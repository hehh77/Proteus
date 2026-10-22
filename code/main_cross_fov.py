import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from model import Proteus


REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
TEST_IMAGE_ORDER = (3, 6, 2, 4, 5)
CONTROL_IMAGE_IDS = (1,)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_demo(data_dir):
    frame = pd.read_csv(data_dir / "MIBI2_demo.csv")
    priors = np.load(data_dir / "marker_embedding/MIBI2_marker_embeddings.npy",
                     allow_pickle=True).item()
    if not isinstance(priors, dict) or not priors or not all(isinstance(k, str) for k in priors):
        raise ValueError("Marker embeddings must be a nonempty marker-name dictionary.")
    markers = list(priors)
    required = markers + ["image_id", "cellLabel", "cellType", "cellTypeIdx",
                          "X_cent", "Y_cent"]
    if len(set(markers)) != len(markers):
        raise ValueError("Marker names must be unique.")
    if set(markers) & {"image_id", "cellLabel", "cellType", "cellTypeIdx",
                       "X_cent", "Y_cent", "identifier", "Annotation_num"}:
        raise ValueError("Metadata must not be used as marker features.")
    if set(required) - set(frame.columns) or frame[required].isna().any().any():
        raise ValueError("Missing required columns or values.")
    if frame.duplicated(["image_id", "cellLabel"]).any():
        raise ValueError("Duplicate image_id/cellLabel pairs.")
    for column in ("image_id", "cellTypeIdx"):
        values = frame[column].to_numpy()
        if not np.isfinite(values).all() or not np.equal(values, values.astype(int)).all():
            raise ValueError(column + " must contain integer identifiers.")
    mapping = frame[["cellTypeIdx", "cellType"]].drop_duplicates().sort_values("cellTypeIdx")
    if mapping.cellTypeIdx.duplicated().any() or mapping.cellType.duplicated().any():
        raise ValueError("Each cell type must map to exactly one class index and vice versa.")
    if mapping.cellTypeIdx.tolist() != list(range(len(mapping))):
        raise ValueError("Class indices must be consecutive integers starting at zero.")
    classes = mapping.cellType.tolist()
    class_ids = frame.cellType.map({name: i for i, name in enumerate(classes)})
    if class_ids.isna().any() or not np.array_equal(class_ids, frame.cellTypeIdx):
        raise ValueError("Cell labels do not match the fixed class mapping.")
    info = {"marker_names": markers, "class_names": classes}

    # Explicit marker selection excludes every metadata and target column.
    expression = frame[markers].to_numpy(dtype=np.float32)
    coordinates = frame[["X_cent", "Y_cent"]].to_numpy(dtype=np.float64)
    if not np.isfinite(expression).all() or not np.isfinite(coordinates).all():
        raise ValueError("Non-finite expression or coordinate values.")
    coordinate_statistics = {}
    for image_id in sorted(frame.image_id.unique()):
        rows = frame.image_id.to_numpy() == image_id
        mean = coordinates[rows].mean(axis=0)
        std = coordinates[rows].std(axis=0, ddof=1)
        if not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError("Each image needs nonconstant spatial coordinates.")
        # Whole-image inference: each image uses only its own unlabeled
        # coordinates. No coordinate statistics are shared between images.
        coordinates[rows] = (coordinates[rows] - mean) / (std + 1e-9)
        coordinate_statistics[str(int(image_id))] = {"mean": mean.tolist(),
                                                     "std": std.tolist()}
    embeddings = np.stack([priors[name] for name in markers]).astype(np.float32)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("Invalid marker embeddings.")
    dataset = TensorDataset(torch.from_numpy(expression),
                            torch.from_numpy(coordinates.astype(np.float32)),
                            torch.from_numpy(frame.cellTypeIdx.to_numpy(dtype=np.int64)))
    return frame, dataset, torch.from_numpy(embeddings), info, coordinate_statistics


def make_splits(frame, info):
    test_images = TEST_IMAGE_ORDER
    controls = set(CONTROL_IMAGE_IDS)
    images = frame.image_id.to_numpy()
    if len(test_images) != 5 or len(set(test_images)) != 5:
        raise ValueError("The demo requires five distinct non-control test images.")
    if controls & set(test_images) or set(images) != controls | set(test_images):
        raise ValueError("Control and test image definitions are inconsistent.")
    splits = []
    test_coverage = np.zeros(len(frame), dtype=int)
    for f, test_image in enumerate(test_images):
        validation_image = test_images[(f + 1) % len(test_images)]
        rows = {
            "train": np.flatnonzero(~np.isin(images, [test_image, validation_image])),
            "validation": np.flatnonzero(images == validation_image),
            "test": np.flatnonzero(images == test_image),
        }
        groups = {name: set(images[ix]) for name, ix in rows.items()}
        for left, right in (("train", "validation"), ("train", "test"),
                            ("validation", "test")):
            if groups[left] & groups[right]:
                raise ValueError("An image appears in multiple partitions.")
        if controls - groups["train"] or controls & (groups["validation"] | groups["test"]):
            raise ValueError("Control images must be training-only.")
        if any(len(ix) == 0 for ix in rows.values()):
            raise ValueError("Empty data partition.")
        if set(frame.iloc[rows["train"]].cellTypeIdx) != set(range(len(info["class_names"]))):
            raise ValueError("The training partition does not cover all defined classes.")
        test_coverage[rows["test"]] += 1
        splits.append(rows)
        print("Fold {}: ".format(f + 1) + "; ".join(
            "{} images={} cells={}".format(name, sorted(int(x) for x in groups[name]), len(ix))
            for name, ix in rows.items()), flush=True)
    if not np.array_equal(test_coverage, (~np.isin(images, list(controls))).astype(int)):
        raise ValueError("Each non-control demo cell must be tested exactly once.")
    return splits


def evaluate(model, loader, device, num_classes):
    model.eval()
    truth, predictions = [], []
    with torch.no_grad():
        for expression, coordinates, labels in loader:
            logits, _ = model(expression.to(device), coordinates.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            truth.extend(labels.tolist())
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=list(range(num_classes)), average="macro", zero_division=0)
    metrics = dict(zip(METRICS, map(float, [accuracy_score(truth, predictions),
                                         precision, recall, f1])))
    return metrics, predictions


def train_fold(fold, rows, frame, dataset, embeddings, info, coordinate_stats, args, output, device):
    set_seed(args.seed)
    directory = output / "fold_{}".format(fold)
    directory.mkdir()
    assignment = frame[["image_id", "cellLabel", "cellType", "cellTypeIdx"]].copy()
    assignment.insert(0, "demo_row", np.arange(len(frame)))
    assignment["partition"] = ""
    for name, ix in rows.items():
        assignment.loc[ix, "partition"] = name
    assignment.to_csv(directory / "split_assignment.csv", index=False)
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {name: DataLoader(Subset(dataset, ix.tolist()), batch_size=args.batch_size,
                               shuffle=(name == "train"), num_workers=0,
                               generator=generator if name == "train" else None)
               for name, ix in rows.items()}
    model_config = {"P": len(info["marker_names"]), "marker_embed_dim": embeddings.shape[1],
                    "d_model": 128, "num_heads": 8, "num_layers": 6,
                    "num_classes": len(info["class_names"]), "dropout": 0.1,
                    "coord_embed_dim": 128}
    model = Proteus(initial_marker_embeds=embeddings.clone(), **model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_f1, stale, history = -1.0, 0, []
    checkpoint_path = directory / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for expression, coordinates, labels in loaders["train"]:
            expression, coordinates, labels = (expression.to(device), coordinates.to(device),
                                                 labels.to(device))
            optimizer.zero_grad()
            logits, _ = model(expression, coordinates)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        val_metrics, _ = evaluate(model, loaders["validation"], device, len(info["class_names"]))
        record = {"epoch": epoch, "train_loss": total_loss / len(rows["train"]),
                  "learning_rate": optimizer.param_groups[0]["lr"]}
        record.update({"validation_" + k: v for k, v in val_metrics.items()})
        history.append(record)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        print("Fold {} epoch {}/{}: loss={:.4f}, validation Macro F1={:.4f}".format(
            fold, epoch, args.epochs, record["train_loss"], val_metrics["macro_f1"]), flush=True)
        scheduler.step(val_metrics["macro_f1"])
        if val_metrics["macro_f1"] > best_f1:
            best_f1, stale = val_metrics["macro_f1"], 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": model_config,
                        "epoch": epoch, "validation_metrics": val_metrics,
                        "marker_names": info["marker_names"], "class_names": info["class_names"],
                        "coordinate_statistics": coordinate_stats,
                        "split_images": {k: sorted(int(x) for x in frame.iloc[ix].image_id.unique())
                                         for k, ix in rows.items()}}, checkpoint_path)
        else:
            stale += 1
            if stale >= args.patience:
                break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    # Test labels are used only here, after checkpoint selection has finished.
    test_metrics, predictions = evaluate(model, loaders["test"], device, len(info["class_names"]))
    predicted = assignment.iloc[rows["test"]].copy()
    predicted["predicted_cellTypeIdx"] = predictions
    predicted["predicted_cellType"] = [info["class_names"][i] for i in predictions]
    predicted.to_csv(directory / "test_predictions.csv", index=False)
    result = {"fold": fold, "best_epoch": checkpoint["epoch"],
              "n_test_cells": len(rows["test"]), **test_metrics}
    save_json(directory / "metrics.json", result)
    print("Fold {} test metrics: {}".format(fold, test_metrics), flush=True)
    return result


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=["1", "2", "3", "4", "5", "all"], default="1")
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--patience", type=positive_int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, default=4,
                        help="PyTorch CPU thread count; ignored by CUDA kernels.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data/MIBI2")
    parser.add_argument("--output-dir", type=Path,
                        help="New output directory. Existing directories are never overwritten.")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate data and all five grouped splits without training.")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    frame, dataset, embeddings, info, coordinate_stats = load_demo(args.data_dir)
    splits = make_splits(frame, info)
    if args.check_only:
        print("Validated {} cells, {} markers, {} classes and five disjoint-image splits.".format(
            len(frame), len(info["marker_names"]), len(info["class_names"])))
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    output = args.output_dir or (REPO_ROOT / "Result" / (
        "MIBI2_cross_fov_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
    output.mkdir(parents=True, exist_ok=False)
    run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_config.update(device=str(device), torch_version=str(torch.__version__),
                      model="Proteus from code/model.py; no sample ID input",
                      demo_only=True)
    save_json(output / "run_config.json", run_config)
    print("Device: {}; outputs: {}".format(device, output.resolve()), flush=True)
    folds = list(range(1, 6)) if args.fold == "all" else [int(args.fold)]
    results = []
    for fold in folds:
        results.append(train_fold(fold, splits[fold - 1], frame, dataset, embeddings,
                                  info, coordinate_stats, args, output, device))
        pd.DataFrame(results).to_csv(output / "fold_metrics.csv", index=False)
    summary = {"n_folds": len(results), "demo_only": True,
               "aggregation": "unweighted fold mean; sample standard deviation (ddof=1)",
               "metrics": {}}
    for metric in METRICS:
        values = [r[metric] for r in results]
        summary["metrics"][metric] = {"mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}
    save_json(output / "summary.json", summary)
    print("Completed. These demo metrics are not full-data manuscript results.", flush=True)


if __name__ == "__main__":
    main()
