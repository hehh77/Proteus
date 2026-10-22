#  Proteus

## a context-aware interpretable deep learning framework for multi-level single-cell spatial proteomics analysis

![Alt text](./fig1.png "Optional title")

## Hardware requirements
`Proteus` package requires only a standard computer with enough RAM and a NVIDIA GPU to support operations.
We ran the demo using the following specs:

+ CPU: 32 cores, 2.60 GHz/core
+ RAM: 64 GB
+ GPU: NVIDIA GeForce RTX 3090

## System requirements
This tool is supported for Linux. The tool has been tested on the following system:

+ Debian Linux 6.1.94-1 (kernel version 6.1.0-22) with x86_64 architecture

## Installation
To install the required packages for running Proteus, please use the following command:
```bash
conda create -n <env_name> python==3.9
conda activate <env_name>
pip install -r requirements.txt
```

### Time cost
Typical install time on a "normal" desktop computer is about 30 minutes.



## Usage
The utilization of Proteus involves a few key stages. Firstly, it is necessary to prepare and process spatial proteomics data. Following data preparation, the model training can be conducted. Once a model is trained, it can then be applied for further analysis and to explore potential insights from spatial proteomics data. Note that all the commands are run in the `code` folder.

```bash
cd ./code
```

## Dataset Pre-processing

### Data Storage and Demo Dataset
Single-cell spatial proteomics data should be placed within the ./data/ directory. For demonstration purposes, we have included the CODEX dataset, which is located in the ./data/CODEX/ folder.

### Running the Dataset Splitting Script
Once the data is in place, the dataset splitting script needs to be executed. This script prepares the data by dividing it into training and testing sets for cross-validation. This CODEX example uses random cell-level splits to demonstrate annotation within sampled tissue. Cells from the same image can occur in different partitions, so this example does not assess transfer to an unseen image. For grouped evaluation, use the optional [MIBI2 cross-FOV example](#optional-cross-fov-training-on-the-mibi2-demo-dataset) below.

Execute the following command from the code directory:
```bash
python dataset_processing.py
```
### Expected Output
Upon script completion, the following files and folders will be generated within the ./data/CODEX/fold/ directory (when processing the CODEX dataset):

- fold_{fold}_training: Files containing the training data for each fold.
- fold_{fold}_test: Files containing the test data for each fold.
- cell_type_mapping: A file mapping cell types.

The raw CODEX data, which was used to generate this demo dataset, can be downloaded from the 
[MAPS Zenodo repository](https://zenodo.org/records/10067010).

### Marker Embeddings
For the demo, pre-processed marker embeddings using ESM3, named "CODEX_marker_embeddings.npy", have been provided in the marker_embedding/ folder.


## Model Training

### Running the Training Script
Execute the following command from the code directory for model training:
```bash
python main.py
```

### Time cost
Expected run time for demo on a "normal" desktop computer is about 300 minutes. This duration may vary depending on the hardware specifications and the size of the dataset.

### Expected Output
Upon successful execution, the script will create a new directory under `../Result`. The directory will be named `CODEX_{timestamp}`, where `{timestamp}` represents the date and time of the run.
This directory will contain the following subfolders and files:

- `logs`: This folder contains the logging information for the training process. It contains training.log: Records the training progress, including metrics and other relevant information for each epoch and fold.
- `models`: This folder stores the trained model weights. It contains `best_model_fold{fold_number}.pt`: The saved weights of the best performing model for each cross-validation fold.



## (Optional) Cross-FOV Training on the MIBI2 Demo Dataset

A sampled MIBI2 dataset and matching marker embeddings are provided in `data/MIBI2/` for training on separate fields of view (FOVs). Training, validation and test images are disjoint, and the control image is used only for training. The script checks this separation and selects the checkpoint using validation Macro F1.

From the `code` directory, run:

```bash
python main_cross_fov.py --fold 1 --epochs 20
```

Use `--fold all` to run five folds sequentially, or `--check-only` to inspect the splits without training. Checkpoints, predictions and metrics are saved under `Result/MIBI2_cross_fov_<timestamp>/` at the repository root. This small demo illustrates the grouped training workflow; it does not reproduce the full-data manuscript benchmarks.

## (Optional) Training on Custom Datasets: Preparation and Embedding Extraction
For custom datasets, the following guidelines apply:

### Data Formatting:
- Data must be pre-processed into a CSV file.
- Each row in the CSV is to represent a single cell.

The columns must include:

- Marker Columns: n columns, where each column represents a specific protein marker, and the corresponding cell value indicates the expression level for that marker.

- Other Information Columns: m columns containing additional information.
Required Spatial Coordinates: Columns named "X_cent" and "Y_cent" must be included to represent the spatial x and y coordinates of each cell.

- Labels for Training: It is recommended to include columns relevant to the specific analysis task, such as "cellType" or other categorical or continuous labels for model training.

### Marker Embedding Extraction with ESM3:
After data formatting, embeddings for the protein markers need to be extracted using ESM3. Please refer to the official [ESM3 tutorial and repository](https://github.com/evolutionaryscale/esm) for detailed instructions on embedding extraction.
Extracted embeddings are to be saved as a .npy file.

The .npy file must contain a Python dictionary. In this dictionary:
- The keys must be strings that exactly match the marker column names in the CSV dataset.
- The values should be the corresponding numerical embedding arrays (e.g., NumPy arrays) extracted by ESM3 for each protein marker.

### Tutorial for Embedding Analysis and Visualization
After training your model, you can use the provided Jupyter notebook tutorial to load the saved model and extract embeddings for downstream analysis. The tutorial is located in the `./tutorial` folder and demonstrates:

- Loading a trained model and extracting cell-level embeddings
- UMAP visualization of learned embeddings
- Cell type clustering analysis
- Distance analysis between cell type centers
- Neighborhood diversity and purity calculations
- Spatial heterogeneity degree (Shd) analysis

To use the tutorial:
1. Navigate to the `./tutorial` folder
2. Open `cell_level_embedding_analysis.ipynb`
3. **Important**: Update the `saved_path` variable to point to your trained model checkpoint. Replace CODEX_XXXXXXXX_XXXXXX with your actual result directory name generated during training.

The notebook provides comprehensive examples for performing various downstream analyses on the learned embeddings.


### Tutorial for Cell-Marker Interaction Matrix Analysis
This tutorial demonstrates how to extract the cell-marker interaction matrix from a trained model and use it for downstream biological analysis, using the MIBI2 dataset. The tutorial demonstrates:

- Extracting cell-marker attention scores from a trained model
- Cell-type-level attention heatmaps across markers
- Marker co-attention networks for representative cell clusters
- Differential marker expression analysis
- Pathway enrichment analysis of highly attended markers

To use the tutorial:
1. Navigate to the `./tutorial` folder
2. Open `cell_marker_interaction_analysis.ipynb`
3. **Important**: Update the `saved_path` variable to point to your trained model checkpoint. Replace XXXXXXXX_XXXXXX with your actual result directory name generated during training.

**Interpretation note**: The cell-marker interaction matrix contains model-derived attention scores. These analyses are exploratory and intended for hypothesis generation and prioritization. Attention scores and the resulting co-attention networks should not be interpreted as direct evidence of physical protein interactions, causal regulatory dependencies, or validated disease mechanisms.

### Tutorial for Marker Embedding Analysis
This tutorial demonstrates how to extract the context-updated marker embeddings from a trained model and interpret them, using the MIBI2 dataset. The tutorial demonstrates:

- Extracting initial (ESM3-derived) and context-updated marker embeddings
- Visualizing marker embedding structure before and after training
- Differential marker expression analysis in the tumor compartment
- Construction of marker similarity networks from the updated embeddings

To use the tutorial:
1. Navigate to the `./tutorial` folder
2. Open `marker_embedding_analysis.ipynb`
3. **Important**: Update the `saved_path` variable to point to your trained model checkpoint. Replace XXXXXXXX_XXXXXX with your actual result directory name generated during training.

**Interpretation note**: Markers with similar updated embeddings can be interpreted as having related model-derived roles in the supervised task for the analyzed dataset. Such proximity does not by itself demonstrate direct physical interaction, co-regulation, or causal dependency, and the two embedding spaces are projected independently, so their coordinates should not be compared point by point.


### Tutorial for End-to-End Model Training and Output Extraction
This tutorial demonstrates the complete Proteus workflow on the bundled CODEX demo dataset, from data preparation through to the extraction of all three model outputs. It is self-contained and requires no additional downloads. The tutorial demonstrates:

- Stratified splitting of the CODEX demo dataset into training, validation, and test sets 
- Model training with validation-based checkpoint selection
- Evaluation on the held-out test set
- Extraction and visualization of the three Proteus outputs: cell-level embeddings, the cell-marker interaction matrix, and updated marker embeddings
- Export of all outputs to disk for use in downstream analysis

To use the tutorial:
1. Navigate to the `./tutorial` folder
2. Open `end_to_end_worked_tutorial.ipynb`
3. Run all cells. Model outputs and figures are written to `./tutorial/result/`.

**Note**: To keep this tutorial practical to run, the model is trained for 20 epochs. This abbreviated setting is intended to demonstrate the complete workflow and is not the recommended configuration for a scientific analysis.



## Data Availability
The repository includes the CODEX demo and a randomly sampled MIBI2 subset for the optional cross-FOV example. The full source CODEX, MIBI1, and MIBI2 datasets can be downloaded from the
[MAPS Zenodo repository](https://zenodo.org/records/10067010). The hIntestine dataset can be downloaded from the
[DRYAD repository](https://datadryad.org/landing/show?id=doi%3A10.5061%2Fdryad.g4f4qrfrc). 

