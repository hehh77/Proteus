import torch
import numpy as np
import pandas as pd
import logging
import os
from datetime import datetime
from scipy.spatial.distance import cdist

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def create_experiment_folders(base_name="CODEX"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{base_name}_{timestamp}"
    base_dir = f"../Result/{experiment_name}"
    
    folders = {
        'base': base_dir,
        'models': os.path.join(base_dir, 'models'),
        'logs': os.path.join(base_dir, 'logs'),
    }
    
    for folder in folders.values():
        os.makedirs(folder, exist_ok=True)
        
    return folders

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def setup_logger(log_dir):
    log_file = os.path.join(log_dir, 'training.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger()


def evaluate_model(model, data_loader, device):
    """Evaluates the model on a given dataset."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for x_expr, xy, labels in data_loader:
            x_expr, xy, labels = x_expr.to(device), xy.to(device), labels.to(device)
            # Proteus model expects xy coordinates
            logits, _ = model(x_expr, xy) 
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0 
    ) 
    
    return accuracy, precision, recall, f1


def get_all_embedding(model, data_loader, device):
    model.eval()
    
    all_cell_embeddings = []
    all_protein_embeddings = []
    all_attn_weights = []

    with torch.no_grad():
        for x_expr, xy, labels in data_loader:
            x_expr, xy, labels = x_expr.to(device), xy.to(device), labels.to(device)
            cell_embeds, protein_embeds, attn_weights = model.get_embeddings(x_expr, xy)

            all_cell_embeddings.append(cell_embeds)
            all_protein_embeddings.append(protein_embeds)
            all_attn_weights.append(attn_weights)

    all_cell_embeddings = torch.cat(all_cell_embeddings, dim=0)
    all_protein_embeddings = torch.cat(all_protein_embeddings, dim=0)
    all_attn_weights = torch.cat(all_attn_weights, dim=0)

    return all_cell_embeddings, all_protein_embeddings, all_attn_weights


def load_adj_and_features(threshold=0.03,path = None):

    unused_column = ["core","id","CellId","X","Y","Tumor"]
    if path is None:
        print("Please input the path of the feature file")
        return None

    feature_file = pd.read_csv(path)
    proteins_all = list(feature_file.columns)[3:]
    cell_list = list(feature_file.iloc[:,0])
    location_x = np.array(feature_file['X']).reshape(-1,1)
    location_y = -np.array(feature_file['Y']).reshape(-1,1)
    features = feature_file.drop(unused_column, axis=1).values
    location = np.concatenate((location_x, location_y),axis=1)
    cell_distance = cdist(location,location, 'euclid')
    Min = np.min(cell_distance)
    Max = np.max(cell_distance)
    cell_distance = (cell_distance - Min) / (Max - Min)
    adj_threshold = np.where(cell_distance<threshold,1,0)

    return location, cell_list,features,proteins_all,adj_threshold

def shd_score(adj,label):
    np.fill_diagonal(adj,0)
    label_consistent_num = 0
    for i in range(adj.shape[0]):
        label_ = np.where(label==label[i],1,0)
        sum_ = adj[i,:]*label_
        label_consistent_num += sum_.sum()
    return label_consistent_num/adj.sum()