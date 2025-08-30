'''
static_dgi_threshold.py

Compute embeddings with the pre-trained DGI encoder and apply a distance threshold
for anomaly detection using the same global configuration and model definitions
as your RL pipeline—self-contained.

This version uses the training-set centroid for both threshold tuning and evaluation,
and also reports train-set ROC/F1 for sanity checks.

Usage:
    python static_dgi_threshold.py
'''
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from src.data_loader import DataLoader
from src.graph_builder import GraphBuilder

# --- SIEMGAT Definition ----------------------------------------------------
class SIEMGAT(nn.Module):
    def __init__(self, in_channels, hidden, heads, dropout):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden * heads, hidden * heads,
                             heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

# --- Global paths & hyperparameters ----------------------------------------
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(BASE_DIR, 'data')
FEATURE_CSV  = os.path.join(DATA_DIR, 'features.csv')
SUMMARY_PATH = os.path.join(DATA_DIR, 'summary_3s.parquet')
PRE_HIDDEN   = 47
PRE_HEADS    = 1
PRE_DROPOUT  = 0.4837
SPLIT_RATIO  = 0.8

# --- Load data, labels, and graph ------------------------------------------
loader = DataLoader(data_dir=DATA_DIR, feature_csv_path=FEATURE_CSV)
df = loader.data_frames.copy()
df['window_start'] = df['Stime'].dt.floor('3s')
labels_df = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
summ = pd.read_parquet(SUMMARY_PATH)
summ = summ.merge(labels_df, on=['dstip','window_start'], how='left').fillna(0)
summ['Label'] = summ['Label'].astype(int)

parts     = loader.participants
edge_np,_ = GraphBuilder.by_subnet(parts, mask_octets=3)
edge_index= torch.as_tensor(edge_np, dtype=torch.long)

# --- Feature columns --------------------------------------------------------
feat_cols = [c for c in summ.columns
             if c not in {'dstip','window_start','window_end','attack_cat','Label'}]
unique_ws = sorted(summ['window_start'].unique())

# --- Initialize encoder ----------------------------------------------------
in_ch   = len(feat_cols)
encoder = SIEMGAT(in_ch, PRE_HIDDEN, PRE_HEADS, PRE_DROPOUT)
# To load pre-trained weights: encoder.load_state_dict(torch.load('dgi_encoder.pth'))
encoder.eval()

# --- Compute embeddings and labels -----------------------------------------
Z_list, Y_list = [], []
for ws in unique_ws:
    grp = summ[summ['window_start']==ws]
    M = np.zeros((len(parts), len(feat_cols)), dtype=np.float32)
    y = []
    for i, ip in enumerate(parts):
        row = grp[grp['dstip']==ip]
        if not row.empty:
            M[i] = row[feat_cols].iloc[0].values.astype(np.float32)
            y.append(int(row['Label'].iloc[0]))
        else:
            y.append(0)
    with torch.no_grad():
        z = encoder(torch.as_tensor(M), edge_index).numpy()
    Z_list.append(z)
    Y_list.append(y)
Z = np.vstack(Z_list)
Y = np.hstack(Y_list)

# --- Chronological split ---------------------------------------------------
N = len(parts)
split_ws = int(SPLIT_RATIO * len(unique_ws))
split_pt = split_ws * N
Z_tr, Y_tr = Z[:split_pt], Y[:split_pt]
Z_te, Y_te = Z[split_pt:], Y[split_pt:]

# --- Centroid & threshold tuning on train split ----------------------------
mu_tr = Z_tr.mean(axis=0)
def find_threshold(Z_train, Y_train, steps=200):
    d = np.linalg.norm(Z_train - mu_tr, axis=1)
    ths = np.linspace(d.min(), d.max(), steps)
    best_t, best_auc = ths[0], 0.0
    for t in ths:
        preds = (d > t).astype(int)
        auc = roc_auc_score(Y_train, preds)
        if auc > best_auc:
            best_auc, best_t = auc, t
    return best_t
threshold = find_threshold(Z_tr, Y_tr)

# --- Evaluate on train for sanity -----------------------------------------
d_tr = np.linalg.norm(Z_tr - mu_tr, axis=1)
preds_tr = (d_tr > threshold).astype(int)
roc_tr = roc_auc_score(Y_tr, preds_tr)
f1_tr  = f1_score(Y_tr, preds_tr)
print(f"Train   → ROC={roc_tr:.4f}, F1={f1_tr:.4f}, threshold={threshold:.4f}")

# --- Evaluate on held-out set ---------------------------------------------
d_te = np.linalg.norm(Z_te - mu_tr, axis=1)
preds_te = (d_te > threshold).astype(int)
roc_te = roc_auc_score(Y_te, preds_te)
f1_te  = f1_score(Y_te, preds_te)
print(f"Test    → ROC={roc_te:.4f}, F1={f1_te:.4f}")
