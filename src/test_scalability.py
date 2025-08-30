#!/usr/bin/env python3
import os
import time
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.nn import GATConv
from sklearn.preprocessing import StandardScaler
import networkx as nx
import matplotlib.pyplot as plt

# --- Configuration ---
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
SUMMARY_PATH = os.path.join(DATA_DIR, 'summary_3s.parquet')
# Scalability sweep factors (replication multipliers)
SCALE_FACTORS = [20, 40, 80, 160, 320, 640, 1280, 2560]
EPOCHS = 100               # realistic number of DGI training epochs
SIM_LATENCY = 0.002        # 2 ms simulated network latency per message
GOSSIP_FANOUT = 3          # peers per node per gossip round

# --- DGI Encoder & Loss Definition ---
class DGIEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=1):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads)
        self.conv2 = GATConv(hidden_dim * heads, out_dim, heads=1)
        self.dropout = nn.Dropout(0.3)
    def forward(self, x, edge_index):
        h = F.elu(self.conv1(x, edge_index))
        return self.conv2(self.dropout(h), edge_index)

def dgi_loss(encoder, x_real, edge_index):
    z = encoder(x_real, edge_index)
    summary = torch.sigmoid(z.mean(dim=0))
    perm = torch.randperm(z.size(0))
    z_perm = encoder(x_real[perm], edge_index)
    pos = (z * summary).sum(dim=1)
    neg = (z_perm * summary).sum(dim=1)
    return - (F.logsigmoid(pos).mean() + F.logsigmoid(-neg).mean())

# --- Helper: Build Data and Graph ---
def build_scale(factor):
    # Load and replicate dataset
    summary = pd.read_parquet(SUMMARY_PATH)
    dfs = []
    for r in range(factor):
        df = summary.copy()
        df['dstip'] = df['dstip'].apply(lambda ip: f"{r}.{ip.split('.')[-1]}")
        dfs.append(df)
    expanded = pd.concat(dfs, ignore_index=True)
    # Feature columns
    disallowed = {'dstip', 'window_start', 'window_end', 'attack_cat'}
    feat_cols = [c for c in expanded.columns if c not in disallowed]
    # Agents and windows
    participants = sorted(expanded['dstip'].unique())
    windows = sorted(expanded['window_start'].unique())
    T, N = len(windows), len(participants)
    # Build feature snapshot from first window
    data_all = np.zeros((T, N, len(feat_cols)), dtype=np.float32)
    for t, ws in enumerate(windows):
        grp = expanded[expanded['window_start']==ws]
        for j, ip in enumerate(participants):
            row = grp[grp['dstip']==ip]
            if not row.empty:
                data_all[t,j] = row[feat_cols].iloc[0].to_numpy()
    # Graph: /24 prefix edges
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i, ip_i in enumerate(participants):
        pfx = ip_i.rsplit('.',1)[0]
        for j, ip_j in enumerate(participants):
            if i<j and ip_j.startswith(pfx+'.'):
                G.add_edge(i,j)
    # Edge index
    ei = torch.tensor(list(G.edges()), dtype=torch.long).t().contiguous()
    ei = torch.cat([ei, ei.flip(0)], dim=1)
    # Adjacency for gossip
    adj = {i:list(G.neighbors(i)) for i in G.nodes()}
    return data_all, feat_cols, ei, adj, N

# --- Main Scalability Sweep ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
results = {'agents': [], 'dgi_time': [], 'gossip_parallel_time': []}

for factor in SCALE_FACTORS:
    print(f"Running scale factor={factor}...")
    data_all, feat_cols, edge_index, adj, N = build_scale(factor)
    # Prepare input
    x_np = StandardScaler().fit(data_all.reshape(-1, len(feat_cols))).transform(data_all[0])
    x = torch.from_numpy(x_np).to(device)
    ei = edge_index.to(device)
    # Profile DGI
    enc = DGIEncoder(len(feat_cols), 64, 32).to(device)
    opt = Adam(enc.parameters(), lr=1e-3)
    enc.train()
    t0 = time.time()
    for _ in range(EPOCHS):
        loss = dgi_loss(enc, x, ei)
        opt.zero_grad(); loss.backward(); opt.step()
    dgi_time = time.time() - t0
    # Profile parallel gossip (per-round latency)
    rounds = int(np.ceil(np.log2(N)))
    # simulate one message overhead (detach before numpy)
    t1 = time.time()
    sample_emb = enc(x, ei)[0].detach().cpu().numpy()
    payload = pickle.dumps(sample_emb)
    _ = pickle.loads(payload)
    overhead = time.time() - t1 - SIM_LATENCY
    gossip_time = rounds * (SIM_LATENCY + overhead)
    # Record
    results['agents'].append(N)
    results['dgi_time'].append(dgi_time)
    results['gossip_parallel_time'].append(gossip_time)
    print(f"N={N}: DGI {dgi_time:.3f}s, Gossip {gossip_time:.3f}s")

# --- Plotting ---
plt.figure()
plt.plot(results['agents'], results['dgi_time'], marker='o')
plt.plot(results['agents'], results['gossip_parallel_time'], marker='o')
plt.xlabel('Number of Agents')
plt.ylabel('Time (s)')
plt.legend(['DGI Compute', 'Gossip Parallel'])
plt.title('Scalability of DGI and Gossip Communication')
plt.grid(True)
out_path = os.path.join(DATA_DIR, 'scalability_plot.png')
plt.savefig(out_path, dpi=300)
print(f"Saved plot to {out_path}")
