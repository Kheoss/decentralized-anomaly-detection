
#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.nn import GATConv
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score, roc_auc_score
from src.data_loader import DataLoader

# --- Hyperparameters ---
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
FEATURE_CSV = os.path.join(DATA_DIR, 'features.csv')
SUMMARY_PATH = os.path.join(DATA_DIR, 'summary_3s.parquet')
NUM_ENVS = 6
CHUNK_SIZE = 2048
EPISODES = 3

# DGI dims and online update
DGI_HIDDEN = 64
DGI_OUT = 32
DGI_LR = 1e-3
DGI_STEPS_PER_EP = 10  # number of online DGI updates per episode

# Reward shaping weights
tp, fp, fn = 1.0, 0.5, 0.2

# --- DGI Encoder & loss ---
class DGIEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, heads=1):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads)
        self.conv2 = GATConv(hidden_dim * heads, out_dim, heads=1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x, edge_index):
        x = x.float()
        h = F.elu(self.conv1(x, edge_index))
        h = self.dropout(h)
        return self.conv2(h, edge_index)


def dgi_loss(encoder, x_real, edge_index):
    z_real = encoder(x_real, edge_index)
    summary = torch.sigmoid(z_real.mean(dim=0))
    perm = torch.randperm(z_real.size(0))
    z_corr = encoder(x_real[perm], edge_index)
    pos_score = (z_real * summary).sum(dim=1)
    neg_score = (z_corr * summary).sum(dim=1)
    return - (F.logsigmoid(pos_score).mean() + F.logsigmoid(-neg_score).mean())

# --- Environment per-agent ---
class SingleIPEnv(gym.Env):
    def __init__(self, data, labels, weight):
        super().__init__()
        self.data = data  # shape (T, F+DGI_OUT)
        self.labels = labels
        self.weight = weight
        self.T, self.feat_dim = data.shape
        self.t = 0
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.feat_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(2)

    def reset(self, **kwargs):
        self.t = 0
        return self.data[self.t], {}

    def step(self, action):
        lbl = self.labels[self.t]
        act = int(action)
        if act == 1 and lbl == 1:
            r = tp
        elif act == 1 and lbl == 0:
            r = -fp
        elif act == 0 and lbl == 1:
            r = -fn
        else:
            r = 0.0
        r *= self.weight
        self.t += 1
        done = self.t >= self.T
        obs = self.data[self.t] if not done else np.zeros(self.feat_dim, dtype=np.float32)
        return obs, float(r), done, False, {}

if __name__ == '__main__':
    # Load & preprocess data
    loader = DataLoader(data_dir=DATA_DIR, feature_csv_path=FEATURE_CSV)
    df = loader.data_frames.copy()
    df['window_start'] = df['Stime'].dt.floor('3s')
    lbl_df = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
    summary = pd.read_parquet(SUMMARY_PATH).merge(
        lbl_df, on=['dstip','window_start'], how='left'
    ).fillna(0)
    summary['Label'] = summary['Label'].astype(int)

    # Participants and feature columns
    participants = loader.participants
    feat_cols = [c for c in summary.columns if c not in {
        'dstip','window_start','window_end','attack_cat','Label'
    }]
    windows = sorted(summary['window_start'].unique())
    T = len(windows)
    feat_dim = len(feat_cols)

    # Build raw feature & label arrays
    data_all = np.zeros((T, len(participants), feat_dim), dtype=np.float32)
    labels_all = np.zeros((T, len(participants)), dtype=int)
    for t, ws in enumerate(windows):
        grp = summary[summary['window_start'] == ws]
        for j, ip in enumerate(participants):
            row = grp[grp['dstip'] == ip]
            if not row.empty:
                data_all[t,j] = row[feat_cols].iloc[0].to_numpy()
                labels_all[t,j] = int(row['Label'].iloc[0])

    # Filter active IPs
    pos_counts = labels_all.sum(axis=0)
    act_idxs = np.where(pos_counts > 0)[0]
    parts = [participants[i] for i in act_idxs]
    data_all = data_all[:, act_idxs]
    labels_all = labels_all[:, act_idxs]
    N = len(parts)

    # Construct /24 subnet edges
    edges = []
    for i, ip_i in enumerate(parts):
        net_i = ip_i.rsplit('.', 1)[0]
        for j, ip_j in enumerate(parts):
            if i < j and ip_j.startswith(net_i + '.'):
                edges += [(i,j),(j,i)]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    # Device, encoder, optimizer, scaler
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    encoder = DGIEncoder(feat_dim, DGI_HIDDEN, DGI_OUT).to(device)
    dgi_optimizer = Adam(encoder.parameters(), lr=DGI_LR)
    scaler = StandardScaler().fit(data_all.reshape(-1, feat_dim))

    # RL loop with online DGI
    for ep in range(1, EPISODES+1):
        print(f"=== Episode {ep}/{EPISODES} ===")

        # 1) Online DGI updates on random time slices
        encoder.train()
        for _ in range(DGI_STEPS_PER_EP):
            t_idx = np.random.randint(0, T)
            x = torch.from_numpy(scaler.transform(data_all[t_idx])).to(device)
            loss = dgi_loss(encoder, x, edge_index.to(device))
            dgi_optimizer.zero_grad()
            loss.backward()
            dgi_optimizer.step()

        # 2) Compute updated embeddings for all timesteps
        encoder.eval()
        with torch.no_grad():
            embeddings = np.stack([
                encoder(torch.from_numpy(scaler.transform(data_all[t])).to(device), edge_index.to(device))
                .cpu().numpy() for t in range(T)
            ], axis=0)

        # 3) Concatenate raw features + embeddings
        data_ext = np.concatenate([data_all, embeddings], axis=2)
        split = int(0.8 * T)

        # 4) Build per-agent environments & models
        models, train_envs, eval_envs = {}, {}, {}
        weights = 1.0 / (labels_all.mean(axis=0) + 1e-3)
        for i, ip in enumerate(parts):
            Xi, yi, w = data_ext[:, i], labels_all[:, i], weights[i]
            Xtr, ytr = Xi[:split], yi[:split]
            Xev, yev = Xi[split:], yi[split:]

            train_envs[i] = DummyVecEnv([
                lambda d=Xtr, l=ytr, wt=w: SingleIPEnv(d, l, wt)
                for _ in range(NUM_ENVS)
            ])
            eval_envs[i] = SingleIPEnv(Xev, yev, w)

            model_path = os.path.join(DATA_DIR, f'ppo_ip_{ip}')
            if os.path.isfile(model_path):
                model = RecurrentPPO.load(model_path, env=train_envs[i], device=device)
                print(f"Loaded model for {ip}")
            else:
                model = RecurrentPPO(
                    'MlpLstmPolicy', train_envs[i],
                    learning_rate=1e-3, n_steps=CHUNK_SIZE,
                    batch_size=128, gamma=0.99, verbose=0
                )
                print(f"Created new model for {ip}")
            models[i] = model

        # 5) Train & evaluate per-IP, then global
        y_true_global, y_pred_global = [], []
        for i, ip in enumerate(parts):
            model = models[i]
            model.learn(total_timesteps=split * NUM_ENVS, reset_num_timesteps=False)

            env = eval_envs[i]
            obs, _ = env.reset()
            done = False
            y_true, y_pred = [], []
            while not done:
                act, _ = model.predict(obs, deterministic=True)
                obs, _, done, _, _ = env.step(act)
                y_pred.append(int(act))
                y_true.append(int(env.labels[env.t-1]))

            y_true_global.extend(y_true)
            y_pred_global.extend(y_pred)

            print(f"IP {ip}: P={precision_score(y_true,y_pred):.3f}, R={recall_score(y_true,y_pred):.3f}, "
                  f"A={accuracy_score(y_true,y_pred):.3f}, F1={f1_score(y_true,y_pred):.3f}, "
                  f"ROC={roc_auc_score(y_true,y_pred):.3f}")

        p, r, a, f1, roc = (
            precision_score(y_true_global,y_pred_global),
            recall_score(y_true_global,y_pred_global),
            accuracy_score(y_true_global,y_pred_global),
            f1_score(y_true_global,y_pred_global),
            roc_auc_score(y_true_global,y_pred_global)
        )
        print(f"Overall: P={p:.3f}, R={r:.3f}, A={a:.3f}, F1={f1:.3f}, ROC={roc:.3f}\n")

    # Save models
    for i, ip in enumerate(parts):
        models[i].save(os.path.join(DATA_DIR, f'ppo_ip_{ip}'))
    print("Done.")

