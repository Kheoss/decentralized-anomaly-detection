#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import torch
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score, roc_auc_score
from src.data_loader import DataLoader

# Hyperparameters & reward weights
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
FEATURE_CSV = os.path.join(DATA_DIR, 'features.csv')
SUMMARY_PATH = os.path.join(DATA_DIR, 'summary_3s.parquet')

NUM_ENVS = 1        # we’ll use exactly one env per agent
CHUNK_SIZE = 2048   # timesteps per rollout (=> n_steps)
EPISODES = 3        # full passes over the training data
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'

TP_REWARD = 1.0
FP_PENALTY = 0.5
FN_PENALTY = 0.2

class SingleIPEnv(gym.Env):
    def __init__(self, data, labels, weight):
        super().__init__()
        self.data   = data
        self.labels = labels
        self.weight = weight
        self.T, self.F = data.shape
        self.t = 0
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.F,), dtype=np.float32)
        self.action_space      = spaces.Discrete(2)

    def reset(self, **kwargs):
        self.t = 0
        return self.data[self.t], {}

    def step(self, action):
        lbl = self.labels[self.t]
        act = int(action)
        if   act == 1 and lbl == 1:  r = TP_REWARD
        elif act == 1 and lbl == 0:  r = -FP_PENALTY
        elif act == 0 and lbl == 1:  r = -FN_PENALTY
        else:                        r = 0.0
        r *= self.weight

        self.t += 1
        done = self.t >= self.T
        obs  = self.data[self.t] if not done else np.zeros(self.F, dtype=np.float32)
        return obs, float(r), done, False, {}

if __name__ == '__main__':
    # 1) Load & merge labels
    loader = DataLoader(data_dir=DATA_DIR, feature_csv_path=FEATURE_CSV)
    df = loader.data_frames.copy()
    df['window_start'] = df['Stime'].dt.floor('3s')
    lbl_df = (
        df.groupby(['dstip','window_start'])['Label']
          .max()
          .reset_index()
    )

    summary = (
        pd.read_parquet(SUMMARY_PATH)
          .merge(lbl_df, on=['dstip','window_start'], how='left')
          .fillna(0)
    )
    summary['Label'] = summary['Label'].astype(int)

    participants = loader.participants
    feat_cols    = [c for c in summary.columns if c not in {'dstip','window_start','window_end','attack_cat','Label'}]
    windows      = sorted(summary['window_start'].unique())
    T            = len(windows)
    F            = len(feat_cols)

    # 2) Build 3D arrays [time, agent, features/label]
    data_all   = np.zeros((T, len(participants), F), dtype=np.float32)
    labels_all = np.zeros((T, len(participants)),      dtype=int)

    for t, ws in enumerate(windows):
        grp = summary[summary['window_start']==ws]
        for j, ip in enumerate(participants):
            row = grp[grp['dstip']==ip]
            if not row.empty:
                data_all[t,j]   = row[feat_cols].iloc[0].to_numpy(dtype=np.float32)
                labels_all[t,j] = int(row['Label'].iloc[0])

    # keep only IPs with at least one positive
    pos_counts  = labels_all.sum(axis=0)
    active_idxs = np.where(pos_counts > 0)[0]
    active_ips  = [participants[i] for i in active_idxs]

    data   = data_all[:, active_idxs, :]
    labels = labels_all[:, active_idxs]

    num_agents = len(active_idxs)

    # 3) Normalize features globally
    flat   = data.reshape(-1, F)
    scaler = StandardScaler().fit(flat)
    data   = scaler.transform(flat).reshape(T, num_agents, F)

    # 4) Compute per-agent weighting
    pos_rate   = labels.mean(axis=0)
    ip_weights = 1.0 / (pos_rate + 1e-3)

    # 5) train/val split
    split = int(0.8 * T)

    # 6) Build ONE shared VecEnv: one env instance **per agent**
    def make_env(idx):
        def _init():
            Xtr = data[:split, idx, :]
            ytr = labels[:split, idx]
            return SingleIPEnv(Xtr, ytr, ip_weights[idx])
        return _init

    train_env = DummyVecEnv([make_env(i) for i in range(num_agents)])

    # 7) Single shared Recurrent PPO
    model = RecurrentPPO(
        policy='MlpLstmPolicy',
        env=train_env,
        learning_rate=1e-3,
        n_steps=CHUNK_SIZE,
        batch_size=128,
        gamma=0.99,
        verbose=1,
        device=DEVICE,
    )

    # 8) Prepare per-agent evaluation envs
    eval_envs = {}
    for idx, ip in enumerate(active_ips):
        Xev = data[split:, idx, :]
        yev = labels[split:, idx]
        eval_envs[idx] = SingleIPEnv(Xev, yev, ip_weights[idx])

    # 9) Training + evaluation loop
    for ep in range(1, EPISODES+1):
        print(f"\n=== Episode {ep}/{EPISODES} ===")
        # learn across ALL agents
        model.learn(total_timesteps=CHUNK_SIZE, reset_num_timesteps=False)

        # collect global lists
        y_true_global, y_pred_global = [], []

        # evaluate each agent separately
        for idx, ip in enumerate(active_ips):
            env = eval_envs[idx]
            obs, _ = env.reset()
            done   = False

            y_true, y_pred = [], []
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, done, _, _ = env.step(action)
                y_pred.append(int(action))
                y_true.append(int(env.labels[env.t-1]))

            # per-agent metrics
            prec = precision_score(y_true, y_pred, zero_division=1)
            rec  = recall_score(y_true, y_pred, zero_division=0)
            acc  = accuracy_score(y_true, y_pred)
            f1   = f1_score(y_true, y_pred, zero_division=0)
            roc  = roc_auc_score(y_true, y_pred)

            print(f"IP {idx} ({ip}): P={prec:.3f}, R={rec:.3f}, A={acc:.3f}, F1={f1:.3f}, ROC={roc:.3f}")

            y_true_global.extend(y_true)
            y_pred_global.extend(y_pred)

        # system-wide metrics
        p, r, a, f1, roc = (
            precision_score(y_true_global, y_pred_global),
            recall_score(y_true_global, y_pred_global),
            accuracy_score(y_true_global, y_pred_global),
            f1_score(y_true_global, y_pred_global),
            roc_auc_score(y_true_global, y_pred_global),
        )
        print(f"Overall: P={p:.3f}, R={r:.3f}, A={a:.3f}, F1={f1:.3f}, ROC={roc:.3f}\n")

    # 10) Save the single shared model
    out_path = os.path.join(DATA_DIR, 'ppo_shared_policy')
    model.save(out_path)
    print(f"Training complete. Shared policy saved to {out_path}")
