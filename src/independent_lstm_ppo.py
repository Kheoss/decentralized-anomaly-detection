#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from sklearn.metrics import precision_score, roc_auc_score, f1_score, accuracy_score
from typing import List
from src.data_loader import DataLoader

# Hyperparameters
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
FEATURE_CSV = os.path.join(DATA_DIR, 'features.csv')
SUMMARY_PATH = os.path.join(DATA_DIR, 'summary_3s.parquet')
NUM_ENVS = 6     # number of parallel envs (<= available cores)
NUM_IPS = 47     # first N IPs to train/evaluate on
TRAIN_STEPS = 200_000
CHUNK_SIZE = 2048  # windows per episode chunk
EPOCHS = 3         # full passes over training chunks

class MultiIPEnv(gym.Env):
    metadata = {'render.modes': []}

    def __init__(self, data: np.ndarray, labels: np.ndarray):
        super().__init__()
        self.data = data
        self.labels = labels
        self.T, self.num_ips, self.num_features = data.shape
        self.t = 0
        # observation: (num_ips, features)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.num_ips, self.num_features), dtype=np.float32
        )
        # action: 0/1 per IP
        self.action_space = spaces.MultiDiscrete([2] * self.num_ips)

    def reset(self, **kwargs):
        self.t = 0
        return self.data[self.t], {}

    def step(self, actions):
        lbls = self.labels[self.t]
        acts = np.array(actions, dtype=int)
        # reward: +1 TP, -0.1 FP, -0.5 FN
        reward = ((acts == 1) & (lbls == 1)).sum()*1.0
        reward -= ((acts == 1) & (lbls == 0)).sum()*0.1
        reward -= ((acts == 0) & (lbls == 1)).sum()*0.5
        self.t += 1
        terminated = self.t >= self.T
        obs = self.data[self.t] if not terminated else np.zeros_like(self.data[0])
        info = {'labels': lbls, 'actions': acts}
        return obs, float(reward), terminated, False, info

class RocF1EpisodeCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.labels_buf: List[np.ndarray] = []
        self.actions_buf: List[np.ndarray] = []

    def _on_step(self) -> bool:
        info = self.locals['infos'][0]
        self.labels_buf.append(info['labels'])
        self.actions_buf.append(info['actions'])
        if self.locals['dones'][0]:
            L = np.vstack(self.labels_buf)
            A = np.vstack(self.actions_buf)
            # per-IP
            for i in range(L.shape[1]):
                y, a = L[:, i], A[:, i]
                roc = roc_auc_score(y, a) if len(np.unique(y))>1 else float('nan')
                acc = accuracy_score(y, a)
                f1  = f1_score(y, a, zero_division=0)
                prec = precision_score(y, a, zero_division=1)
                print(f"IP {i}: ROC={roc:.4f}, F1={f1:.4f}, Precision={prec:.4f}, Accuracy={acc:.4f}")
            # system-wide union rule
            y_sys = np.any(L==1, axis=1).astype(int)
            a_sys = np.any(A==1, axis=1).astype(int)
            roc_sys = roc_auc_score(y_sys,a_sys) if len(np.unique(y_sys))>1 else float('nan')
            acc_sys = accuracy_score(y_sys,a_sys)
            f1_sys  = f1_score(y_sys,a_sys, zero_division=0)
            prec_sys = precision_score(y_sys,a_sys, zero_division=1)
            print(f"System: ROC={roc_sys:.4f}, F1={f1_sys:.4f}, Precision={prec_sys:.4f}, Accuracy={acc_sys:.4f}")
            self.labels_buf.clear()
            self.actions_buf.clear()
        return True

if __name__ == '__main__':
    # Load & preprocess once
    loader = DataLoader(data_dir=DATA_DIR, feature_csv_path=FEATURE_CSV)
    df = loader.data_frames.copy()
    df['window_start'] = df['Stime'].dt.floor('3s')
    labels_df = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
    summary = pd.read_parquet(SUMMARY_PATH).merge(
        labels_df, on=['dstip','window_start'], how='left'
    ).fillna(0)
    summary['Label'] = summary['Label'].astype(int)

    parts = loader.participants[:NUM_IPS]
    feat_cols = [c for c in summary.columns if c not in {'dstip','window_start','window_end','attack_cat','Label'}]
    windows = sorted(summary['window_start'].unique())
    T = len(windows)

    # build arrays
    data = np.zeros((T,NUM_IPS,len(feat_cols)), dtype=np.float32)
    labels = np.zeros((T,NUM_IPS), dtype=int)
    for t, ws in enumerate(windows):
        grp = summary[summary['window_start']==ws]
        for i, ip in enumerate(parts):
            row = grp[grp['dstip']==ip]
            if not row.empty:
                data[t,i] = row[feat_cols].iloc[0].to_numpy(dtype=np.float32)
                labels[t,i] = int(row['Label'].iloc[0])

    # print frequencies
    for i,cnt in enumerate(labels.sum(axis=0)):
        print(f"IP {i} ({parts[i]}): {cnt} attacks out of {T} windows ({cnt/T:.2%})")
    print(f"Full episode length: {T} steps, IPs: {NUM_IPS}, features: {len(feat_cols)}")

    # train/eval split
    split_idx = int(0.8*T)
    train_data, train_labels = data[:split_idx], labels[:split_idx]
    eval_data,  eval_labels  = data[split_idx:], labels[split_idx:]
    print(f"Training on {split_idx} steps, evaluating on {T-split_idx} steps")

    num_chunks = (split_idx + CHUNK_SIZE -1)//CHUNK_SIZE
    print(f"Training over {num_chunks} chunks (size={CHUNK_SIZE}) for {EPOCHS} epochs")

    model = None
    callback = RocF1EpisodeCallback()

    for epoch in range(1, EPOCHS+1):
        print(f"=== Epoch {epoch}/{EPOCHS} ===")
        for idx in range(num_chunks):
            start = idx*CHUNK_SIZE
            end   = min((idx+1)*CHUNK_SIZE, split_idx)
            sub_d = train_data[start:end]
            sub_l = train_labels[start:end]
            ep_len = end-start
            # envs
            env_fns = [lambda d=sub_d,l=sub_l: MultiIPEnv(d,l) for _ in range(NUM_ENVS)]
            env = DummyVecEnv(env_fns)
            if model is None:
                model = RecurrentPPO(
                    policy='MlpLstmPolicy', env=env,
                    learning_rate=1e-4, n_steps=ep_len,
                    batch_size=64, verbose=0
                )
            else:
                model.set_env(env)

            print(f"Epoch {epoch}, chunk {idx+1}/{num_chunks} (len={ep_len})")
            model.learn(total_timesteps=ep_len*NUM_ENVS,
                        reset_num_timesteps=False,
                        callback=callback)
            env.close()

    model.save("ppo_multi_ip_lstm_chunks")
    print("Training complete.")

    # evaluation
    print("Evaluation on held-out data...")
    eval_env = MultiIPEnv(eval_data, eval_labels)
    obs, _ = eval_env.reset()
    all_L, all_A = [], []
    done = False
    while not done:
        acts, _ = model.predict(obs, deterministic=True)
        all_L.append(eval_env.labels[eval_env.t])
        all_A.append(np.array(acts, dtype=int))
        obs, _, done, _, _ = eval_env.step(acts)
    L = np.vstack(all_L)
    A = np.vstack(all_A)
    print("Evaluation results:")
    for i in range(L.shape[1]):
        y, a = L[:,i], A[:,i]
        roc = roc_auc_score(y,a) if len(np.unique(y))>1 else float('nan')
        f1  = f1_score(y,a, zero_division=0)
        prec= precision_score(y,a, zero_division=1)
        acc = accuracy_score(y,a)
        print(f"IP {i} ({parts[i]}): ROC={roc:.4f}, F1={f1:.4f}, Precision={prec:.4f}, Accuracy={acc:.4f}")
    # system-wide
    y_sys = np.any(L==1,axis=1).astype(int)
    a_sys = np.any(A==1,axis=1).astype(int)
    roc_sys = roc_auc_score(y_sys,a_sys) if len(np.unique(y_sys))>1 else float('nan')
    f1_sys  = f1_score(y_sys,a_sys, zero_division=0)
    prec_sys= precision_score(y_sys,a_sys, zero_division=1)
    acc_sys = accuracy_score(y_sys,a_sys)
    print(f"System held-out: ROC={roc_sys:.4f}, F1={f1_sys:.4f}, Precision={prec_sys:.4f}, Accuracy={acc_sys:.4f}")
