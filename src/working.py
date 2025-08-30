#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from sklearn.metrics import precision_score, roc_auc_score, f1_score, accuracy_score
from typing import List
from src.data_loader import DataLoader

# Hyperparameters
data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
feature_csv = os.path.join(data_dir, 'features.csv')
summary_path = os.path.join(data_dir, 'summary_3s.parquet')
TRAIN_STEPS = 200_000
NUM_ENVS = 6  # number of parallel envs
NUM_IPS = 10  # first N IPs

class MultiIPEnv(gym.Env):
    """
    SIEM environment with pre-cached numpy observations for speed.
    Observation: array shape (NUM_IPS, num_features).
    Action: array shape (NUM_IPS,) with values 0/1.
    Reward: sum of per-IP rewards.
    """
    metadata = {'render.modes': []}

    def __init__(self, data: np.ndarray, labels: np.ndarray):
        super().__init__()
        # data: shape (T, NUM_IPS, num_features)
        # labels: shape (T, NUM_IPS)
        self.data = data
        self.labels = labels
        self.T, self.num_ips, self.num_features = data.shape
        self.t = 0
        # Define spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.num_ips, self.num_features), dtype=np.float32
        )
        self.action_space = spaces.MultiDiscrete([2] * self.num_ips)

    def reset(self, **kwargs):
        self.t = 0
        return self.data[self.t], {}

    def step(self, actions):
        lbls = self.labels[self.t]
        acts = np.array(actions, dtype=int)
        # compute reward: +1 TP, -0.1 FP, -0.5 FN
        reward = ((acts == 1) & (lbls == 1)).sum() * 1.0
        reward -= ((acts == 1) & (lbls == 0)).sum() * 0.1
        reward -= ((acts == 0) & (lbls == 1)).sum() * 0.5
        self.t += 1
        terminated = self.t >= self.T
        truncated = False
        obs = self.data[self.t] if not terminated else np.zeros_like(self.data[0])
        info = {'labels': lbls, 'actions': acts}
        return obs, float(reward), terminated, truncated, info

class RocF1EpisodeCallback(BaseCallback):
    """
    Compute per-IP ROC AUC, F1, and Precision at episode end.
    """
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
            for i in range(L.shape[1]):
                y = L[:, i]
                a = A[:, i]
                roc = roc_auc_score(y, a) if len(np.unique(y)) > 1 else float('nan')
                f1 = f1_score(y, a, zero_division=0)
                prec = precision_score(y, a, zero_division=0)
                accuracy = accuracy_score(y, a); 
                print(f"IP {i}: ROC={roc:.4f}, F1={f1:.4f}, Precision={prec:.4f}, Accuracy={accuracy:.4f}")
            self.labels_buf.clear()
            self.actions_buf.clear()
        return True

if __name__ == '__main__':
    # Load and preprocess data once
    loader = DataLoader(data_dir=data_dir, feature_csv_path=feature_csv)
    df = loader.data_frames.copy()
    df['window_start'] = df['Stime'].dt.floor('3s')
    labels_df = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
    summary = pd.read_parquet(summary_path).merge(
        labels_df, on=['dstip','window_start'], how='left'
    ).fillna(0)
    summary['Label'] = summary['Label'].astype(int)

    parts = loader.participants[:NUM_IPS]
    feat_cols = [c for c in summary.columns if c not in {'dstip','window_start','window_end','attack_cat','Label'}]
    windows = sorted(summary['window_start'].unique())
    T = len(windows)

    # Build full dataset arrays: data (T, NUM_IPS, num_features), labels (T, NUM_IPS)
    data = np.zeros((T, NUM_IPS, len(feat_cols)), dtype=np.float32)
    labels = np.zeros((T, NUM_IPS), dtype=int)
    for t, ws in enumerate(windows):
        grp = summary[summary['window_start'] == ws]
        for i, ip in enumerate(parts):
            row = grp[grp['dstip'] == ip]
            if not row.empty:
                data[t, i] = row[feat_cols].iloc[0].to_numpy(dtype=np.float32)
                labels[t, i] = int(row['Label'].iloc[0])

    # Print attack frequencies
    attack_counts = labels.sum(axis=0)
    for i, count in enumerate(attack_counts):
        print(f"IP {i} ({parts[i]}): {count} attacks out of {T} windows ({count/T:.2%})")
    print(f"Full episode length: {T} steps, IPs: {NUM_IPS}, features: {len(feat_cols)}")

    # Split data into train and evaluation sets (80/20)
    split_idx = int(0.8 * T)
    train_data, train_labels = data[:split_idx], labels[:split_idx]
    eval_data, eval_labels = data[split_idx:], labels[split_idx:]
    print(f"Training on {split_idx} steps, evaluating on {T-split_idx} steps")

    # Train over chunks on train_data
    CHUNK_SIZE = 2048  # windows per episode chunk
    num_chunks = (split_idx + CHUNK_SIZE - 1) // CHUNK_SIZE
    print(f"Training over {num_chunks} sub-episodes (chunk size={CHUNK_SIZE})")

    model = None
    for idx in range(num_chunks):
        start = idx * CHUNK_SIZE
        end = min((idx + 1) * CHUNK_SIZE, split_idx)
        sub_data = train_data[start:end]
        sub_labels = train_labels[start:end]
        ep_length = end - start
        # Create env for this sub-episode
        def make_env():
            return MultiIPEnv(sub_data, sub_labels)
        env_fns = [make_env for _ in range(NUM_ENVS)]
        env = DummyVecEnv(env_fns)

        if idx == 0:
            model = RecurrentPPO(
                policy='MlpLstmPolicy',
                env=env,
                learning_rate=1e-4,
                n_steps=CHUNK_SIZE,
                batch_size=64,
                verbose=1
            )
        else:
            model.set_env(env)

        print(f"=== Training chunk {idx+1}/{num_chunks}, length={ep_length}")
        total_ts = ep_length * NUM_ENVS
        model.learn(
            total_timesteps=total_ts,
            reset_num_timesteps=(idx == 0),
            callback=RocF1EpisodeCallback()
        )
        env.close()

    model.save("ppo_multi_ip_lstm_chunks")
    print("Training complete.")

    # Evaluation on held-out data
    print("Starting evaluation on held-out 20% of data...")
    eval_env = MultiIPEnv(eval_data, eval_labels)
    obs, _ = eval_env.reset()
    all_labels = []
    all_actions = []
    done = False
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        all_labels.append(eval_env.labels[eval_env.t])
        all_actions.append(np.array(action, dtype=int))
        obs, _, done, _, _ = eval_env.step(action)
    # Compute metrics per IP
    L = np.vstack(all_labels)
    A = np.vstack(all_actions)
    print("Evaluation results:")
    for i in range(L.shape[1]):
        y = L[:, i]
        a = A[:, i]
        roc = roc_auc_score(y, a) if len(np.unique(y)) > 1 else float('nan')
        f1 = f1_score(y, a, zero_division=0)
        prec = precision_score(y, a, zero_division=0)
        print(f"IP {i} ({parts[i]}): ROC={roc:.4f}, F1={f1:.4f}, Precision={prec:.4f}")
    print("All sub-episodes trained.")
