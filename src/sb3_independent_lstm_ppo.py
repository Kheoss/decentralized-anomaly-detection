'''
sb3_independent_lstm_ppo.py

Train independent LSTM-PPO policies with Stable-Baselines3 (RecurrentPPO) for each agent.
After training, evaluate each policy on the held-out split and compute per-agent and overall ROC/AUC and F1.

Usage:
    python sb3_independent_lstm_ppo.py
'''
import os
import numpy as np
import pandas as pd
import gymnasium as gym
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from sklearn.metrics import roc_auc_score, f1_score
from src.data_loader import DataLoader

# --- Global paths & hyperparameters ---------------------------------------
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(BASE_DIR, 'data')
FEATURE_CSV  = os.path.join(DATA_DIR, 'features.csv')
SUMMARY_PATH = os.path.join(DATA_DIR, 'summary_3s.parquet')
TRAIN_TIMESTEPS = 1_000_000  # adjust as needed

# --- Single-agent wrapper --------------------------------------------------
class SingleAgentSIEMEnv(gym.Env):
    def __init__(self, agent_idx, summary, parts, feat_cols, windows):
        super().__init__()
        self.agent_idx = agent_idx
        self.parts = parts
        self.feat_cols = feat_cols
        self.windows = windows
        self.summary = summary
        # obs space
        obs_dim = len(feat_cols)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), dtype=np.float32)
        # binary action: alert or not
        self.action_space = gym.spaces.Discrete(2)
        self.t = 0
    def reset(self, **kwargs):
        """Reset must accept seed/options from SB3’s VecEnv."""
        self.t = 0
        obs, label = self._get_obs()
        return obs, {}  # Gymnasium-style: (obs, info)
    
    def step(self, action):
        obs, label = self._get_obs()
        # reward: true positive +1, false positive -0.1, false negative -0.5, true negative 0
        if action == 1:
            reward = 1.0 if label == 1 else -0.1
        else:
            reward = -0.5 if label == 1 else 0.0
        self.t += 1
        done = (self.t >= len(self.windows))
        return obs, reward, done, False, {'label': label, 'action': action}
    def _get_obs(self):
        ws = self.windows[self.t]
        grp = self.summary[self.summary['window_start']==ws]
        ip = self.parts[self.agent_idx]
        row = grp[grp['dstip']==ip]
        if not row.empty:
            obs = row[self.feat_cols].iloc[0].values.astype(np.float32)
            label = int(row['Label'].iloc[0])
        else:
            obs = np.zeros(len(self.feat_cols), dtype=np.float32)
            label = 0
        return obs, label

# --- Main ------------------------------------------------------------------
def main():
    # Load data
    loader = DataLoader(data_dir=DATA_DIR, feature_csv_path=FEATURE_CSV)
    df = loader.data_frames.copy()
    df['window_start'] = df['Stime'].dt.floor('3s')
    label_df = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
    summ = pd.read_parquet(SUMMARY_PATH).merge(label_df, on=['dstip','window_start'], how='left').fillna(0)
    summ['Label'] = summ['Label'].astype(int)
    parts = loader.participants
    feat_cols = [c for c in summ.columns if c not in {'dstip','window_start','window_end','attack_cat','Label'}]
    unique_ws = sorted(summ['window_start'].unique())
    split = int(0.8 * len(unique_ws))
    train_ws = unique_ws[:split]
    test_ws  = unique_ws[split:]

    # Train one policy per agent
    policies = []
    for i in range(len(parts)):
        # wrap env
        env = DummyVecEnv([lambda i=i: SingleAgentSIEMEnv(i, summ, parts, feat_cols, train_ws)])
        model = RecurrentPPO(
            'MlpLstmPolicy',
            env,
            batch_size=64,
            learning_rate=1e-4,
            verbose=0,
            tensorboard_log=None,        # ← either remove this line or set to None
        )
        print(f'Training agent {i}...')
        model.learn(total_timesteps=TRAIN_TIMESTEPS)
        policies.append(model)

    # Evaluate
    all_roc, all_f1 = [], []
    # per-window system-level
    sys_preds = []
    sys_labels = []
    for i, model in enumerate(policies):
        env = DummyVecEnv([lambda i=i: SingleAgentSIEMEnv(i, summ, parts, feat_cols, test_ws)])
        obs = env.reset()[0]
        preds, labels = [], []
        done=False
        while not done:
            action, *_ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(action)
            preds.append(int(action[0]))
            labels.append(info[0]['label'])
        roc = roc_auc_score(labels, preds)
        f1  = f1_score(labels, preds)
        print(f'Agent {i}: ROC={roc:.4f}, F1={f1:.4f}')
        all_roc.append(roc)
        all_f1.append(f1)
        sys_preds.append(preds)
        sys_labels.append(labels)
    # Aggregate system-level
    # For each timestep (window), union of alerts and union of labels
    sys_preds = np.array(sys_preds)  # shape [agents, windows]
    sys_labels= np.array(sys_labels)
    union_preds = (sys_preds.sum(axis=0) > 0).astype(int)
    union_labels= (sys_labels.sum(axis=0) > 0).astype(int)
    roc_sys = roc_auc_score(union_labels, union_preds)
    f1_sys  = f1_score(union_labels, union_preds)
    print(f'System-level: ROC={roc_sys:.4f}, F1={f1_sys:.4f}')

if __name__ == '__main__':
    main()
