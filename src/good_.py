import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only; set GPU IDs if available

import gymnasium as gym
import ray
from ray import tune
from ray.tune.registry import register_env
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.algorithms.callbacks import DefaultCallbacks
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
from torch_geometric.nn import GATConv
from torch_geometric.nn.models import DeepGraphInfomax
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader

# --- Paths & Hyperparameters ----------------------------------------------
BASE_DIR         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR         = os.path.join(BASE_DIR, "data")
FEATURE_CSV      = os.path.join(DATA_DIR, "features.csv")
SUMMARY_PATH     = os.path.join(DATA_DIR, "summary_3s.parquet")

PRE_HIDDEN       = 47
PRE_HEADS        = 1
PRE_DROPOUT      = 0.4837
LR_DGI           = 4e-4
EPOCHS_DGI       = 1      # one epoch per RL iteration

TRAIN_BATCH_SIZE = 512   # total train batch
LR_RL            = 1e-4
MAX_ITERS        = 50

from src.data_loader   import DataLoader
from src.graph_builder import GraphBuilder

# --- Load & prepare summary -----------------------------------------------
loader    = DataLoader(data_dir=DATA_DIR, feature_csv_path=FEATURE_CSV)
df        = loader.data_frames.copy()
df['window_start'] = df['Stime'].dt.floor('3s')
label_df  = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
summ_df   = pd.read_parquet(SUMMARY_PATH).merge(label_df, on=['dstip','window_start'], how='left')
summ_df['Label'] = summ_df['Label'].fillna(0).astype(int)

# Features
exclude   = {'dstip','window_start','window_end','attack_cat','Label'}
feat_cols = [c for c in summ_df.columns if c not in exclude]
parts, (edge_np, _) = loader.participants, GraphBuilder.by_subnet(loader.participants, mask_octets=3)
edge_index = torch.as_tensor(edge_np, dtype=torch.long)

# --- Graph Attention Encoder ---------------------------------------------
class SIEMGAT(nn.Module):
    def __init__(self, in_ch, hidden, heads, dropout):
        super().__init__()
        self.conv1 = GATConv(in_ch, hidden, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden * heads, hidden * heads, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout
    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

# --- Build train graphs --------------------------------------------------
unique_windows = sorted(summ_df['window_start'].unique())
split_idx      = int(0.8 * len(unique_windows))
train_graphs   = []
for ws in unique_windows[:split_idx]:
    grp = summ_df[summ_df['window_start']==ws]
    M   = np.zeros((len(parts), len(feat_cols)), dtype=np.float32)
    for i, ip in enumerate(parts):
        row = grp[grp['dstip']==ip]
        if not row.empty:
            M[i] = row[feat_cols].iloc[0].values.astype(np.float32)
    train_graphs.append(Data(x=torch.as_tensor(M, dtype=torch.float32), edge_index=edge_index))

# --- DGI Setup -----------------------------------------------------------
def summary_fn(z, *args):
    return torch.sigmoid(z.mean(dim=0))

def corrupt_fn(x, edge_index):
    idx = torch.randperm(x.size(0))
    return x[idx], edge_index

in_ch     = len(feat_cols)
embed_dim = PRE_HIDDEN * PRE_HEADS

dgi_encoder = SIEMGAT(in_ch, PRE_HIDDEN, PRE_HEADS, PRE_DROPOUT)
dgi = DeepGraphInfomax(
    hidden_channels=embed_dim,
    encoder=dgi_encoder,
    summary=summary_fn,
    corruption=corrupt_fn
)
dgi_optimizer = optim.Adam(dgi.parameters(), lr=LR_DGI)

# Pretrain one epoch of DGI on train_graphs
dgi_encoder.train()
for batch in PyGDataLoader(train_graphs, batch_size=4, shuffle=True):
    dgi_optimizer.zero_grad()
    pos_z, neg_z, sum_z = dgi(batch.x, batch.edge_index)
    dgi.loss(pos_z, neg_z, sum_z).backward()
    dgi_optimizer.step()
dgi_encoder.eval()

# --- MultiAgent Environment -----------------------------------------------
class SIEMEnv(MultiAgentEnv):
    def __init__(self, config):
        loader = DataLoader(data_dir=config['data_dir'], feature_csv_path=config['feature_csv'])
        df     = loader.data_frames.copy()
        df['window_start'] = df['Stime'].dt.floor('3s')
        lbl    = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
        summ   = pd.read_parquet(config['summary_path']).merge(lbl, on=['dstip','window_start'], how='left').fillna(0)
        self.feat_cols = feat_cols
        self.parts = loader.participants
        self.edge_index    = edge_index
        windows = sorted(summ['window_start'].unique())
        self.windows = windows[:split_idx] if not config.get('eval') else windows[split_idx:]
        self.summary, self.N = summ, len(self.parts)
        self.encoder = dgi_encoder
        obs_dim     = len(self.feat_cols) + embed_dim
        self.possible_agents = [f"agent_{i}" for i in range(self.N)]
        self.observation_space = gym.spaces.Dict({aid: gym.spaces.Box(-np.inf, np.inf, (obs_dim,), dtype=np.float32)
                                                 for aid in self.possible_agents})
        self.action_space      = gym.spaces.Dict({aid: gym.spaces.Discrete(2) for aid in self.possible_agents})

    def reset(self, **kwargs):
        self.t      = 0
        self.agents = self.possible_agents.copy()
        return self._make_obs_infos()

    def _make_obs_infos(self):
        ws  = self.windows[self.t]
        grp = self.summary[self.summary['window_start']==ws]
        M   = np.zeros((self.N, len(self.feat_cols)), dtype=np.float32)
        labels = {}
        for i, ip in enumerate(self.parts):
            row = grp[grp['dstip']==ip]
            labels[f"agent_{i}"] = int(row['Label'].iloc[0]) if not row.empty else 0
            if not row.empty:
                M[i] = row[self.feat_cols].iloc[0].values.astype(np.float32)
        with torch.no_grad():
            z = self.encoder(torch.as_tensor(M, dtype=torch.float32), self.edge_index).numpy()
        obs, infos = {}, {}
        for i, aid in enumerate(self.possible_agents):
            obs[aid]   = np.concatenate([M[i], z[i]]).astype(np.float32)
            infos[aid] = {'label': labels[aid]}
        return obs, infos

    def step(self, action):
        grp = self.summary[self.summary['window_start']==self.windows[self.t]]
        y   = {f"agent_{i}": int(grp[grp['dstip']==ip]['Label'].iloc[0]) if not grp[grp['dstip']==ip].empty else 0
               for i, ip in enumerate(self.parts)}
        obs, rewards, infos = {}, {}, {}
        for aid in self.possible_agents:
            a = action[aid]
            rewards[aid] = 1.0 if a==1 and y[aid]==1 else -0.1 if a==1 else -0.5 if y[aid]==1 else 0.0
            infos[aid]   = {'label': y[aid], 'action': a}
        self.t += 1
        done      = self.t >= len(self.windows)
        self.agents = [] if done else self.possible_agents.copy()
        if not done:
            obs, new_infos = self._make_obs_infos()
            infos.update(new_infos)
        terminateds = {aid: done for aid in self.possible_agents}
        terminateds['__all__'] = done
        truncateds  = {aid: False for aid in self.possible_agents + ['__all__']}
        return obs, rewards, terminateds, truncateds, infos

# --- Callbacks: DGI fine-tune + Manual ROC/F1 -----------------------------
class DGIAndEvalCallbacks(DefaultCallbacks):
    def on_train_result(self, *, algorithm, result, **kwargs):
        # Fine-tune DGI
        dgi_encoder.train()
        for batch in PyGDataLoader(train_graphs, batch_size=4, shuffle=True):
            dgi_optimizer.zero_grad()
            pos_z, neg_z, sum_z = dgi(batch.x, batch.edge_index)
            dgi.loss(pos_z, neg_z, sum_z).backward()
            dgi_optimizer.step()
        dgi_encoder.eval()

        # Manual evaluation for ROC and F1
        eval_env = SIEMEnv({'data_dir': DATA_DIR,
                            'feature_csv': FEATURE_CSV,
                            'summary_path': SUMMARY_PATH,
                            'eval': True})
        obs, infos = eval_env.reset()
        all_actions, all_labels = [], []
        done = False
        policy = algorithm.get_policy("shared")
        while not done:
            actions = {}
            for aid, o in obs.items():
                act = policy.compute_single_action(o)[0]
                actions[aid] = act
                all_labels.append(infos[aid]['label'])
                all_actions.append(act)
            obs, _, term, _, infos = eval_env.step(actions)
            done = term['__all__']
        roc = roc_auc_score(all_labels, all_actions)
        f1  = f1_score(all_labels, all_actions)
        print(f"== Eval ROC-AUC: {roc:.4f}, F1: {f1:.4f}")

# --- RL Training ----------------------------------------------------------
def main():
    register_env("SIEMEnv-v0", lambda cfg: SIEMEnv(cfg))
    ray.shutdown(); ray.init(ignore_reinit_error=True)
    config = (
        PPOConfig()
          .api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)
          .environment(env="SIEMEnv-v0", env_config={
              "data_dir": DATA_DIR,
              "feature_csv": FEATURE_CSV,
              "summary_path": SUMMARY_PATH
          })
          .framework("torch")
          .callbacks(DGIAndEvalCallbacks)
          .env_runners(num_env_runners=0, rollout_fragment_length="auto")
          .training(train_batch_size=TRAIN_BATCH_SIZE, lr=LR_RL)
          .multi_agent(
            policies={"shared": (None, None, None,
                {"model": {"use_lstm": False}})
            },
            policy_mapping_fn=lambda agent_id, episode, **kwargs: "shared"
        )
    )

    tune.run(
      "PPO",
      config=config.to_dict(),
      stop={"training_iteration": MAX_ITERS},
      verbose=1
    )

if __name__ == "__main__":
    main()
