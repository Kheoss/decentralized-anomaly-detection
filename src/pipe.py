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
from sklearn.metrics import roc_auc_score, f1_score
from torch_geometric.nn import GATConv
from torch_geometric.nn.models import DeepGraphInfomax
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader

# --- Paths & Hyperparameters ----------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FEATURE_CSV = os.path.join(DATA_DIR, "features.csv")
SUMMARY_PATH = os.path.join(DATA_DIR, "summary_3s.parquet")

PRE_HIDDEN = 47
PRE_HEADS = 1
PRE_DROPOUT = 0.4837
LR_DGI = 4e-4

TRAIN_BATCH_SIZE = 512
LR_RL = 1e-4
MAX_ITERS = 50

from src.data_loader import DataLoader
from src.graph_builder import GraphBuilder

# --- Data Preparation & Graphs --------------------------------------------
loader = DataLoader(data_dir=DATA_DIR, feature_csv_path=FEATURE_CSV)
df = loader.data_frames.copy()
df['window_start'] = df['Stime'].dt.floor('3s')
label_df = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
summ_df = pd.read_parquet(SUMMARY_PATH).merge(label_df, on=['dstip','window_start'], how='left')
summ_df['Label'] = summ_df['Label'].fillna(0).astype(int)
exclude = {'dstip','window_start','window_end','attack_cat','Label'}
feat_cols = [c for c in summ_df.columns if c not in exclude]
parts, (edge_np, _) = loader.participants, GraphBuilder.by_subnet(loader.participants, mask_octets=3)
edge_index = torch.as_tensor(edge_np, dtype=torch.long)
unique_windows = sorted(summ_df['window_start'].unique())
split_idx = int(0.8 * len(unique_windows))
train_graphs = []
for ws in unique_windows[:split_idx]:
    grp = summ_df[summ_df['window_start']==ws]
    M = np.zeros((len(parts), len(feat_cols)), dtype=np.float32)
    for i, ip in enumerate(parts):
        row = grp[grp['dstip']==ip]
        if not row.empty:
            M[i] = row[feat_cols].iloc[0].values.astype(np.float32)
    train_graphs.append(Data(x=torch.as_tensor(M), edge_index=edge_index))

# --- DGI Encoder Setup ----------------------------------------------------
class SIEMGAT(nn.Module):
    def __init__(self, in_ch, hidden, heads, dropout):
        super().__init__()
        self.conv1 = GATConv(in_ch, hidden, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden*heads, hidden*heads, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout
    def forward(self, x, edge_index):
        x = F.elu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.conv2(x, edge_index)

def summary_fn(z, *args):
    return torch.sigmoid(z.mean(dim=0))

def corrupt_fn(x, edge_index):
    idx = torch.randperm(x.size(0))
    return x[idx], edge_index

in_ch = len(feat_cols)
embed_dim = PRE_HIDDEN * PRE_HEADS
dgi_encoder = SIEMGAT(in_ch, PRE_HIDDEN, PRE_HEADS, PRE_DROPOUT)
dgi = DeepGraphInfomax(hidden_channels=embed_dim, encoder=dgi_encoder, summary=summary_fn, corruption=corrupt_fn)
dgi_optimizer = optim.Adam(dgi.parameters(), lr=LR_DGI)

# Pretrain DGI
for batch in PyGDataLoader(train_graphs, batch_size=4, shuffle=True):
    dgi_optimizer.zero_grad()
    pos_z, neg_z, sum_z = dgi(batch.x, batch.edge_index)
    dgi.loss(pos_z, neg_z, sum_z).backward()
    dgi_optimizer.step()
dgi_encoder.eval()

# --- SIEMEnv Definition --------------------------------------------------
class SIEMEnv(MultiAgentEnv):
    def __init__(self, config):
        loader = DataLoader(data_dir=config['data_dir'], feature_csv_path=config['feature_csv'])
        df = loader.data_frames.copy()
        df['window_start'] = df['Stime'].dt.floor('3s')
        lbl = df.groupby(['dstip','window_start'])['Label'].max().reset_index()
        summ = pd.read_parquet(config['summary_path']).merge(lbl, on=['dstip','window_start'], how='left').fillna(0)
        self.feat_cols = feat_cols
        self.parts = loader.participants
        self.edge_index = edge_index
        windows = sorted(summ['window_start'].unique())
        self.windows = windows[:split_idx] if not config.get('eval') else windows[split_idx:]
        self.summary = summ
        self.N = len(self.parts)
        self.encoder = dgi_encoder
        obs_dim = len(self.feat_cols) + embed_dim
        self.possible_agents = [f"agent_{i}" for i in range(self.N)]
        self.observation_space = gym.spaces.Dict({aid: gym.spaces.Box(-np.inf, np.inf, (obs_dim,), dtype=np.float32) for aid in self.possible_agents})
        self.action_space = gym.spaces.Dict({aid: gym.spaces.Discrete(2) for aid in self.possible_agents})
    def reset(self, **kwargs):
        self.t = 0
        self.agents = self.possible_agents.copy()
        return self._make_obs_infos()
    def _make_obs_infos(self):
        ws = self.windows[self.t]
        grp = self.summary[self.summary['window_start']==ws]
        M = np.zeros((self.N, len(self.feat_cols)), dtype=np.float32)
        labels = {}
        for i, ip in enumerate(self.parts):
            row = grp[grp['dstip']==ip]
            labels[f"agent_{i}"] = int(row['Label'].iloc[0]) if not row.empty else 0
            if not row.empty:
                M[i] = row[self.feat_cols].iloc[0].values.astype(np.float32)
        with torch.no_grad():
            z = self.encoder(torch.as_tensor(M), self.edge_index).numpy()
        obs, infos = {}, {}
        for i, aid in enumerate(self.possible_agents):
            obs[aid] = np.concatenate([M[i], z[i]]).astype(np.float32)
            infos[aid] = {'label': labels[aid]}
        return obs, infos
    def step(self, action):
        ws = self.windows[self.t]
        grp = self.summary[self.summary['window_start']==ws]
        y = {f"agent_{i}": int(grp[grp['dstip']==ip]['Label'].iloc[0]) if not grp[grp['dstip']==ip].empty else 0 for i, ip in enumerate(self.parts)}
        obs, rewards, infos = {}, {}, {}
        for aid in self.possible_agents:
            a = action[aid]
            rewards[aid] = 1.0 if a==1 and y[aid]==1 else -0.1 if a==1 else -0.5 if y[aid]==1 else 0.0
            infos[aid] = {'label': y[aid], 'action': a}
        self.t += 1
        done = self.t >= len(self.windows)
        self.agents = [] if done else self.possible_agents.copy()
        if not done:
            obs, new_infos = self._make_obs_infos()
            infos.update(new_infos)
        terminateds = {aid: done for aid in self.possible_agents}; terminateds['__all__'] = done
        truncateds = {aid: False for aid in self.possible_agents + ['__all__']}
        return obs, rewards, terminateds, truncateds, infos


# --- Callback: Online DGI fine-tune + automated eval -----------------------
class DGIAndEvalCallbacks(DefaultCallbacks):
    def on_train_result(self, *, algorithm, **kwargs):
        # Fine-tune DGI encoder
        dgi_encoder.train()
        for batch in PyGDataLoader(train_graphs, batch_size=4, shuffle=True):
            dgi_optimizer.zero_grad()
            pos_z, neg_z, sum_z = dgi(batch.x, batch.edge_index)
            dgi.loss(pos_z, neg_z, sum_z).backward()
            dgi_optimizer.step()
        dgi_encoder.eval()

        # Trigger built-in evaluation and report ROC/F1
        eval_res = algorithm.evaluate()
        em = eval_res.get("evaluation", {}).get("custom_metrics", {})
        roc = em.get("roc_auc")
        f1 = em.get("f1")
        if roc is not None and f1 is not None:
            algorithm.logger.info(f"[Eval] ROC={roc:.4f}, F1={f1:.4f}")
            tune.report(roc_auc=roc, f1=f1)

    def on_evaluate_end(
        self,
        *,
        evaluation,            # the dict RLlib passes
        algorithm=None,        # will be None if RLlib didn’t send it
        metrics_logger=None,   # same here
        **kwargs,
    ):
        # pick up the hist_stats from whatever RLlib called it
        hist = evaluation.get("hist_stats", {})
        all_actions, all_labels = [], []

        for key, vals in hist.items():
            if key.startswith("action_"):
                aid = key.split("action_")[1]
                acts = vals or []
                labs = hist.get(f"label_{aid}", [])
                all_actions.extend(acts)
                all_labels.extend(labs)

        if len(all_labels) > 0:
            roc = roc_auc_score(all_labels, all_actions)
            f1  = f1_score(all_labels, all_actions)
            # log into Tune
            if metrics_logger:
                metrics_logger.log_dict({"roc_auc": roc, "f1": f1})
            else:
                evaluation.setdefault("custom_metrics", {}) \
                          .update({"roc_auc": roc, "f1": f1})
        else:
            # use self.logger (from DefaultCallbacks) so we’re never calling .logger
            self.logger.warning("No actions/labels collected in this eval; skipping ROC/F1.")

# --- Main: Configure and Run PPO with LSTM & Eval# --- Main: Configure and Run PPO with LSTM & Eval -------------------------
def main():
    register_env("SIEMEnv-v0", lambda cfg: SIEMEnv(cfg))
    ray.shutdown(); ray.init(ignore_reinit_error=True, num_cpus=5, num_gpus=0)
    config = (
        PPOConfig()
          .api_stack(enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True)
          .environment(env="SIEMEnv-v0", env_config={
              "data_dir": DATA_DIR,
              "feature_csv": FEATURE_CSV,
              "summary_path": SUMMARY_PATH
          })
          .framework("torch")
          .callbacks(DGIAndEvalCallbacks)
          .env_runners(num_env_runners=0, rollout_fragment_length=20, batch_mode="truncate_episodes")
          
          .training(train_batch_size=TRAIN_BATCH_SIZE, lr=LR_RL)
          .multi_agent(policies={"shared": (None, None, None, {"model": {"use_lstm": True, "lstm_cell_size": 256}})}, policy_mapping_fn=lambda agent_id, episode, **kwargs: "shared")
          .evaluation(
            evaluation_interval=1,                    # every training iteration
            evaluation_duration=1,                     # we’ll use episodes, so set to 0 env steps
            evaluation_duration_unit="episodes",  # evaluate in episodes

        )

          
    )
    tune.run("PPO", config=config.to_dict(), stop={"training_iteration": MAX_ITERS}, verbose=1)

if __name__ == "__main__":
    main()
