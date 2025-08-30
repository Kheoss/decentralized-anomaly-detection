import numpy as np
import pandas as pd
import torch
import gym
from gym import spaces
from typing import Dict

from src.data_loader   import DataLoader
from src.graph_builder import GraphBuilder
from src.gat_model     import SIEMGAT

class PlainSIEMEnv:
    def __init__(
        self,
        data_dir: str,
        feature_csv: str,
        summary_path: str,
        gat_path: str,
        window_sec: int = 3,
        false_alarm_penalty: float = 0.1,
    ):
        # ─── Load data & summaries ───────────────────────────────────────────
        loader      = DataLoader(data_dir=data_dir, feature_csv_path=feature_csv)
        orig_df     = loader.data_frames
        summary_df  = pd.read_parquet(summary_path)
        orig_df['window_start'] = orig_df['Stime'].dt.floor(f'{window_sec}s')
        labels = (
            orig_df.groupby(['dstip','window_start'])['Label']
                  .max()
                  .reset_index()
        )
        summary_df = summary_df.merge(labels, on=['dstip','window_start'], how='left')
        summary_df['Label'] = summary_df['Label'].fillna(0).astype(int)

        # ─── Build per‐window (M, y) list ───────────────────────────────────────
        self.participants = loader.participants
        self.feat_cols    = [c for c in summary_df.columns
                             if c not in ('dstip','window_start','window_end','attack_cat','Label')]
        self.windows = []
        for ws, sub in summary_df.groupby('window_start', sort=False):
            M = np.zeros((len(self.participants), len(self.feat_cols)), dtype=np.float32)
            y = np.zeros((len(self.participants),),             dtype=np.float32)
            for i, ip in enumerate(self.participants):
                row = sub[sub['dstip']==ip]
                if not row.empty:
                    M[i] = row[self.feat_cols].iloc[0].values.astype(np.float32)
                    y[i] = row['Label'].iloc[0]
            self.windows.append((M, y))

        # ─── Load & freeze GAT ─────────────────────────────────────────────────
        self.edge_index = GraphBuilder.by_subnet(self.participants, mask_octets=3)[0]
        self.gat = SIEMGAT(
            in_channels     = len(self.feat_cols),
            hidden_channels = 32,
            heads           = 4,
            dropout         = 0.2
        )
        self.gat.load_state_dict(torch.load(gat_path, map_location='cpu'))
        self.gat.eval()

        self.false_penalty = false_alarm_penalty
        self.T  = len(self.windows)
        self.t  = 0
        self.N  = len(self.participants)
        self.F  = len(self.feat_cols)

        # ─── Observation & action spaces ──────────────────────────────────────
        # each agent sees: [ local F dims | own GAT score (1) | full GAT vector (N) ]
        obs_dim = self.F + 1 + self.N
        self.observation_spaces = {
            f"agent_{i}": spaces.Box(-np.inf, np.inf, (obs_dim,), dtype=np.float32)
            for i in range(self.N)
        }
        self.action_spaces = {
            f"agent_{i}": spaces.Discrete(2)
            for i in range(self.N)
        }

    def reset(self) -> Dict[str, np.ndarray]:
        self.t = 0
        return self._get_obs()

    def _get_obs(self) -> Dict[str, np.ndarray]:
        M, _ = self.windows[self.t]                # M: [N, F]
        with torch.no_grad():
            scores = torch.sigmoid(self.gat(
                torch.tensor(M), torch.tensor(self.edge_index)
            )).cpu().numpy()                       # [N]
        obs = {}
        for i in range(self.N):
            obs[f"agent_{i}"] = np.concatenate([
                M[i],                              # F dims
                [scores[i]],                       # own score
                scores                             # full vector
            ]).astype(np.float32)
        return obs

    def step(self, actions: Dict[str,int]):
        """
        actions: dict agent_id -> 0/1
        returns: obs_next, rewards, dones, infos
        """
        M, y = self.windows[self.t]
        tp = sum((actions[f"agent_{i}"]==1 and y[i]==1) for i in range(self.N))
        fp = sum((actions[f"agent_{i}"]==1 and y[i]==0) for i in range(self.N))
        reward = tp - self.false_penalty * fp

        self.t += 1
        done = (self.t >= self.T)
        obs  = self._get_obs() if not done else {}

        rewards = {aid: reward for aid in actions}
        dones   = {aid: done   for aid in actions}
        dones["__all__"] = done
        infos   = {aid: {}     for aid in actions}

        return obs, rewards, dones, infos
