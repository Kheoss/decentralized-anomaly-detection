import numpy as np
import pandas as pd
import torch
import gym
import ray
from ray import tune, init
from ray.tune.registry import register_env
from ray.rllib.env.multi_agent_env import MultiAgentEnv

from src.data_loader   import DataLoader
from src.graph_builder import GraphBuilder
from src.gat_model     import SIEMGAT

class SIEMMarlTrainer:
    def __init__(self,
                 data_dir="data",
                 feature_csv="data/features.csv",
                 summary_path="../data/summary_3s.parquet",
                 gat_path="gat_central_best.pt",
                 hidden_channels=32,
                 heads=4,
                 dropout=0.2,
                 false_alarm_penalty=0.1):
        # file paths & hyperparams
        self.data_dir            = data_dir
        self.feature_csv         = feature_csv
        self.summary_path        = summary_path
        self.gat_path            = gat_path
        self.hidden_channels     = hidden_channels
        self.heads               = heads
        self.dropout             = dropout
        self.false_alarm_penalty = false_alarm_penalty

    def load_data(self):
        loader      = DataLoader(data_dir=self.data_dir,
                                 feature_csv_path=self.feature_csv)
        orig_df     = loader.data_frames
        summary_df  = pd.read_parquet(self.summary_path)

        # merge window labels
        orig_df['window_start'] = orig_df['Stime'].dt.floor('3s')
        label_df = (
            orig_df.groupby(['dstip','window_start'], sort=False)['Label']
                  .max().reset_index()
        )
        summary_df = summary_df.merge(label_df, on=['dstip','window_start'],
                                      how='left').fillna({'Label': 0})

        # feature columns
        exclude   = {'dstip','window_start','window_end','Label','attack_cat'}
        feat_cols = [c for c in summary_df.columns if c not in exclude]

        # graph adjacency
        participants, (edge_index, _) = (
            loader.participants,
            GraphBuilder.by_subnet(loader.participants, mask_octets=3)
        )

        # stash
        self.loader       = loader
        self.summary_df   = summary_df
        self.feat_cols    = feat_cols
        self.participants = participants
        self.edge_index   = edge_index

    def prepare_windows(self):
        windows = []
        for ws, sub in self.summary_df.groupby('window_start', sort=False):
            M = np.zeros((len(self.participants), len(self.feat_cols)), dtype=float)
            y = np.zeros((len(self.participants),),                   dtype=float)
            for i, ip in enumerate(self.participants):
                row = sub[sub['dstip']==ip]
                if not row.empty:
                    M[i] = row[self.feat_cols].iloc[0].values.astype(float)
                    y[i] = float(row['Label'].iloc[0])
            windows.append((ws, M, y))
        self.windows = windows

    def load_gat_scorer(self):
        gat = SIEMGAT(in_channels     = len(self.feat_cols),
                      hidden_channels = self.hidden_channels,
                      heads           = self.heads,
                      dropout         = self.dropout)
        gat.load_state_dict(torch.load(self.gat_path, map_location='cpu'))
        gat.eval()

        class AnomalyScorer:
            def __init__(self, model, edge):
                self.model = model
                self.edge  = edge
            def score(self, M):
                with torch.no_grad():
                    logits = self.model(torch.tensor(M, dtype=torch.float), self.edge)
                    return torch.sigmoid(logits).cpu().numpy()

        self.scorer = AnomalyScorer(gat, self.edge_index)

    def register_env(self):
        # capture large objects in closure to avoid protobuf serialization
        windows      = self.windows
        participants = self.participants
        scorer       = self.scorer
        false_pen    = self.false_alarm_penalty

        class SIEMEnv(MultiAgentEnv):
            def __init__(self, config=None):
                self.windows    = windows
                self.parts      = participants
                self.scorer     = scorer
                self.false_pen  = false_pen
                self.t          = 0
                self.T          = len(self.windows)
                F = self.windows[0][1].shape[1]
                N = len(self.parts)
                # obs = [F local + 1 own score + N full scores]
                self.observation_space = gym.spaces.Box(
                    -np.inf, np.inf, shape=(F + 1 + N,), dtype=np.float32
                )
                self.action_space = gym.spaces.Discrete(2)

            def reset(self):
                self.t = 0
                return self._get_obs()

            def _get_obs(self):
                _, M, _ = self.windows[self.t]
                scores  = self.scorer.score(M)
                obs     = {}
                for i in range(len(self.parts)):
                    obs[f"agent_{i}"] = np.concatenate([
                        M[i],
                        [scores[i]],
                        scores
                    ]).astype(np.float32)
                return obs

            def step(self, action_dict):
                _, _, labels = self.windows[self.t]
                tp = sum((action_dict[f"agent_{i}"]==1 and labels[i]==1)
                         for i in range(len(self.parts)))
                fp = sum((action_dict[f"agent_{i}"]==1 and labels[i]==0)
                         for i in range(len(self.parts)))
                reward = tp - self.false_pen * fp
                self.t += 1
                done = (self.t >= self.T)
                obs  = self._get_obs() if not done else {}
                rewards = {aid: reward for aid in action_dict}
                dones   = {aid: done for aid in action_dict}
                dones["__all__"] = done
                infos   = {aid: {} for aid in action_dict}
                return obs, rewards, dones, infos

        # save class and register without serializing windows
        self.env_cls = SIEMEnv
        register_env("SIEMEnv-v0", lambda cfg: SIEMEnv())

    def train(self, max_iters=500):
        # 1) data + env prep
        self.load_data()
        self.prepare_windows()
        self.load_gat_scorer()
        self.register_env()

        # 2) get spaces
        dummy     = self.env_cls()
        obs_space = dummy.observation_space
        act_space = dummy.action_space

        # 3) basic DQN config
        config = {
            "env":                     "SIEMEnv-v0",
            "framework":               "torch",
            "num_workers":             0,
            "num_gpus":                0,
            "rollout_fragment_length": 1,
            "train_batch_size":        32,
            "lr":                      5e-4,
            "gamma":                   0.99,
            "multiagent": {
                "policies": {
                    "shared": (None, obs_space, act_space, {})
                },
                "policy_mapping_fn": lambda aid: "shared"
            },
            "log_level": "WARN"
        }

        # 4) restart Ray in local mode
        ray.shutdown()
        init(local_mode=True, ignore_reinit_error=True)

        # 5) run
        tune.run(
            "DQN",
            config=config,
            stop={"training_iteration": max_iters},
            local_dir="~/ray_results/siem_marl",
            name="SIEM-DQN"
        )

# Usage:
# trainer = SIEMMarlTrainer()
# trainer.train(max_iters=500)
