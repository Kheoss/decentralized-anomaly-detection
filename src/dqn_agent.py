import torch
import copy, random
import torch.nn as nn
import torch.optim as optim
from collections import deque

class DQNAgent:
    def __init__(self,
                 obs_dim: int,
                 n_actions: int,
                 lr: float = 1e-3,
                 gamma: float = 0.99,
                 buffer_size: int = 10_000):
        # simple MLP Q‐network
        self.q = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 64),      nn.ReLU(),
            nn.Linear(64,  n_actions)
        )
        self.target = copy.deepcopy(self.q)
        self.opt    = optim.Adam(self.q.parameters(), lr=lr)
        self.gamma  = gamma
        self.replay = deque(maxlen=buffer_size)
        self.eps    = 1.0
        self.eps_min= 0.1
        self.eps_dec= 1e-5

    def select(self, obs):
        # ε-greedy
        if random.random() < self.eps:
            return random.randrange(self.q[-1].out_features)
        with torch.no_grad():
            qs = self.q(torch.tensor(obs).float().unsqueeze(0))
            return int(qs.argmax(1).item())

    def store(self, o, a, r, o2, d):
        self.replay.append((o,a,r,o2,d))

    def update(self, batch_size=64):
        if len(self.replay) < batch_size:
            return
        batch = random.sample(self.replay, batch_size)
        o,a,r,o2,d = zip(*batch)
        o  = torch.tensor(o).float()
        a  = torch.tensor(a).long()
        r  = torch.tensor(r).float()
        o2 = torch.tensor(o2).float()
        d  = torch.tensor(d).float()

        q0 = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q1 = self.target(o2).max(1)[0]
        y  = r + self.gamma * q1 * (1 - d)
        loss = nn.functional.mse_loss(q0, y)

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self.eps = max(self.eps - self.eps_dec, self.eps_min)

    def sync(self):
        self.target.load_state_dict(self.q.state_dict())
