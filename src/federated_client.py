import copy
import torch
import torch.nn.functional as F
from torch_geometric.data import DataLoader
from src.gat_model import SIEMGAT

class FedClient:
    """
    Simulated federated client for training SIEMGAT locally.
    """
    def __init__(
        self,
        client_id: str,
        global_model: SIEMGAT,
        dataset,
        epochs: int = 1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4
    ):
        self.client_id = client_id
        # initialize local model with global weights
        self.model = SIEMGAT(
            in_channels=global_model.gat1.in_channels,
            hidden_channels=global_model.gat1.out_channels,
            heads=global_model.gat1.heads,
            dropout=global_model.gat1.dropout
        )
        self.model.load_state_dict(global_model.state_dict())
        self.dataset = dataset
        self.loader = DataLoader(dataset, batch_size=1, shuffle=True)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.epochs = epochs

    def train_round(self):
        """
        Perform local training for `self.epochs` epochs on the client's dataset.
        """
        self.model.train()
        for _ in range(self.epochs):
            for data in self.loader:
                self.optimizer.zero_grad()
                out = self.model(data.x, data.edge_index)
                loss = F.binary_cross_entropy(out, data.y)
                loss.backward()
                self.optimizer.step()

    def get_weights(self):
        """
        Return a copy of local model weights and number of samples.
        """
        return copy.deepcopy(self.model.state_dict()), len(self.dataset)

    def set_weights(self, state_dict):
        """
        Load global weights into the local model.
        """
        self.model.load_state_dict(state_dict)
