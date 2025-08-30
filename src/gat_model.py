# ► GAT definition & training utilities

import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from typing import Optional

class SIEMGAT(torch.nn.Module):
    """
    Graph Attention Network for decentralized SIEM.
    Takes node feature matrix X and edge_index, outputs a per-node anomaly score.

    Architecture:
      - GATConv layer 1: in_channels -> hidden_channels (with multiple heads)
      - ELU activation
      - GATConv layer 2: hidden_channels*heads -> 1 output per node
      - Sigmoid to map to [0,1]
    """
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 16,
        heads: int = 4,
        dropout: float = 0.2
    ):
        super().__init__()
        self.gat1 = GATConv(
            in_channels=in_channels,
            out_channels=hidden_channels,
            heads=heads,
            dropout=dropout
        )
        # second layer outputs single channel per head, so multiply in_channels
        self.gat2 = GATConv(
            in_channels=hidden_channels * heads,
            out_channels=1,
            heads=1,
            concat=False,
            dropout=dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        x: [N, F] input features
        edge_index: [2, E] connectivity
        edge_weight: optional [E] edge weights for weighted attention

        returns: [N] anomaly scores between 0 and 1
        """
        # Layer 1
        h = self.gat1(x, edge_index, edge_weight)
        h = F.elu(h)
        # Layer 2
        h = self.gat2(h, edge_index, edge_weight)
        # Flatten to [N]
        out = torch.sigmoid(h).squeeze(-1)
        return out

