# ► builds adjacency (edges) among IP “agents”

import torch
from typing import List, Dict, Tuple

class GraphBuilder:
    """
    Builds a static adjacency graph among agents (destination IPs) based on
    IP subnet co-location or other heuristics.

    Methods
    -------
    by_subnet(participants: List[str], mask_octets: int = 3) -> Tuple[torch.Tensor, Dict[str,int]]
        Connects two IPs if they share the first `mask_octets` octets (e.g., /24 if mask_octets=3).
        Returns an edge_index tensor of shape [2, E] and a mapping ip->node index.
    """
    @staticmethod
    def by_subnet(
        participants: List[str],
        mask_octets: int = 3
    ) -> Tuple[torch.Tensor, Dict[str,int]]:
        # Build mapping from IP to index
        node_index = {ip: idx for idx, ip in enumerate(participants)}
        edges = []  # List of (src_idx, dst_idx)

        # Split each IP into octets
        octets = {ip: ip.split('.') for ip in participants}

        # Compare pairs (i,j)
        n = len(participants)
        for i in range(n):
            ip_i = participants[i]
            oct_i = octets[ip_i]
            for j in range(i+1, n):
                ip_j = participants[j]
                oct_j = octets[ip_j]
                # if first mask_octets match, connect
                if oct_i[:mask_octets] == oct_j[:mask_octets]:
                    idx_i, idx_j = node_index[ip_i], node_index[ip_j]
                    edges.append((idx_i, idx_j))
                    edges.append((idx_j, idx_i))

        if not edges:
            # No edges found; return empty tensor
            edge_index = torch.empty((2,0), dtype=torch.long)
        else:
            src, dst = zip(*edges)
            edge_index = torch.tensor([list(src), list(dst)], dtype=torch.long)

        return edge_index, node_index
