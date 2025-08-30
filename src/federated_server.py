import copy
import torch
import torch.nn.functional as F
from torch_geometric.data import DataLoader
from src.gat_model import SIEMGAT

class FedServer:
    """
    Orchestrates federated averaging of SIEMGAT models across clients.
    """
    def __init__(self, global_model: SIEMGAT):
        self.global_model = global_model

    def broadcast(self):
        """
        Return a copy of the global model’s weights for clients to download.
        """
        return copy.deepcopy(self.global_model.state_dict())

    def aggregate(self, client_states):
        """
        Perform weighted averaging of client weight updates.
        
        Args:
          client_states: list of tuples (state_dict, num_samples)
        """
        total_samples = sum(nsamples for _, nsamples in client_states)
        new_state = {}
        # initialize new_state with zeros
        for key in client_states[0][0].keys():
            new_state[key] = torch.zeros_like(client_states[0][0][key])
        # aggregate
        for state_dict, nsamples in client_states:
            for key in state_dict:
                new_state[key] += state_dict[key] * (nsamples / total_samples)
        # update global model
        self.global_model.load_state_dict(new_state)