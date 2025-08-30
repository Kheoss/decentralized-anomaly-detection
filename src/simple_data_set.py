from torch_geometric.data import Data, InMemoryDataset

class SimpleDataset(InMemoryDataset):
    def __init__(self, data_list):
        super().__init__('.', None, None, None)
        self.data, self.slices = self.collate(data_list)