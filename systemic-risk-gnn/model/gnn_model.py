import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class SysRiskGNN(torch.nn.Module):

    def __init__(self):

        super().__init__()

        self.conv1 = GCNConv(3,16)
        self.conv2 = GCNConv(16,8)

        self.classifier = torch.nn.Linear(8,1)
        self.regressor = torch.nn.Linear(8,1)


    def forward(self,data):

        x, edge_index = data.x, data.edge_index

        x = self.conv1(x,edge_index)
        x = F.relu(x)

        x = self.conv2(x,edge_index)
        x = F.relu(x)

        distress = torch.sigmoid(self.classifier(x))

        srisk = F.relu(self.regressor(x))

        return distress, srisk