import torch
import torch.nn as nn
from torch_geometric.nn.conv import GatedGraphConv
from torch_geometric.nn import global_mean_pool
from torch_geometric.data import Batch, Data


class Devign1(nn.Module):
    def __init__(self, gated_graph_conv_args, device, export_feature=False):
        super(Devign1, self).__init__()
        
        self.export_feature = export_feature
        
        # Graph neural network layer
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        
        # Classifier network
        self.classifier = nn.Sequential(
            nn.Linear(gated_graph_conv_args["out_channels"], 128), 
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(128, 1) 
        ).to(device)
        
    def forward(self, data, edge_weight=None):
        # Extract input data
        x_in, ast_edges, cfg_edges, cdg_edges, ddg_edges = data.x, data.ast_edge_index, data.cfg_edge_index, data.cdg_edge_index, data.ddg_edge_index

        # Combine all edges
        edge_index = torch.cat([ast_edges, cfg_edges, cdg_edges, ddg_edges], dim=1)
        
        # Graph convolution
        x_gnn = self.ggnn(x_in, edge_index, edge_weight)

        # Graph-level pooling
        graph_representation = global_mean_pool(x_gnn, data.batch)
        
        if self.export_feature:
            return graph_representation
        
        # Classification
        logits = self.classifier(graph_representation)
        return logits

    def save(self, path):
        print(path)
        torch.save(self.state_dict(), path)
        print("save!!!!!!")

    def load(self, path):
        self.load_state_dict(torch.load(path))


class Devign1Wrapper(nn.Module):
    def __init__(self, devign1_model):
        super(Devign1Wrapper, self).__init__()
        self.devign1_model = devign1_model
        
    def forward(self, x, edge_index, **kwargs):
        edge_mask = kwargs.pop('edge_mask', None)
    
        if 'batch' in kwargs:
            data = Batch(x=x, **kwargs)
        else:
            data = Data(x=x, **kwargs)
        
        return self.devign1_model(data, edge_weight=edge_mask)
class Devign1Feature(nn.Module):
    def __init__(self, gated_graph_conv_args, device):
        super(Devign1Feature, self).__init__()

        # Graph neural network layer (same as Devign1)
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        self.output_dim = gated_graph_conv_args["out_channels"]
        self.device = device

    def forward(self, data):
        # Extract input data
        x_in, ast_edges, cfg_edges, cdg_edges, ddg_edges = (
            data.x,
            data.ast_edge_index,
            data.cfg_edge_index,
            data.cdg_edge_index,
            data.ddg_edge_index,
        )

        # Combine all edges
        edge_index = torch.cat([ast_edges, cfg_edges, cdg_edges, ddg_edges], dim=1)

        # Graph convolution
        x_gnn = self.ggnn(x_in, edge_index)

        # Graph-level pooling → this is the graph_feature
        graph_feature = global_mean_pool(x_gnn, data.batch)

        return graph_feature

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path))
