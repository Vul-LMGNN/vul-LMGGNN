import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import GatedGraphConv
from torch_geometric.nn.aggr import AttentionalAggregation


class StageGGNN(nn.Module):
    def __init__(self, gated_graph_conv_args, emb_size, device):
        super(StageGGNN, self).__init__()

        out_channels = gated_graph_conv_args["out_channels"]

        # Project input to hidden size
        self.linear = nn.Linear(emb_size, out_channels).to(device)

        # Define stages
        self.stages = ["ast", "cfg", "cdg", "ddg"]

        # Stage experts + norm
        self.stage_experts = nn.ModuleDict()
        self.stage_norms = nn.ModuleDict()
        for stage_name in self.stages:
            self.stage_experts[stage_name] = GatedGraphConv(**gated_graph_conv_args).to(device)
            self.stage_norms[stage_name] = nn.BatchNorm1d(out_channels).to(device)

        # Learnable gates per stage
        self.stage_alphas = nn.ParameterDict({
            stage_name: nn.Parameter(torch.tensor(0.5)) for stage_name in self.stages
        })

        # Input residual scale
        self.residual_scale = nn.Parameter(torch.tensor(1.0))

        # Regularization
        self.dropout = nn.Dropout(0.2)

        # Attention pooling
        gate_nn = nn.Sequential(
            nn.Linear(out_channels, out_channels // 2),
            nn.ReLU(),
            nn.Linear(out_channels // 2, 1),
        ).to(device)
        self.pool = AttentionalAggregation(gate_nn).to(device)

        # Classifier -> logits
        self.classifier = nn.Sequential(
            nn.Linear(out_channels, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1)
        ).to(device)
        
    def forward(self, data):
        x, batch = data.x, data.batch

        current_x = F.relu(self.linear(x))
        x0 = current_x
        
        for stage_name in self.stages:
            edge_index_name = f"{stage_name}_edge_index"
            if hasattr(data, edge_index_name):
                edge_index = getattr(data, edge_index_name)
                expert = self.stage_experts[stage_name]
                expert_output = expert(current_x, edge_index)

                # gated residual per stage
                alpha = torch.sigmoid(self.stage_alphas[stage_name])
                current_x = current_x + alpha * expert_output

                # norm + activation + dropout
                current_x = self.stage_norms[stage_name](current_x)
                current_x = F.relu(current_x)
                current_x = self.dropout(current_x)

        # input residual
        current_x = current_x + self.residual_scale * x0

        # Attention pooling
        graph_representation = self.pool(current_x, index=data.batch)
        
        logits = self.classifier(graph_representation)
        probs = torch.sigmoid(logits)
        return probs

    def save(self, path):
        print(path)
        torch.save(self.state_dict(), path)
        print("save!!!!!!")

    def load(self, path):
        self.load_state_dict(torch.load(path))
