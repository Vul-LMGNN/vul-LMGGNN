import torch
import torch.nn as nn
from torch_geometric.nn.conv import GatedGraphConv
from torch_geometric.nn import global_mean_pool


class StageGGNN(nn.Module):
    def __init__(self, gated_graph_conv_args, emb_size, device):
        super(StageGGNN, self).__init__()

        self.linear = nn.Linear(emb_size, gated_graph_conv_args["out_channels"]).to(device)

        self.stages = ["ast", "cfg", "cdg", "ddg"]

        self.stage_experts = nn.ModuleDict()
        for stage_name in self.stages:
            self.stage_experts[stage_name] = GatedGraphConv(**gated_graph_conv_args).to(device)
        
        # Classifier network
        self.classifier = nn.Sequential(
            nn.Linear(gated_graph_conv_args["out_channels"], 128), 
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(128, 1) 
        ).to(device)
        
    def forward(self, data):
        # Extract input data
        x, batch = data.x, data.batch

        current_x = self.linear(x).relu()
        
        for stage_name in self.stages:
            edge_index_name = f"{stage_name}_edge_index"
            
            if hasattr(data, edge_index_name):
                edge_index = getattr(data, edge_index_name)
                
                expert = self.stage_experts[stage_name]
                
                expert_output = expert(current_x, edge_index)

                current_x = current_x + expert_output

        # Graph-level pooling
        graph_representation = global_mean_pool(current_x, data.batch)
        
        # Classification
        logits = self.classifier(graph_representation)
        probs = torch.sigmoid(logits)
        
        return probs

    def save(self, path):
        print(path)
        torch.save(self.state_dict(), path)
        print("save!!!!!!")

    def load(self, path):
        self.load_state_dict(torch.load(path))
