import os
import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import GatedGraphConv

from transformers import AutoModel

from utils.data.helper import convert_pt_to_hf


class BertGGCN(nn.Module):
    def __init__(self, gated_graph_conv_args, emb_size, device, hugging_path=None, finetune_file=None, bert_finetuned=False, export_feature=False, model_config=None):
        super(BertGGCN, self).__init__()
        
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        self.device = device
        self.export_feature = export_feature
        
        if not os.path.exists(hugging_path):
            convert_pt_to_hf(finetune_file, hugging_path, model_config)
            
        if bert_finetuned:
            print("Using Bert from hugging face:", finetune_file)
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
        else:
            hf_model_name = model_config['model_name']
            print(f"Using Bert from {hf_model_name}")
            self.bert_model = AutoModel.from_pretrained(hf_model_name).to(device)

        ggnn_out_dim = gated_graph_conv_args["out_channels"]
        bert_out_dim = self.bert_model.config.hidden_size
        combined_dim = ggnn_out_dim + bert_out_dim

        # Normalize each modality separately to balance scales
        self.ggnn_normalizer = nn.LayerNorm(ggnn_out_dim).to(device)
        self.bert_normalizer = nn.LayerNorm(bert_out_dim).to(device)

        self.combined_classifier = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        ).to(device)

        print(f"[LMGNN] Fusion Method: Norm-Combine")
        print(f"[LMGNN] GGNN Dim: {ggnn_out_dim}, BERT Dim: {bert_out_dim}, Combined Dim: {combined_dim}")

    def forward(self, data):
        x_in, ast_edges, cfg_edges, cdg_edges, ddg_edges = data.x, data.ast_edge_index, data.cfg_edge_index, data.cdg_edge_index, data.ddg_edge_index
        edge_index = torch.cat([ast_edges, cfg_edges, cdg_edges, ddg_edges], dim=1)
        
        x_gnn = self.ggnn(x_in, edge_index)
        graph_representation = global_mean_pool(x_gnn, data.batch)
        
        input_ids, attention_mask = data.input_ids, data.attention_mask
        cls_feats = self.bert_model(input_ids, attention_mask)[0][:, 0]

        # Normalize each modality separately, then concatenate
        norm_graph_feats = self.ggnn_normalizer(graph_representation)
        norm_bert_feats = self.bert_normalizer(cls_feats)
        
        combined_features = torch.cat([norm_graph_feats, norm_bert_feats], dim=1)
        
        if self.export_feature:
            return combined_features
        
        logits = self.combined_classifier(combined_features)
        return logits


    def save(self, path):
        print(path)
        torch.save(self.state_dict(), path)
        print("save!!!!!!")

    def load(self, path):
        self.load_state_dict(torch.load(path))