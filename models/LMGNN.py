import os
import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import GatedGraphConv

from transformers import AutoModel, AutoTokenizer
from transformers import RobertaTokenizer, RobertaModel

from models.layers import encode_input
from utils.data.helper import convert_pt_to_hf


class BertGGCN(nn.Module):
    def __init__(self, gated_graph_conv_args, emb_size, device, hugging_path=None, finetune_file=None, bert_finetuned=False):
        super(BertGGCN, self).__init__()
        
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        self.device = device
        
        if not os.path.exists(hugging_path):
            convert_pt_to_hf(finetune_file, hugging_path)
            
        if bert_finetuned:
            print("Using Bert from hugging face:", finetune_file)
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
            self.tokenizer = AutoTokenizer.from_pretrained(hugging_path)
        else:
            print("Using Bert from microsoft/codebert-base")
            self.bert_model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)
            self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")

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
        
        input_ids, attention_mask = encode_input(data.func, self.tokenizer, self.device)
        cls_feats = self.bert_model(input_ids, attention_mask)[0][:, 0]

        # Normalize each modality separately, then concatenate
        norm_graph_feats = self.ggnn_normalizer(graph_representation)
        norm_bert_feats = self.bert_normalizer(cls_feats)
        
        combined_features = torch.cat([norm_graph_feats, norm_bert_feats], dim=1)
        logits = self.combined_classifier(combined_features)
        
        return logits


    def save(self, path):
        print(path)
        torch.save(self.state_dict(), path)
        print("save!!!!!!")

    def load(self, path):
        self.load_state_dict(torch.load(path))


class BertGGCNFeature(nn.Module):
    def __init__(self, gated_graph_conv_args, emb_size, device,
                 hugging_path=None, finetune_file=None, bert_finetuned=False):
        super(BertGGCNFeature, self).__init__()
        
        self.in_proj = nn.Linear(emb_size, gated_graph_conv_args["out_channels"]).to(device)
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        self.device = device
        
        if not os.path.exists(hugging_path):
            convert_pt_to_hf(finetune_file, hugging_path)
            
        if bert_finetuned:
            print("Using Bert from hugging face:", hugging_path)
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
            self.tokenizer = AutoTokenizer.from_pretrained(hugging_path)
        else:
            print("Using Bert from microsoft/codebert-base")
            self.bert_model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)
            self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")

    def forward(self, data):
        x_in, ast_edges, cfg_edges, cdg_edges, ddg_edges = (
            data.x, data.ast_edge_index, data.cfg_edge_index,
            data.cdg_edge_index, data.ddg_edge_index
        )
        edge_index = torch.cat([ast_edges, cfg_edges, cdg_edges, ddg_edges], dim=1)
        
        # Extract GGNN feature
        x_gnn_input = self.in_proj(x_in)
        x_gnn = self.ggnn(x_gnn_input, edge_index)
        ggnn_feat = global_mean_pool(x_gnn, data.batch)  # [B, output_dim]
        
        # Extract BERT feature
        input_ids, attention_mask = encode_input(data.func, self.tokenizer, self.device)
        bert_feat = self.bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )[0][:, 0]  # [B, bert_dim]
        
        fused_feat = torch.cat((ggnn_feat, bert_feat), dim=1)
        
        return fused_feat

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path))
