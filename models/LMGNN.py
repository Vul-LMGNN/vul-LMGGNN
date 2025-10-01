import os
import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import GatedGraphConv

from transformers import AutoModel, AutoTokenizer
from transformers import RobertaTokenizer, RobertaModel

from models.Devign1 import Devign1
from models.StageGGNN import StageGGNN
from models.layers import encode_input
from utils.data.helper import convert_pt_to_hf


class BertGGCN(nn.Module):
    def __init__(self, gated_graph_conv_args, emb_size, device, hugging_path=None, finetune_file=None, bert_finetuned=False):
        super(BertGGCN, self).__init__()
        
        self.in_proj = nn.Linear(emb_size, gated_graph_conv_args["out_channels"]).to(device)
        self.k = 0.6
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        self.device = device
        
        if not os.path.exists(hugging_path):
            self.convert_pt_to_hf(finetune_file, hugging_path)
            
        if bert_finetuned:
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
        else:
            self.bert_model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)

        self.classifier_ggnn = nn.Sequential(
            nn.Linear(gated_graph_conv_args["out_channels"], 128), 
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(128, 1) 
        ).to(device)

        self.feat_dim = self.bert_model.config.hidden_size
        self.classifier_bert = torch.nn.Linear(self.feat_dim, 1).to(device)
        

    def forward(self, data):
        x_in, ast_edges, cfg_edges, cdg_edges, ddg_edges = data.x, data.ast_edge_index, data.cfg_edge_index, data.cdg_edge_index, data.ddg_edge_index
        edge_index = torch.cat([ast_edges, cfg_edges, cdg_edges, ddg_edges], dim=1)
        
        x_gnn_input = self.in_proj(x_in)
        x_gnn = self.ggnn(x_gnn_input, edge_index)
        graph_representation = global_mean_pool(x_gnn, data.batch)
        logit_ggnn = self.classifier_ggnn(graph_representation)
        
        input_ids, attention_mask = data.input_ids, data.attention_mask
        cls_feats = self.bert_model(input_ids.to(self.device), attention_mask.to(self.device))[0][:, 0]
        cls_logit = self.classifier_bert(cls_feats.to(self.device))  # [B, 1]   
        
        # Normalize cả 2 về [0, 1] bằng sigmoid
        gnn_norm = torch.sigmoid(logit_ggnn)  # [0, 1]
        cls_norm = torch.sigmoid(cls_logit)    # [0, 1]
        
        pred = gnn_norm * self.k + cls_norm * (1 - self.k)
        return pred.clamp(1e-7, 1 - 1e-7)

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
        else:
            print("Using Bert from microsoft/codebert-base")
            self.bert_model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)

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
        input_ids, attention_mask = data.input_ids, data.attention_mask
        bert_feat = self.bert_model(
            input_ids.to(self.device),
            attention_mask.to(self.device)
        )[0][:, 0]  # [B, bert_dim]
        
        fused_feat = torch.cat((ggnn_feat, bert_feat), dim=1)
        
        return fused_feat

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path))
