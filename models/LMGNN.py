import os
import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import GatedGraphConv
from torch_geometric.utils import to_dense_batch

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
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        self.device = device
        self.d_model = 512
        
        if not os.path.exists(hugging_path):
            convert_pt_to_hf(finetune_file, hugging_path)
            
        if bert_finetuned:
            print("Using finetune file", finetune_file)
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
            self.tokenizer = AutoTokenizer.from_pretrained(hugging_path)
        else:
            print("Using bert from codebert-base")
            self.bert_model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)
            self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")

        gnn_dim = gated_graph_conv_args["out_channels"]
        bert_dim = self.bert_model.config.hidden_size
        
        # Project both to same dimension
        self.gnn_proj = nn.Linear(gnn_dim, self.d_model).to(device)
        self.bert_proj = nn.Linear(bert_dim, self.d_model).to(device)
        
        # Normalization layers
        self.norm_gnn = nn.LayerNorm(self.d_model).to(device)
        self.norm_bert = nn.LayerNorm(self.d_model).to(device)
        
        # Single classifier for fused features
        self.classifier = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(self.d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        ).to(device)
        

    def forward(self, data):
        x_in, ast_edges, cfg_edges, cdg_edges, ddg_edges = data.x, data.ast_edge_index, data.cfg_edge_index, data.cdg_edge_index, data.ddg_edge_index
        edge_index = torch.cat([ast_edges, cfg_edges, cdg_edges, ddg_edges], dim=1)
        
        # GNN embeddings
        x_gnn_input = self.in_proj(x_in)
        x_gnn = self.ggnn(x_gnn_input, edge_index)
        gnn_embeds, gnn_mask = to_dense_batch(x_gnn, data.batch)  # [B, N_gnn, gnn_dim]
        gnn_projected = self.gnn_proj(gnn_embeds)  # [B, N_gnn, d_model]
        
        # BERT embeddings
        input_ids, attention_mask = encode_input(data.func, self.tokenizer, self.device)
        bert_outputs = self.bert_model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        bert_embeds = bert_outputs.last_hidden_state  # [B, N_bert, bert_dim]
        bert_projected = self.bert_proj(bert_embeds)  # [B, N_bert, d_model]
        
        # 1. Pooling riêng cho GNN
        gnn_mask_expanded = gnn_mask.unsqueeze(-1).float()
        gnn_sum = (gnn_projected * gnn_mask_expanded).sum(dim=1)
        gnn_count = gnn_mask_expanded.sum(dim=1).clamp(min=1e-9)
        gnn_final_vector = gnn_sum / gnn_count

        # 2. Pooling riêng cho BERT
        bert_mask_expanded = attention_mask.unsqueeze(-1).float()
        bert_sum = (bert_projected * bert_mask_expanded).sum(dim=1)
        bert_count = bert_mask_expanded.sum(dim=1).clamp(min=1e-9)
        bert_final_vector = bert_sum / bert_count

        # 3. Fuse sau khi đã có hai bản tóm tắt công bằng
        norm_gnn_final = self.norm_gnn(gnn_final_vector)
        norm_bert_final = self.norm_bert(bert_final_vector)
        
        fused_vector = torch.cat([norm_gnn_final, norm_bert_final], dim=1)
        
        # 4. Phân loại
        logit = self.classifier(fused_vector)
        pred = torch.sigmoid(logit)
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
