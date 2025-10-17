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
        self.k = 0.6
        
        if bert_finetuned:
            print(f"[VULATLM] Converting HF and Using Bert from: {finetune_file}")
            convert_pt_to_hf(finetune_file, hugging_path, model_config)
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
        else:
            hf_model_name = model_config['model_name']
            print(f"[VULATLM] Using Bert from {hf_model_name}")
            self.bert_model = AutoModel.from_pretrained(hf_model_name).to(device)

        # Detect encoder-decoder models (e.g., T5, CodeT5)
        self.is_encoder_decoder = hasattr(self.bert_model, 'encoder') and hasattr(self.bert_model, 'decoder')

        if self.is_encoder_decoder:
            bert_dim = self.bert_model.config.d_model  # Dành cho T5 / CodeT5
        else:
            bert_dim = self.bert_model.config.hidden_size  # Dành cho BERT / RoBERTa / GraphCodeBERT
        
        self.in_proj = nn.Linear(bert_dim, gated_graph_conv_args["out_channels"])
        self.dropout = nn.Dropout(0.1)
            
        # Classifiers
        self.gnn_classifier = nn.Sequential(
            nn.Linear(gated_graph_conv_args["out_channels"], 128), 
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(128, 1) 
        ).to(device)
        self.bert_classifier = nn.Linear(bert_dim, 1).to(device)

    def forward(self, data):
        # Extract GNN features
        x_in, ast_edges, cfg_edges, cdg_edges, ddg_edges = data.x, data.ast_edge_index, data.cfg_edge_index, data.cdg_edge_index, data.ddg_edge_index
        x_in = self.in_proj(self.dropout(x_in))
        edge_index = torch.cat([ast_edges, cfg_edges, cdg_edges, ddg_edges], dim=1)
        x_gnn = self.ggnn(x_in, edge_index)
        gnn_embedding = global_mean_pool(x_gnn, data.batch)
        
        # Extract Transformer features
        input_ids, attention_mask = data.input_ids, data.attention_mask
        if self.is_encoder_decoder:
            outputs = self.bert_model.encoder(
                input_ids=input_ids.to(self.device),
                attention_mask=attention_mask
            )
            last_hidden = outputs.last_hidden_state  # [B, L, D]
            bert_embedding = (last_hidden * attention_mask.unsqueeze(-1)).sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)
        else:
            outputs = self.bert_model(input_ids=input_ids.to(self.device), attention_mask=attention_mask)
            bert_embedding = outputs[0][:, 0]
        
        # Classification
        gnn_logits = self.gnn_classifier(gnn_embedding)
        bert_logits = self.bert_classifier(self.dropout(bert_embedding))
        
        # Fusion
        fusion_logits = self.k * gnn_logits + (1 - self.k) * bert_logits

        return fusion_logits

    def save(self, path):
        print(path)
        torch.save(self.state_dict(), path)
        print("save!!!!!!")

    def load(self, path):
        self.load_state_dict(torch.load(path))