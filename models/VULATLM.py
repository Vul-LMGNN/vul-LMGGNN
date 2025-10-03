import os
import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import GatedGraphConv
from torch_geometric.utils import to_dense_batch

from transformers import AutoModel, AutoTokenizer
from transformers import RobertaTokenizer, RobertaModel

from models.layers import encode_input
from utils.data.helper import convert_pt_to_hf


class VULATLM(nn.Module): 
    def __init__(
        self,
        gated_graph_conv_args,
        emb_size,
        device,
        d_model=512,
        nhead=8,
        hugging_path=None,
        finetune_file=None,
        bert_finetuned=False,
        dropout=0.3
    ):
        super(VULATLM, self).__init__()
        
        self.device = device
        self.d_model = d_model
        self.nhead = nhead
        self.fusion_k = 0.6

        gnn_dim = gated_graph_conv_args["out_channels"]
        
        self.in_proj_gnn = nn.Linear(emb_size, gnn_dim).to(device)
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        
        # Load BERT model
        if hugging_path and not os.path.exists(hugging_path) and finetune_file:
            print(f"[VULATLM] Converting checkpoint to HuggingFace format...")
            convert_pt_to_hf(finetune_file, hugging_path)
        
        if bert_finetuned and hugging_path:
            print(f"[VULATLM] Loading fine-tuned BERT from: {finetune_file}")
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
            self.tokenizer = AutoTokenizer.from_pretrained(hugging_path)
        else:
            print("[VULATLM] Loading BERT from: microsoft/codebert-base")
            self.bert_model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)
            self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
        
        bert_dim = self.bert_model.config.hidden_size
        print(f"[VULATLM] BERT initialized: {bert_dim} dims")
        print(f"[VULATLM] Cross-Attention: d_model={d_model}, nhead={nhead}")
        
        # Direction 1: GNN → BERT
        self.gnn_q_proj = nn.Linear(gnn_dim, d_model).to(device)
        self.bert_k_proj = nn.Linear(bert_dim, d_model).to(device)
        self.bert_v_proj = nn.Linear(bert_dim, d_model).to(device)
        
        self.gnn_enhancer = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        ).to(device)
        
        self.norm_gnn = nn.LayerNorm(d_model).to(device)
        self.dropout_gnn = nn.Dropout(dropout).to(device)
        
        d_ff = 4 * d_model
        self.ffn_gnn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        ).to(device)
        self.norm_gnn_ffn = nn.LayerNorm(d_model).to(device)
        
        # Direction 2: BERT → GNN
        self.bert_q_proj = nn.Linear(bert_dim, d_model).to(device)
        self.gnn_k_proj = nn.Linear(gnn_dim, d_model).to(device)
        self.gnn_v_proj = nn.Linear(gnn_dim, d_model).to(device)
        
        self.bert_enhancer = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        ).to(device)
        
        self.norm_bert = nn.LayerNorm(d_model).to(device)
        self.dropout_bert = nn.Dropout(dropout).to(device)
        self.ffn_bert = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        ).to(device)
        self.norm_bert_ffn = nn.LayerNorm(d_model).to(device)
        
        # Heads for fusion options
        # 1) MLP fusion on concatenated features
        self.fusion_classifier = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(d_model // 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 1)
        ).to(device)

        # 2) Weighted-sum fusion heads (independent scalar logits per modality)
        self.head_ggnn = nn.Linear(d_model, 1).to(device)
        self.head_bert = nn.Linear(d_model, 1).to(device)
        
        print(f"[VULATLM] Model initialized successfully!")
        print(f"[VULATLM] Total parameters: {self.count_parameters():,}")
        
    def count_parameters(self):
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, data):
        x_in = data.x
        edge_index = torch.cat([
            data.ast_edge_index,
            data.cfg_edge_index,
            data.cdg_edge_index,
            data.ddg_edge_index
        ], dim=1)
        
        # Extract structural features
        x_gnn_input = self.in_proj_gnn(x_in)
        x_gnn = self.ggnn(x_gnn_input, edge_index)
        gnn_embeds, gnn_mask = to_dense_batch(x_gnn, data.batch)
        
        # Extract semantic features
        input_ids, attention_mask = encode_input(data.func, self.tokenizer, self.device)
        bert_outputs = self.bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        bert_embeds = bert_outputs.last_hidden_state

        # Cross-attention: GNN → BERT
        gnn_q = self.gnn_q_proj(gnn_embeds)
        bert_k = self.bert_k_proj(bert_embeds)
        bert_v = self.bert_v_proj(bert_embeds)
        
        gnn_enhanced_attn, _ = self.gnn_enhancer(
            query=self.norm_gnn(gnn_q),
            key=self.norm_bert(bert_k),
            value=self.norm_bert(bert_v),
            key_padding_mask=~attention_mask.bool(),
            need_weights=False
        )
        gnn_enhanced = gnn_q + self.dropout_gnn(gnn_enhanced_attn)
        
        gnn_ffn_out = self.ffn_gnn(self.norm_gnn_ffn(gnn_enhanced))
        gnn_enhanced = gnn_enhanced + gnn_ffn_out

        # Cross-attention: BERT → GNN
        bert_q = self.bert_q_proj(bert_embeds)
        gnn_k = self.gnn_k_proj(gnn_embeds)
        gnn_v = self.gnn_v_proj(gnn_embeds)
        
        bert_enhanced_attn, _ = self.bert_enhancer(
            query=self.norm_bert(bert_q),
            key=self.norm_gnn(gnn_k),
            value=self.norm_gnn(gnn_v),
            key_padding_mask=~gnn_mask,
            need_weights=False
        )
        bert_enhanced = bert_q + self.dropout_bert(bert_enhanced_attn)
        
        bert_ffn_out = self.ffn_bert(self.norm_bert_ffn(bert_enhanced))
        bert_enhanced = bert_enhanced + bert_ffn_out

        # Pooling: BERT
        bert_mask_expanded = attention_mask.unsqueeze(-1).float()
        bert_sum = (bert_enhanced * bert_mask_expanded).sum(dim=1)
        bert_count = bert_mask_expanded.sum(dim=1).clamp(min=1e-9)
        bert_final = bert_sum / bert_count
        
        # Pooling: GNN
        gnn_mask_expanded = gnn_mask.unsqueeze(-1).float()
        gnn_sum = (gnn_enhanced * gnn_mask_expanded).sum(dim=1)
        gnn_count = gnn_mask_expanded.sum(dim=1).clamp(min=1e-9)
        gnn_final = gnn_sum / gnn_count
        
        # Fusion
        gnn_logit = self.head_ggnn(gnn_final)   # [B, 1]
        bert_logit = self.head_bert(bert_final) # [B, 1]
        gnn_prob = torch.sigmoid(gnn_logit)
        bert_prob = torch.sigmoid(bert_logit)
        pred = gnn_prob * self.fusion_k + bert_prob * (1.0 - self.fusion_k)
        return pred.clamp(1e-7, 1 - 1e-7)

    def save(self, path):
        """Save model checkpoint"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[VULATLM] Saving model to: {path}")
        torch.save({
            'model_state_dict': self.state_dict(),
            'd_model': self.d_model,
            'nhead': self.nhead,
        }, path)
        print("[VULATLM] Model saved successfully!")
    
    def load(self, path):
        """Load model checkpoint"""
        print(f"[VULATLM] Loading model from: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        print("[VULATLM] Model loaded successfully!")