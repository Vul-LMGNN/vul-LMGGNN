import os
import torch
import torch.nn as nn
from torch_geometric.nn.conv import GatedGraphConv
from torch_geometric.utils import to_dense_batch

from transformers import AutoModel

from utils.data.helper import convert_pt_to_hf


class VULATLM(nn.Module): 
    def __init__(
        self,
        gated_graph_conv_args,
        device,
        d_model=512,
        nhead=8,
        hugging_path=None,
        finetune_file=None,
        bert_finetuned=False,
        dropout=0.3,
        export_feature=False,
        model_config=None
    ):
        super(VULATLM, self).__init__()
        
        self.device = device
        self.d_model = d_model
        self.nhead = nhead
        self.export_feature = export_feature

        gnn_dim = gated_graph_conv_args["out_channels"]
        
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        
        # Load BERT model
        if hugging_path and not os.path.exists(hugging_path) and finetune_file:
            print(f"[VULATLM] Converting checkpoint to HuggingFace format...")
            convert_pt_to_hf(finetune_file, hugging_path, model_config)
        
        if bert_finetuned and hugging_path:
            print(f"[VULATLM] Loading fine-tuned BERT from: {finetune_file}")
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
        else:
            hf_model_name = model_config['model_name']
            print(f"Using Bert from {hf_model_name}")
            self.bert_model = AutoModel.from_pretrained(hf_model_name).to(device)
        
        bert_dim = self.bert_model.config.hidden_size
        print(f"[VULATLM] BERT initialized: {bert_dim} dims")
        print(f"[VULATLM] Cross-Attention: d_model={d_model}, nhead={nhead}")
        print(f"[VULATLM] FFN blocks: d_ff={d_model*4}")
        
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
        
        # LayerNorm for GNN branch
        self.norm_gnn_q = nn.LayerNorm(d_model).to(device)
        self.norm_bert_kv = nn.LayerNorm(d_model).to(device)
        self.norm_ffn_gnn_input = nn.LayerNorm(d_model).to(device)
        self.dropout_ffn_gnn = nn.Dropout(dropout).to(device)
        self.dropout_gnn = nn.Dropout(dropout).to(device)
        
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
        
        # LayerNorm for BERT branch
        self.norm_bert_q = nn.LayerNorm(d_model).to(device)
        self.norm_gnn_kv = nn.LayerNorm(d_model).to(device)
        self.norm_ffn_bert_input = nn.LayerNorm(d_model).to(device)
        self.dropout_ffn_bert = nn.Dropout(dropout).to(device)
        self.dropout_bert = nn.Dropout(dropout).to(device)
        
        # FFN blocks for each branch after cross-attention
        d_ff = d_model * 4
        
        self.ffn_gnn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        ).to(device)

        self.ffn_bert = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        ).to(device)
        
        # Normalize pooled features before fusion (after cross-attention)
        self.norm_gnn_final = nn.LayerNorm(d_model).to(device)
        self.norm_bert_final = nn.LayerNorm(d_model).to(device)
        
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
        
        print(f"[VULATLM] Dropout: {dropout}")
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
        x_gnn = self.ggnn(x_in, edge_index)
        gnn_embeds, gnn_mask = to_dense_batch(x_gnn, data.batch)
        
        # Extract semantic features 
        input_ids, attention_mask = data.input_ids, data.attention_mask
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
            query=self.norm_gnn_q(gnn_q),
            key=self.norm_bert_kv(bert_k),
            value=self.norm_bert_kv(bert_v),
            key_padding_mask=~attention_mask.bool(),
            need_weights=False
        )
        gnn_enhanced = gnn_q + self.dropout_gnn(gnn_enhanced_attn)

        # Cross-attention: BERT → GNN
        bert_q = self.bert_q_proj(bert_embeds)
        gnn_k = self.gnn_k_proj(gnn_embeds)
        gnn_v = self.gnn_v_proj(gnn_embeds)
        
        bert_enhanced_attn, _ = self.bert_enhancer(
            query=self.norm_bert_q(bert_q),
            key=self.norm_gnn_kv(gnn_k),
            value=self.norm_gnn_kv(gnn_v),
            key_padding_mask=~gnn_mask,
            need_weights=False
        )
        bert_enhanced = bert_q + self.dropout_bert(bert_enhanced_attn)

        # FFN blocks for each branch
        ffn_gnn_input = self.norm_ffn_gnn_input(gnn_enhanced)
        ffn_gnn_output = self.ffn_gnn(ffn_gnn_input)
        gnn_processed = gnn_enhanced + self.dropout_ffn_gnn(ffn_gnn_output)

        ffn_bert_input = self.norm_ffn_bert_input(bert_enhanced)
        ffn_bert_output = self.ffn_bert(ffn_bert_input)
        bert_processed = bert_enhanced + self.dropout_ffn_bert(ffn_bert_output)

        # Pooling: GNN (use processed sequences)
        gnn_mask_expanded = gnn_mask.unsqueeze(-1).float()
        gnn_sum = (gnn_processed * gnn_mask_expanded).sum(dim=1)
        gnn_count = gnn_mask_expanded.sum(dim=1).clamp(min=1e-9)
        gnn_final = gnn_sum / gnn_count
        
        # Pooling: BERT (use processed sequences)
        bert_mask_expanded = attention_mask.unsqueeze(-1).float()
        bert_sum = (bert_processed * bert_mask_expanded).sum(dim=1)
        bert_count = bert_mask_expanded.sum(dim=1).clamp(min=1e-9)
        bert_final = bert_sum / bert_count
        
        # Normalize each modality separately before fusion
        norm_gnn_final = self.norm_gnn_final(gnn_final)
        norm_bert_final = self.norm_bert_final(bert_final)
        
        fused_vector = torch.cat([norm_gnn_final, norm_bert_final], dim=1)
        
        if self.export_feature:
            return fused_vector
        
        logit = self.classifier(fused_vector)
        return logit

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