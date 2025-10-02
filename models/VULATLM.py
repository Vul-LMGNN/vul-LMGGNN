"""
VULATLM: Vulnerability Attention with Transformers and Language Models

A cross-attention based architecture for code vulnerability detection that combines:
- Graph Neural Networks (GNN) for structural analysis
- BERT/RoBERTa for semantic understanding
- Bidirectional Cross-Attention for mutual learning

Author: Your Research Team
"""

import os
import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import GatedGraphConv
from torch_geometric.utils import to_dense_batch
from transformers import AutoModel, RobertaModel

from utils.data.helper import convert_pt_to_hf


class VULATLM(nn.Module):
    """
    VULATLM: Vulnerability Attention with Transformers and Language Models
    
    Architecture Overview:
    ┌─────────────────────────────────────────────────────────────────┐
    │                    Input: Code Function                          │
    └──────────────────┬──────────────────────────────────────────────┘
                       │
         ┌─────────────┴──────────────┐
         ↓                            ↓
    ┌─────────┐                  ┌─────────┐
    │   GNN   │                  │  BERT   │
    │ (Graph  │                  │(Semantic│
    │Structure│                  │Context) │
    └────┬────┘                  └────┬────┘
         │                            │
         │     Cross-Attention        │
         │    ┌────────────────┐      │
         └────→ GNN ← BERT     ←──────┘
              │ BERT ← GNN     │
              └────────┬───────┘
                       ↓
              ┌─────────────────┐
              │ Fusion Classifier│
              └────────┬─────────┘
                       ↓
                  Prediction
    
    Key Features:
    1. Bidirectional Cross-Attention: GNN and BERT learn from each other
    2. Rich Gradient Flow: Both branches receive gradients from multiple paths
    3. Feature-level Fusion: No information bottleneck
    4. Residual Connections: Stable training
    5. Multi-head Attention: Capture different aspects of interactions
    
    Args:
        gated_graph_conv_args (dict): Configuration for GNN
            - out_channels: Output dimension of GNN
            - num_layers: Number of message passing layers
            - aggr: Aggregation method ('add', 'mean', 'max')
        emb_size (int): Input node embedding size
        device (torch.device): Device to run the model on
        d_model (int): Hidden dimension for attention mechanism (default: 512)
        nhead (int): Number of attention heads (default: 8)
        hugging_path (str): Path to fine-tuned BERT model
        finetune_file (str): Path to .pt checkpoint file
        bert_finetuned (bool): Whether to use fine-tuned BERT
        dropout (float): Dropout rate (default: 0.3)
    
    Example:
        >>> model = VULATLM(
        ...     gated_graph_conv_args={'out_channels': 256, 'num_layers': 3, 'aggr': 'add'},
        ...     emb_size=769,
        ...     device=torch.device('cuda'),
        ...     d_model=512,
        ...     nhead=8,
        ...     bert_finetuned=True
        ... )
        >>> output = model(data)  # [batch_size, 1]
    """
    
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
        
        # ============================================================
        # Section 1: Graph Neural Network Branch
        # Purpose: Extract structural features from code property graph
        # ============================================================
        
        gnn_dim = gated_graph_conv_args["out_channels"]
        
        self.in_proj_gnn = nn.Linear(emb_size, gnn_dim).to(device)
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        
        
        # ============================================================
        # Section 2: BERT/RoBERTa Branch
        # Purpose: Extract semantic features from code text
        # ============================================================
        
        # Load BERT model
        if hugging_path and not os.path.exists(hugging_path) and finetune_file:
            print(f"[VULATLM] Converting checkpoint to HuggingFace format...")
            convert_pt_to_hf(finetune_file, hugging_path)
        
        if bert_finetuned and hugging_path:
            print(f"[VULATLM] Loading fine-tuned BERT from: {finetune_file}")
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
        else:
            print("[VULATLM] Loading BERT from: microsoft/codebert-base")
            self.bert_model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)
        
        bert_dim = self.bert_model.config.hidden_size
        print(f"[VULATLM] BERT initialized: {bert_dim} dims")
        
        # ============================================================
        # Section 3: Cross-Attention Mechanism
        # Purpose: Enable mutual learning between GNN and BERT
        # ============================================================
        
        print(f"[VULATLM] Cross-Attention: d_model={d_model}, nhead={nhead}")
        
        # Direction 1: GNN → BERT (GNN queries BERT for semantic context)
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
        
        # FFN for GNN branch (Transformer-style)
        d_ff = 4 * d_model  # Standard: 4x expansion
        self.ffn_gnn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        ).to(device)
        self.norm_gnn_ffn = nn.LayerNorm(d_model).to(device)
        
        # Direction 2: BERT → GNN (BERT queries GNN for structural info)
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
        
        # FFN for BERT branch (Transformer-style)
        self.ffn_bert = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        ).to(device)
        self.norm_bert_ffn = nn.LayerNorm(d_model).to(device)
        
        # ============================================================
        # Section 4: Fusion & Classification
        # Purpose: Combine enhanced features and make final prediction
        # ============================================================
        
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
        
        print(f"[VULATLM] Model initialized successfully!")
        print(f"[VULATLM] Total parameters: {self.count_parameters():,}")
        
    def count_parameters(self):
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, data):
        """
        Forward pass with cross-attention fusion
        
        Args:
            data: PyTorch Geometric data batch containing:
                - x: Node features [num_nodes, emb_size]
                - ast_edge_index, cfg_edge_index, cdg_edge_index, ddg_edge_index: Graph edges
                - input_ids: BERT input token ids [batch_size, seq_len]
                - attention_mask: BERT attention mask [batch_size, seq_len]
                - batch: Batch assignment for nodes [num_nodes]
        
        Returns:
            pred: Binary predictions [batch_size, 1] in range (0, 1)
        
        Forward Pass Flow:
            1. Extract GNN features from graph
            2. Extract BERT features from text
            3. Cross-attention: GNN ↔ BERT (with FFN layers)
            4. Fuse enhanced features
            5. Classification
        
        Note:
            Attention weights are not computed (need_weights=False) to save GPU memory.
            Set need_weights=True in attention calls if you need them for visualization.
        """
        
        # ============================================================
        # Phase 1: Feature Extraction
        # ============================================================
        
        # GNN Branch: Extract graph structural features
        x_in = data.x
        edge_index = torch.cat([
            data.ast_edge_index,
            data.cfg_edge_index,
            data.cdg_edge_index,
            data.ddg_edge_index
        ], dim=1)
        
        # GNN forward pass
        x_gnn_input = self.in_proj_gnn(x_in)
        x_gnn = self.ggnn(x_gnn_input, edge_index)  # [num_nodes_total, gnn_dim]
        
        # Pack GNN nodes into dense batch format (with padding)
        gnn_embeds, gnn_mask = to_dense_batch(x_gnn, data.batch)  
        # gnn_embeds: [B, max_num_nodes, gnn_dim]
        # gnn_mask: [B, max_num_nodes] - True for real nodes, False for padding
        
        # BERT Branch: Extract semantic features (FULL SEQUENCE, not just CLS)
        input_ids = data.input_ids.to(self.device)
        attention_mask = data.attention_mask.to(self.device)
        
        bert_outputs = self.bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        bert_embeds = bert_outputs.last_hidden_state  # [B, seq_len, bert_dim]
        # attention_mask: [B, seq_len] - already available, 1 for real tokens, 0 for padding
        
        # ============================================================
        # Phase 2: Cross-Attention
        # ============================================================

        # ─────────────────────────────────────────────────────────
        # Cross-Attention 1: Graph attend to Text
        # ─────────────────────────────────────────────────────────
        # Query: EACH node in graph [B, num_nodes, d_model]
        # Key/Value: EACH token in text [B, seq_len, d_model]
        # Result: Graph enriched with semantic text info
        
        gnn_q = self.gnn_q_proj(gnn_embeds)     # [B, num_nodes, d_model]
        bert_k = self.bert_k_proj(bert_embeds)  # [B, seq_len, d_model]
        bert_v = self.bert_v_proj(bert_embeds)  # [B, seq_len, d_model]
        
        # Sub-layer 1: Cross-Attention (Pre-LN)
        gnn_enhanced_attn, _ = self.gnn_enhancer(
            query=self.norm_gnn(gnn_q),
            key=self.norm_bert(bert_k),
            value=self.norm_bert(bert_v),
            key_padding_mask=~attention_mask.bool(),  # Mask out padding tokens (True = ignore)
            need_weights=False  # Don't compute attention weights to save memory
        )
        gnn_enhanced = gnn_q + self.dropout_gnn(gnn_enhanced_attn)  # [B, num_nodes, d_model]
        
        # Sub-layer 2: Feed-Forward Network (Pre-LN)
        gnn_ffn_out = self.ffn_gnn(self.norm_gnn_ffn(gnn_enhanced))
        gnn_enhanced = gnn_enhanced + gnn_ffn_out  # [B, num_nodes, d_model]
        
        # ─────────────────────────────────────────────────────────
        # Cross-Attention 2: Text attend to Graph
        # ─────────────────────────────────────────────────────────
        # Query: EACH token in text [B, seq_len, d_model]
        # Key/Value: EACH node in graph [B, num_nodes, d_model]
        # Result: Text enriched with graph structure info
        
        bert_q = self.bert_q_proj(bert_embeds)  # [B, seq_len, d_model]
        gnn_k = self.gnn_k_proj(gnn_embeds)     # [B, num_nodes, d_model]
        gnn_v = self.gnn_v_proj(gnn_embeds)     # [B, num_nodes, d_model]
        
        # Sub-layer 1: Cross-Attention (Pre-LN)
        bert_enhanced_attn, _ = self.bert_enhancer(
            query=self.norm_bert(bert_q),
            key=self.norm_gnn(gnn_k),
            value=self.norm_gnn(gnn_v),
            key_padding_mask=~gnn_mask,  # Mask out padding nodes (True = ignore)
            need_weights=False  # Don't compute attention weights to save memory
        )
        bert_enhanced = bert_q + self.dropout_bert(bert_enhanced_attn)  # [B, seq_len, d_model]
        
        # Sub-layer 2: Feed-Forward Network (Pre-LN)
        bert_ffn_out = self.ffn_bert(self.norm_bert_ffn(bert_enhanced))
        bert_enhanced = bert_enhanced + bert_ffn_out  # [B, seq_len, d_model]
        
        # ============================================================
        # Phase 3: Pooling & Fusion
        # ============================================================
        
        # Pool BERT: Mean pooling over sequence (ignore padding)
        # bert_enhanced: [B, seq_len, d_model]
        # attention_mask: [B, seq_len]
        bert_mask_expanded = attention_mask.unsqueeze(-1).float()  # [B, seq_len, 1]
        bert_sum = (bert_enhanced * bert_mask_expanded).sum(dim=1)  # [B, d_model]
        bert_count = bert_mask_expanded.sum(dim=1).clamp(min=1e-9)  # [B, 1]
        bert_final = bert_sum / bert_count  # [B, d_model]
        
        # Pool GNN: Mean pooling over nodes (ignore padding)
        # gnn_enhanced: [B, num_nodes, d_model]
        # gnn_mask: [B, num_nodes]
        gnn_mask_expanded = gnn_mask.unsqueeze(-1).float()  # [B, num_nodes, 1]
        gnn_sum = (gnn_enhanced * gnn_mask_expanded).sum(dim=1)  # [B, d_model]
        gnn_count = gnn_mask_expanded.sum(dim=1).clamp(min=1e-9)  # [B, 1]
        gnn_final = gnn_sum / gnn_count  # [B, d_model]
        
        # Concatenate pooled features
        fused_feat = torch.cat([gnn_final, bert_final], dim=1)  # [B, d_model * 2]
        
        # Final classification
        logit = self.fusion_classifier(fused_feat)  # [B, 1]
        pred = torch.sigmoid(logit)
        
        # Clamp to avoid numerical issues
        pred = pred.clamp(1e-7, 1 - 1e-7)
        
        # Note: Attention weights are not computed (need_weights=False) to save memory
        # If you need attention weights for visualization, set need_weights=True above
        
        return pred
    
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