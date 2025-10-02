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
    
    def forward(self, data, return_attention_weights=False):
        """
        Forward pass with cross-attention fusion
        
        Args:
            data: PyTorch Geometric data batch containing:
                - x: Node features [num_nodes, emb_size]
                - ast_edge_index, cfg_edge_index, cdg_edge_index, ddg_edge_index: Graph edges
                - input_ids: BERT input token ids [batch_size, seq_len]
                - attention_mask: BERT attention mask [batch_size, seq_len]
                - batch: Batch assignment for nodes [num_nodes]
            
            return_attention_weights (bool): If True, also return attention weights
        
        Returns:
            pred: Binary predictions [batch_size, 1] in range (0, 1)
            attention_weights (optional): Dict with 'gnn_to_bert' and 'bert_to_gnn' weights
        
        Forward Pass Flow:
            1. Extract GNN features from graph
            2. Extract BERT features from text
            3. Cross-attention: GNN ↔ BERT
            4. Fuse enhanced features
            5. Classification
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
        
        x_gnn_input = self.in_proj_gnn(x_in)
        x_gnn = self.ggnn(x_gnn_input, edge_index)
        gnn_feat = global_mean_pool(x_gnn, data.batch)  # [B, gnn_dim]
        
        # BERT Branch: Extract semantic features
        input_ids = data.input_ids.to(self.device)
        attention_mask = data.attention_mask.to(self.device)
        
        bert_outputs = self.bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        bert_feat = bert_outputs.last_hidden_state[:, 0, :]  # CLS token [B, bert_dim]
        
        # ============================================================
        # Phase 2: Cross-Attention
        # ============================================================
        
        # Prepare for attention (add sequence dimension)
        gnn_feat_seq = gnn_feat.unsqueeze(1)    # [B, 1, gnn_dim]
        bert_feat_seq = bert_feat.unsqueeze(1)  # [B, 1, bert_dim]
        
        # Cross-Attention 1: GNN attend to BERT
        # GNN asks: "What semantic information does BERT have that's relevant to me?"
        gnn_q = self.gnn_q_proj(gnn_feat_seq)     # Query from GNN
        bert_k = self.bert_k_proj(bert_feat_seq)  # Key from BERT
        bert_v = self.bert_v_proj(bert_feat_seq)  # Value from BERT
        
        gnn_enhanced_attn, gnn_attn_weights = self.gnn_enhancer(
            query=gnn_q,
            key=bert_k,
            value=bert_v
        )
        
        # Residual connection + Layer Norm + Dropout
        gnn_enhanced = self.norm_gnn(gnn_q + self.dropout_gnn(gnn_enhanced_attn))
        
        # Cross-Attention 2: BERT attend to GNN
        # BERT asks: "What structural information does GNN have that's relevant to me?"
        bert_q = self.bert_q_proj(bert_feat_seq)  # Query from BERT
        gnn_k = self.gnn_k_proj(gnn_feat_seq)     # Key from GNN
        gnn_v = self.gnn_v_proj(gnn_feat_seq)     # Value from GNN
        
        bert_enhanced_attn, bert_attn_weights = self.bert_enhancer(
            query=bert_q,
            key=gnn_k,
            value=gnn_v
        )
        
        # Residual connection + Layer Norm + Dropout
        bert_enhanced = self.norm_bert(bert_q + self.dropout_bert(bert_enhanced_attn))
        
        # ============================================================
        # Phase 3: Fusion & Classification
        # ============================================================
        
        # Remove sequence dimension
        gnn_final = gnn_enhanced.squeeze(1)   # [B, d_model]
        bert_final = bert_enhanced.squeeze(1)  # [B, d_model]
        
        # Concatenate enhanced features (no information loss)
        fused_feat = torch.cat([gnn_final, bert_final], dim=1)  # [B, d_model * 2]
        
        # Final classification
        logit = self.fusion_classifier(fused_feat)  # [B, 1]
        pred = torch.sigmoid(logit)
        
        # Clamp to avoid numerical issues
        pred = pred.clamp(1e-7, 1 - 1e-7)
        
        if return_attention_weights:
            return pred, {
                'gnn_to_bert': gnn_attn_weights,
                'bert_to_gnn': bert_attn_weights
            }
        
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