import os
import torch
import torch.nn as nn
from torch_geometric.nn.conv import GatedGraphConv
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_batch

from transformers import AutoModel

from utils.data.helper import convert_pt_to_hf


class VULSAT(nn.Module): 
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
        super(VULSAT, self).__init__()
        
        self.device = device
        self.d_model = d_model
        self.nhead = nhead
        self.export_feature = export_feature

        gnn_dim = gated_graph_conv_args["out_channels"]
        
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        
        if hugging_path and not os.path.exists(hugging_path) and finetune_file:
            print(f"[VULSAT] Converting checkpoint to HuggingFace format...")
            convert_pt_to_hf(finetune_file, hugging_path, model_config)
        
        if bert_finetuned and hugging_path:
            print(f"[VULSAT] Loading fine-tuned BERT from: {finetune_file}")
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
        else:
            hf_model_name = model_config['model_name']
            print(f"Using Bert from {hf_model_name}")
            self.bert_model = AutoModel.from_pretrained(hf_model_name).to(device)
        
        # Detect encoder-decoder models (e.g., T5, CodeT5)
        self.is_encoder_decoder = hasattr(self.bert_model, 'encoder') and hasattr(self.bert_model, 'decoder')
        if self.is_encoder_decoder:
            bert_dim = self.bert_model.config.d_model  # T5/CodeT5
        else:
            bert_dim = self.bert_model.config.hidden_size  # BERT-like
        print(f"[VULSAT] BERT initialized: {bert_dim} dims")
        print(f"[VULSAT] Self-Attention: d_model={d_model}, nhead={nhead}")
        print(f"[VULSAT] Dropout: {dropout}")
        
        self.gnn_proj = nn.Linear(gnn_dim, d_model).to(device)
        self.bert_proj = nn.Linear(bert_dim, d_model).to(device)
        
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        ).to(device)
        
        d_ff = 4 * d_model
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout) 
        ).to(device)
        
        # Normalize attention/ffn outputs
        self.norm_bert_input = nn.LayerNorm(d_model).to(device)
        self.norm_gnn_input = nn.LayerNorm(d_model).to(device)
        self.norm_attn_input = nn.LayerNorm(d_model).to(device) 
        self.norm_ffn_input = nn.LayerNorm(d_model).to(device)   
        self.dropout_attn = nn.Dropout(dropout).to(device)
        self.dropout_ffn = nn.Dropout(dropout).to(device)
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 256), 
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1)
        ).to(device)
        
        print(f"[VULSAT] Model initialized successfully!")
        print(f"[VULSAT] Total parameters: {self.count_parameters():,}")
        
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
        
        x_gnn = self.ggnn(x_in, edge_index)
            
        input_ids, attention_mask = data.input_ids, data.attention_mask
        if self.is_encoder_decoder:
            encoder_outputs = self.bert_model.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
            bert_embeds = encoder_outputs.last_hidden_state
        else:
            bert_outputs = self.bert_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
            bert_embeds = bert_outputs.last_hidden_state

        # 1. GNN Summary Token: Pool all GNN nodes into single vector
        gnn_summary_vec = global_mean_pool(x_gnn, data.batch)  # [B, gnn_dim]
        gnn_summary_proj = self.norm_gnn_input(self.gnn_proj(gnn_summary_vec)).unsqueeze(1)  # [B, 1, d_model]

        # 2. BERT Summary Token: Use [CLS] token (first token)
        bert_cls_vec = bert_embeds[:, 0]  # [B, bert_dim]
        bert_summary_proj = self.norm_bert_input(self.bert_proj(bert_cls_vec)).unsqueeze(1)  # [B, 1, d_model]

        # 3. Combine two summary tokens: [B, 2, d_model]
        combined_sequence = torch.cat([gnn_summary_proj, bert_summary_proj], dim=1)

        # Self-Attention Block on SHORT sequence (only 2 tokens!)
        norm_for_attn = self.norm_attn_input(combined_sequence)
        attn_output, _ = self.self_attn(
            query=norm_for_attn,
            key=norm_for_attn,
            value=norm_for_attn,
            need_weights=False
        )
        combined_sequence = combined_sequence + self.dropout_attn(attn_output)
        
        # FFN block
        ffn_input = self.norm_ffn_input(combined_sequence)
        ffn_output = self.ffn(ffn_input)
        final_sequence = combined_sequence + self.dropout_ffn(ffn_output)

        # Final pooling: mean over 2 enriched tokens
        final_vector = final_sequence.mean(dim=1)  # [B, d_model]
        
        if self.export_feature:
            return final_vector
        
        logit = self.classifier(final_vector)
        return logit

    def save(self, path):
        """Save model checkpoint"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[VULSAT] Saving model to: {path}")
        torch.save({
            'model_state_dict': self.state_dict(),
            'd_model': self.d_model,
            'nhead': self.nhead,
        }, path)
        print("[VULSAT] Model saved successfully!")
    
    def load(self, path):
        """Load model checkpoint"""
        print(f"[VULSAT] Loading model from: {path}")
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint['model_state_dict'])
        print("[VULSAT] Model loaded successfully!")

