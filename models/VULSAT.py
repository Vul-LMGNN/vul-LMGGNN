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


class VULSAT(nn.Module): 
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
        super(VULSAT, self).__init__()
        
        self.device = device
        self.d_model = d_model
        self.nhead = nhead

        gnn_dim = gated_graph_conv_args["out_channels"]
        
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        
        if hugging_path and not os.path.exists(hugging_path) and finetune_file:
            print(f"[VULSAT] Converting checkpoint to HuggingFace format...")
            convert_pt_to_hf(finetune_file, hugging_path)
        
        if bert_finetuned and hugging_path:
            print(f"[VULSAT] Loading fine-tuned BERT from: {finetune_file}")
            self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)
            self.tokenizer = AutoTokenizer.from_pretrained(hugging_path)
        else:
            print("[VULSAT] Loading BERT from: microsoft/codebert-base")
            self.bert_model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)
            self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
        
        bert_dim = self.bert_model.config.hidden_size
        print(f"[VULSAT] BERT initialized: {bert_dim} dims")
        print(f"[VULSAT] Self-Attention: d_model={d_model}, nhead={nhead}")
        
        self.gnn_proj = nn.Linear(gnn_dim, d_model).to(device)
        self.bert_proj = nn.Linear(bert_dim, d_model).to(device)
        
        # Normalize
        self.norm_gnn_proj = nn.LayerNorm(d_model).to(device)
        self.norm_bert_proj = nn.LayerNorm(d_model).to(device)
        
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
            nn.Dropout(dropout)  # Thêm lại dropout cuối FFN
        ).to(device)
        
        # Normalize attention/ffn outputs
        self.norm_attn_input = nn.LayerNorm(d_model).to(device)  # Normalize before attention
        self.norm_attn_output = nn.LayerNorm(d_model).to(device)  # Normalize attn_output
        self.norm_ffn_input = nn.LayerNorm(d_model).to(device)    # Normalize before FFN
        self.norm_ffn_output = nn.LayerNorm(d_model).to(device)   # Normalize ffn_output
        self.dropout_attn = nn.Dropout(dropout).to(device)
        self.dropout_ffn = nn.Dropout(dropout).to(device)
        
        self.fusion_classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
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
        gnn_embeds, gnn_mask = to_dense_batch(x_gnn, data.batch)
        
        input_ids, attention_mask = encode_input(data.func, self.tokenizer, self.device)
        bert_outputs = self.bert_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )
        bert_embeds = bert_outputs.last_hidden_state

        print("Mean of gnn_embeds:", gnn_embeds.mean(), "Std of gnn_embeds:", gnn_embeds.std())
        print("Mean of bert_embeds:", bert_embeds.mean(), "Std of bert_embeds:", bert_embeds.std())

        # Normalize after projection
        gnn_projected = self.norm_gnn_proj(self.gnn_proj(gnn_embeds))
        bert_projected = self.norm_bert_proj(self.bert_proj(bert_embeds))
        
        combined_sequence = torch.cat([gnn_projected, bert_projected], dim=1)
        combined_mask = torch.cat([gnn_mask, attention_mask.bool()], dim=1)

        print("Mean of gnn_projected:", gnn_projected.mean(), "Std of gnn_projected:", gnn_projected.std())
        print("Mean of bert_projected:", bert_projected.mean(), "Std of bert_projected:", bert_projected.std())
        print("Mean of combined_sequence:", combined_sequence.mean(), "Std of combined_sequence:", combined_sequence.std())

        # Self-Attention Block (input already normalized from projection)
        norm_for_attn = self.norm_attn_input(combined_sequence)
        attn_output, _ = self.self_attn(
            query=norm_for_attn,
            key=norm_for_attn,
            value=norm_for_attn,
            key_padding_mask=~combined_mask,
            need_weights=False
        )
        # Normalize attention output + Dropout + Residual
        print("Mean of attn_output:", attn_output.mean(), "Std of attn_output:", attn_output.std())
        print("Mean of combined_sequence:", combined_sequence.mean(), "Std of combined_sequence:", combined_sequence.std())
        combined_sequence = combined_sequence + self.dropout_attn(attn_output)
        
        # Pre-LN FFN Block
        # 1. Normalize BEFORE ffn
        ffn_input = self.norm_ffn_input(combined_sequence)
        ffn_output = self.ffn(ffn_input)
        # 2. Normalize FFN output + Dropout + Residual
        final_sequence = combined_sequence + self.dropout_ffn(self.norm_ffn_output(ffn_output))

        mask_expanded = combined_mask.unsqueeze(-1).float()
        sequence_sum = (final_sequence * mask_expanded).sum(dim=1)
        mask_count = mask_expanded.sum(dim=1).clamp(min=1e-9)
        final_vector = sequence_sum / mask_count
        
        logit = self.fusion_classifier(final_vector)
        pred = torch.sigmoid(logit)

        return pred.clamp(1e-7, 1 - 1e-7)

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

