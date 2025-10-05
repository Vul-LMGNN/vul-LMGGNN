import torch
import torch.nn as nn
from transformers import AutoModel

class CodeT5pClassifier(nn.Module):
    def __init__(self, model_name: str = 'Salesforce/codet5p-220m', num_classes: int = 2, device=None):
        super(CodeT5pClassifier, self).__init__()
        self.device = device
        self.backbone = AutoModel.from_pretrained(model_name).to(self.device)
        
        # CodeT5+ uses encoder-decoder, we only need encoder
        if hasattr(self.backbone, 'encoder'):
            hidden_size = self.backbone.encoder.config.d_model
        else:
            hidden_size = self.backbone.config.d_model
            
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(hidden_size, num_classes).to(self.device)

    def forward(self, input_ids, attention_mask):
        # CodeT5+ encoder-only forward pass
        if hasattr(self.backbone, 'encoder'):
            encoder_outputs = self.backbone.encoder(
                input_ids=input_ids.to(self.device),
                attention_mask=attention_mask.to(self.device),
                return_dict=True
            )
            last_hidden = encoder_outputs.last_hidden_state  # [B, L, H]
        else:
            outputs = self.backbone(
                input_ids=input_ids.to(self.device),
                attention_mask=attention_mask.to(self.device),
                return_dict=True
            )
            last_hidden = outputs.last_hidden_state
            
        # Mean pooling over sequence (CodeT5 doesn't have CLS token like BERT)
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float().to(self.device)
        sum_hidden = torch.sum(last_hidden * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        mean_pooled = sum_hidden / sum_mask
        
        x = self.dropout(mean_pooled)
        logits = self.fc(x)
        return logits

    def save(self, path):
        torch.save(self.state_dict(), path)

    def load(self, path):
        self.load_state_dict(torch.load(path))

