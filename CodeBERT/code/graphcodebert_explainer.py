# coding=utf-8
"""
GraphCodeBERT Explainer for XAI using LIT-NLP
Adapted from codebert_explainer.py for GraphCodeBERT model
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from transformers import AutoTokenizer, AutoModel
from lit_nlp.api import model as lit_model
from lit_nlp.api import types as lit_types
from lit_nlp.lib import utils
import transformers

# Add project root to path to import models
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)

from models.GraphCodeBERT import GraphCodeBertClassifier


class GraphCodeBertModelWithXAI(GraphCodeBertClassifier):
    """Extend GraphCodeBertClassifier to return hidden_states and attentions for XAI"""
    
    def forward(self, input_ids, attention_mask):
        # Get outputs with hidden states and attentions
        outputs = self.backbone(
            input_ids=input_ids.to(self.device), 
            attention_mask=attention_mask.to(self.device),
            output_hidden_states=True,
            output_attentions=True
        )
        last_hidden = outputs.last_hidden_state
        cls_repr = last_hidden[:, 0]
        x = self.dropout(cls_repr)
        logits = self.fc(x)
        
        # Return logits along with hidden_states and attentions for XAI
        return logits, outputs.hidden_states, outputs.attentions


class GraphCodeBertExplainerModel(lit_model.Model):
    """LIT-NLP compatible wrapper for GraphCodeBERT XAI"""
    
    LABELS = [0, 1]  # non-vulnerable, vulnerable
    compute_grads: bool = True
    
    def __init__(self, model_name='microsoft/graphcodebert-base'):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = GraphCodeBertModelWithXAI(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def load_model(self, checkpoint_path):
        """Load model checkpoint"""
        state_dict = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
    def predict_minibatch(self, inputs):
        """Predict and compute gradients for XAI"""
        
        # Encode input texts (use 400 max_length to match notebook format)
        encoded_input = self.tokenizer.batch_encode_plus(
            [ex["sentence"] for ex in inputs],
            return_tensors="pt",
            add_special_tokens=True,
            max_length=400,  # Match notebook: 398 content tokens + <s> + </s>
            padding="longest",
            truncation="longest_first"
        )
        
        # Move to device
        for key in encoded_input:
            encoded_input[key] = encoded_input[key].to(self.device)
        
        # Forward pass with gradient tracking
        with torch.set_grad_enabled(self.compute_grads):
            logits, hidden_states, attentions = self.model(
                encoded_input["input_ids"],
                encoded_input["attention_mask"]
            )
            
            # Compute gradients for XAI (inside grad context)
            input_emb_grad = None
            if self.compute_grads and hidden_states:
                # Enable gradients for input embeddings
                hidden_states[0].requires_grad_(True)
                hidden_states[0].retain_grad()
                
                # Compute scalar for gradient
                scalar_pred_for_gradients = torch.max(logits, dim=1, keepdim=False)[0]
                
                # Compute gradients
                input_emb_grad = torch.autograd.grad(
                    scalar_pred_for_gradients.sum(),  # Need scalar output
                    hidden_states[0],
                    retain_graph=True,
                    create_graph=False
                )[0]
        
        # Convert logits to probabilities
        probs = torch.softmax(logits, dim=-1)
        
        # Prepare outputs
        batched_outputs = {
            "probas": probs,
            "input_ids": encoded_input["input_ids"],
            "ntok": torch.sum(encoded_input["attention_mask"], dim=1),
        }
        
        # Add cls_emb only if hidden_states is available
        if hidden_states:
            batched_outputs["cls_emb"] = hidden_states[-1][:, 0]
        
        # Get labels (convert to int to avoid numpy.bool_ issue)
        arg_max = torch.argmax(probs, dim=-1).cpu().numpy()
        labels = [int(ex.get('label', arg_max[i])) for (i, ex) in enumerate(inputs)]
        batched_outputs['label'] = torch.tensor(labels, dtype=torch.long)
        
        # Add attention layers
        if attentions:
            for i, layer_attention in enumerate(attentions):
                batched_outputs[f"layer_{i}/attention"] = layer_attention
        
        # Add gradients if computed
        if input_emb_grad is not None:
            batched_outputs["input_emb_grad"] = input_emb_grad
        
        # Convert to numpy (only for tensors)
        detached_outputs = {}
        for k, v in batched_outputs.items():
            if isinstance(v, torch.Tensor):
                detached_outputs[k] = v.cpu().detach().numpy()
            else:
                detached_outputs[k] = v
        
        # Unbatch outputs
        for output in utils.unbatch_preds(detached_outputs):
            ntok = output.pop("ntok")
            output["tokens"] = self.tokenizer.convert_ids_to_tokens(
                output.pop("input_ids")[:ntok]
            )
            
            # Set token gradients
            if self.compute_grads and "input_emb_grad" in output:
                output["token_grad_sentence"] = output["input_emb_grad"][:ntok]
            
            # Process attention
            for key in list(output.keys()):
                if key.startswith("layer_") and "/attention" in key:
                    output[key] = output[key][:, :ntok, :ntok].transpose((0, 2, 1)).copy()
            
            yield output
    
    def input_spec(self) -> lit_types.Spec:
        return {
            "sentence": lit_types.TextSegment(),
            "label": lit_types.CategoryLabel(vocab=self.LABELS, required=False),
            "tokens": lit_types.Tokens(parent='sentence', required=False),
            "input_emb_grad": lit_types.TokenEmbeddings(align="tokens", required=False)
        }
    
    def output_spec(self) -> lit_types.Spec:
        ret = {
            "tokens": lit_types.Tokens(),
            "probas": lit_types.MulticlassPreds(parent="label", vocab=self.LABELS, null_idx=0),
            "cls_emb": lit_types.Embeddings()
        }
        
        # Gradients
        if self.compute_grads:
            ret['input_emb_grad'] = lit_types.TokenEmbeddings(align="tokens")
            ret['label'] = lit_types.CategoryLabel(vocab=self.LABELS, required=False)
            ret["token_grad_sentence"] = lit_types.TokenGradients(
                align="tokens",
                grad_for="input_emb_grad",
                grad_target_field_key="label",
            )
        
        # Attention heads
        num_layers = 12  # GraphCodeBERT has 12 layers
        for i in range(num_layers):
            ret[f"layer_{i}/attention"] = lit_types.AttentionHeads(
                align_in="tokens", align_out="tokens"
            )
        
        return ret


class Arg:
    """Configuration for XAI pipeline"""
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir = 'data/model'
        self.model_path = 'data/model/bert_da_fine-tuned.pt'
        self.test_data_file = None  # Optional, can be set if needed
        self.batch_size = 128


def main():
    """Test the explainer"""
    args = Arg()
    model = GraphCodeBertExplainerModel()
    model.load_model(args.model_path)
    print("GraphCodeBERT Explainer Model loaded successfully!")
    print(f"Device: {args.device}")


if __name__ == "__main__":
    main()
