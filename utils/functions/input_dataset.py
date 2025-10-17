from torch.utils.data import Dataset as TorchDataset
from torch_geometric.loader import DataLoader
import torch
from transformers import AutoModel, AutoTokenizer

class InputDataset(TorchDataset):
    def __init__(self, dataset, max_length: int = 128, model_config=None, device=None):
        self.dataset = dataset
        self.max_length = max_length
        self.node_embeddings_list = []

        # Load tokenizer and encoder
        self.tokenizer = AutoTokenizer.from_pretrained(model_config['model_name'])
        self.encoder = AutoModel.from_pretrained(model_config['model_name']).to(device)
        self.encoder.eval()
        
        # Detect encoder-decoder
        is_encoder_decoder = hasattr(self.encoder, 'encoder') and hasattr(self.encoder, 'decoder')
        
        print(f"[InputDataset] Creating frozen node embeddings using {model_config['model_name']}...")
        
        for func_idx in range(len(self.dataset)):
            row = self.dataset.iloc[func_idx]
            node_codes_list = row["node_code"]  # List chứa code của các nodes
            
            batch_size = 512
            func_node_embeds = []
            
            with torch.no_grad():
                for i in range(0, len(node_codes_list), batch_size):
                    batch_end = min(i + batch_size, len(node_codes_list))
                    batch_codes = node_codes_list[i:batch_end]
                    
                    encoded = self.tokenizer(
                        batch_codes,
                        max_length=self.max_length,
                        truncation=True,
                        padding='max_length',
                        return_tensors="pt"
                    )
                    
                    input_ids = encoded.input_ids.to(device)
                    attention_mask = encoded.attention_mask.to(device)
                    
                    if is_encoder_decoder:
                        outputs = self.encoder.encoder(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            return_dict=True
                        )
                        last_hidden = outputs.last_hidden_state
                        mask_expanded = attention_mask.unsqueeze(-1).float()
                        batch_embeds = (last_hidden * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
                    else:
                        outputs = self.encoder(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            return_dict=True
                        )
                        batch_embeds = outputs.last_hidden_state[:, 0]
                    
                    func_node_embeds.append(batch_embeds.cpu())
            
            # Concatenate embeddings cho function này
            node_embeds = torch.cat(func_node_embeds, dim=0)  # [num_nodes_in_func, hidden_dim]
            self.node_embeddings_list.append(node_embeds)
            
            if (func_idx + 1) % 100 == 0:
                print(f"[InputDataset] Processed {func_idx + 1}/{len(self.dataset)} functions")
        
        print(f"[InputDataset] Node embeddings created for {len(self.node_embeddings_list)} functions")
        
        # Clean up encoder
        del self.encoder
        torch.cuda.empty_cache()

        # Embedding Funcs
        funcs = self.dataset["func"].tolist()
        encoded = self.tokenizer(
            funcs,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt'
        )
        self.func_input_ids = encoded.input_ids
        self.func_attention_mask = encoded.attention_mask

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset.iloc[index]
        data = row.input
        data.func = row.func
        data.x = self.node_embeddings_list[index] 
        data.input_ids = self.func_input_ids[index].unsqueeze(0)
        data.attention_mask = self.func_attention_mask[index].unsqueeze(0)
        
        return data

    def get_loader(self, batch_size, shuffle=True):
        return DataLoader(dataset=self, batch_size=batch_size, shuffle=shuffle, drop_last=False)
