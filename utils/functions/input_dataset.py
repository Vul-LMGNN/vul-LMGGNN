from pyexpat import model
from torch.utils.data import Dataset as TorchDataset
from torch_geometric.loader import DataLoader
import torch
from transformers import AutoTokenizer

class InputDataset(TorchDataset):
    def __init__(self, dataset, max_length: int = 128, model_config=None):
        self.dataset = dataset
        
        if model_config:
            self.tokenizer = AutoTokenizer.from_pretrained(model_config['model_name'])
            
            # Embedding Funcs
            funcs = self.dataset["func"].tolist()
            encoded = self.tokenizer(
                funcs,
                max_length=max_length,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            )
            self.func_input_ids = encoded.input_ids
            self.func_attention_mask = encoded.attention_mask
        
            print("Initializing InputDataset with tokenizer:", model_config['model_name'], "and max_length:", max_length)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset.iloc[index]
        data = row.input
        data.func = row.func
        
        if hasattr(self, 'tokenizer'):
            data.input_ids = self.func_input_ids[index].unsqueeze(0)
            data.attention_mask = self.func_attention_mask[index].unsqueeze(0)
        
        return data

    def get_loader(self, batch_size, shuffle=True):
        return DataLoader(dataset=self, batch_size=batch_size, shuffle=shuffle, drop_last=False)
