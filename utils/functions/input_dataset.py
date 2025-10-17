from torch.utils.data import Dataset as TorchDataset
from torch_geometric.loader import DataLoader

class InputDataset(TorchDataset):
    def __init__(self, dataset, tokenizer=None, max_length: int = 128):
        self.dataset = dataset
        
        # Embedding funcs
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.input_ids = None
        self.attention_mask = None

        if self.tokenizer is not None:
            print(f"Encoding with tokenizer: {self.tokenizer.name_or_path} (max_length={self.max_length})")
            funcs = self.dataset["func"].tolist()
            encoded = self.tokenizer(
                funcs,
                max_length=self.max_length,
                truncation=True,
                padding='max_length',
                return_tensors='pt'
            )
            self.input_ids = encoded.input_ids
            self.attention_mask = encoded.attention_mask

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset.iloc[index]
        data = row.input
        data.func = row.func
        if self.input_ids is not None:
            data.input_ids = self.input_ids[index].unsqueeze(0)
            data.attention_mask = self.attention_mask[index].unsqueeze(0)
        return data

    def get_loader(self, batch_size, shuffle=True):
        return DataLoader(dataset=self, batch_size=batch_size, shuffle=shuffle, drop_last=False)
