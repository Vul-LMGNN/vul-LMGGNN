import os
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.data as Data
from transformers import AutoTokenizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
from argparse import ArgumentParser
from models.BERT import BertClassifier
from models.CodeT5p import CodeT5pClassifier
from utils.figure.plot import plot_confusion_matrix, plot_roc_curve
import configs
from utils.data.helper import loads, check_split_exists
from utils.data.input import train_val_test_split, load_split_datasets

torch.manual_seed(2020)

# Model configurations
MODEL_CONFIGS = {
    'graphcodebert': {
        'model_name': 'microsoft/graphcodebert-base',
        'tokenizer_name': 'microsoft/graphcodebert-base',
        'classifier_class': BertClassifier,
        'finetune_suffix': 'graphcodebert'
    },
    'codebert': {
        'model_name': 'microsoft/codebert-base',
        'tokenizer_name': 'microsoft/codebert-base',
        'classifier_class': BertClassifier,
        'finetune_suffix': 'codebert'
    },
    'codet5p': {
        'model_name': 'Salesforce/codet5p-220m',
        'tokenizer_name': 'Salesforce/codet5p-220m',
        'classifier_class': CodeT5pClassifier,
        'finetune_suffix': 'codet5p'
    },
    'codet5p-770m': {
        'model_name': 'Salesforce/codet5p-770m',
        'tokenizer_name': 'Salesforce/codet5p-770m',
        'classifier_class': CodeT5pClassifier,
        'finetune_suffix': 'codet5p_770m'
    }
}

def encode_input(text, tokenizer, max_length: int = 128):
    input = tokenizer(text, max_length=max_length, truncation=True, padding='max_length', return_tensors='pt')
    return input.input_ids, input.attention_mask

class CustomDataset(Data.Dataset):
    def __init__(self, input_ids, attention_mask, label, nums):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.label = label
        self.num = nums

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, index):
        return self.input_ids[index], self.attention_mask[index], self.label[index], self.num[index]

def train(model, device, train_loader, optimizer, epoch):
    model.train()
    running_loss = 0.0
    progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Training Epoch {epoch}")
    for batch_idx, batch in progress_bar:
        x1, x2, y, num = batch
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        y_pred = model(x1, x2)
        model.zero_grad()
        loss = F.cross_entropy(y_pred, y.squeeze())
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        progress_bar.set_postfix({"loss": f"{running_loss:.6f}"})

def val(model, device, test_loader, figure_save_path: str = 'workspace/figure'):
    model.eval()
    test_loss = 0.0
    y_true = []
    y_pred = []

    progress_bar = tqdm(enumerate(test_loader), total=len(test_loader), desc="Validating")
    for batch_idx, batch in progress_bar:
        x1, x2, y, num = batch
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        with torch.no_grad():
            y_ = model(x1, x2)
        test_loss += F.cross_entropy(y_, y.squeeze()).item()
        pred = y_.max(-1, keepdim=True)[1]
        y_true.extend(y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
        progress_bar.set_postfix({"loss": f"{test_loss:.4f}"})

    test_loss /= len(test_loader)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    plot_confusion_matrix(
        y_true, y_pred,
        save_path=os.path.join(figure_save_path, 'confusion_matrix_finetune_val.png'),
        title='Confusion Matrix - Fine-tune Model (Validation)'
    )

    print('Valid set: Average loss: {:.4f}, Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%'.format(
        test_loss, accuracy * 100, precision * 100, recall * 100, f1 * 100))

    return accuracy, precision, recall, f1

def test(model, device, test_loader, figure_save_path: str = 'workspace/figure'):
    model.eval()
    test_loss = 0.0
    y_true = []
    y_pred = []
    y_probs = []
    num_list = []

    progress_bar = tqdm(enumerate(test_loader), total=len(test_loader), desc="Testing")
    for batch_idx, batch in progress_bar:
        x1, x2, y, num = batch
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        with torch.no_grad():
            y_ = model(x1, x2)
        test_loss += F.cross_entropy(y_, y.squeeze()).item()
        pred = y_.max(-1, keepdim=True)[1]
        y_true.extend(y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
        y_probs.extend(torch.softmax(y_, dim=1).cpu().numpy()[:, 1])
        num_list.extend(num.cpu().numpy())
        progress_bar.set_postfix({"loss": f"{test_loss:.4f}"})

    test_loss /= len(test_loader)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    plot_confusion_matrix(
        y_true, y_pred,
        save_path=os.path.join(figure_save_path, 'confusion_matrix_finetune_test.png'),
        title='Confusion Matrix - Fine-tune Model (Test)'
    )
    plot_roc_curve(
        y_true, y_probs,
        save_path=os.path.join(figure_save_path, 'roc_curve_finetune_test.png'),
        title='ROC Curve - Fine-tune Model (Test)'
    )
    results_array = np.column_stack((y_true, y_pred, y_probs, num_list))
    header_text = "True label, Predicted label, Predicted Probability"
    np.savetxt(os.path.join(figure_save_path, 'results_finetune_test.txt'), results_array, fmt='%1.6f', delimiter='\t', header=header_text)

    print('Test set: Average loss: {:.4f}, Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%'.format(
        test_loss, accuracy * 100, precision * 100, recall * 100, f1 * 100))

    return accuracy, precision, recall, f1
    

def get_all_gpus_info():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free",
         "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, text=True
    )
    gpus = []
    for line in result.stdout.strip().split("\n"):
        parts = line.split(",")
        # Bỏ khoảng trắng dư thừa và convert
        idx, total, used, free = [int(p.strip()) for p in parts]
        gpus.append({"id": idx, "total": total, "used": used, "free": free})
    return gpus

def get_free_gpu():
    gpus = get_all_gpus_info()
    best_gpu = max(gpus, key=lambda x: x["free"])
    return best_gpu["id"], gpus

if  __name__ == '__main__':
    parser = ArgumentParser(description='Fine-tune Language Models for Vulnerability Detection')
    parser.add_argument('--model_type', type=str, default='graphcodebert', 
                        choices=['graphcodebert', 'codebert', 'codet5p', 'codet5p-770m'],
                        help='Model type to fine-tune')
    args = parser.parse_args()
    
    PATHS = configs.Paths()
    Bertggnn = configs.BertGGNN()
    context = configs.Process()
    
    # Get model config
    model_config = MODEL_CONFIGS[args.model_type]
    print(f"\n{'='*60}")
    print(f"Fine-tuning Model: {args.model_type.upper()}")
    print(f"Model Name: {model_config['model_name']}")
    print(f"{'='*60}\n")
    
    # Chọn GPU rảnh nhất
    gpu_id, gpus_info = get_free_gpu()
    print("Tình trạng tất cả GPU hiện tại:")
    for g in gpus_info:
        print(f"GPU {g['id']}: total={g['total']} MB, used={g['used']} MB, free={g['free']} MB")
    print("\nChọn GPU có nhiều VRAM trống nhất:", gpu_id)
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print("Torch device =", device)

    input_df = loads(PATHS.input)
    print(f"Total samples: {len(input_df)}")

    split_dir = PATHS.split
    if check_split_exists(split_dir):
        train_dataset, val_dataset, test_dataset, _, _ = load_split_datasets(split_dir, input_df)
    else:
        train_dataset, val_dataset, test_dataset, _, _ = train_val_test_split(input_df, shuffle=context.shuffle, save_path=split_dir)

    train_df = train_dataset.dataset
    val_df = val_dataset.dataset
    test_df = test_dataset.dataset

    train_data = train_df["func"].tolist()
    val_data = val_df["func"].tolist()
    test_data = test_df["func"].tolist()

    train_labels = torch.tensor(train_df["target"].values).to(torch.int64)
    val_labels = torch.tensor(val_df["target"].values).to(torch.int64)
    test_labels = torch.tensor(test_df["target"].values).to(torch.int64)

    train_nums = train_df.index.tolist()
    val_nums = val_df.index.tolist()
    test_nums = test_df.index.tolist()

    batch_size = context.batch_size
    tokenizer = AutoTokenizer.from_pretrained(model_config['tokenizer_name'])
    print(f"Tokenizer loaded: {model_config['tokenizer_name']}")

    print("Encoding input data...")
    train_input_ids, train_attention_mask = encode_input(train_data, tokenizer)
    val_input_ids, val_attention_mask = encode_input(val_data, tokenizer)
    test_input_ids, test_attention_mask = encode_input(test_data, tokenizer)

    train_ds = CustomDataset(train_input_ids, train_attention_mask, train_labels, train_nums)
    val_ds = CustomDataset(val_input_ids, val_attention_mask, val_labels, val_nums)
    test_ds = CustomDataset(test_input_ids, test_attention_mask, test_labels, test_nums)

    train_loader = Data.DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = Data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = Data.DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Create model based on selected type
    ModelClass = model_config['classifier_class']
    model = ModelClass(model_name=model_config['model_name'], device=device).to(device)
    model_test = ModelClass(model_name=model_config['model_name'], device=device).to(device)
    
    if hasattr(model.backbone, 'gradient_checkpointing_enable'):
        model.backbone.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)

    NUM_EPOCHS = context.epochs
    # Create model-specific checkpoint filename
    finetune_file = os.path.join(
        os.path.dirname(Bertggnn.finetune_file),
        f"{model_config['finetune_suffix']}_finetune.pt"
    )
    best_f1 = -1.0
    best_epoch = -1

    print(f"Starting training for {NUM_EPOCHS} epochs with batch_size={batch_size}...")
    print(f"Model checkpoint will be saved to: {finetune_file}")
    for epoch in range(1, NUM_EPOCHS + 1):
        train(model, device, train_loader, optimizer, epoch)
        acc, precision, recall, f1 = val(model, device, val_loader)
        if f1 > best_f1:
            best_f1 = f1
            best_epoch = epoch
            torch.save(model.state_dict(), finetune_file)
        print("acc is: {:.4f}\n".format(acc))

    print(f"Training completed. Testing best model from epoch {best_epoch} (F1={best_f1:.4f})...")
    model_test.load_state_dict(torch.load(finetune_file, map_location=device))
    test(model_test, device, test_loader)
