from argparse import ArgumentParser
import os
import json
import subprocess
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

import configs
from models.LMGNN import BertGGCN
from models.Devign1 import Devign1
from models.VULATLM import VULATLM
from models.VULSAT import VULSAT
from test import test
from utils.data.helper import check_split_exists, loads
from utils.data.input import train_val_test_split, load_split_datasets
from transformers import AutoTokenizer
from utils.figure.plot import plot_validation_loss
from utils.functions.input_dataset import InputDataset

PATHS = configs.Paths()
FILES = configs.Files()
DEVICE = FILES.get_device()


def train(model, device, train_loader, optimizer, epoch):
    train_loss = 0.0

    model.train()
    progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Training Epoch {epoch}")
    for batch_idx, batch in progress_bar:
        batch.to(device)

        y_pred = model(batch)
        optimizer.zero_grad()
        batch.y = batch.y.view(-1).float()  # Always 1D, works for batch_size=1
        loss = F.binary_cross_entropy_with_logits(y_pred.view(-1), batch.y)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        progress_bar.set_postfix({"loss": f"{train_loss:.6f}"})

    train_loss /= len(train_loader)
    print(f"Training Epoch {epoch} finished. Loss: {train_loss:.6f}")


def validate(model, device, test_loader, epoch):
    model.eval()
    test_loss = 0.0
    y_true = []
    y_pred = []

    progress_bar = tqdm(enumerate(test_loader), total=len(test_loader), desc=f"Validating Epoch {epoch}")
    for batch_idx, batch in progress_bar:
        batch.to(device)
        with torch.no_grad():
            y_logits = model(batch)                # batch.func is a list of strings, not a tensor

        batch.y = batch.y.view(-1).float()  # Always 1D, works for batch_size=1
        # BCE with logits
        y_logits_flat = y_logits.view(-1)  # Always 1D
        test_loss += F.binary_cross_entropy_with_logits(y_logits_flat, batch.y).item()
        y_probs = torch.sigmoid(y_logits_flat)
        pred = (y_probs > 0.5).long()
        y_true.extend(batch.y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
        progress_bar.set_postfix({"loss": f"{test_loss:.4f}"})
    test_loss /= len(test_loader)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print('Valid set: Average loss: {:.4f}, Accuracy: {:.2f}%, Precision: {:.2f}%, Recall: {:.2f}%, F1: {:.2f}%'.format(
        test_loss, accuracy * 100, precision * 100, recall * 100, f1 * 100))

    return test_loss, accuracy, precision, recall, f1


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


if __name__ == '__main__':
    parser: ArgumentParser = ArgumentParser()
    parser.add_argument('-m', '--modeLM', action='store_true', help='Specify the mode for LMTrain')
    parser.add_argument('-bf', '--bert_finetuned', action='store_true', help='True if the BERT model is finetuned')
    parser.add_argument('-p', '--path', default="data/model/devign1.pt", help='Specify the path for the model')
    parser.add_argument('-t', '--train', action='store_true', help='Specify the mode for Train')
    parser.add_argument('-ef', '--export_features', action='store_true', help='Export graph features (JSONLines) for Reveal')
    parser.add_argument('-fo', '--feature_out', type=str, default='workspace/GGNNinput_graph_ggnn.jsonlines', help='Output JSONLines file path')
    parser.add_argument('--use_vulatlm', action='store_true', help='Use VULATLM model (cross-attention)')
    parser.add_argument('--use_vulsat', action='store_true', help='Use VULSAT model (self-attention)')
    parser.add_argument('--model_type', type=str, default='none', 
                        choices=['graphcodebert', 'codebert', 'codet5p', 'codet5p-770m'],
                        help='Model type to use')
    args = parser.parse_args()

    context = configs.Process()
    split_dir = PATHS.split
    input_dataset = loads(PATHS.input)
    
    if args.model_type == 'none':
        print("Not using tokenizer")
        tokenizer = None
    else:
        model_type = configs.MODEL_CONFIGS.get(args.model_type)
        tokenizer_name = model_type.get('tokenizer_name')
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        print(f"Using tokenizer: {tokenizer_name}")

    if check_split_exists(split_dir):
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = load_split_datasets(split_dir, input_dataset, tokenizer=tokenizer)
    else:
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = train_val_test_split(input_dataset, shuffle=context.shuffle, save_path=split_dir, tokenizer=tokenizer)
    
    # Create DataLoaders
    train_loader, val_loader, test_loader, test_short_loader, test_long_loader = list(
        map(lambda x: x.get_loader(context.batch_size, shuffle=context.shuffle),
            [train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset]))

    Bertggnn = configs.BertGGNN()
    gated_graph_conv_args = Bertggnn.model["gated_graph_conv_args"]
    emb_size = Bertggnn.model["emb_size"]

    # Chọn GPU rảnh nhất
    gpu_id, gpus_info = get_free_gpu()
    print("Tình trạng tất cả GPU hiện tại:")
    for g in gpus_info:
        print(f"GPU {g['id']}: total={g['total']} MB, used={g['used']} MB, free={g['free']} MB")

    print("\nChọn GPU có nhiều VRAM trống nhất:", gpu_id)

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print("Torch device =", device)

    # Only export features and exit
    if args.export_features:
        os.makedirs(os.path.dirname(args.feature_out), exist_ok=True)
        
        if args.use_vulatlm:
            finetune_file = Bertggnn.finetune_file
            hugging_path = Bertggnn.hugging_path
            d_model = Bertggnn.model["d_model"]
            nhead = Bertggnn.model["nhead"]
            dropout = Bertggnn.model["dropout"]
            
            feature_model = VULATLM(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout,
                export_feature=True
            ).to(device)
        elif args.use_vulsat:
            finetune_file = Bertggnn.finetune_file
            hugging_path = Bertggnn.hugging_path
            d_model = Bertggnn.model["d_model"]
            nhead = Bertggnn.model["nhead"]
            dropout = Bertggnn.model["dropout"]
            
            feature_model = VULSAT(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout,
                export_feature=True
            ).to(device)
        elif args.modeLM:
            finetune_file = Bertggnn.finetune_file
            hugging_path = Bertggnn.hugging_path

            feature_model = BertGGCN(
                gated_graph_conv_args, emb_size, device, 
                hugging_path, finetune_file, args.bert_finetuned,
                export_feature=True
            ).to(device)
        else:
            feature_model = Devign1(gated_graph_conv_args, device, export_feature=True).to(device)

        # Load trained weights (strict=False to allow missing classifier if needed)
        state = torch.load(args.path, map_location=device)
        missing, unexpected = feature_model.load_state_dict(state, strict=False)
        if len(missing) > 0:
            print(f"[warn] missing keys when loading into feature model: {missing}")
        if len(unexpected) > 0:
            print(f"[warn] unexpected keys in state dict: {unexpected}")

        feature_model.eval()

        # Export in original dataset order to align with split indices
        full_dataset = InputDataset(input_dataset)
        full_loader = full_dataset.get_loader(context.batch_size, shuffle=False)

        with open(args.feature_out, 'w') as fout:
            progress = tqdm(enumerate(full_loader), total=len(full_loader), desc="Export all (orig order)")
            for _, batch in progress:
                batch.to(device)

                with torch.no_grad():
                    feats = feature_model(batch)  # [B, D]
                    
                feats_cpu = feats.detach().cpu().numpy()
                targets_cpu = batch.y.view(-1).long().detach().cpu().numpy()  # Always 1D
                func_list = batch.func

                for i in range(feats_cpu.shape[0]):
                    rec = {"graph_feature": feats_cpu[i].tolist(), "target": int(targets_cpu[i]), "func": func_list[i]}
                    fout.write(json.dumps(rec) + "\n")

        print(f"Wrote features to {args.feature_out}")
        raise SystemExit(0)

    if args.train:
        # Select model based on the modeLM and use_vulatlm arguments
        if args.use_vulatlm:
            finetune_file = Bertggnn.finetune_file
            hugging_path = Bertggnn.hugging_path
            d_model = Bertggnn.model["d_model"]
            nhead = Bertggnn.model["nhead"]
            dropout = Bertggnn.model["dropout"]
            
            model = VULATLM(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout
            ).to(device)
            
            model_test = VULATLM(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout
            ).to(device)

            bert_backbone_params = []
            from_scratch_params = [] 

            for name, param in model.named_parameters():
                if name.startswith('bert_model'):
                    bert_backbone_params.append(param)
                else:
                    from_scratch_params.append(param)

            optimizer = torch.optim.AdamW([
                {
                    'params': bert_backbone_params, 
                    'lr': 2e-5,          
                    'weight_decay': 1e-4
                },
                {
                    'params': from_scratch_params, 
                    'lr': 1e-4,          
                    'weight_decay': 1.3e-6
                }
            ])
        elif args.use_vulsat:
            finetune_file = Bertggnn.finetune_file
            hugging_path = Bertggnn.hugging_path
            d_model = Bertggnn.model["d_model"]
            nhead = Bertggnn.model["nhead"]
            dropout = Bertggnn.model["dropout"]
            
            model = VULSAT(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout
            ).to(device)
            
            model_test = VULSAT(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout
            ).to(device)

            bert_backbone_params = []
            from_scratch_params = [] 

            for name, param in model.named_parameters():
                if name.startswith('bert_model'):
                    bert_backbone_params.append(param)
                else:
                    from_scratch_params.append(param)

            optimizer = torch.optim.AdamW([
                {
                    'params': bert_backbone_params, 
                    'lr': 2e-5,          
                    'weight_decay': 1e-4
                },
                {
                    'params': from_scratch_params, 
                    'lr': 1e-4,          
                    'weight_decay': 1.3e-6
                }
            ])

        elif args.modeLM:
            finetune_file = Bertggnn.finetune_file
            hugging_path = Bertggnn.hugging_path
            
            model = BertGGCN(gated_graph_conv_args, emb_size, device, hugging_path, finetune_file, args.bert_finetuned).to(device)
            model_test = BertGGCN(gated_graph_conv_args, emb_size, device, hugging_path, finetune_file, args.bert_finetuned).to(device)

            bert_backbone_params = []
            from_scratch_params = [] 

            for name, param in model.named_parameters():
                if name.startswith('bert_model'):
                    bert_backbone_params.append(param)
                else:
                    from_scratch_params.append(param)

            optimizer = torch.optim.AdamW([
                {
                    'params': bert_backbone_params, 
                    'lr': 2e-5,          
                    'weight_decay': 1e-4
                },
                {
                    'params': from_scratch_params, 
                    'lr': 1e-4,          
                    'weight_decay': 1.3e-6
                }
            ])
        else:
            # Use Devign1 model (GNN only)
            model = Devign1(gated_graph_conv_args, device).to(device)
            model_test = Devign1(gated_graph_conv_args, device).to(device)        

            optimizer = torch.optim.AdamW(
                model.parameters(), 
                lr=Bertggnn.learning_rate, 
                weight_decay=Bertggnn.weight_decay
            )

        best_f1 = 0.0
        best_loss = float('inf')
        NUM_EPOCHS = context.epochs
        PATH = args.path
        losses = []
        early_stopping = 0
        patience = 10

        print(f"\nStarting training for {NUM_EPOCHS} epochs...")
        print(f"Model will be saved to: {PATH}\n")

        for epoch in range(1, NUM_EPOCHS + 1):
            train(model, device, train_loader, optimizer, epoch)
            loss, acc, precision, recall, f1 = validate(model, device, val_loader, epoch)
            losses.append(loss)
            
            if f1 > best_f1:
                best_f1 = f1
                early_stopping = 0
                torch.save(model.state_dict(), PATH)
                print(f"✓ New best F1: {best_f1:.4f} - Model saved!")
            else:
                early_stopping += 1
                print(f"Early stopping counter: {early_stopping}/{patience}")
                
            if early_stopping >= patience:
                print(f"\n⚠ Early stopping triggered at epoch {epoch}")
                break
            print()
            
        print(f"\nTraining finished! Best F1: {best_f1:.4f}")
        plot_validation_loss(losses, 'workspace/validation_loss.png')

        # Load best model and test
        state = torch.load(PATH, map_location=device)
        model_test.load_state_dict(state)
        
        print("Testing full")
        test(model_test, device, test_loader, 'workspace/')
        print("Testing short")
        test(model_test, device, test_short_loader, 'workspace/')
        print("Testing long")
        test(model_test, device, test_long_loader, 'workspace/')



