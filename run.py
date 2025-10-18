import os
from argparse import ArgumentParser

import torch
from transformers import AutoTokenizer

import configs
from models.Devign1 import Devign1
from models.LMGNN import BertGGCN
from models.VULATLM import VULATLM
from models.VULSAT import VULSAT
from utils.data.helper import check_split_exists, loads
from utils.data.input import load_split_datasets, train_val_test_split
from utils.figure.plot import plot_validation_loss
from utils.helper import get_best_gpu
from utils.process.export_feature import export_feature
from utils.process.trainer import train, validate


PATHS = configs.Paths()
FILES = configs.Files()
DEVICE = FILES.get_device()

if __name__ == '__main__':
    parser: ArgumentParser = ArgumentParser()
    parser.add_argument('-t', '--train', action='store_true', help='Specify the mode for Train')
    parser.add_argument('-p', '--path', default="data/model/devign1.pt", help='Specify the path for the model')
    parser.add_argument('-in', '--input_name', type=str, default='input', help='Input folder name')
    parser.add_argument('-lf', '--len_file', type=int, default=None, help='Use only a subset of data files for quick testing')
    parser.add_argument('-bf', '--bert_finetuned', action='store_true', help='True if the BERT model is finetuned')
    # Export features
    parser.add_argument('-ef', '--export_features', action='store_true', help='Export graph features (JSONLines) for Reveal')
    parser.add_argument('-fo', '--feature_out', type=str, default='workspace/GGNNinput_graph_ggnn.jsonlines', help='Output JSONLines file path')
    # Model selection
    parser.add_argument('--model_train', type=str, default='devign1', 
                        choices=['devign1', 'bertggcn', 'vulatlm', 'vulsat'], 
                        help='Model to train')
    parser.add_argument('--model_type', type=str, default='none', 
                        choices=['graphcodebert', 'codebert', 'codet5p', 'codet5p-770m'],
                        help='Model type to use')
    
    args = parser.parse_args()

    context = configs.Process()
    Bertggnn = configs.BertGGNN()
    split_dir = PATHS.split
    model_config = None

    gated_graph_conv_args = Bertggnn.model["gated_graph_conv_args"]
    emb_size = Bertggnn.model["emb_size"]
    d_model = Bertggnn.model["d_model"]
    nhead = Bertggnn.model["nhead"]
    dropout = Bertggnn.model["dropout"]
    input_path = os.path.join(PATHS.input, args.input_name)

    gpu_id = get_best_gpu()
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print("Torch device =", device)

    # Get tokenizer and finetune file for trainner
    if args.model_type == 'none':
        print("Not using tokenizer")
        tokenizer = None
    else:
        model_config = configs.MODEL_CONFIGS[args.model_type]
        finetune_file = os.path.join(
            os.path.dirname(Bertggnn.finetune_file),
            f"{model_config['finetune_suffix']}_finetune.pt"
        )
        hugging_path = Bertggnn.hugging_path

    print("Load input pkl file")
    input_dataset = loads(PATHS.input, args.len_file)
    if check_split_exists(split_dir):
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = load_split_datasets(split_dir, input_dataset, max_length=128, model_config=model_config, device=device)
    else:
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = train_val_test_split(input_dataset, shuffle=context.shuffle, save_path=split_dir, max_length=128, model_config=model_config, device=device)
    
    # Create DataLoaders
    train_loader, val_loader, test_loader, test_short_loader, test_long_loader = list(
        map(lambda x: x.get_loader(context.batch_size, shuffle=context.shuffle),
            [train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset]))

    # Export features for Reveal
    if args.export_features:
        # Select model 
        if args.model_train == 'vulatlm':
            feature_model = VULATLM(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout,
                export_feature=True,
                model_config=model_config
            ).to(device)
        elif args.model_train == 'vulsat':
            feature_model = VULSAT(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout,
                export_feature=True,
                model_config=model_config
            ).to(device)
        elif args.model_train == 'bertggcn':
            feature_model = BertGGCN(
                gated_graph_conv_args, emb_size, device, 
                hugging_path, finetune_file, args.bert_finetuned,
                export_feature=True,
                model_config=model_config
            ).to(device)
        else:
            feature_model = Devign1(gated_graph_conv_args, device, export_feature=True).to(device)

        export_feature(args, feature_model, device, input_dataset, tokenizer, context)
        raise SystemExit(0)

    if args.train:
        # Select model 
        if args.model_train == 'vulatlm':
            model = VULATLM(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout,
                model_config=model_config
            ).to(device)
            
            model_test = VULATLM(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout,
                model_config=model_config
            ).to(device)
        elif args.model_train == 'vulsat':
            model = VULSAT(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout,
                model_config=model_config
            ).to(device)
            
            model_test = VULSAT(
                gated_graph_conv_args=gated_graph_conv_args,
                device=device,
                d_model=d_model,
                nhead=nhead,
                hugging_path=hugging_path,
                finetune_file=finetune_file,
                bert_finetuned=args.bert_finetuned,
                dropout=dropout,
                model_config=model_config
            ).to(device)
        elif args.model_train == 'bertggcn':
            model = BertGGCN(gated_graph_conv_args, emb_size, device, hugging_path, finetune_file, args.bert_finetuned, model_config=model_config).to(device)
            model_test = BertGGCN(gated_graph_conv_args, emb_size, device, hugging_path, finetune_file, args.bert_finetuned, model_config=model_config).to(device)
        else:
            # Use Devign1 model (GNN only)
            model = Devign1(gated_graph_conv_args, device).to(device)
            model_test = Devign1(gated_graph_conv_args, device).to(device)        

        # Optimizer
        if args.model_type == 'none':
            optimizer = torch.optim.AdamW(
                model.parameters(), 
                lr=Bertggnn.learning_rate, 
                weight_decay=Bertggnn.weight_decay
            )
        else:
            bert_backbone_params = []
            from_scratch_params = [] 
            for name, param in model.named_parameters():
                if name.startswith('bert_model'):
                    bert_backbone_params.append(param)
                else:
                    from_scratch_params.append(param)
            # Use different learning rate
            optimizer = torch.optim.AdamW([
                {
                    'params': bert_backbone_params, # Model fintune should smaller
                    'lr': 2e-5,          
                    'weight_decay': 1e-4
                },
                {
                    'params': from_scratch_params, 
                    'lr': 1e-4,          
                    'weight_decay': 1.3e-6
                }
            ])

        best_f1 = 0.0
        NUM_EPOCHS = context.epochs
        PATH = args.path
        losses = []
        early_stopping = 0
        patience = 13
        
        if os.path.exists(PATH):
            print(f"Loading existing model from {PATH}")
            state = torch.load(PATH, map_location=device)
            model.load_state_dict(state)
        
        print(f"\nStarting training for {NUM_EPOCHS} epochs...")
        print(f"Model will be saved to: {PATH}\n")
        for epoch in range(1, NUM_EPOCHS + 1):
            train(model, device, train_loader, optimizer, epoch)
            loss, acc, precision, recall, f1 = validate(model, device, val_loader, epoch, 'Val')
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
        validate(model_test, device, test_loader, 0, 'Test')
        print("Testing short")
        validate(model_test, device, test_short_loader, 0, 'Test')
        print("Testing long")
        validate(model_test, device, test_long_loader, 0, 'Test')



