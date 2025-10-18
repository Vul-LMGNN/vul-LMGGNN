import os
import json
import torch
from tqdm import tqdm
from utils.functions.input_dataset import InputDataset
from transformers import AutoTokenizer

def export_feature(args, feature_model, device, input_dataset, context, model_config=None):
    os.makedirs(os.path.dirname(args.feature_out), exist_ok=True)  
    
    tokenizer = AutoTokenizer.from_pretrained(model_config['model_name'])

    # Load trained weights (strict=False to allow missing classifier if needed)
    state = torch.load(args.path, map_location=device)
    missing, unexpected = feature_model.load_state_dict(state, strict=False)
    if len(missing) > 0:
        print(f"[warn] missing keys when loading into feature model: {missing}")
    if len(unexpected) > 0:
        print(f"[warn] unexpected keys in state dict: {unexpected}")

    feature_model.eval()

    # Export in original dataset order to align with split indices
    full_dataset = InputDataset(input_dataset, tokenizer)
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