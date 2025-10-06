from argparse import ArgumentParser
import json
import subprocess
import time
import pickle
import sys
import os
import pandas as pd

import torch
from transformers import AutoTokenizer
from graphcodebert_explainer import GraphCodeBertExplainerModel, Arg
from lit_nlp.components import gradient_maps
from utils.data.helper import get_best_gpu

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

start_time = time.time()


def get_data_from_project(num_samples=1):
    """Load all data from data/input/*.pkl files (same as explainer.py)"""
    
    # Load data files (same as explainer.py)
    data_files = [f for f in os.listdir('data/input') if f.endswith('.pkl')]
    data_files.sort()
    
    input_data = []
    global_idx = 0
    
    # Process each file
    for file_idx, data_file in enumerate(data_files):
        if len(input_data) >= num_samples:
            break
            
        df = pd.read_pickle(f'data/input/{data_file}')
        
        # Process each row (same as explainer.py)
        for local_idx in range(len(df)):
            if len(input_data) >= num_samples:
                break
                
            sample = df.iloc[local_idx]
            
            # Get idx (try from sample, otherwise use global counter)
            if 'idx' in sample:
                sample_idx = sample['idx']
            else:
                sample_idx = global_idx
            
            # Extract data from sample
            input_data.append({
                'sentence': sample['func'],
                'label': sample['target'],
                'vulnerable_lines': sample.get('vulnerable_lines', None),  # Use .get() for safety
                'idx': sample_idx
            })
            
            global_idx += 1
    
    print(f"\nTotal samples loaded: {len(input_data)}")
    
    return input_data

def get_max_match(original, start_index, tokens):
    """
    Find the position of token subsequence 'tokens' in 'original' starting from start_index
    
    Args:
        original: List of all tokens from the function
        start_index: Position to start searching from
        tokens: List of tokens from one line
        
    Returns:
        List of indices where tokens match in original
    """
    lo = len(original)
    lt = len(tokens)
    if lt == 0:
        return []
    
    for i in range(start_index, lo - lt + 1):
        found = True
        for j in range(lt):
            if original[i + j] != tokens[j]:
                found = False
                break
        if found:
            return list(range(i, i + lt))
    return []

def calculate_score(scores, ids):
    """Sum the scores for given token indices"""
    return sum([scores[id] for id in ids]) if ids else 0.0


if __name__ == "__main__":
    parser: ArgumentParser = ArgumentParser()
    parser.add_argument('--model_path', type=str, default='workspace/part-2/finetune/graphcodebert_finetune.pt', help='Path to the trained model checkpoint')    
    arg_terminal = parser.parse_args()

    arg = Arg()
    arg.model_path = arg_terminal.model_path

    # Chọn GPU rảnh nhất
    gpu_id = get_best_gpu()

    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print("Torch device =", device)

    # Load GraphCodeBERT model
    model = GraphCodeBertExplainerModel(device=device)
    model.load_model(arg_terminal.model_path)
    print(f"Model loaded successfully!")

    inputs = get_data_from_project(num_samples=10)  # Set num_samples=10 for testing
    
    # Get predictions for all inputs first (before XAI)
    print("\n" + "="*80)
    print("GETTING MODEL PREDICTIONS...")
    print("="*80)
    
    predictions = []
    for i, input_sample in enumerate(inputs):
        # Use model to predict
        pred_result = list(model.predict_minibatch([input_sample]))[0]
        if 'probas' in pred_result:
            pred_prob = float(pred_result['probas'][1])  # Vulnerable class probability
        else:
            pred_prob = None
        predictions.append(pred_prob)
        
        if (i + 1) % 100 == 0:
            print(f"Predicted {i+1}/{len(inputs)} samples...")
    
    print(f"Finished predictions for {len(predictions)} samples")
    
    # Initialize Integrated Gradients explainer
    ig = gradient_maps.IntegratedGradients()
        
    # Run XAI in batches
    ig_results = []
    batch_size = arg.batch_size
    
    for i in range(0, len(inputs), batch_size):
        batch_end = min(i + batch_size, len(inputs))
        print(f"Processing batch {i} to {batch_end}...")
        
        batch_results = ig.run(inputs[i:batch_end], model, inputs)
        ig_results += batch_results
        
        print(f"Finished batch {i} to {batch_end}, total results: {len(ig_results)}")
    
    print(f"\nFinished all batches! Total results: {len(ig_results)}")
    
    # Save XAI results (ig_results already has correct format from LIT-NLP)
    output_dir = 'workspace/graphcodebert_xai'
    os.makedirs(output_dir, exist_ok=True)
    output_file = f'{output_dir}/explanation_graphcodebert.pkl'
    pickle.dump(ig_results, open(output_file, 'wb'))

    print(f"\nResults saved to:")
    print(f"  - {output_file}")

    elapsed_time = time.time() - start_time
    print(f"\nTotal time elapsed: {elapsed_time:.2f} seconds")
    print("XAI Explanation Done!")


    #------------ logic for mapping line score below ------------
    print("\n" + "="*80)
    print("MAPPING TOKEN GRADIENTS TO LINE SCORES...")
    print("="*80)
    
    # Initialize tokenizer (same as used in explainer)
    tokenizer = AutoTokenizer.from_pretrained('microsoft/graphcodebert-base')
    
    # Use the input_data that already has all information
    # Map tokens to line scores
    line_score_results = []
    
    for sample_idx, explanation in enumerate(ig_results):
        if sample_idx >= len(inputs):
            break
            
        func_text = inputs[sample_idx]['sentence']
        func_idx = inputs[sample_idx]['idx']
        func_label = inputs[sample_idx]['label']
        vulnerable_lines = inputs[sample_idx]['vulnerable_lines']
        
        # Get prediction from pre-computed predictions array
        prediction = predictions[sample_idx] if sample_idx < len(predictions) else None
        
        print(f"\n--- Function {sample_idx+1}/{len(inputs)} (idx={func_idx}) ---")
        if prediction is not None:
            print(f" prediction: {prediction:.4f}")
        print(f" label: {func_label}")
        
        # Get tokens and salience from explanation
        explanation_tokens = explanation['token_grad_sentence'].tokens
        explanation_scores = explanation['token_grad_sentence'].salience
        
        # Build original tokenization (same as notebook)
        # Use encode_plus to properly handle truncation and avoid warnings
        encoded = tokenizer.encode_plus(
            func_text,
            add_special_tokens=True,
            max_length=400,  # 398 + <s> + </s>
            truncation=True,
            return_tensors=None
        )
        original_tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
        
        # Check if tokens match (for debugging)
        if original_tokens != explanation_tokens:
            print(f"Warning: Token mismatch for sample {func_idx} (likely due to truncation)")
        
        # Split function into lines
        lines = func_text.split("\n")
        
        # Map each line to its token scores
        start_index = 1  # Start at 1 to skip <s> token
        lines_scores = []
        
        for line in lines:
            line_tokens = tokenizer.tokenize(line)
            
            # Find matching tokens in explanation
            ids = get_max_match(explanation_tokens, start_index, line_tokens)
            
            if ids:
                start_index = ids[-1] + 1
            
            # Calculate score for this line (convert to Python float for JSON)
            line_score = float(calculate_score(explanation_scores, ids))
            lines_scores.append(line_score)
        
        # Calculate XAI metrics if GT vulnerable lines exist (same logic as GNN explainer.py)
        metrics_result = None
        if vulnerable_lines is not None and len(vulnerable_lines) > 0:
            # Convert vulnerable_lines to set (handle both list and single value)
            if isinstance(vulnerable_lines, list):
                # Convert 1-based line numbers to 0-based for internal processing
                gt_vulnerable_lines = set([line - 1 for line in vulnerable_lines if line > 0])
            else:
                gt_vulnerable_lines = set([vulnerable_lines - 1]) if vulnerable_lines > 0 else set()
            
            # Calculate metrics
            line_score_pairs = [(idx, score) for idx, score in enumerate(lines_scores)]
            line_score_pairs.sort(key=lambda x: x[1], reverse=True)
            
            num_vul_lines = len(gt_vulnerable_lines)
            predicted_vulnerable_lines = set([idx for idx, _ in line_score_pairs[:num_vul_lines]])
            
            intersection = gt_vulnerable_lines.intersection(predicted_vulnerable_lines)
            union = gt_vulnerable_lines.union(predicted_vulnerable_lines)
            
            msp = len(intersection) / len(predicted_vulnerable_lines) if len(predicted_vulnerable_lines) > 0 else 0
            msr = len(intersection) / len(gt_vulnerable_lines) if len(gt_vulnerable_lines) > 0 else 0
            miou = len(intersection) / len(union) if len(union) > 0 else 0
            
            metrics_result = {
                'msp': msp,
                'msr': msr,
                'miou': miou,
                'gt_vulnerable_lines': [line + 1 for line in sorted(gt_vulnerable_lines)],  # Convert back to 1-based
                'predicted_vulnerable_lines': [line + 1 for line in sorted(predicted_vulnerable_lines)],  # Convert back to 1-based
                'intersection': [line + 1 for line in sorted(intersection)]  # Convert back to 1-based
            }
            
            print(f"\n--- XAI METRICS ---")
            print(f"MSP (Precision): {msp:.4f}")
            print(f"MSR (Recall): {msr:.4f}")
            print(f"MIoU: {miou:.4f}")
            print(f"GT Vulnerable Lines: {sorted(gt_vulnerable_lines)}")
            print(f"Predicted Vulnerable Lines: {sorted(predicted_vulnerable_lines)}")
            print(f"Intersection: {sorted(intersection)}")
        else:
            metrics_result = None
            print(f"\n--- XAI SKIPPED (GT has no vulnerability) ---")
        
        # Store result (convert all numeric types to Python native for JSON)
        line_score_results.append({
            'idx': int(func_idx),  # Ensure Python int
            'func': func_text,
            'prediction': float(prediction) if prediction is not None else None,
            'label': int(func_label),  # Ensure Python int
            'scores': lines_scores,
            'metrics': metrics_result
        })
        
        print("="*80)
        
        if (sample_idx + 1) % 100 == 0:
            print(f"Processed {sample_idx + 1}/{len(ig_results)} samples...")
    
    # Calculate average metrics
    all_metrics = [result['metrics'] for result in line_score_results if result['metrics'] is not None]
    
    print(f"\n" + "="*80)
    print(f"XAI EVALUATION SUMMARY:")
    print(f"Total samples processed: {len(line_score_results)}")
    print(f"Samples with GT vulnerability: {len(all_metrics)}")
    
    if all_metrics:
        avg_msp = sum(m['msp'] for m in all_metrics) / len(all_metrics)
        avg_msr = sum(m['msr'] for m in all_metrics) / len(all_metrics)
        avg_miou = sum(m['miou'] for m in all_metrics) / len(all_metrics)
        
        print(f"\nAVERAGE XAI QUALITY METRICS:")
        print(f"Average MSP (Precision): {avg_msp:.4f}")
        print(f"Average MSR (Recall): {avg_msr:.4f}")
        print(f"Average MIoU: {avg_miou:.4f}")
    else:
        print(f"\nNo samples with GT vulnerability to evaluate")
    
    print(f"="*80)
    
    # Save line scores to JSON
    line_scores_file = f'{output_dir}/line_scores_graphcodebert.json'
    with open(line_scores_file, 'w') as f:
        json.dump(line_score_results, f, indent=2)
    
    print(f"\n" + "="*80)
    print(f"LINE SCORE MAPPING COMPLETE!")
    print(f"Processed {len(line_score_results)} functions")
    print(f"Results saved to:")
    print(f"  - {line_scores_file}")
    
    # ===== Export summary and detailed metrics =====
    try:
        from datetime import datetime
        import csv
        
        # Summary JSON
        summary = {
            "timestamp": datetime.now().isoformat(),
            "model": "GraphCodeBERT",
            "num_samples_processed": len(line_score_results),
            "num_samples_with_gt": len(all_metrics),
            "averages": {
                "msp": (sum(m['msp'] for m in all_metrics) / len(all_metrics)) if all_metrics else None,
                "msr": (sum(m['msr'] for m in all_metrics) / len(all_metrics)) if all_metrics else None,
                "miou": (sum(m['miou'] for m in all_metrics) / len(all_metrics)) if all_metrics else None,
            }
        }
        
        with open(f"{output_dir}/explainer_summary.json", "w", encoding="utf-8") as fsum:
            json.dump(summary, fsum, indent=4, ensure_ascii=False)
        
        # Metrics CSV
        csv_rows = []
        for item in line_score_results:
            metrics = item.get("metrics") or {}
            csv_rows.append({
                "idx": item.get("idx"),
                "prediction": item.get("prediction"),
                "label": item.get("label"),
                "msp": metrics.get("msp"),
                "msr": metrics.get("msr"),
                "miou": metrics.get("miou"),
                "gt_count": len(metrics.get("gt_vulnerable_lines", [])) if metrics else 0,
                "pred_count": len(metrics.get("predicted_vulnerable_lines", [])) if metrics else 0,
                "intersection_count": len(metrics.get("intersection", [])) if metrics else 0,
            })
        
        with open(f"{output_dir}/explainer_metrics.csv", "w", newline="", encoding="utf-8") as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=["idx", "prediction", "label", "msp", "msr", "miou", "gt_count", "pred_count", "intersection_count"])
            writer.writeheader()
            writer.writerows(csv_rows)
        
        print(f"\nSummary files saved:")
        print(f"  - {output_dir}/explainer_summary.json")
        print(f"  - {output_dir}/explainer_metrics.csv")
    
    except Exception as e:
        print(f"Error saving summary files: {e}")
    
    # ===== Export Top 10 Best and Worst samples =====
    try:
        # Filter samples with metrics
        ranked = []
        for item in line_score_results:
            metrics = item.get("metrics")
            if not metrics:
                continue
            ranked.append({
                "idx": item.get("idx"),
                "func": item.get("func"),
                "msp": metrics.get("msp"),
                "msr": metrics.get("msr"),
                "miou": metrics.get("miou"),
                "gt_vulnerable_lines": metrics.get("gt_vulnerable_lines", []),
                "predicted_vulnerable_lines": metrics.get("predicted_vulnerable_lines", []),
                "intersection": metrics.get("intersection", []),
            })
        
        if ranked:
            # Sort by MIoU
            ranked_sorted = sorted(ranked, key=lambda r: (r["miou"] if r["miou"] is not None else -1.0), reverse=True)
            best_k = ranked_sorted[:10]  # Top 10 best
            worst_k = list(reversed(ranked_sorted))[:10]  # Top 10 worst
            
            def enrich(sample):
                """Enrich sample with line texts"""
                func_text = sample["func"] or ""
                lines = func_text.split("\n")
                
                def pick_lines(indices):
                    # Convert 1-based indices to 0-based for array access
                    safe_idx = sorted(set([i - 1 for i in (indices or []) if i > 0]))
                    texts = [lines[i] if 0 <= i < len(lines) else "" for i in safe_idx]
                    return [i + 1 for i in safe_idx], texts  # Return 1-based indices for display
                
                gt_idx, gt_text = pick_lines(sample.get("gt_vulnerable_lines"))
                pred_idx, pred_text = pick_lines(sample.get("predicted_vulnerable_lines"))
                inter_idx, inter_text = pick_lines(sample.get("intersection"))
                
                return {
                    "idx": sample.get("idx"),
                    "msp": sample.get("msp"),
                    "msr": sample.get("msr"),
                    "miou": sample.get("miou"),
                    "func": func_text,
                    "gt_lines_idx": gt_idx,
                    "gt_lines_text": gt_text,
                    "pred_lines_idx": pred_idx,
                    "pred_lines_text": pred_text,
                    "intersection_idx": inter_idx,
                    "intersection_text": inter_text,
                }
            
            best_payload = [enrich(s) for s in best_k]
            worst_payload = [enrich(s) for s in worst_k]
            
            # Save JSON files
            with open(f"{output_dir}/explainer_top_best.json", "w", encoding="utf-8") as fbest:
                json.dump(best_payload, fbest, indent=4, ensure_ascii=False)
            with open(f"{output_dir}/explainer_top_worst.json", "w", encoding="utf-8") as fworst:
                json.dump(worst_payload, fworst, indent=4, ensure_ascii=False)
            
            print(f"\nRanking files saved:")
            print(f"  - {output_dir}/explainer_top_best.json (top 10 highest MIoU)")
            print(f"  - {output_dir}/explainer_top_worst.json (bottom 10 lowest MIoU)")
            
            # Save TXT files with tags
            def render_text_report(items):
                blocks = []
                for s in items:
                    func_text = s.get("func") or ""
                    lines = func_text.split("\n")
                    gt_set = set(s.get("gt_lines_idx", []))
                    pred_set = set(s.get("pred_lines_idx", []))
                    inter_set = set(s.get("intersection_idx", []))
                    
                    header = [
                        f"IDX: {s.get('idx')}",
                        f"MSP: {s.get('msp'):.4f} | MSR: {s.get('msr'):.4f} | MIoU: {s.get('miou'):.4f}",
                        "--- CODE ---"
                    ]
                    shown = []
                    for i, line in enumerate(lines):
                        tags = []
                        line_num_1based = i + 1
                        if line_num_1based in gt_set: tags.append("GT")
                        if line_num_1based in pred_set: tags.append("PRED")
                        if line_num_1based in inter_set: tags.append("INTERSECT")
                        tag_str = (" [" + ", ".join(tags) + "]") if tags else ""
                        shown.append(f"{i+1:04d}:{tag_str} {line}")
                    blocks.append("\n".join(header + shown))
                return "\n\n" + ("="*80) + "\n\n".join(blocks) + "\n\n" + ("="*80) + "\n"
            
            with open(f"{output_dir}/explainer_top_best.txt", "w", encoding="utf-8") as fbest_txt:
                fbest_txt.write("TOP 10 BEST (by MIoU) - GraphCodeBERT XAI\n")
                fbest_txt.write(render_text_report(best_payload))
            with open(f"{output_dir}/explainer_top_worst.txt", "w", encoding="utf-8") as fworst_txt:
                fworst_txt.write("TOP 10 WORST (by MIoU) - GraphCodeBERT XAI\n")
                fworst_txt.write(render_text_report(worst_payload))
            
            print(f"  - {output_dir}/explainer_top_best.txt (human-readable)")
            print(f"  - {output_dir}/explainer_top_worst.txt (human-readable)")
        else:
            print(f"\nNo samples with metrics to rank")
    
    except Exception as e:
        print(f"Error saving top/bottom samples: {e}")


