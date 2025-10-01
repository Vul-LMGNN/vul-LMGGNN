import torch
import json 
import random
import numpy as np
import pandas as pd
import configs
from models.Devign1 import Devign1, Devign1Wrapper
from torch_geometric.explain import GNNExplainer, ExplainerConfig, ModelConfig
from utils.data.helper import loads, check_split_exists
from utils.data.input import load_split_datasets, train_val_test_split

PATHS = configs.Paths()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)
random.seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    context = configs.Process()
    split_dir = PATHS.split
    
    Bertggnn = configs.BertGGNN()
    gated_graph_conv_args = Bertggnn.model["gated_graph_conv_args"]
    
    model_origin = Devign1(gated_graph_conv_args, device=DEVICE).to(DEVICE)
    state_dict = torch.load("data/model/devign1_manhnhatttt.pt", map_location=DEVICE)
    model_origin.load_state_dict(state_dict)
    model_origin.eval()
    
    model_wrapper = Devign1Wrapper(model_origin)
    
    explainer_config = ExplainerConfig(
        explanation_type="model",
        edge_mask_type="object"
    )

    model_config = ModelConfig(
        mode="binary_classification",
        task_level="graph",
        return_type="raw"
    )

    explainer = GNNExplainer(
        epochs=1000,
        lr=0.01
    )

    explainer.connect(explainer_config, model_config)

    num_samples = 2000
    print(f"--- Chạy GNNExplainer trên {num_samples} functions ---")

    with open("data/raw/function.json", 'r') as f:
        raw_funcs_data = json.load(f)

    # Load data files
    import os
    data_files = [f for f in os.listdir('data/input') if f.endswith('.pkl')]
    data_files.sort()
    print(f"Found {len(data_files)} data files")

    all_line_scores_results = []
    global_sample_idx = 0
    
    # Process each file
    for file_idx, data_file in enumerate(data_files):
        if global_sample_idx >= num_samples:
            break
            
        print(f"\nProcessing {data_file} ({file_idx+1}/{len(data_files)})")
        df = pd.read_pickle(f'data/input/{data_file}')
        
        # Process each sample in the file
        for local_idx in range(len(df)):
            if global_sample_idx >= num_samples:
                break
                
            sample = df.iloc[local_idx]
            test_data = sample['input']
            vulnerable_lines = sample['vulnerable_lines']
            node_tokens = sample['node_tokens']
            raw_func_string = sample['func']
            
            test_data = test_data.to(DEVICE)
            
            with torch.no_grad():
                original_prediction = model_origin(test_data)
                original_prediction_class = (original_prediction > 0.5).float()
            
            print(f"\n--- Function {global_sample_idx+1}/{num_samples} ---")
            print(f"Original prediction: {original_prediction.item():.4f}")
            print(f"Original class: {test_data.y.item()}")
        
            # Chỉ chạy explainer khi model dự đoán có lỗ hổng
            if original_prediction <= 0.5 or not vulnerable_lines:
                print("Model predicts no vulnerability, skipping explanation")
                global_sample_idx += 1
                continue
        
            print("Model predicts vulnerability, running explainer...")
            
            combined_edge_index = torch.cat([
                test_data.ast_edge_index, 
                test_data.cfg_edge_index, 
                test_data.cdg_edge_index, 
                test_data.ddg_edge_index
            ], dim=1)
            
            data_dict = test_data.to_dict()
            data_dict.pop('x', None)
            data_dict.pop('edge_index', None)
            
            target_tensor = original_prediction_class.view(-1, 1).float()

            explanation = explainer(
                model=model_wrapper,
                x=test_data.x,
                edge_index=combined_edge_index,
                target=target_tensor,
                **data_dict
            )
            
            edge_mask = explanation.edge_mask
            
            collector = {
                'edge_importance': edge_mask,
                'node_tokens': node_tokens
            }
            
            print("="*50)
            # print(f'checkkkk: {collector["node_tokens"]}')

            lines = raw_func_string.split('\n')

            if node_tokens is None:
                # Tạo kết quả rỗng để không làm sai lệch index
                all_line_scores_results.append({
                    'idx': global_sample_idx,
                    'func': raw_func_string,
                    'scores': [0] * len(lines),
                    'error': 'node_tokens not found'
                })
                global_sample_idx += 1
                continue
            
            num_nodes = len(node_tokens)
            node_to_line_nos = {idx: [] for idx in range(num_nodes)}
            for ind_node, tokens_of_node in enumerate(node_tokens):
                num_tokens_in_node = len(tokens_of_node)
                if num_tokens_in_node == 0: continue
                line_tokens_found = [[] for _ in range(len(lines))]
                for ind_token, token in enumerate(tokens_of_node):
                    for ind_line, line in enumerate(lines):
                        if token in line:
                            line_tokens_found[ind_line].append(ind_token)
                for ind_line in range(len(lines)):
                    if len(set(line_tokens_found[ind_line])) == num_tokens_in_node:
                        node_to_line_nos[ind_node].append(ind_line)
            
            line_scores = [[] for _ in range(len(lines))]
            edges_0, edges_1 = combined_edge_index[0].tolist(), combined_edge_index[1].tolist()
            edge_importance = edge_mask.tolist()
            for u, v, score in zip(edges_0, edges_1, edge_importance):
                related_lines = node_to_line_nos.get(u, []) + node_to_line_nos.get(v, [])
                for line_num in related_lines:
                    line_scores[line_num].append(score)

            final_line_scores = [sum(scores) for scores in line_scores]

            print("\n--- XONG MAP ---")

            metrics_result = None
            if vulnerable_lines is not None and len(vulnerable_lines) > 0:
                # Model dự đoán có lỗ hổng + GT có lỗ hổng → Đánh giá XAI quality
                if isinstance(vulnerable_lines, list):
                    # Convert 1-based line numbers to 0-based for internal processing
                    gt_vulnerable_lines = set([line - 1 for line in vulnerable_lines if line > 0])
                else:
                    gt_vulnerable_lines = set([vulnerable_lines - 1]) if vulnerable_lines > 0 else set()
                
                line_score_pairs = [(idx, score) for idx, score in enumerate(final_line_scores)]
                line_score_pairs.sort(key=lambda x: x[1], reverse=True)
                
                num_vul_lines = len(gt_vulnerable_lines)
                predicted_vulnerable_lines = set([idx for idx, _ in line_score_pairs[:num_vul_lines]])
                
                intersection = gt_vulnerable_lines.intersection(predicted_vulnerable_lines)
                union = gt_vulnerable_lines.union(predicted_vulnerable_lines)
                
                msp = len(intersection) / len(predicted_vulnerable_lines) if len(predicted_vulnerable_lines) > 0 else 0
                
                msr = len(intersection) / len(gt_vulnerable_lines) if len(gt_vulnerable_lines) > 0 else 0
                
                miou = len(intersection) / len(union) if len(union) > 0 else 0
                
                metrics_result = {
                    'xai_type': 'model_correct_gt_has_vul',
                    'msp': msp,
                    'msr': msr, 
                    'miou': miou,
                    'gt_vulnerable_lines': [line + 1 for line in gt_vulnerable_lines],  # Convert back to 1-based for output
                    'predicted_vulnerable_lines': [line + 1 for line in predicted_vulnerable_lines],  # Convert back to 1-based for output
                    'intersection': [line + 1 for line in intersection]  # Convert back to 1-based for output
                }
                
                print(f"\n--- XAI METRICS (Model correct, GT has vulnerability) ---")
                print(f"MSP (Precision): {msp:.4f}")
                print(f"MSR (Recall): {msr:.4f}")
                print(f"MIoU: {miou:.4f}")
                print(f"GT Vulnerable Lines: {sorted(gt_vulnerable_lines)}")
                print(f"Predicted Vulnerable Lines: {sorted(predicted_vulnerable_lines)}")
                print(f"Intersection: {sorted(intersection)}")
            else:
                # Model dự đoán có lỗ hổng + GT không có lỗ hổng → Model sai, XAI vô nghĩa
                metrics_result = {
                    'xai_type': 'model_wrong_gt_no_vul',
                    'msp': None,
                    'msr': None, 
                    'miou': None,
                    'gt_vulnerable_lines': [],
                    'predicted_vulnerable_lines': [],
                    'intersection': []
                }
                print(f"\n--- XAI MEANINGLESS (Model wrong, GT has no vulnerability) ---")
                print("Model predicts vulnerability but GT has none - XAI explanation is meaningless")

            all_line_scores_results.append({
                'idx': global_sample_idx,
                'func': raw_func_string,
                'scores': final_line_scores,
                'metrics': metrics_result
            })
            print("="*80)
            
            global_sample_idx += 1 

    # Phân loại metrics theo XAI type
    meaningful_metrics = [result['metrics'] for result in all_line_scores_results 
                         if result['metrics'] is not None and result['metrics'].get('xai_type') == 'model_correct_gt_has_vul']
    meaningless_metrics = [result['metrics'] for result in all_line_scores_results 
                          if result['metrics'] is not None and result['metrics'].get('xai_type') == 'model_wrong_gt_no_vul']
    
    print(f"\n{'='*80}")
    print(f"TỔNG KẾT XAI EVALUATION:")
    print(f"Total samples processed: {len(all_line_scores_results)}")
    print(f"Meaningful XAI samples (model correct, GT has vul): {len(meaningful_metrics)}")
    print(f"Meaningless XAI samples (model wrong, GT no vul): {len(meaningless_metrics)}")
    
    if meaningful_metrics:
        avg_msp = sum(m['msp'] for m in meaningful_metrics) / len(meaningful_metrics)
        avg_msr = sum(m['msr'] for m in meaningful_metrics) / len(meaningful_metrics)
        avg_miou = sum(m['miou'] for m in meaningful_metrics) / len(meaningful_metrics)
        
        print(f"\nXAI QUALITY METRICS (chỉ tính cho meaningful samples):")
        print(f"Average MSP (Precision): {avg_msp:.4f}")
        print(f"Average MSR (Recall): {avg_msr:.4f}")
        print(f"Average MIoU: {avg_miou:.4f}")
    else:
        print(f"\nKhông có meaningful XAI samples để đánh giá")
    
    print(f"{'='*80}")

    with open("line_scores.json", 'w') as f_out:
        json.dump(all_line_scores_results, f_out, indent=4)

    # ===== Tổng hợp kết quả cuối để phục vụ báo cáo =====
    try:
        import os
        from datetime import datetime
        import csv

        os.makedirs("workspace", exist_ok=True)

        summary = {
            "timestamp": datetime.now().isoformat(),
            "num_samples_requested": num_samples,
            "num_samples_processed": len(all_line_scores_results),
            "num_meaningful_xai": len(meaningful_metrics),
            "num_meaningless_xai": len(meaningless_metrics),
            "averages": {
                "msp": (sum(m['msp'] for m in meaningful_metrics) / len(meaningful_metrics)) if meaningful_metrics else None,
                "msr": (sum(m['msr'] for m in meaningful_metrics) / len(meaningful_metrics)) if meaningful_metrics else None,
                "miou": (sum(m['miou'] for m in meaningful_metrics) / len(meaningful_metrics)) if meaningful_metrics else None,
            }
        }

        with open("workspace/explainer_summary.json", "w", encoding="utf-8") as fsum:
            json.dump(summary, fsum, indent=4, ensure_ascii=False)

        # Ghi CSV theo sample cho dễ phân tích ngoại bảng
        csv_rows = []
        for item in all_line_scores_results:
            metrics = item.get("metrics") or {}
            csv_rows.append({
                "idx": item.get("idx"),
                "xai_type": metrics.get("xai_type"),
                "msp": metrics.get("msp"),
                "msr": metrics.get("msr"),
                "miou": metrics.get("miou"),
                "gt_count": len(metrics.get("gt_vulnerable_lines", [])) if metrics else 0,
                "pred_count": len(metrics.get("predicted_vulnerable_lines", [])) if metrics else 0,
                "intersection_count": len(metrics.get("intersection", [])) if metrics else 0,
            })

        with open("workspace/explainer_metrics.csv", "w", newline="", encoding="utf-8") as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=["idx", "xai_type", "msp", "msr", "miou", "gt_count", "pred_count", "intersection_count"])
            writer.writeheader()
            writer.writerows(csv_rows)

        print("\nĐã ghi báo cáo tổng hợp:")
        print("- workspace/explainer_summary.json")
        print("- workspace/explainer_metrics.csv")
    except Exception as e:
        print(f"Không thể ghi file tổng hợp: {e}")

    # ===== Xuất 10 mẫu tốt nhất và 10 mẫu tệ nhất (theo MIoU) kèm code và dòng dễ tổn thương =====
    try:
        # Lọc các sample có metrics
        ranked = []
        for item in all_line_scores_results:
            metrics = item.get("metrics")
            if not metrics:
                continue
            ranked.append({
                "idx": item.get("idx"),
                "func": item.get("func"),
                "msp": metrics.get("msp"),
                "msr": metrics.get("msr"),
                "miou": metrics.get("miou"),
                "xai_type": metrics.get("xai_type"),
                "gt_vulnerable_lines": metrics.get("gt_vulnerable_lines", []),
                "predicted_vulnerable_lines": metrics.get("predicted_vulnerable_lines", []),
                "intersection": metrics.get("intersection", []),
            })

        if ranked:
            # Lấy meaningful XAI samples để xếp hạng
            meaningful_ranked = [r for r in ranked if r.get("xai_type") == "model_correct_gt_has_vul"]
            # Lấy meaningless XAI samples để xếp hạng
            meaningless_ranked = [r for r in ranked if r.get("xai_type") == "model_wrong_gt_no_vul"]
            
            if meaningful_ranked:
                ranked_sorted = sorted(meaningful_ranked, key=lambda r: (r["miou"] if r["miou"] is not None else -1.0), reverse=True)
                best_k = ranked_sorted[:10]  # Top 10 best
                worst_k = list(reversed(ranked_sorted))[:10]  # Top 10 worst
            else:
                best_k = []
                worst_k = []
                
            if meaningless_ranked:
                meaningless_sorted = sorted(meaningless_ranked, key=lambda r: (r["miou"] if r["miou"] is not None else -1.0), reverse=True)
                meaningless_k = meaningless_sorted[:10]  # Top 10 meaningless
            else:
                meaningless_k = []

            def enrich(sample):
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
            meaningless_payload = [enrich(s) for s in meaningless_k]

            with open("workspace/explainer_top_best.json", "w", encoding="utf-8") as fbest:
                json.dump(best_payload, fbest, indent=4, ensure_ascii=False)
            with open("workspace/explainer_top_worst.json", "w", encoding="utf-8") as fworst:
                json.dump(worst_payload, fworst, indent=4, ensure_ascii=False)
            with open("workspace/explainer_top_meaningless.json", "w", encoding="utf-8") as fmeaningless:
                json.dump(meaningless_payload, fmeaningless, indent=4, ensure_ascii=False)

            print("\nĐã ghi xếp hạng mẫu:")
            print("- workspace/explainer_top_best.json (top 10 MIoU cao)")
            print("- workspace/explainer_top_worst.json (bottom 10 MIoU thấp)")
            print("- workspace/explainer_top_meaningless.json (top 10 meaningless XAI)")

            # Bản đọc tay: TXT có đánh số dòng và gắn nhãn GT/PRED/INTERSECT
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
                        # Convert 0-based line index to 1-based for comparison with GT/PRED sets
                        line_num_1based = i + 1
                        if line_num_1based in gt_set: tags.append("GT")
                        if line_num_1based in pred_set: tags.append("PRED")
                        if line_num_1based in inter_set: tags.append("INTERSECT")
                        tag_str = (" [" + ", ".join(tags) + "]") if tags else ""
                        shown.append(f"{i+1:04d}:{tag_str} {line}")
                    blocks.append("\n".join(header + shown))
                return "\n\n" + ("="*80) + "\n\n".join(blocks) + "\n\n" + ("="*80) + "\n"

            with open("workspace/explainer_top_best.txt", "w", encoding="utf-8") as fbest_txt:
                fbest_txt.write("TOP 10 BEST (by MIoU)\n")
                fbest_txt.write(render_text_report(best_payload))
            with open("workspace/explainer_top_worst.txt", "w", encoding="utf-8") as fworst_txt:
                fworst_txt.write("TOP 10 WORST (by MIoU)\n")
                fworst_txt.write(render_text_report(worst_payload))
            with open("workspace/explainer_top_meaningless.txt", "w", encoding="utf-8") as fmeaningless_txt:
                fmeaningless_txt.write("TOP 10 MEANINGLESS XAI (by MIoU)\n")
                fmeaningless_txt.write(render_text_report(meaningless_payload))

            print("- workspace/explainer_top_best.txt (bản đọc tay)")
            print("- workspace/explainer_top_worst.txt (bản đọc tay)")
            print("- workspace/explainer_top_meaningless.txt (bản đọc tay)")
        else:
            print("\nKhông có mẫu nào có metrics để xếp hạng.")
    except Exception as e:
        print(f"Không thể ghi top/bottom mẫu: {e}")