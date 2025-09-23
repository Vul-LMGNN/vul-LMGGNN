import torch
import json 
import random
import numpy as np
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
    input_dataset = loads(PATHS.input)
    from utils.functions.input_dataset import InputDataset
    full_dataset = InputDataset(input_dataset)
    test_loader = full_dataset.get_loader(batch_size=1, shuffle=False)
    
    Bertggnn = configs.BertGGNN()


    gated_graph_conv_args = Bertggnn.model["gated_graph_conv_args"]
    
    model_origin = Devign1(gated_graph_conv_args, device=DEVICE).to(DEVICE)
    state_dict = torch.load("data/model/model.pth", map_location=DEVICE)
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

    num_samples = 100
    print(f"--- Chạy GNNExplainer trên {num_samples} functions ---")

    with open("data/raw/function.json", 'r') as f:
        raw_funcs_data = json.load(f)

    all_line_scores_results = []
    
    for i, test_data in enumerate(test_loader):
        if i >= num_samples:
            break
            
        test_data = test_data.to(DEVICE)
        
        with torch.no_grad():
            original_prediction = model_origin(test_data)
            original_prediction_class = (original_prediction > 0.5).float()
        
        print(f"\n--- Function {i+1}/{num_samples} ---")
        print(f"Original prediction: {original_prediction.item():.4f}")
        print(f"Original class: {test_data.y.item()}")
        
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
       
        node_tokens = None
        vulnerable_lines = None
        
        if node_tokens is None:
            current_idx = i  
            if hasattr(full_dataset, 'dataset'):
                original_df = full_dataset.dataset
                if 'node_tokens' in original_df.columns:
                    node_tokens = original_df.iloc[current_idx]['node_tokens']
                if 'vulnerable_lines' in original_df.columns:
                    vulnerable_lines = original_df.iloc[current_idx]['vulnerable_lines']
        

        collector = {
            'edge_importance': edge_mask,
            'node_tokens': node_tokens
        }
        
        print("="*50)
        # print(f'checkkkk: {collector["node_tokens"]}')

        raw_func_string = raw_funcs_data[i]['func']
        lines = raw_func_string.split('\n')

        if node_tokens is None:
            # Tạo kết quả rỗng để không làm sai lệch index
            all_line_scores_results.append({
                'idx': i,
                'func': raw_func_string,
                'scores': [0] * len(lines),
                'error': 'node_tokens not found'
            })
        else:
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
                if isinstance(vulnerable_lines, list):
                    gt_vulnerable_lines = set(vulnerable_lines)
                else:
                    gt_vulnerable_lines = set([vulnerable_lines])
                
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
                    'msp': msp,
                    'msr': msr, 
                    'miou': miou,
                    'gt_vulnerable_lines': list(gt_vulnerable_lines),
                    'predicted_vulnerable_lines': list(predicted_vulnerable_lines),
                    'intersection': list(intersection)
                }
                
                print(f"\n--- METRICS ---")
                print(f"MSP (Precision): {msp:.4f}")
                print(f"MSR (Recall): {msr:.4f}")
                print(f"MIoU: {miou:.4f}")
                print(f"GT Vulnerable Lines: {sorted(gt_vulnerable_lines)}")
                print(f"Predicted Vulnerable Lines: {sorted(predicted_vulnerable_lines)}")
                print(f"Intersection: {sorted(intersection)}")
            else:
                print(f"\n--- NO METRICS ---")

            all_line_scores_results.append({
                'idx': i,
                'func': raw_func_string,
                'scores': final_line_scores,
                'metrics': metrics_result
            })
        print("="*80) 

    all_metrics = [result['metrics'] for result in all_line_scores_results if result['metrics'] is not None]
    
    if all_metrics:
        avg_msp = sum(m['msp'] for m in all_metrics) / len(all_metrics)
        avg_msr = sum(m['msr'] for m in all_metrics) / len(all_metrics)
        avg_miou = sum(m['miou'] for m in all_metrics) / len(all_metrics)
        
        print(f"\n{'='*80}")
        print(f"TỔNG KẾT METRICS CHO {len(all_metrics)} SAMPLES:")
        print(f"Average MSP (Precision): {avg_msp:.4f}")
        print(f"Average MSR (Recall): {avg_msr:.4f}")
        print(f"Average MIoU: {avg_miou:.4f}")
        print(f"{'='*80}")
    else:
        print(f"\n{'='*80}")
        print("vulnerable_lines không có")
        print(f"{'='*80}")

    with open("line_scores.json", 'w') as f_out:
        json.dump(all_line_scores_results, f_out, indent=4)