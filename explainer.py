import torch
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
    
    if check_split_exists(split_dir):
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = load_split_datasets(split_dir, input_dataset)
    else:
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = train_val_test_split(input_dataset, shuffle=context.shuffle, save_path=split_dir)

    test_loader = test_dataset.get_loader(batch_size=1, shuffle=False)
    
    Bertggnn = configs.BertGGNN()
    gated_graph_conv_args = Bertggnn.model["gated_graph_conv_args"]
    
    model_origin = Devign1(gated_graph_conv_args, device=DEVICE).to(DEVICE)
    model_origin.load_state_dict(torch.load("data/model/devign1.pt"))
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

        print(f"Edge mask shape: {edge_mask.shape}")
        print(f"Edge mask stats - Mean: {edge_mask.mean().item():.4f}, Max: {edge_mask.max().item():.4f}, Min: {edge_mask.min().item():.4f}")
        
        num_top_edges = min(5, len(edge_mask))
        top_indices = torch.topk(edge_mask, num_top_edges).indices
        important_edges = combined_edge_index[:, top_indices].tolist()

        print(f"Top {num_top_edges} edges:")
        for j, (u, v) in enumerate(zip(important_edges[0], important_edges[1])):
            print(f"  Edge ({u}, {v}): {edge_mask[top_indices[j]]:.4f}")
        
        ast_edges_count = test_data.ast_edge_index.shape[1]
        cfg_edges_count = test_data.cfg_edge_index.shape[1]
        cdg_edges_count = test_data.cdg_edge_index.shape[1]
        ddg_edges_count = test_data.ddg_edge_index.shape[1]
        
        print(f"Edge counts - AST: {ast_edges_count}, CFG: {cfg_edges_count}, CDG: {cdg_edges_count}, DDG: {ddg_edges_count}")
        print("="*50)