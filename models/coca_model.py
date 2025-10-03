import torch
import torch.nn as nn
import torch.optim as optim
import math
from tqdm import tqdm
from torch_geometric.data import Data


class ExplainModelGraphPyG(nn.Module):
    def __init__(self, num_nodes, base_model):
        super(ExplainModelGraphPyG, self).__init__()
        self.num_nodes = num_nodes
        self.base_model = base_model
        self.adj_mask = self.construct_adj_mask()
        self.diag_mask = torch.ones(self.num_nodes, self.num_nodes) - torch.eye(self.num_nodes)

    def forward(self, data):
        device = data.x.device
        if self.adj_mask.device != device:
            self.adj_mask = self.adj_mask.to(device)
            self.diag_mask = self.diag_mask.to(device)
        combined_edge_index = data.edge_index
        factual_edge_weight = self.get_masked_edge_weight(combined_edge_index)
        counterfactual_edge_weight = 1.0 - factual_edge_weight
        x = data.x
        data_dict = data.to_dict()
        data_dict.pop('x', None)
        data_dict.pop('edge_index', None)
        pred1 = self.base_model(x, combined_edge_index, edge_mask=factual_edge_weight, **data_dict)
        pred2 = self.base_model(x, combined_edge_index, edge_mask=counterfactual_edge_weight, **data_dict)
        return pred1, pred2, factual_edge_weight

    def loss(self, pred1, pred2, factual_edge_weight, ori_pred, gam, lam, alp):
        relu = nn.ReLU()
        bpr1 = relu(gam + 0.5 - pred1)
        bpr2 = relu(gam + pred2 - 0.5)
        L1 = torch.linalg.norm(factual_edge_weight, ord=1)
        loss = L1 + lam * (alp * bpr1 + (1 - alp) * bpr2)
        return loss, L1, bpr1, bpr2

    def construct_adj_mask(self):
        mask = nn.Parameter(torch.FloatTensor(self.num_nodes, self.num_nodes))
        std = nn.init.calculate_gain("relu") * math.sqrt(2.0 / (self.num_nodes * 2))
        with torch.no_grad():
            mask.normal_(1.0, std)
        return mask

    def get_masked_edge_weight(self, edge_index):
        sym_mask = torch.sigmoid(self.adj_mask)
        sym_mask = (sym_mask + sym_mask.t()) / 2
        sym_mask = sym_mask * self.diag_mask.to(sym_mask.device)
        mask_values_for_edges = sym_mask[edge_index[0], edge_index[1]]
        return mask_values_for_edges


class CocaExplanation:
    def __init__(self, edge_mask: torch.Tensor):
        self.edge_mask = edge_mask


class CocaExplainer:
    def __init__(self, epochs: int, lr: float, patience: int = 50, min_delta: float = 1e-5, 
                 gam: float = 0.1, lam: float = 2.0, alp: float = 0.7):
        self.epochs = epochs
        self.lr = lr
        self.patience = patience
        self.min_delta = min_delta
        self.gam = gam  
        self.lam = lam  
        self.alp = alp  

    def __call__(self, model, x, edge_index, target, **kwargs):
        device = x.device
        num_nodes = x.size(0)
        
        explainer_model = ExplainModelGraphPyG(num_nodes=num_nodes, base_model=model).to(device)
        
        data_dict = {'x': x, 'edge_index': edge_index, 'y': target}
        data_dict.update(kwargs)
        data = Data.from_dict(data_dict).to(device)
        
        final_edge_mask = self._train(explainer_model, data)
        
        return CocaExplanation(edge_mask=final_edge_mask.cpu())

    def _train(self, explainer_model, data):
        optimizer = optim.AdamW([explainer_model.adj_mask], lr=self.lr, weight_decay=1e-4)
        
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-6
        )
        
        # Freeze base_model
        for param in explainer_model.base_model.parameters():
            param.requires_grad = False
        
        with torch.no_grad():
            x = data.x
            combined_edge_index = data.edge_index
            data_dict = data.to_dict()
            data_dict.pop('x', None)
            data_dict.pop('edge_index', None)
            original_prediction = explainer_model.base_model(x, combined_edge_index, **data_dict)

        best_loss = float('inf')
        patience_counter = 0
        best_model_state = None

        progress_bar = tqdm(range(self.epochs), desc="Coca Explaining", leave=False)
        for epoch in progress_bar:
            explainer_model.train()
            optimizer.zero_grad()
            
            pred1, pred2, factual_edge_weight = explainer_model(data)
            
            loss, l1_norm, bpr1_loss, bpr2_loss = explainer_model.loss(
                pred1, pred2, factual_edge_weight, original_prediction,
                gam=self.gam, lam=self.lam, alp=self.alp
            )

            loss.backward()
            
            torch.nn.utils.clip_grad_norm_([explainer_model.adj_mask], max_norm=1.0)
            
            optimizer.step()
            scheduler.step(loss.item())
            
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'L1': f'{l1_norm.item():.2f}',
                'BPR1': f'{bpr1_loss.item():.3f}',
                'BPR2': f'{bpr2_loss.item():.3f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })

            if loss.item() < best_loss - self.min_delta:
                best_loss = loss.item()
                patience_counter = 0
                best_model_state = explainer_model.state_dict().copy()
            else:
                patience_counter += 1
            
            if patience_counter >= self.patience:
                break
        
        # Unfreeze base_model
        for param in explainer_model.base_model.parameters():
            param.requires_grad = True

        if best_model_state:
            explainer_model.load_state_dict(best_model_state)
        
        explainer_model.eval()
        with torch.no_grad():
            final_edge_mask = explainer_model.get_masked_edge_weight(data.edge_index)
        
        return final_edge_mask