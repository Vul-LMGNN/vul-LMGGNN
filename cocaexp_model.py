import torch
import math

class ExplainModelGraph(torch.nn.Module):
    def __init__(self, graph, base_model, args):
        super(ExplainModelGraph, self).__init__()
        self.graph = graph
        self.num_nodes = len(self.graph.nodes())
        self.base_model = base_model
        self.args = args
        self.adj_mask = self.construct_adj_mask()
        # For masking diagonal entries
        self.diag_mask = torch.ones(self.num_nodes, self.num_nodes) - torch.eye(self.num_nodes)
        if self.args.gpu:
            self.diag_mask = self.diag_mask.cuda()

    def forward(self):
        masked_adj = self.get_masked_adj()
        # should be reversed in the future
        pred1 = self.base_model(self.graph, self.graph.ndata['feat'].float(), masked_adj)  # factual
        pred2 = self.base_model(self.graph, self.graph.ndata['feat'].float(),
                                self.graph.edata['weight'] - masked_adj)  # counterfactual
        return pred1, pred2

    def loss(self, pred1, pred2, ori_pred, gam, lam, alp):
        relu = torch.nn.ReLU()
        bpr1 = relu(gam + 0.5 - pred1)  # factual
        bpr2 = relu(gam + pred2 - 0.5)  # counterfactual
        masked_adj = self.get_masked_adj()
        L1 = torch.linalg.norm(masked_adj, ord=1)
        loss = L1 + lam * (alp * bpr1 + (1 - alp) * bpr2)
        return bpr1, bpr2, L1, loss

    def construct_adj_mask(self):
        mask = torch.nn.Parameter(torch.FloatTensor(self.num_nodes, self.num_nodes))
        std = torch.nn.init.calculate_gain("relu") * math.sqrt(
            2.0 / (self.num_nodes + self.num_nodes)
        )
        with torch.no_grad():
            mask.normal_(1.0, std)
        return mask

    def get_masked_adj(self):
        sym_mask = torch.sigmoid(self.adj_mask)
        sym_mask = (sym_mask + sym_mask.t()) / 2
        adj = self.graph.edata['weight']
        flatten_sym_mask = torch.reshape(sym_mask, (-1,))
        masked_adj = adj * flatten_sym_mask
        # masked_adj = masked_adj * self.diag_mask
        ''
        return masked_adj



class ExplainModelGraphPyG(torch.nn.Module):
    def __init__(self, num_nodes, base_model, args, combined_edge_index):
        super(ExplainModelGraphPyG, self).__init__()
        self.num_nodes = num_nodes
        self.base_model = base_model
        self.args = args
        self.combined_edge_index = combined_edge_index

        # Việc khởi tạo mask vẫn giữ nguyên, vì nó là thao tác trên tensor
        self.adj_mask = self.construct_adj_mask()
        
        # Mask để loại bỏ đường chéo (self-loops) nếu cần
        self.diag_mask = torch.ones(self.num_nodes, self.num_nodes) - torch.eye(self.num_nodes)
        if self.args.gpu:
            self.diag_mask = self.diag_mask.cuda()

    def forward(self, data):
        """
        Hàm forward trong PyG thường nhận vào một đối tượng `Data` 
        hoặc các tensor riêng lẻ như x, edge_index, edge_weight.
        """
        x, edge_index = data.x, self.combined_edge_index
        
        # Lấy trọng số cạnh gốc, nếu không có thì mặc định là 1
        original_edge_weight = data.edge_weight if data.edge_weight is not None else torch.ones(data.num_edges, device=x.device)

        # Lấy trọng số cạnh đã được "che" (lời giải thích)
        factual_edge_weight = self.get_masked_edge_weight(edge_index, original_edge_weight)

        # Trọng số phản thực tế (counterfactual) là phần còn lại
        counterfactual_edge_weight = original_edge_weight - factual_edge_weight
        
        # Gọi base_model với cú pháp PyG
        # Factual prediction: Chỉ dùng các cạnh quan trọng
        pred1 = self.base_model(x, edge_index, factual_edge_weight)
        
        # Counterfactual prediction: Dùng các cạnh không quan trọng
        pred2 = self.base_model(x, edge_index, counterfactual_edge_weight)
        
        # Trả về cả các dự đoán và trọng số đã được che để dùng trong hàm loss
        return pred1, pred2, factual_edge_weight

    def loss(self, pred1, pred2, factual_edge_weight, ori_pred, gam, lam, alp):
        """
        Hàm loss được sửa lại một chút để nhận trực tiếp factual_edge_weight
        thay vì phải tính toán lại.
        """
        relu = torch.nn.ReLU()
        bpr1 = relu(gam + 0.5 - pred1)  # factual
        bpr2 = relu(gam + pred2 - 0.5)  # counterfactual
        
        # L1 norm giờ được tính trên vector trọng số cạnh, hiệu quả hơn nhiều
        L1 = torch.linalg.norm(factual_edge_weight, ord=1)
        
        loss = L1 + lam * (alp * bpr1 + (1 - alp) * bpr2)
        return bpr1, bpr2, L1, loss

    def construct_adj_mask(self):
        """Hàm này không thay đổi vì nó chỉ làm việc với tensor."""
        mask = torch.nn.Parameter(torch.FloatTensor(self.num_nodes, self.num_nodes))
        std = torch.nn.init.calculate_gain("relu") * math.sqrt(
            2.0 / (self.num_nodes + self.num_nodes)
        )
        with torch.no_grad():
            mask.normal_(1.0, std)
        return mask

    def get_masked_edge_weight(self, edge_index, original_edge_weight):
        """
        Đây là phần thay đổi quan trọng nhất. Thay vì làm việc với ma trận kề
        dày đặc (dense), chúng ta sẽ lấy giá trị mask cho các cạnh hiện có.
        """
        # Tạo ma trận mask dày đặc với điểm số (0, 1) như cũ
        sym_mask = torch.sigmoid(self.adj_mask)
        sym_mask = (sym_mask + sym_mask.t()) / 2
        
        # --- THAY ĐỔI CỐT LÕI ---
        # Lấy ra các giá trị mask tương ứng với các cạnh có trong đồ thị
        # edge_index[0] là danh sách các node nguồn
        # edge_index[1] là danh sách các node đích
        # Đây là cách hiệu quả để áp dụng dense mask lên sparse graph trong PyG
        mask_values_for_edges = sym_mask[edge_index[0], edge_index[1]]
        
        # Nhân trọng số gốc với điểm số mask để có trọng số giải thích
        masked_weight = original_edge_weight * mask_values_for_edges
        
        return masked_weight