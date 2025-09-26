import torch
import torch.nn as nn
import os

from torch_geometric.nn import global_mean_pool
from torch_geometric.nn.conv import GatedGraphConv
from transformers import AutoModel, AutoTokenizer
from transformers import RobertaTokenizer, RobertaModel

from .GraphCodeBERT import GraphCodeBertClassifier
from .layers import encode_input


class BertGGCN(nn.Module):
    def __init__(self, gated_graph_conv_args, conv_args, emb_size, device, k=0.6, hugging_path=None, finetune_file=None):
        super(BertGGCN, self).__init__()
        
        self.in_proj = nn.Linear(emb_size, gated_graph_conv_args["out_channels"]).to(device)
        self.k = k
        self.ggnn = GatedGraphConv(**gated_graph_conv_args).to(device)
        self.nb_class = 1
        
        # if not os.path.exists(hugging_path):
        #     self.convert_pt_to_hf(finetune_file, hugging_path)
            
        # self.tokenizer = AutoTokenizer.from_pretrained(hugging_path)
        # self.bert_model = AutoModel.from_pretrained(hugging_path).to(device)

        self.tokenizer = RobertaTokenizer.from_pretrained("microsoft/codebert-base")
        self.bert_model = RobertaModel.from_pretrained("microsoft/codebert-base").to(device)
        
        self.feat_dim = self.bert_model.config.hidden_size
        self.classifier_bert = torch.nn.Linear(self.feat_dim, self.nb_class).to(device)

        self.classifier_ggnn = nn.Sequential(
            nn.Linear(gated_graph_conv_args["out_channels"], 128), 
            nn.ReLU(),
            nn.Dropout(0.5), 
            nn.Linear(128, 1) 
        ).to(device)
        self.device = device

    def convert_pt_to_hf(self, finetune_file, out):
        """Convert .pt checkpoint to Hugging Face format"""
        
        if not os.path.exists(finetune_file):
            raise FileNotFoundError(f"Checkpoint {finetune_file} not found!")
        
        # Create output directory
        os.makedirs(out, exist_ok=True)
        
        # Load model and checkpoint
        m = GraphCodeBertClassifier()
        state_dict = torch.load(finetune_file, map_location="cpu")
        m.load_state_dict(state_dict)
        
        # Save backbone in HF format
        m.backbone.save_pretrained(out)
        
        # Save tokenizer
        tokenizer = AutoTokenizer.from_pretrained("microsoft/graphcodebert-base")
        tokenizer.save_pretrained(out)

    def forward(self, data):
        # the DataLoader format
        # DataBatch(x=[1640, 101], edge_index=[2, 933], y=[8], func=[8], batch=[1640], ptr=[9])

        # if self.training:
        #     self.update_nodes(data)

        x, ast_edges, cfg_edges, cdg_edges, ddg_edges, func_text = data.x, data.ast_edge_index, data.cfg_edge_index, data.cdg_edge_index, data.ddg_edge_index, data.func
        x = self.in_proj(x)
        edge_index = torch.cat([ast_edges, cfg_edges, cdg_edges, ddg_edges], dim=1)
        x = self.ggnn(x, edge_index)
        graph_representation = global_mean_pool(x, data.batch)
        logit_ggnn = self.classifier_ggnn(graph_representation)

        input_ids, attention_mask = encode_input(func_text, self.tokenizer)
        cls_feats = self.bert_model(input_ids.to(self.device), attention_mask.to(self.device))[0][:, 0]
        cls_logit = self.classifier_bert(cls_feats.to(self.device))

        pred = (logit_ggnn + 1e-10) * self.k + cls_logit * (1 - self.k)
        # pred = torch.log(pred)

        return pred

    # def update_nodes(self, data):

    #     for n_id, node in data.x.items():
    #         # Get node's code
    #         node_code = node.get_code()
    #         tokenized_code = self.tokenizer(node_code, True)

    #         input_ids, attention_mask = encode_input(tokenized_code, self.tokenizer_bert)
    #         cls_feats = self.bert_model(input_ids.to("cuda"), attention_mask.to("cuda"))[0][:, 0]

    #         source_embedding = np.mean(cls_feats.cpu().detach().numpy(), 0)
    #         # The node representation is the concatenation of label and source embeddings
    #         embedding = np.concatenate((np.array([node.type]), source_embedding), axis=0)
    #         # print(node.label, node.properties.properties.get("METHOD_FULL_NAME"))
    #         data.x = embedding

    def save(self, path):
        print(path)
        torch.save(self.state_dict(), path)
        print("save!!!!!!")

    def load(self, path):
        self.load_state_dict(torch.load(path))

