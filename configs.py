import json
import torch
from models.BERT import BertClassifier
from models.CodeT5p import CodeT5pClassifier


class Config(object):
    def __init__(self, config, file_path="configs.json"):
        with open(file_path) as config_file:
            self._config = json.load(config_file)
            self._config = self._config.get(config)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_property(self, property_name):
        return self._config.get(property_name)

    def get_device(self):
        return self.device

    def all(self):
        return self._config


class Create(Config):
    def __init__(self):
        super().__init__('create')

    @property
    def filter_column_value(self):
        return self.get_property('filter_project')

    @property
    def slice_size(self):
        return self.get_property('slice_size')

    @property
    def joern_cli_dir(self):
        return self.get_property('joern_cli_dir')


class Data(Config):
    def __init__(self, config):
        super().__init__(config)

    @property
    def cpg(self):
        return self.get_property('cpg')

    @property
    def raw(self):
        return self.get_property('raw')

    @property
    def input(self):
        return self.get_property('input')

    @property
    def model(self):
        return self.get_property('model')

    @property
    def tokens(self):
        return self.get_property('tokens')

    @property
    def split(self):
        return self.get_property('split')


class Paths(Data):
    def __init__(self):
        super().__init__('paths')

    @property
    def joern(self):
        return self.get_property('joern')


class Files(Data):
    def __init__(self):
        super().__init__('files')

    @property
    def tokens(self):
        return self.get_property('tokens')


class Embed(Config):
    def __init__(self):
        super().__init__('embed')

    @property
    def nodes_dim(self):
        return self.get_property('nodes_dim')

    @property
    def edge_type(self):
        return self.get_property('edge_type')


class Process(Config):
    def __init__(self):
        super().__init__('process')

    @property
    def epochs(self):
        return self.get_property('epochs')

    @property
    def patience(self):
        return self.get_property('patience')

    @property
    def batch_size(self):
        return self.get_property('batch_size')

    @property
    def dataset_ratio(self):
        return self.get_property('dataset_ratio')

    @property
    def shuffle(self):
        return self.get_property('shuffle')
    
    @property
    def model_chose(self):
        return self.get_property('model_chose')


class BertGGNN(Config):
    def __init__(self):
        super().__init__('bertggnn')

    @property
    def learning_rate(self):
        return self.get_property('learning_rate')

    @property
    def weight_decay(self):
        return self.get_property('weight_decay')

    @property
    def loss_lambda(self):
        return self.get_property('loss_lambda')

    @property
    def finetune_file(self):
        return self.get_property('finetune_file')

    @property
    def hugging_path(self):
        return self.get_property('hugging_path')

    @property
    def model(self):
        return self.get_property('model')

# Model configurations
MODEL_CONFIGS = {
    'graphcodebert': {
        'model_name': './models_cache/graphcodebert',
        'tokenizer_name': 'microsoft/graphcodebert-base',
        'classifier_class': BertClassifier,
        'finetune_suffix': 'graphcodebert'
    },
    'codebert': {
        'model_name': 'microsoft/codebert-base',
        'tokenizer_name': 'microsoft/codebert-base',
        'classifier_class': BertClassifier,
        'finetune_suffix': 'codebert'
    },
    'codet5p': {
        'model_name': './models_cache/codet5p-220m',
        'tokenizer_name': 'Salesforce/codet5p-220m',
        'classifier_class': CodeT5pClassifier,
        'finetune_suffix': 'codet5p'
    },
    'codet5p-770m': {
        'model_name': './models_cache/codet5p-770m',
        'tokenizer_name': 'Salesforce/codet5p-770m',
        'classifier_class': CodeT5pClassifier,
        'finetune_suffix': 'codet5p_770m'
    }
}