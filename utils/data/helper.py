import glob
import pickle
import subprocess
import shutil

import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer
import os
from os import listdir
from os.path import isfile, join
from ..functions import parse


def read(path, json_file):
    """
    :param path: str
    :param json_file: str
    :return DataFrame
    """
    return pd.read_json(path + json_file)


def get_ratio(dataset, ratio):
    approx_size = int(len(dataset) * ratio)
    return dataset[:approx_size]


def get_len_file(dataset, len_file):
    return dataset[:len_file]


def load(path, pickle_file, ratio=1):
    dataset = pd.read_pickle(os.path.join(path, pickle_file))
    dataset.info(memory_usage='deep')
    if ratio < 1:
        dataset = get_ratio(dataset, ratio)

    return dataset


def write(data_frame: pd.DataFrame, path, file_name):
    data_frame.to_pickle(os.path.join(path, file_name))


def save_split_indices(indices_map, path, file_name='split_idx.pkl'):
    with open(os.path.join(path, file_name), 'wb') as f:
        pickle.dump(indices_map, f)


def load_split_indices(path, file_name='split_idx.pkl'):
    with open(os.path.join(path, file_name), 'rb') as f:
        return pickle.load(f)


def apply_filter(data_frame: pd.DataFrame, filter_func):
    return filter_func(data_frame)


def rename(data_frame: pd.DataFrame, old, new):
    return data_frame.rename(columns={old: new})


def tokenize(data_frame: pd.DataFrame):
    data_frame["tokens"] = data_frame["func"].apply(parse.tokenizer)
    # Change column name
    # data_frame.rename(columns={"func": "tokens"}, inplace=True)
    # Keep just the tokens
    return data_frame[["tokens", "func"]]


def count_tokens(code_text):
    return len(parse.tokenizer(code_text))


def to_files(data_frame: pd.DataFrame, out_path):
    # path = f"{self.out_path}/{self.dataset_name}/"
    os.makedirs(out_path)

    for idx, row in data_frame.iterrows():
        file_name = f"{idx}.c"
        with open(os.path.join(out_path, file_name), 'w') as f:
            f.write(row.func)


def create_with_index(data, columns):
    data_frame = pd.DataFrame(data, columns=columns)
    data_frame.index = list(data_frame["Index"])

    return data_frame


def inner_join_by_index(df1, df2):
    return pd.merge(df1, df2, left_index=True, right_index=True)


def check_file_exists(file_path):
    return os.path.isfile(file_path)


def get_directory_files(directory):
    return [os.path.basename(file) for file in glob.glob(f"{directory}/*.pkl")]


def loads(data_sets_dir, len_file=None):
    data_sets_files = sorted([f for f in listdir(data_sets_dir) if isfile(join(data_sets_dir, f))])

    if len_file is not None:
        data_sets_files = get_len_file(data_sets_files, len_file)

    dataset = load(data_sets_dir, data_sets_files[0])
    data_sets_files.remove(data_sets_files[0])

    for ds_file in data_sets_files:
        dataset = pd.concat([dataset, load(data_sets_dir, ds_file)])

    dataset = dataset.reset_index(drop=True)
    return dataset


def clean(data_frame: pd.DataFrame):
    return data_frame.drop_duplicates(subset="func", keep=False)


def drop(data_frame: pd.DataFrame, keys):
    for key in keys:
        del data_frame[key]


def slice_frame(data_frame: pd.DataFrame, size: int):
    data_frame_size = len(data_frame)
    return data_frame.groupby(np.arange(data_frame_size) // size)

def check_split_exists(split_dir):
    return os.path.isfile(os.path.join(split_dir, 'split_idx.pkl'))

def convert_pt_to_hf(finetune_file, out, model_config):
    if not os.path.exists(finetune_file):
        raise FileNotFoundError(f"Checkpoint {finetune_file} not found!")

    if model_config is None:
        raise ValueError("model_config must be provided to convert_pt_to_hf")

    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)

    # Instantiate the configured classifier and load weights
    classifier_cls = model_config['classifier_class']
    model_name = model_config['model_name']
    tokenizer_name = model_config['tokenizer_name']

    model = classifier_cls(model_name=model_name, num_classes=2, device=None)
    state_dict = torch.load(finetune_file, map_location="cpu")
    model.load_state_dict(state_dict)

    # Save backbone and tokenizer in HF format
    model.backbone.save_pretrained(out)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.save_pretrained(out)
    
def get_best_gpu():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free",
         "--format=csv,noheader,nounits"],
        stdout=subprocess.PIPE, text=True
    )
    gpus = []
    for line in result.stdout.strip().split("\n"):
        parts = line.split(",")
        idx, total, used, free = [int(p.strip()) for p in parts]
        
        print("Tình trạng GPU hiện tại:")
        print(f"GPU {idx}: total={total} MB, used={used} MB, free={free} MB")
        
        gpus.append({"id": idx, "total": total, "used": used, "free": free})

    best_gpu = max(gpus, key=lambda x: x["free"])
    print("\nChọn GPU có nhiều VRAM trống nhất:", best_gpu["id"])
    return best_gpu["id"]