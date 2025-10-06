import sys
sys.path.append('.')
import pandas as pd
from utils.data.helper import loads
import configs

# Check how data is loaded
PATHS = configs.Paths()
input_dataset = loads(PATHS.input)
print(f'input_dataset type: {type(input_dataset)}')
print(f'input_dataset shape: {input_dataset.shape}')

# Check sample 1113
if 1113 in input_dataset.index:
    sample = input_dataset.loc[1113]
    vul_lines = sample["vulnerable_lines"]
    print(f'Sample 1113 vulnerable lines: {vul_lines}')
    print(f'Type: {type(vul_lines)}')
    print(f'Length: {len(vul_lines) if isinstance(vul_lines, list) else "not a list"}')
else:
    print('Sample 1113 not found in input_dataset')
    print(f'Available indices: {input_dataset.index.min()} to {input_dataset.index.max()}')
    
    # Check if it's in a different file
    import os
    data_files = [f for f in os.listdir('data/input') if f.endswith('.pkl')]
    for data_file in data_files:
        df = pd.read_pickle(f'data/input/{data_file}')
        if 1113 in df.index:
            sample = df.loc[1113]
            vul_lines = sample["vulnerable_lines"]
            print(f'Found in {data_file}:')
            print(f'Vulnerable lines: {vul_lines}')
            print(f'Type: {type(vul_lines)}')
            print(f'Length: {len(vul_lines) if isinstance(vul_lines, list) else "not a list"}')
            break
