import pandas as pd
from utils.data.helper import loads
import configs

# Check how data is loaded
PATHS = configs.Paths()
input_dataset = loads(PATHS.input)
print(f'input_dataset type: {type(input_dataset)}')
print(f'input_dataset shape: {input_dataset.shape}')
print(f'input_dataset columns: {input_dataset.columns.tolist()}')

# Check sample 1113
if 1113 in input_dataset.index:
    sample = input_dataset.loc[1113]
    print(f'\nSample 1113 from input_dataset:')
    print(f'Target: {sample["target"]}')
    print(f'Vulnerable lines: {sample["vulnerable_lines"]}')
    print(f'Vulnerable lines type: {type(sample["vulnerable_lines"])}')
    print(f'Vulnerable lines length: {len(sample["vulnerable_lines"]) if isinstance(sample["vulnerable_lines"], list) else "not a list"}')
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
            print(f'\nFound in {data_file}:')
            print(f'Target: {sample["target"]}')
            print(f'Vulnerable lines: {sample["vulnerable_lines"]}')
            break
