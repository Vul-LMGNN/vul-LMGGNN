import pandas as pd
import json

# Load the data to check sample 1113
df = pd.read_pickle('data/input/0_cpg_input.pkl')
sample_idx = 1113

# Check if this index exists
if sample_idx < len(df):
    sample = df.iloc[sample_idx]
    print(f'Sample {sample_idx}:')
    print(f'Target: {sample["target"]}')
    print(f'Vulnerable lines: {sample["vulnerable_lines"]}')
    
    # Check function length
    func_lines = sample['func'].split('\n')
    print(f'Function has {len(func_lines)} lines')
    
    # Check if vulnerable lines exceed function length
    vul_lines = sample['vulnerable_lines']
    if isinstance(vul_lines, list):
        max_vul_line = max(vul_lines) if vul_lines else 0
        print(f'Max vulnerable line: {max_vul_line}')
        print(f'Vulnerable lines > function length: {max_vul_line > len(func_lines)}')
        
        # Show first few lines of function
        print(f'\nFirst 10 lines of function:')
        for i, line in enumerate(func_lines[:10]):
            print(f'{i+1:3d}: {line}')
        
        # Show vulnerable lines
        print(f'\nVulnerable lines: {vul_lines}')
        print(f'Vulnerable lines count: {len(vul_lines)}')
        
        for line_num in vul_lines[:10]:  # Show first 10
            if 1 <= line_num <= len(func_lines):
                print(f'Line {line_num}: {func_lines[line_num-1]}')
            else:
                print(f'Line {line_num}: OUT OF RANGE (function has {len(func_lines)} lines)')
else:
    print(f'Sample {sample_idx} not found in dataset')
