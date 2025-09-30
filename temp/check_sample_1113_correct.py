import pandas as pd

# Check sample 1113 in the correct file
df = pd.read_pickle('data/input/11_cpg_input.pkl')
sample = df.loc[1113]

print('Sample 1113 in 11_cpg_input.pkl:')
print(f'Target: {sample["target"]}')
print(f'Vulnerable lines: {sample["vulnerable_lines"]}')
func_lines = sample['func'].split('\n')
print(f'Function length: {len(func_lines)}')

# Check if vulnerable lines make sense
func_lines = sample['func'].split('\n')
vul_lines = sample['vulnerable_lines']
print(f'\nVulnerable lines analysis:')
for line_num in vul_lines:
    if 1 <= line_num <= len(func_lines):
        print(f'Line {line_num}: {func_lines[line_num-1]}')
    else:
        print(f'Line {line_num}: OUT OF RANGE (function has {len(func_lines)} lines)')

# Check the function content
print(f'\nFunction content (first 30 lines):')
for i, line in enumerate(func_lines[:30]):
    print(f'{i+1:3d}: {line}')
