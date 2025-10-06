import pandas as pd

# Load data
df = pd.read_pickle('data/input/0_cpg_input.pkl')

print("=== DATA STRUCTURE ANALYSIS ===")
print(f"Total samples: {len(df)}")
print(f"Columns: {df.columns.tolist()}")

# Check samples with vulnerable lines
vul_samples = df[df['vulnerable_lines'].apply(lambda x: len(x) > 0)]
print(f"\nSamples with vulnerable lines: {len(vul_samples)}")

if len(vul_samples) > 0:
    sample = vul_samples.iloc[0]
    print(f"\n=== FIRST VULNERABLE SAMPLE ===")
    print(f"Index: {vul_samples.index[0]}")
    print(f"Target: {sample['target']}")
    print(f"Vulnerable lines: {sample['vulnerable_lines']}")
    print(f"Node tokens count: {len(sample['node_tokens'])}")
    
    # Show first few node tokens
    print(f"\nFirst 3 node tokens:")
    for i, tokens in enumerate(sample['node_tokens'][:3]):
        print(f"  Node {i}: {tokens}")
    
    # Show function lines
    func_lines = sample['func'].split('\n')
    print(f"\nFunction has {len(func_lines)} lines")
    print("First 5 lines:")
    for i, line in enumerate(func_lines[:5]):
        print(f"  Line {i}: {line}")
    
    # Check if vulnerable lines make sense
    print(f"\nVulnerable lines analysis:")
    for line_num in sample['vulnerable_lines']:
        if 1 <= line_num <= len(func_lines):
            print(f"  Line {line_num}: {func_lines[line_num-1]}")
        else:
            print(f"  Line {line_num}: OUT OF RANGE (function has {len(func_lines)} lines)")

# Check node_tokens structure
print(f"\n=== NODE_TOKENS STRUCTURE ===")
sample = df.iloc[0]
print(f"Node tokens type: {type(sample['node_tokens'])}")
print(f"Node tokens length: {len(sample['node_tokens'])}")
print(f"First node tokens type: {type(sample['node_tokens'][0])}")
print(f"First node tokens content: {sample['node_tokens'][0]}")
