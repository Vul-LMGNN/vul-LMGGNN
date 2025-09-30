import json

# Check line_scores.json for sample 1113
with open('line_scores.json', 'r') as f:
    data = json.load(f)

# Find sample 1113
for item in data:
    if item.get('idx') == 1113:
        metrics = item.get('metrics', {})
        print(f'Sample 1113 from line_scores.json:')
        print(f'  gt_vulnerable_lines: {metrics.get("gt_vulnerable_lines", [])}')
        print(f'  gt_count: {len(metrics.get("gt_vulnerable_lines", []))}')
        print(f'  predicted_vulnerable_lines: {metrics.get("predicted_vulnerable_lines", [])}')
        print(f'  pred_count: {len(metrics.get("predicted_vulnerable_lines", []))}')
        print(f'  msp: {metrics.get("msp")}')
        print(f'  msr: {metrics.get("msr")}')
        print(f'  miou: {metrics.get("miou")}')
        break
