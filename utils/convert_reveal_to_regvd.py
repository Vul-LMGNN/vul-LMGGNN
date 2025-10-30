#!/usr/bin/env python3
"""
Convert Reveal input data to REGVD format
Loads input pickle files, applies existing split indices, and creates REGVD-style JSONL files
"""

import os
import json
import pandas as pd
from utils.data.helper import loads, load_split_indices, check_split_exists
from utils.data.input import load_split_datasets


def convert_to_regvd_format(input_path, split_path, output_path, len_file=None):
    """
    Convert Reveal input data to REGVD format
    
    Args:
        input_path: Path to input pickle files directory
        split_path: Path to split indices directory  
        output_path: Path to output REGVD JSONL files
        len_file: Optional limit on number of input files to process
    """
    
    print("=" * 60)
    print("CONVERTING REVEAL DATA TO REGVD FORMAT")
    print("=" * 60)
    
    # 1. Load all input data
    print(f"\n1. Loading input data from: {input_path}")
    if len_file:
        print(f"   Limiting to first {len_file} files")
    
    input_dataset = loads(input_path, len_file)
    print(f"   Loaded {len(input_dataset)} samples")
    print(f"   Columns: {input_dataset.columns.tolist()}")
    
    # 2. Check if split exists, create if not
    print(f"\n2. Checking split indices at: {split_path}")
    if check_split_exists(split_path):
        print("   Found existing split indices, loading...")
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = load_split_datasets(
            split_path, input_dataset, max_length=128, model_config=None
        )
    else:
        print("   No existing split found, creating new split...")
        from utils.data.input import train_val_test_split
        train_dataset, val_dataset, test_dataset, test_short_dataset, test_long_dataset = train_val_test_split(
            input_dataset, shuffle=True, save_path=split_path, max_length=128, model_config=None
        )
    
    # 3. Create output directory
    os.makedirs(output_path, exist_ok=True)
    print(f"\n3. Output directory: {output_path}")
    
    # 4. Convert each split to REGVD format
    splits = {
        'train': train_dataset,
        'valid': val_dataset, 
        'test': test_dataset,
        'test_short': test_short_dataset,
        'test_long': test_long_dataset
    }
    
    for split_name, dataset in splits.items():
        print(f"\n4. Converting {split_name} split...")
        
        # Get the underlying DataFrame
        df = dataset.dataset if hasattr(dataset, 'dataset') else dataset
        
        # Convert to REGVD format
        regvd_data = []
        for idx, row in df.iterrows():
            regvd_item = {
                'func': row['func'],
                'target': int(row['target']),
                'dataset': 'Reveal',  # Set dataset name
                'idx': int(idx),      # Use original index
                'project': 'Unknown'  # Set project as Unknown since not available
            }
            regvd_data.append(regvd_item)
        
        # Save to JSONL file
        output_file = os.path.join(output_path, f'{split_name}.jsonl')
        with open(output_file, 'w', encoding='utf-8') as f:
            for item in regvd_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        print(f"   Saved {len(regvd_data)} samples to {output_file}")
        
        # Print sample statistics
        targets = [item['target'] for item in regvd_data]
        positive_count = sum(targets)
        negative_count = len(targets) - positive_count
        print(f"   Positive samples: {positive_count} ({positive_count/len(targets)*100:.1f}%)")
        print(f"   Negative samples: {negative_count} ({negative_count/len(targets)*100:.1f}%)")
    
    print(f"\n" + "=" * 60)
    print("CONVERSION COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    
    # Print summary
    total_samples = sum(len(splits[name].dataset if hasattr(splits[name], 'dataset') else splits[name]) 
                       for name in splits.keys())
    print(f"Total samples processed: {total_samples}")
    print(f"Output files created in: {output_path}")


def main():
    """Main function with default paths"""
    
    # Default paths
    input_path = "data/input"
    split_path = "data/split" 
    output_path = "workspace/regvd_data"
    
    # You can modify these paths or add command line arguments
    print("Converting Reveal data to REGVD format...")
    print(f"Input path: {input_path}")
    print(f"Split path: {split_path}")
    print(f"Output path: {output_path}")
    
    # Convert data
    convert_to_regvd_format(
        input_path=input_path,
        split_path=split_path, 
        output_path=output_path,
        len_file=None  # Set to a number to limit input files for testing
    )


if __name__ == "__main__":
    main()
