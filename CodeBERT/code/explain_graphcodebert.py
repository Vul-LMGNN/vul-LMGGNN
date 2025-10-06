import json
import time
import pickle
import sys
import os
import pandas as pd

# Add parent directory to path to import project modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import configs
from graphcodebert_explainer import GraphCodeBertExplainerModel, Arg
from lit_nlp.components import gradient_maps


start_time = time.time()


def get_data_from_project(num_samples=None):
    """Load all data from data/input/*.pkl files (same as explainer.py)"""
    
    # Load data files (same as explainer.py)
    data_files = [f for f in os.listdir('data/input') if f.endswith('.pkl')]
    data_files.sort()
    
    all_funcs = []
    all_labels = []
    
    # Process each file
    for file_idx, data_file in enumerate(data_files):
        df = pd.read_pickle(f'data/input/{data_file}')
        
        # Extract func and target columns
        all_funcs.extend(df["func"].tolist())
        all_labels.extend(df["target"].tolist())
    
    print(f"\nTotal samples loaded: {len(all_funcs)}")
    
    # Convert to XAI format
    input_data = []
    for i in range(len(all_funcs)):
        input_data.append({
            'sentence': all_funcs[i],
            'label': all_labels[i]
        })
        
        if num_samples and len(input_data) >= num_samples:
            break
    
    return input_data


if __name__ == "__main__":
    # Load data using project's data loading pipeline
    inputs = get_data_from_project(num_samples=1)  # Set num_samples=10 for testing
    
    # Initialize model and args
    args = Arg()
    
    # Load GraphCodeBERT model
    model = GraphCodeBertExplainerModel()
    model.load_model(args.model_path)
    print(f"Model loaded successfully!")
    
    # Initialize Integrated Gradients explainer
    ig = gradient_maps.IntegratedGradients()
        
    # Run XAI in batches
    ig_results = []
    batch_size = args.batch_size
    
    for i in range(0, len(inputs), batch_size):
        batch_end = min(i + batch_size, len(inputs))
        print(f"Processing batch {i} to {batch_end}...")
        
        batch_results = ig.run(inputs[i:batch_end], model, inputs)
        ig_results += batch_results
        
        print(f"Finished batch {i} to {batch_end}, total results: {len(ig_results)}")
    
    print(f"\nFinished all batches! Total results: {len(ig_results)}")
    

    # Convert to format compatible with notebook: 
    # token_grad_sentence should be an object with .tokens and .salience attributes
    import numpy as np
    from types import SimpleNamespace
    
    def compute_salience(token_grad):
        """Compute scalar salience from gradient vectors"""
        arr = np.array(token_grad)
        if arr.ndim == 1:
            return arr.tolist()
        # Use L2 norm per token (standard approach)
        return np.linalg.norm(arr, axis=1).tolist()

    converted_results = []
    for sample in ig_results:
        tokens = sample.get('tokens')
        grad = sample.get('token_grad_sentence')
        
        # Compute scalar salience per token
        salience = compute_salience(grad) if grad is not None else [0.0] * len(tokens)
        
        # Create object with .tokens and .salience attributes (like their format)
        token_grad_obj = SimpleNamespace(tokens=tokens, salience=salience)
        
        # Keep all fields but replace token_grad_sentence with object
        sample_out = dict(sample)
        sample_out['token_grad_sentence'] = token_grad_obj
        converted_results.append(sample_out)

    output_file = 'explanation_graphcodebert.pkl'
    output_dir = './results'
    os.makedirs(output_dir, exist_ok=True)
    pickle.dump(converted_results, open(output_file, 'wb'))
    pickle.dump(converted_results, open(f'{output_dir}/{output_file}', 'wb'))

    print(f"\nResults saved to:")
    print(f"  - {output_file}")
    print(f"  - {output_dir}/{output_file}")

    elapsed_time = time.time() - start_time
    print(f"\nTotal time elapsed: {elapsed_time:.2f} seconds")
    print("XAI Explanation Done!")


#------------ logic for mapping line score below ------------


