from argparse import ArgumentParser
import json
import time
import pickle
import sys
import os
import pandas as pd

from transformers import AutoTokenizer
from graphcodebert_explainer import GraphCodeBertExplainerModel, Arg
from lit_nlp.components import gradient_maps

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

start_time = time.time()


def get_data_from_project(num_samples=1):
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
    parser: ArgumentParser = ArgumentParser()
    parser.add_argument('--model_path', type=str, default='workspace/part-2/finetune/graphcodebert_finetune.pt', help='Path to the trained model checkpoint')    
    arg_terminal = parser.parse_args()

    arg = Arg()
    arg.model_path = arg_terminal.model_path

    # Load GraphCodeBERT model
    model = GraphCodeBertExplainerModel()
    model.load_model(arg_terminal.model_path)
    print(f"Model loaded successfully!")

    inputs = get_data_from_project(num_samples=1)  # Set num_samples=10 for testing
    
    # Initialize Integrated Gradients explainer
    ig = gradient_maps.IntegratedGradients()
        
    # Run XAI in batches
    ig_results = []
    batch_size = arg.batch_size
    
    for i in range(0, len(inputs), batch_size):
        batch_end = min(i + batch_size, len(inputs))
        print(f"Processing batch {i} to {batch_end}...")
        
        batch_results = ig.run(inputs[i:batch_end], model, inputs)
        ig_results += batch_results
        
        print(f"Finished batch {i} to {batch_end}, total results: {len(ig_results)}")
    
    print(f"\nFinished all batches! Total results: {len(ig_results)}")
    
    # Save XAI results (ig_results already has correct format from LIT-NLP)
    output_file = 'explanation_graphcodebert.pkl'
    output_dir = './results'
    os.makedirs(output_dir, exist_ok=True)
    pickle.dump(ig_results, open(output_file, 'wb'))
    pickle.dump(ig_results, open(f'{output_dir}/{output_file}', 'wb'))

    print(f"\nResults saved to:")
    print(f"  - {output_file}")
    print(f"  - {output_dir}/{output_file}")

    elapsed_time = time.time() - start_time
    print(f"\nTotal time elapsed: {elapsed_time:.2f} seconds")
    print("XAI Explanation Done!")


    #------------ logic for mapping line score below ------------
    print("\n" + "="*80)
    print("MAPPING TOKEN GRADIENTS TO LINE SCORES...")
    print("="*80)
    
    # Initialize tokenizer (same as used in explainer)
    tokenizer = AutoTokenizer.from_pretrained('microsoft/graphcodebert-base')
    
    def get_max_match(original, start_index, tokens):
        """
        Find the position of token subsequence 'tokens' in 'original' starting from start_index
        
        Args:
            original: List of all tokens from the function
            start_index: Position to start searching from
            tokens: List of tokens from one line
            
        Returns:
            List of indices where tokens match in original
        """
        lo = len(original)
        lt = len(tokens)
        if lt == 0:
            return []
        
        for i in range(start_index, lo - lt + 1):
            found = True
            for j in range(lt):
                if original[i + j] != tokens[j]:
                    found = False
                    break
            if found:
                return list(range(i, i + lt))
        return []
    
    def calculate_score(scores, ids):
        """Sum the scores for given token indices"""
        return sum([scores[id] for id in ids]) if ids else 0.0
    
    # Load raw function data to get original code text
    all_raw_funcs = []
    all_raw_idxs = []
    data_files = [f for f in os.listdir('data/input') if f.endswith('.pkl')]
    data_files.sort()
    
    for data_file in data_files:
        df = pd.read_pickle(f'data/input/{data_file}')
        all_raw_funcs.extend(df["func"].tolist())
        # Try to get idx if exists, otherwise use sequential index
        if 'idx' in df.columns:
            all_raw_idxs.extend(df["idx"].tolist())
        else:
            all_raw_idxs.extend(range(len(all_raw_funcs) - len(df), len(all_raw_funcs)))
    
    # Map tokens to line scores
    line_score_results = []
    
    for sample_idx, explanation in enumerate(ig_results):
        if sample_idx >= len(all_raw_funcs):
            break
            
        func_text = all_raw_funcs[sample_idx]
        func_idx = all_raw_idxs[sample_idx]
        
        # Get tokens and salience from explanation
        explanation_tokens = explanation['token_grad_sentence'].tokens
        explanation_scores = explanation['token_grad_sentence'].salience
        
        # Build original tokenization (same as notebook)
        # Use encode_plus to properly handle truncation and avoid warnings
        encoded = tokenizer.encode_plus(
            func_text,
            add_special_tokens=True,
            max_length=400,  # 398 + <s> + </s>
            truncation=True,
            return_tensors=None
        )
        original_tokens = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
        
        # Check if tokens match (for debugging)
        if original_tokens != explanation_tokens:
            print(f"Warning: Token mismatch for sample {func_idx} (likely due to truncation)")
        
        # Split function into lines
        lines = func_text.split("\n")
        
        # Map each line to its token scores
        start_index = 1  # Start at 1 to skip <s> token
        lines_scores = []
        
        for line in lines:
            line_tokens = tokenizer.tokenize(line)
            
            # Find matching tokens in explanation
            ids = get_max_match(explanation_tokens, start_index, line_tokens)
            
            if ids:
                start_index = ids[-1] + 1
            
            # Calculate score for this line (convert to Python float for JSON)
            line_score = float(calculate_score(explanation_scores, ids))
            lines_scores.append(line_score)
        
        # Store result (convert idx to int for JSON)
        line_score_results.append({
            'idx': int(func_idx) if hasattr(func_idx, '__int__') else func_idx,
            'scores': lines_scores,
        })
        
        if (sample_idx + 1) % 100 == 0:
            print(f"Processed {sample_idx + 1}/{len(ig_results)} samples...")
    
    # Save line scores to JSON
    line_scores_file = 'line_scores_graphcodebert.json'
    with open(line_scores_file, 'w') as f:
        json.dump(line_score_results, f, indent=2)
    
    with open(f'{output_dir}/{line_scores_file}', 'w') as f:
        json.dump(line_score_results, f, indent=2)
    
    print(f"\n" + "="*80)
    print(f"LINE SCORE MAPPING COMPLETE!")
    print(f"Processed {len(line_score_results)} functions")
    print(f"Results saved to:")
    print(f"  - {line_scores_file}")
    print(f"  - {output_dir}/{line_scores_file}")


