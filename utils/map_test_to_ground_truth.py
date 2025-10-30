import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import pandas as pd

import configs
from utils.data.helper import loads, check_split_exists
from utils.data.input import load_split_datasets, train_val_test_split
from transformers import AutoTokenizer


def read_json_array(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def merge_raw_jsons(raw_dir: str) -> pd.DataFrame:
    # Strictly require these three files
    required_files = [
        os.path.join(raw_dir, "train.json"),
        os.path.join(raw_dir, "valid.json"),
        os.path.join(raw_dir, "test.json"),
    ]

    missing = [p for p in required_files if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(
            "Missing required raw JSON files: " + ", ".join(missing)
        )

    candidates: List[str] = required_files

    if not candidates:
        raise FileNotFoundError(
            f"No raw json files found in {raw_dir}. Expected train/validation/test .json files."
        )

    frames: List[pd.DataFrame] = []
    for path in sorted(candidates):
        data = read_json_array(path)
        frames.append(pd.DataFrame(data))

    merged = pd.concat(frames, ignore_index=True)
    # Ensure required columns exist
    if "func" not in merged.columns:
        raise KeyError("Merged raw JSONs must contain a 'func' field")
    return merged


def build_prefix_index(df: pd.DataFrame, prefix_len: int) -> Dict[str, List[int]]:
    index: Dict[str, List[int]] = {}
    funcs = df["func"].astype(str)
    for i, f in enumerate(funcs):
        key = f[:prefix_len]
        index.setdefault(key, []).append(i)
    return index


def map_test_to_ground_truth(
    test_funcs: List[str], raw_df: pd.DataFrame, prefix_len: int
) -> Tuple[List[Optional[dict]], List[Tuple[int, str]]]:
    prefix_index = build_prefix_index(raw_df, prefix_len)
    matches: List[Optional[dict]] = []
    issues: List[Tuple[int, str]] = []  # (idx, reason)

    raw_funcs = raw_df["func"].astype(str).tolist()

    for idx, f in enumerate(test_funcs):
        prefix = (f or "")[:prefix_len]
        cand_idx = prefix_index.get(prefix, [])

        match_obj: Optional[dict] = None
        if len(cand_idx) == 1:
            match_obj = raw_df.iloc[cand_idx[0]].to_dict()
        elif len(cand_idx) > 1:
            # Disambiguate by full startswith on func
            for ci in cand_idx:
                if raw_funcs[ci].startswith(f):
                    match_obj = raw_df.iloc[ci].to_dict()
                    break
            # If still ambiguous, take the first candidate
            if match_obj is None:
                match_obj = raw_df.iloc[cand_idx[0]].to_dict()
                issues.append((idx, "ambiguous_prefix_multiple_matches"))
        else:
            # No candidate by prefix; try slower scan with startswith
            found = None
            for ci, rfunc in enumerate(raw_funcs):
                if rfunc.startswith(prefix):
                    found = ci
                    break
            if found is not None:
                match_obj = raw_df.iloc[found].to_dict()
                issues.append((idx, "prefix_not_indexed_but_found_by_scan"))
            else:
                match_obj = None
                issues.append((idx, "no_match"))

        matches.append(match_obj)

    return matches, issues


def create_ground_truth_all(
    test_input, raw_df: pd.DataFrame, prefix_len: int, out_path: str
) -> None:
    """Create ground truth for all test functions"""
    # Extract test functions
    test_funcs = test_input.dataset["func"].astype(str).tolist()
    print(f"Test size (all): {len(test_funcs)}")

    # Map by prefix
    matches, issues = map_test_to_ground_truth(test_funcs, raw_df, prefix_len)

    # Report issues summary
    num_no_match = sum(1 for _, r in issues if r == "no_match")
    num_ambiguous = sum(1 for _, r in issues if r == "ambiguous_prefix_multiple_matches")
    print(f"No-match: {num_no_match}, Ambiguous: {num_ambiguous}")

    # Save output
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(matches, f, ensure_ascii=False, indent=2)
    print("Saved:", out_path)

    # Also save a simple CSV report of issues (optional)
    if issues:
        report_path = os.path.splitext(out_path)[0] + "_issues.csv"
        pd.DataFrame(issues, columns=["test_index", "reason"]).to_csv(report_path, index=False)
        print("Saved issues report:", report_path)


def create_ground_truth_128_tokens(
    test_input, raw_df: pd.DataFrame, prefix_len: int, out_path: str, model_type: str
) -> None:
    """Create ground truth for test functions with ≤128 tokens only (using transformer tokenizer)"""
    # Get tokenizer for accurate token counting
    model_config = configs.MODEL_CONFIGS[model_type]
    tokenizer = AutoTokenizer.from_pretrained(model_config['tokenizer_name'])
    print(f"Using tokenizer: {model_config['tokenizer_name']}")

    # Extract test functions
    test_funcs = test_input.dataset["func"].astype(str).tolist()
    print(f"Test size (all): {len(test_funcs)}")

    # Filter functions with <= 128 tokens (using transformer tokenizer)
    test_funcs_128 = []
    test_indices_128 = []  # Keep track of original indices

    print("Filtering functions with ≤128 tokens using transformer tokenizer...")
    for idx, func in enumerate(test_funcs):
        # Count tokens exactly as transformer would see (including special tokens if any)
        tokens = tokenizer.encode(func, add_special_tokens=True)
        token_count = len(tokens)

        if token_count <= 128:
            test_funcs_128.append(func)
            test_indices_128.append(idx)

    print(f"Test size (≤128 tokens): {len(test_funcs_128)}")

    # Map by prefix (for filtered set)
    matches, issues = map_test_to_ground_truth(test_funcs_128, raw_df, prefix_len)
    print(f"Matches: {len(matches)}")
    print(f"Issues: {len(issues)}")

    # Report issues summary
    num_no_match = sum(1 for _, r in issues if r == "no_match")
    num_ambiguous = sum(1 for _, r in issues if r == "ambiguous_prefix_multiple_matches")
    print(f"No-match: {num_no_match}, Ambiguous: {num_ambiguous}")

    # Save output
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(matches, f, ensure_ascii=False, indent=2)
    print("Saved:", out_path)

    # Also save a simple CSV report of issues (optional)
    if issues:
        report_path = os.path.splitext(out_path)[0] + "_issues.csv"
        pd.DataFrame(issues, columns=["test_index", "reason"]).to_csv(report_path, index=False)
        print("Saved issues report:", report_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Map current split test set to raw ground truth by function prefix"
    )
    parser.add_argument(
        "--input-name",
        dest="input_name",
        default="input",
        help="Name of folder inside PATHS.input containing input PKLs (same as run.py)",
    )
    parser.add_argument(
        "--raw-dir",
        dest="raw_dir",
        default="data/raw",
        help="Directory containing merged raw JSON files (train/validation/test .json)",
    )
    parser.add_argument(
        "--prefix-len",
        dest="prefix_len",
        type=int,
        default=100,
        help="Prefix length used for startswith matching",
    )
    parser.add_argument(
        "--mode",
        dest="mode",
        choices=["all", "128_tokens"],
        default="all",
        help="Mode: 'all' for all test functions, '128_tokens' for functions with ≤128 tokens only",
    )
    parser.add_argument(
        "--model-type",
        dest="model_type",
        default="graphcodebert",
        choices=["graphcodebert", "codebert", "codet5p", "codet5p-770m"],
        help="Model type to get tokenizer for accurate token counting",
    )
    parser.add_argument(
        "--out",
        dest="out_path",
        default="workspace/test_ground_truth.json",
        help="Output JSON file with ground-truth objects aligned to test set",
    )

    args = parser.parse_args()

    PATHS = configs.Paths()
    split_dir = PATHS.split
    input_path = os.path.join(PATHS.input, args.input_name)

    # Load full dataset (DataFrame)
    print("Load input pkl file from:", input_path)
    input_dataset_df = loads(input_path, len_file=None)

    # Load splits
    if check_split_exists(split_dir):
        print("Loading existing split indices…")
        _, _, test_input, _, _ = load_split_datasets(split_dir, input_dataset_df, max_length=128)
    else:
        print("Split indices missing; creating new ones (will not match past runs)")
        _, _, test_input, _, _ = train_val_test_split(input_dataset_df, save_path=split_dir, max_length=128)

    # Merge raw JSONs
    raw_df = merge_raw_jsons(args.raw_dir)
    print(f"Merged raw size: {len(raw_df)}")

    # Choose mode and call appropriate function
    if args.mode == "all":
        # Use provided output path
        create_ground_truth_all(test_input, raw_df, args.prefix_len, args.out_path)
    elif args.mode == "128_tokens":
        # Auto-add suffix for 128_tokens mode
        if not args.out_path.endswith("_128_tokens.json"):
            out_path_128 = args.out_path.replace('.json', '_128_tokens.json')
        else:
            out_path_128 = args.out_path
        create_ground_truth_128_tokens(test_input, raw_df, args.prefix_len, out_path_128, args.model_type)


if __name__ == "__main__":
    main()


