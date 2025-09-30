"""
Export only the 'test' split samples to a JSON file.

Sources:
  - Dataset: configs.Paths().input (e.g., data/input/*.pkl merged via utils.data.helper.loads)
  - Split indices: data/split/split_idx.pkl (dict with key 'test')

Output:
  - Default: temp/test_set.json

Usage:
  python temp/export_test_json.py
  python temp/export_test_json.py -o temp/custom_test.json
"""

from __future__ import annotations

import argparse
import os
import sys
import json

# Ensure project root is on sys.path so we can import local modules when running from file
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pickle
import glob
import pandas as pd


DEFAULT_SPLIT_PKL = os.path.join("data", "split", "split_idx.pkl")
DEFAULT_OUTPUT = os.path.join("temp", "test_set.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export only the 'test' split samples to a JSON file."
    )
    parser.add_argument(
        "-I",
        "--input-dir",
        help="Directory containing input DataFrame pickles (*.pkl). Overrides configs.json paths.input if provided.",
    )
    parser.add_argument(
        "-s",
        "--split-pkl",
        default=DEFAULT_SPLIT_PKL,
        help="Path to split_idx.pkl (dict with indices). Default: %(default)s",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT,
        help="Path to write the JSON file. Default: %(default)s",
    )
    return parser.parse_args()


def fail(msg: str, code: int = 1) -> "NoReturn":  # type: ignore[name-defined]
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(code)


def main() -> None:
    args = parse_args()

    # Resolve input directory
    if args.input_dir:
        input_dir = args.input_dir
    else:
        # Load input dir from configs.json without importing project modules
        repo_root = PROJECT_ROOT
        configs_json_path = os.path.join(repo_root, "configs.json")
        try:
            with open(configs_json_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            input_dir = cfg["paths"]["input"]
        except Exception as e:
            fail(f"Failed to read input path from configs.json: {e}")

    # Merge all pickles in input_dir into a single DataFrame (like utils.data.helper.loads)
    try:
        pkl_files = sorted([p for p in os.listdir(input_dir) if p.lower().endswith('.pkl')])
        if not pkl_files:
            fail(f"No .pkl files found in input dir: {input_dir}")
        first = os.path.join(input_dir, pkl_files[0])
        dataset = pd.read_pickle(first)
        for p in pkl_files[1:]:
            df_more = pd.read_pickle(os.path.join(input_dir, p))
            dataset = pd.concat([dataset, df_more])
        dataset = dataset.reset_index(drop=True)
    except Exception as e:
        fail(f"Failed to load dataset from '{input_dir}': {e}")

    # Load split indices and select 'test'
    try:
        split_path = args.split_pkl if os.path.isfile(args.split_pkl) else DEFAULT_SPLIT_PKL
        with open(split_path, 'rb') as f:
            indices_map = pickle.load(f)
    except Exception as e:
        fail(f"Failed to read split indices: {e}")
    test_indices = indices_map.get("test")
    if not isinstance(test_indices, list) or len(test_indices) == 0:
        fail("No 'test' indices found in split_idx.pkl")

    # Slice dataset by indices and reset index for clean JSON
    test_df = dataset.loc[test_indices].reset_index(drop=True)

    # Ensure output directory exists
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # Convert to records and write JSON utf-8
    records = test_df.to_dict(orient="records")
    try:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False)
    except Exception as e:
        fail(f"Failed to write JSON to '{args.output}': {e}")

    print(f"Wrote {len(records)} test samples to '{args.output}'")


if __name__ == "__main__":
    main()


