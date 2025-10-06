"""
Inspect and export contents of split_idx.pkl (a dict of index lists).

Usage examples:
  # Preview keys and counts (default path data/split/split_idx.pkl)
  python temp/inspect_split_idx.py

  # Preview first 20 indices of the 'test' split
  python temp/inspect_split_idx.py -k test -n 20

  # Export 'train' indices to CSV
  python temp/inspect_split_idx.py -k train -o temp/train_indices.csv

Notes:
  - split_idx.pkl is a dict with keys: train, val, test, short, long
  - Each value is a list of original DataFrame indices
"""

from __future__ import annotations

import argparse
import os
import sys
import csv
import pickle
from typing import Dict, List, Any


DEFAULT_INPUT = os.path.join("data", "split", "split_idx.pkl")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect and export contents of split_idx.pkl (dict of index lists)."
    )
    parser.add_argument(
        "-i",
        "--input",
        default=DEFAULT_INPUT,
        help="Path to split_idx.pkl. Default: %(default)s",
    )
    parser.add_argument(
        "-k",
        "--key",
        choices=["train", "val", "test", "short", "long"],
        help="Specific split key to preview/export. If omitted, only overview is shown.",
    )
    parser.add_argument(
        "-n",
        "--rows",
        type=int,
        default=20,
        help="Number of items to preview from the selected key. Default: %(default)s",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Optional CSV path to export the selected key's indices (single column 'index').",
    )
    parser.add_argument(
        "--export-all",
        dest="export_all",
        help="Export all keys to a single CSV with columns 'key,index'",
    )
    return parser.parse_args()


def fail(msg: str, code: int = 1) -> "NoReturn":  # type: ignore[name-defined]
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(code)


def read_split_indices(path: str) -> Dict[str, List[Any]]:
    if not os.path.isfile(path):
        fail(f"File not found: {path}")
    try:
        with open(path, "rb") as f:
            obj = pickle.load(f)
    except Exception as e:
        fail(f"Failed to read pickle from '{path}': {e}")
    if not isinstance(obj, dict):
        fail(f"Expected a dict in '{path}', got {type(obj).__name__}")
    return obj  # type: ignore[return-value]


def print_overview(indices_map: Dict[str, List[Any]]) -> None:
    print("split_idx.pkl overview:")
    for key in ["train", "val", "test", "short", "long"]:
        value = indices_map.get(key)
        if value is None:
            print(f"  - {key}: MISSING")
        else:
            print(f"  - {key}: {len(value)} items")


def preview_key(indices_map: Dict[str, List[Any]], key: str, rows: int) -> None:
    value = indices_map.get(key)
    if value is None:
        fail(f"Key '{key}' not found. Available keys: {list(indices_map.keys())}")
    print(f"\nPreview '{key}' (first {rows} of {len(value)}):")
    for idx in value[: max(0, rows)]:
        print(idx)


def export_key(indices_map: Dict[str, List[Any]], key: str, out_csv: str) -> None:
    value = indices_map.get(key)
    if value is None:
        fail(f"Key '{key}' not found. Available keys: {list(indices_map.keys())}")
    out_dir = os.path.dirname(os.path.abspath(out_csv))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    try:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["index"])  # header
            for item in value:
                writer.writerow([item])
    except Exception as e:
        fail(f"Failed to write CSV to '{out_csv}': {e}")
    print(f"\nExported {len(value)} indices from '{key}' to '{out_csv}'.")


def export_all(indices_map: Dict[str, List[Any]], out_csv: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(out_csv))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    order = ["train", "val", "test", "short", "long"]
    total = 0
    try:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["key", "index"])  # header
            for key in order:
                values = indices_map.get(key) or []
                for item in values:
                    writer.writerow([key, item])
                total += len(values)
    except Exception as e:
        fail(f"Failed to write CSV to '{out_csv}': {e}")
    print(f"\nExported all keys to '{out_csv}' ({total} rows).")


def main() -> None:
    args = parse_args()
    indices_map = read_split_indices(args.input)

    print_overview(indices_map)

    if args.key:
        preview_key(indices_map, args.key, args.rows)
        if args.output:
            export_key(indices_map, args.key, args.output)
    if args.export_all:
        export_all(indices_map, args.export_all)


if __name__ == "__main__":
    main()


