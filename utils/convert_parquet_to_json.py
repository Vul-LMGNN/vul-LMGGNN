import argparse
import json
import os
import pandas as pd
from typing import List


def convert_parquet_to_json(parquet_paths: List[str], output_dir: str | None = None) -> None:
    for parquet_path in parquet_paths:
        if not os.path.isfile(parquet_path):
            print(f"[skip] Not a file: {parquet_path}")
            continue

        base_dir = os.path.dirname(parquet_path)
        out_dir = output_dir or base_dir
        os.makedirs(out_dir, exist_ok=True)

        base_name = os.path.splitext(os.path.basename(parquet_path))[0]
        json_path = os.path.join(out_dir, f"{base_name}.json")

        print(f"[read] {parquet_path}")
        df = pd.read_parquet(parquet_path)

        # Write JSON (array of records) - sử dụng pandas.to_json để handle numpy types
        print(f"[write] {json_path}")
        df.to_json(json_path, orient="records", force_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Parquet files to JSON and JSONL")
    parser.add_argument(
        "paths",
        nargs="+",
        help="Parquet file paths to convert",
    )
    parser.add_argument(
        "--output-dir",
        dest="output_dir",
        default=None,
        help="Optional directory to write outputs to (defaults to same as input)",
    )
    args = parser.parse_args()

    convert_parquet_to_json(args.paths, args.output_dir)


if __name__ == "__main__":
    main()


