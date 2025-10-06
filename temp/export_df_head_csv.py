"""
Export the first N rows of a DataFrame (stored as a pickle) to a CSV.

Defaults:
- input: data/cpg/input/0_cpg_input.pkl
- rows: 20
- output: temp/df_head20.csv

Usage examples (bash):
  # Using uv and the local .venv
  # 1) Install deps and create .venv if needed
  #    uv sync
  # 2) Activate the .venv
  #    source .venv/bin/activate
  # 3) Run with defaults
  #    python temp/export_df_head_csv.py
  # 4) Or specify custom input/output
  #    python temp/export_df_head_csv.py -i data/cpg/input/1_cpg_input.pkl -o temp/sample.csv -n 20
"""

from __future__ import annotations

import argparse
import os
import sys
import pandas as pd


DEFAULT_INPUT = os.path.join("data", "input", "1_cpg_input.pkl")
DEFAULT_OUTPUT = os.path.join("temp", "df_head20.csv")
DEFAULT_ROWS = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the first N rows of a pickled pandas DataFrame to CSV."
    )
    parser.add_argument(
        "-i",
        "--input",
        default=DEFAULT_INPUT,
        help="Path to the input DataFrame pickle (.pkl). Default: %(default)s",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=DEFAULT_OUTPUT,
        help="Path to the output CSV file. Default: %(default)s",
    )
    parser.add_argument(
        "-n",
        "--rows",
        type=int,
        default=DEFAULT_ROWS,
        help="Number of rows to export from the head of the DataFrame. Default: %(default)s",
    )
    return parser.parse_args()


def fail(msg: str, code: int = 1) -> "NoReturn":  # type: ignore[name-defined]
    print(f"Error: {msg}", file=sys.stderr)
    sys.exit(code)


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.input):
        fail(f"Input file not found: {args.input}")

    if args.rows <= 0:
        fail("--rows must be a positive integer")

    try:
        df = pd.read_pickle(args.input)
    except Exception as e:
        fail(f"Failed to read pickle DataFrame from '{args.input}': {e}")

    head = df.head(args.rows)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    try:
        head.to_csv(args.output, index=False)
    except Exception as e:
        fail(f"Failed to write CSV to '{args.output}': {e}")

    print(
        f"Wrote {len(head)} rows to '{args.output}' from DataFrame of shape {tuple(df.shape)}"
    )


if __name__ == "__main__":
    main()
