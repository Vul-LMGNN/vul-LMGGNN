import argparse
import json
import os
import pickle


def load_split_pkl(pkl_path: str) -> dict:
    with open(pkl_path, 'rb') as f:
        return pickle.load(f)


def to_index_split_map(indices_map: dict) -> dict:
    index_to_split = {}
    for split_name, indices in indices_map.items():
        if split_name == "short" or split_name == "long":
            continue
        if split_name == "val":
            split_name = "valid"
        for idx in indices:
            index_to_split[str(int(idx))] = split_name
    return index_to_split


def main():
    parser = argparse.ArgumentParser(description='Convert split_idx.pkl to splits_reveal.json')
    parser.add_argument('--input', type=str, default='data/split/split_idx.pkl', help='Path to split_idx.pkl')
    parser.add_argument('--output', type=str, default=None, help='Output JSON path (default: same dir/splits_reveal.json)')
    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    if args.output is None:
        out_dir = os.path.dirname(input_path)
        output_path = os.path.join(out_dir, 'splits_reveal.json')
    else:
        output_path = os.path.abspath(args.output)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    indices_map = load_split_pkl(input_path)
    index_to_split = to_index_split_map(indices_map)

    with open(output_path, 'w') as f:
        json.dump(index_to_split, f, indent=2)

    print(f"Wrote splits JSON to: {output_path}")


if __name__ == '__main__':
    main()


