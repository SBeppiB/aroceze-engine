"""Export an existing Dataset V2 to DiffSinger's acoustic raw-data layout."""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from aroceze.diffsinger import export_diffsinger_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Existing Dataset V2 directory")
    parser.add_argument("--output", required=True, help="DiffSinger raw-data output directory")
    args = parser.parse_args()
    try:
        result = export_diffsinger_dataset(args.input, args.output)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
