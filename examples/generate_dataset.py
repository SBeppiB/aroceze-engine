"""Generate a synthetic Aroceze dataset. Purely procedural audio.

Usage:
    python examples/generate_dataset.py --preset small  --output dataset
    python examples/generate_dataset.py --preset full   --output dataset --validate
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from aroceze.dataset import full_spec, generate_dataset, small_spec
from aroceze.validate import validate_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["small", "full"], default="small")
    ap.add_argument("--output", default="dataset")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-render even if files already exist")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    spec = small_spec() if args.preset == "small" else full_spec()
    summary = generate_dataset(args.output, spec, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))
    if args.validate:
        report = validate_dataset(args.output)
        print(f"validation ok={report.ok} checked={report.checked} "
              f"failures={len(report.failures)} dup_groups={len(report.duplicate_groups)}")
        for f in report.failures[:20]:
            print(f"FAIL {f['file']}: {f['reason']}")
        if not report.ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
