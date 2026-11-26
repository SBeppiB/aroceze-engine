"""Dataset V2 (phoneme sequences): generate + validate. Procedural audio only.

Usage:
    python examples/generate_dataset_v2.py --preset small --output dataset_v2_small --validate
    python examples/generate_dataset_v2.py --preset full     --output dataset_v2_full      --validate
    python examples/generate_dataset_v2.py --preset stage_b --output dataset_v2_stage_b  --validate
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from aroceze.dataset_v2 import generate_dataset_v2
from aroceze.validate import validate_dataset_v2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["small", "full", "stage_b"], default="small")
    ap.add_argument("--output", default="dataset_v2_small")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    summary = generate_dataset_v2(args.output, preset=args.preset, overwrite=args.overwrite)
    print(json.dumps(summary, indent=2))
    if args.validate:
        report = validate_dataset_v2(args.output)
        print(f"validation ok={report.ok} checked={report.checked} failures={len(report.failures)}")
        for f in report.failures[:20]:
            print(f"FAIL {f['file']}: {f['reason']}")
        if report.coverage:
            print("coverage:", json.dumps(report.coverage, indent=2)[:2000])
        if not report.ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
