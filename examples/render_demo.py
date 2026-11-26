"""Render a demo scale + one note of each vowel. Pure synthesis.

Usage: python examples/render_demo.py [--output output] [--sr 22050]
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from aroceze.audio import write_wav
from aroceze.hybrid import render_hybrid_note, render_melody
from aroceze.voice import VOWELS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="output")
    ap.add_argument("--sr", type=int, default=22050)
    args = ap.parse_args()
    pathlib.Path(args.output).mkdir(parents=True, exist_ok=True)
    write_wav(f"{args.output}/aroceze_scale.wav", render_melody(sr=args.sr), args.sr)
    for v in sorted(VOWELS):
        write_wav(f"{args.output}/aroceze_a4_{v}.wav",
                  render_hybrid_note(69, 0.6, v, sr=args.sr), args.sr)
    print(f"wrote scale + vowels to {args.output}/")


if __name__ == "__main__":
    main()
