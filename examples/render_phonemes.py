"""Demo: isolated phonemes, syllables, phrase, renderer comparison.

Usage: python examples/render_phonemes.py [--output output/phonemes]
"""

import argparse
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from aroceze import render_melody, write_wav
from aroceze.phonemes import ALL_SYMBOLS
from aroceze.singing import Segment, render_phoneme, render_phrase, phrase_text, demo_phrase


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="output/phonemes")
    ap.add_argument("--sr", type=int, default=22050)
    args = ap.parse_args()
    out = pathlib.Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for symbol in ALL_SYMBOLS:
        write_wav(out / f"phoneme_{symbol}.wav",
                  render_phoneme(symbol, 0.5, sr=args.sr), args.sr)

    syllables = [
        Segment("k", 60, 0.12), Segment("a", 60, 0.30),
        Segment("s", 64, 0.30), Segment("a", 64, 0.30),
        Segment("t", 67, 0.12), Segment("i", 67, 0.40),
    ]
    write_wav(out / "syllables.wav", render_phrase(syllables, sr=args.sr), args.sr)

    write_wav(out / "phrase.wav", render_phrase(phrase_text(), sr=args.sr), args.sr)
    write_wav(out / "scale_new.wav", render_phrase(demo_phrase(), sr=args.sr), args.sr)
    write_wav(out / "scale_old.wav", render_melody(sr=args.sr), args.sr)

    print(f"wrote {len(list(out.glob('*.wav')))} WAVs to {out}/ in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
