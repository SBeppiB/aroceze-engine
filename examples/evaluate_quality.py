"""Objective quality evaluation + listening WAV demos.

Usage: python examples/evaluate_quality.py [--output output/eval]
WAVs go to output/eval/ (listening demos; metrics are NOT perceptual QA).
"""

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from aroceze import render_phoneme, render_phrase, write_wav
from aroceze.evaluate import evaluate_all
from aroceze.singing import Segment

PITCHES = (55, 60, 69, 72, 79)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="output/eval")
    ap.add_argument("--sr", type=int, default=22050)
    args = ap.parse_args()
    out = pathlib.Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1) Vowel grid: every vowel at several pitches.
    for v in "aeiou":
        for m in PITCHES:
            write_wav(out / f"vowel_{v}_m{m}.wav", render_phoneme(v, 0.5, midi=m, sr=args.sr), args.sr)
    # 2) Isolated consonants.
    for c in "mns zfvlrhp btdkg".replace(" ", ""):
        write_wav(out / f"cons_{c}.wav", render_phoneme(c, 0.5, sr=args.sr), args.sr)
    # 3) Plosive closure vs burst emphasis (looped burst feel via repetition).
    for c in "ptk":
        events = [Segment(c, 69, 0.3), Segment("a", 69, 0.4)] * 2
        write_wav(out / f"plosive_{c}a.wav", render_phrase(events, sr=args.sr), args.sr)
    # 4) Transitions: sonorant-vowel glide + glide scale.
    write_wav(out / "transition_mama.wav",
              render_phrase([Segment("m", 69, 0.4), Segment("a", 64, 0.4),
                             Segment("m", 67, 0.4), Segment("a", 69, 0.5)], sr=args.sr), args.sr)
    write_wav(out / "glide_scale.wav",
              render_phrase([Segment("a", m, 0.35) for m in (60, 62, 64, 67, 69, 72)], sr=args.sr), args.sr)
    # 5) Short phrase with dynamics.
    phrase = [Segment("k", 60, 0.12), Segment("a", 60, 0.35, 0.8),
              Segment("m", 64, 0.15), Segment("a", 64, 0.35, 1.0),
              Segment("k", 69, 0.12), Segment("a", 69, 0.45, 0.9)]
    write_wav(out / "phrase.wav", render_phrase(phrase, sr=args.sr), args.sr)

    report = evaluate_all(sr=args.sr)
    (out / "eval_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {len(list(out.glob('*.wav')))} eval WAVs to {out}/ in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
