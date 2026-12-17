#!/usr/bin/env python3
"""Classify the emotion in one or more audio files.

    python predict.py samples/*.wav
    python predict.py interview.wav --timeline
"""
import argparse
import json
import sys

from ser import audio
from ser.predict import NoSpeechError, Recogniser


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="wav, flac, ogg or mp3")
    parser.add_argument("--arch", choices=["cnn", "lstm", "cnn_lstm"])
    parser.add_argument("--timeline", action="store_true",
                        help="show each 3 second window of long recordings")
    parser.add_argument("--json", action="store_true", help="machine readable output")
    args = parser.parse_args()

    recogniser = Recogniser(args.arch)
    results, failed = {}, False

    for path in args.files:
        try:
            result = recogniser.predict(audio.load(path))
        except (NoSpeechError, OSError, RuntimeError) as err:
            print(f"{path}: {err}", file=sys.stderr)
            failed = True
            continue
        result.pop("mfcc")
        results[path] = result
        if args.json:
            continue

        note = "  (not sure)" if result["uncertain"] else ""
        print(f"\n{path}\n  {result['emotion']}  {result['confidence']:.0%}{note}")
        ranked = sorted(result["probabilities"].items(), key=lambda kv: -kv[1])
        for emotion, p in ranked:
            print(f"    {emotion:10s} {p:6.1%}  {'#' * round(p * 30)}")
        if args.timeline:
            for w in result["timeline"]:
                print(f"    {w['start']:6.1f}s - {w['end']:5.1f}s  "
                      f"{w['emotion']:10s} {w['confidence']:.0%}")

    if args.json:
        print(json.dumps(results, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
