#!/usr/bin/env python3
"""Score the model on your own recordings.

Name each file after the emotion you acted, for example happy_1.wav,
angry_2.wav, sad_tired.wav, put them in one folder and run:

    python scripts/test_my_voice.py my_recordings/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ser import audio  # noqa: E402
from ser.config import EMOTIONS  # noqa: E402
from ser.predict import NoSpeechError, Recogniser  # noqa: E402


def main(folder):
    recogniser = Recogniser()
    right = total = 0
    for path in sorted(Path(folder).glob("*")):
        expected = path.stem.split("_")[0].lower()
        if expected not in EMOTIONS or path.suffix.lower() not in {".wav", ".flac", ".ogg", ".mp3"}:
            continue
        try:
            result = recogniser.predict(audio.load(path))
        except NoSpeechError as err:
            print(f"{path.name:30s} skipped: {err}")
            continue
        hit = result["emotion"] == expected
        right += hit
        total += 1
        print(f"{path.name:30s} {result['emotion']:10s} {result['confidence']:4.0%}"
              f"  {'ok' if hit else 'wrong'}")

    if not total:
        raise SystemExit(f"No files named like <emotion>_1.wav in {folder}. "
                         f"Emotions: {', '.join(EMOTIONS)}")
    print(f"\n{right} of {total} correct ({right / total:.0%}). "
          f"Guessing would get about {1 / len(EMOTIONS):.0%}.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
