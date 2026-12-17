#!/usr/bin/env python3
"""Download RAVDESS (speech), TESS and EMO-DB into data/. About 1.3 GB.

The audio is fetched from public GitHub copies, pinned to a fixed commit, and
only the .wav folders are downloaded. Needs git. The official sources are
listed in the README if you would rather get the files there: put them
anywhere under data/ and skip this script.

    python scripts/download_data.py            # everything
    python scripts/download_data.py ravdess    # just one set
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ser import datasets  # noqa: E402
from ser.config import DATA_DIR  # noqa: E402

SOURCES = {
    "ravdess": ("https://github.com/younesslanda/Speech-Emotion-Recognition.git",
                "c42e60891a5342b9c3e49a723af12d1ceae8452d",
                "/feature-extraction/ravdess/Actor_*/*.wav", 1440),
    "tess": ("https://github.com/srilav/audioml.git",
             "fa5e190dab3c0975b3c517057da2e81558ad0009",
             "/TESS_Toronto_emotional_speech_set_data/", 2800),
    "emodb": ("https://github.com/x4nth055/emotion-recognition-using-speech.git",
              "00ffe2a5fbfd0b4caa1637b1e9180711203dbebd",
              "/data/emodb/wav/", 454),   # without the 81 "boredom" clips
}


def git(folder, *args):
    subprocess.run(["git", "-C", str(folder), *args], check=True)


def fetch(name):
    url, commit, pattern, expected = SOURCES[name]
    folder = DATA_DIR / f"{name}_repo"
    have = sum(c.corpus == name for c in datasets.scan(folder)) if folder.exists() else 0
    if have >= expected:
        print(f"{name}: already there ({have} clips)")
        return

    print(f"{name}: downloading...")
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / ".git").exists():
        git(folder, "init", "-q")
        git(folder, "remote", "add", "origin", url)
    git(folder, "sparse-checkout", "set", "--no-cone", pattern)
    git(folder, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit)
    git(folder, "checkout", "-q", "FETCH_HEAD")

    have = sum(c.corpus == name for c in datasets.scan(folder))
    print(f"{name}: {have} labelled clips" + ("" if have >= expected else f", expected {expected}"))


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(SOURCES)
    unknown = set(wanted) - set(SOURCES)
    if unknown:
        raise SystemExit(f"Unknown data set: {', '.join(unknown)}")
    DATA_DIR.mkdir(exist_ok=True)
    for name in wanted:
        fetch(name)
