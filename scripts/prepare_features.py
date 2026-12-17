"""Extract MFCCs for every clip under data/."""
import collections
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ser import cache  # noqa: E402

if __name__ == "__main__":
    start = time.time()
    clips = cache.build()
    print(f"{len(clips)} clips in {time.time() - start:.0f}s")
    for corpus, n in sorted(collections.Counter(c.corpus for c in clips).items()):
        speakers = len({c.speaker for c in clips if c.corpus == corpus})
        print(f"  {corpus:8s} {n:5d} clips, {speakers} speakers")
    for emotion, n in collections.Counter(c.emotion for c in clips).most_common():
        print(f"  {emotion:10s} {n}")
