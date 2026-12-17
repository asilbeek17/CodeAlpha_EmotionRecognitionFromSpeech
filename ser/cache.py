"""Compute features once and keep them on disk."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import audio, augment, datasets, features
from .config import CACHE_DIR, DATA_DIR, SEED

N_AUGMENTED = 3


def _process(job):
    index, path = job
    wave = audio.prepare(audio.load(path))
    clean = features.mfcc(wave)
    rng = np.random.default_rng(SEED + index)
    variants = [features.mfcc(audio.normalise(augment.random_variant(wave, rng)))
                for _ in range(N_AUGMENTED)]
    return clean, np.stack(variants), features.summary_vector(clean, wave)


def build(data_dir=DATA_DIR, workers=2):
    clips = datasets.scan(data_dir)
    if not clips:
        raise SystemExit(f"No audio found in {data_dir}. Run scripts/download_data.py first.")

    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_process, enumerate(c.path for c in clips), chunksize=16))

    clean, variants, stats = zip(*results)
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(CACHE_DIR / "clean.npy", np.stack(clean).astype(np.float16))
    np.save(CACHE_DIR / "augmented.npy", np.stack(variants).astype(np.float16))
    np.save(CACHE_DIR / "stats.npy", np.stack(stats))
    (CACHE_DIR / "files.txt").write_text("\n".join(c.path for c in clips))
    return clips


def load():
    """Return (clips, clean, augmented, stats) from the cache."""
    listing = CACHE_DIR / "files.txt"
    if not listing.exists():
        raise SystemExit("No feature cache. Run: python scripts/prepare_features.py")
    clips = [datasets.parse_filename(p) for p in listing.read_text().splitlines()]
    return (
        clips,
        np.load(CACHE_DIR / "clean.npy"),
        np.load(CACHE_DIR / "augmented.npy"),
        np.load(CACHE_DIR / "stats.npy"),
    )
