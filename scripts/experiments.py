#!/usr/bin/env python3
"""Two experiments that explain the headline numbers.

random_split   Clips are split at random, so the same people are in training and
               test data. This is what many online notebooks do.
cross_corpus   Train on RAVDESS and EMO-DB, test on TESS: new speakers, a new
               lab, new equipment.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ser import cache, engine, models  # noqa: E402
from ser.config import REPORT_DIR, SEED  # noqa: E402
from ser.metrics import scores  # noqa: E402


def random_split(clips):
    order = np.random.default_rng(SEED).permutation(len(clips))
    a, b = int(0.7 * len(clips)), int(0.85 * len(clips))
    return order[:a], order[a:b], order[b:]


def cross_corpus(clips):
    others = [i for i, c in enumerate(clips) if c.corpus != "tess"]
    held = {"ravdess_19", "ravdess_20", "ravdess_21", "ravdess_22", "emodb_15", "emodb_16"}
    train = [i for i in others if clips[i].speaker not in held]
    val = [i for i in others if clips[i].speaker in held]
    test = [i for i, c in enumerate(clips) if c.corpus == "tess"]
    return train, val, test


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="cnn", choices=sorted(models.MODELS))
    parser.add_argument("--epochs", type=int, default=42)
    args = parser.parse_args()

    clips, clean, augmented, _ = cache.load()
    labels = np.array([c.label for c in clips])
    out = {"model": args.model}

    for name, split in (("random_split", random_split), ("cross_corpus", cross_corpus)):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        train_idx, val_idx, test_idx = split(clips)
        model = models.build(args.model)
        engine.fit(model, clips, clean, augmented, list(train_idx), list(val_idx),
                   epochs=args.epochs, log=lambda line: print(name, line, flush=True))
        predictions = engine.logits_for(model, clean[test_idx]).argmax(1).numpy()
        out[name] = scores(labels[test_idx], predictions)
        print(name, "acc", round(out[name]["accuracy"], 3), "uar", round(out[name]["uar"], 3))
        (REPORT_DIR / "experiments.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
