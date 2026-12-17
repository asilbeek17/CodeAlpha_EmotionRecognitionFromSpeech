#!/usr/bin/env python3
"""A classical baseline (SVM on MFCC statistics) on the same five folds.

It shows how much the neural networks actually add.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from ser import cache, engine, splits  # noqa: E402
from ser.config import N_FOLDS, REPORT_DIR  # noqa: E402
from ser.metrics import scores  # noqa: E402


def main():
    clips, _, _, stats = cache.load()
    labels = np.array([c.label for c in clips])
    folds = []
    for fold in range(N_FOLDS):
        train_idx, val_idx, test_idx = splits.fold_indices(clips, fold)
        model = make_pipeline(StandardScaler(), SVC(C=4, gamma="scale"))
        weights = engine.sample_weights(clips, train_idx).numpy()
        model.fit(stats[train_idx], labels[train_idx],
                  svc__sample_weight=weights / weights.mean())
        predictions = model.predict(stats[test_idx])
        result = scores(labels[test_idx], predictions)
        print(f"fold {fold}: acc {result['accuracy']:.3f}  uar {result['uar']:.3f}")
        folds.append({
            "fold": fold, "test": result,
            "test_files": [Path(clips[i].path).name for i in test_idx],
            "test_true": labels[test_idx].tolist(),
            "test_pred": predictions.tolist(),
        })
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "runs").mkdir(exist_ok=True)
    for f in folds:
        (REPORT_DIR / "runs" / f"svm_fold{f['fold']}.json").write_text(
            json.dumps({"model": "svm", **f}))


if __name__ == "__main__":
    main()
