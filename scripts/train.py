"""Cross-validated training of one architecture.

    python scripts/train.py --model cnn              # all five folds
    python scripts/train.py --model cnn --folds 0    # a single fold
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ser import cache, engine, models, splits  # noqa: E402
from ser.config import MODEL_DIR, N_FOLDS, REPORT_DIR, SEED  # noqa: E402
from ser.metrics import scores  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(models.MODELS), default="cnn")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--threads", type=int, default=0, help="0 = torch default")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    clips, clean, augmented, _ = cache.load()
    labels = np.array([c.label for c in clips])
    run_dir = REPORT_DIR / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    (MODEL_DIR / args.model).mkdir(parents=True, exist_ok=True)

    for fold in args.folds:
        torch.manual_seed(SEED + fold)
        np.random.seed(SEED + fold)
        train_idx, val_idx, test_idx = splits.fold_indices(clips, fold)
        print(f"--- {args.model} fold {fold}: train {len(train_idx)}, "
              f"val {len(val_idx)}, test {len(test_idx)}", flush=True)

        model = models.build(args.model)
        val_uar, history = engine.fit(
            model, clips, clean, augmented, train_idx, val_idx, epochs=args.epochs,
            log=lambda line: print(line, flush=True))

        val_logits = engine.logits_for(model, clean[val_idx])
        temperature = engine.fit_temperature(val_logits, torch.from_numpy(labels[val_idx]))
        test_logits = engine.logits_for(model, clean[test_idx])
        predictions = test_logits.argmax(1).numpy()
        result = scores(labels[test_idx], predictions)
        print(f"fold {fold} test: acc {result['accuracy']:.3f}  uar {result['uar']:.3f}", flush=True)

        torch.save({"arch": args.model, "state": model.state_dict(),
                    "temperature": temperature}, MODEL_DIR / args.model / f"fold{fold}.pt")
        (run_dir / f"{args.model}_fold{fold}.json").write_text(json.dumps({
            "model": args.model, "fold": fold, "val_uar": val_uar, "test": result,
            "history": history,
            "test_files": [Path(clips[i].path).name for i in test_idx],
            "test_true": labels[test_idx].tolist(),
            "test_pred": predictions.tolist(),
        }))


if __name__ == "__main__":
    main()
