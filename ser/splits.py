"""Speaker-independent splits.

If the same person appears in both training and test data, the network can
score well by recognising the voice and the recording session instead of the
emotion. Every split here keeps speakers apart.
"""
import random

from .config import N_FOLDS, SEED


def speaker_folds(clips, n_folds=N_FOLDS, seed=SEED):
    """Divide RAVDESS and EMO-DB speakers into n_folds groups.

    RAVDESS actors with odd numbers are male and even numbers female, and the
    EMO-DB speakers are dealt the same way, so each fold gets a mix.
    TESS has only two speakers and is never used for testing here.
    """
    rng = random.Random(seed)
    emodb_male = {"03", "10", "11", "12", "15"}

    groups = {}
    for speaker in sorted({c.speaker for c in clips if c.corpus != "tess"}):
        corpus, number = speaker.split("_")
        male = int(number) % 2 == 1 if corpus == "ravdess" else number in emodb_male
        groups.setdefault((corpus, male), []).append(speaker)

    folds = [[] for _ in range(n_folds)]
    turn = 0
    for key in sorted(groups):
        members = groups[key]
        rng.shuffle(members)
        for speaker in members:
            folds[turn % n_folds].append(speaker)
            turn += 1
    return [sorted(f) for f in folds]


def fold_indices(clips, fold, n_folds=N_FOLDS):
    """(train, val, test) indices for one cross-validation fold.

    The fold itself is the test set and the next one is used for early
    stopping, so the test speakers play no part in any training decision.
    """
    folds = speaker_folds(clips, n_folds)
    test = set(folds[fold])
    val = set(folds[(fold + 1) % n_folds])

    train_idx, val_idx, test_idx = [], [], []
    for i, clip in enumerate(clips):
        if clip.speaker in test:
            test_idx.append(i)
        elif clip.speaker in val:
            val_idx.append(i)
        else:
            train_idx.append(i)
    return train_idx, val_idx, test_idx
