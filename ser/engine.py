"""Training and inference loops."""
import copy
import time

import numpy as np
import torch
from torch import nn

from .augment import spec_augment
from .config import EMOTIONS
from .metrics import scores

# TESS is large but comes from only two speakers reading the same carrier
# sentence, so each of its clips counts for less.
CORPUS_WEIGHT = {"ravdess": 1.0, "emodb": 1.0, "tess": 0.3}


def sample_weights(clips, indices):
    weights = np.array([CORPUS_WEIGHT[clips[i].corpus] for i in indices])
    labels = np.array([clips[i].label for i in indices])
    total = np.bincount(labels, weights=weights, minlength=len(EMOTIONS))
    return torch.from_numpy(weights / total[labels])


@torch.no_grad()
def logits_for(model, features, batch_size=96):
    model.eval()
    out = [model(torch.from_numpy(features[i:i + batch_size].astype(np.float32)))
           for i in range(0, len(features), batch_size)]
    return torch.cat(out)


def fit(model, clips, clean, augmented, train_idx, val_idx, *, epochs=45,
        batch_size=48, lr=2e-3, patience=12, log=print):
    """Train with early stopping on validation UAR and return the best weights."""
    labels = np.array([c.label for c in clips])
    weights = sample_weights(clips, train_idx)
    per_epoch = min(len(train_idx), 2400)
    steps = per_epoch // batch_size

    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=lr, total_steps=epochs * steps, pct_start=0.15)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    train_idx = np.asarray(train_idx)

    best = {"uar": -1.0}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.time()
        order = train_idx[torch.multinomial(weights, per_epoch, replacement=True).numpy()]
        running = 0.0

        for step in range(steps):
            idx = order[step * batch_size:(step + 1) * batch_size]
            # Three times in four, use one of the augmented copies.
            choice = np.random.randint(-1, augmented.shape[1], size=len(idx))
            batch = np.stack([clean[i] if c < 0 else augmented[i, c]
                              for i, c in zip(idx, choice)]).astype(np.float32)
            x = spec_augment(torch.from_numpy(batch))
            y = torch.from_numpy(labels[idx])

            # mixup: blend pairs of examples and their targets
            lam = float(np.random.beta(0.3, 0.3))
            lam = max(lam, 1 - lam)
            perm = torch.randperm(len(y))
            out = model(lam * x + (1 - lam) * x[perm])
            loss = lam * criterion(out, y) + (1 - lam) * criterion(out, y[perm])

            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimiser.step()
            schedule.step()
            running += loss.item()

        val = scores(labels[val_idx], logits_for(model, clean[val_idx]).argmax(1).numpy())
        history.append({"epoch": epoch, "loss": running / steps, "val_uar": val["uar"]})
        log(f"epoch {epoch:2d}  loss {running / steps:.3f}  val_uar {val['uar']:.3f}"
            f"  ({time.time() - started:.0f}s)")

        if val["uar"] > best["uar"]:
            best = {"uar": val["uar"], "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
        elif epoch - best["epoch"] >= patience and epoch > epochs // 2:
            break

    model.load_state_dict(best["state"])
    return best["uar"], history


def fit_temperature(logits, labels):
    """Temperature scaling: one number that makes the probabilities less
    over- or under-confident, fitted on validation data."""
    grid = torch.linspace(0.5, 4.0, 71)
    losses = [nn.functional.cross_entropy(logits / t, labels).item() for t in grid]
    return float(grid[int(np.argmin(losses))])
