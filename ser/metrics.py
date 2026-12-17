import numpy as np

from .config import EMOTIONS


def confusion(y_true, y_pred, n=len(EMOTIONS)):
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return matrix


def scores(y_true, y_pred):
    """Accuracy, unweighted average recall (UAR) and macro F1.

    UAR is the usual headline number in emotion recognition because it is not
    inflated by whichever class has the most samples. Classes that do not occur
    in y_true are left out of both averages.
    """
    m = confusion(y_true, y_pred)
    support = m.sum(axis=1)
    present = support > 0
    recall = np.divide(np.diag(m), support, out=np.zeros(len(m)), where=present)
    predicted = m.sum(axis=0)
    precision = np.divide(np.diag(m), predicted, out=np.zeros(len(m)), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(len(m)), where=denom > 0)
    return {
        "accuracy": float(np.trace(m) / m.sum()),
        "uar": float(recall[present].mean()),
        "macro_f1": float(f1[present].mean()),
        "recall": {e: float(recall[i]) for i, e in enumerate(EMOTIONS) if present[i]},
    }
