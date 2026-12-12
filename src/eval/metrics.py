import numpy as np


def confusion(y, p, k):
    return np.bincount(y * k + p, minlength=k * k).reshape(k, k)


def mcc_from_confusion(C: np.ndarray) -> float:
    """Multiclass Matthews correlation (Gorodkin 2004), same value as sklearn.metrics.matthews_corrcoef.
    Uses all k classes; 0 when a margin is degenerate (e.g. everything predicted as one class)."""
    C = C.astype(float); s = C.sum(); c = np.trace(C)
    t, p = C.sum(1), C.sum(0)                          # true counts per class, predicted counts per class
    num = c * s - t @ p
    den = np.sqrt(s ** 2 - p @ p) * np.sqrt(s ** 2 - t @ t)
    return float(num / den) if den > 0 else 0.0


def report(y, p, k=8):
    """accuracy, macro-F1, per-class recall, benign FPR (benign flagged as attack), attack-vs-benign F1, MCC."""
    C = confusion(y, p, k); tp = np.diag(C).astype(float)
    prec = tp / np.maximum(C.sum(0), 1); rec = tp / np.maximum(C.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    present = C.sum(1) > 0
    yb, pb = y > 0, p > 0                       # class 0 = Benign
    tpb = (yb & pb).sum(); fpb = (~yb & pb).sum(); fnb = (yb & ~pb).sum()
    return {"acc": tp.sum() / C.sum(), "macro_f1": f1[present].mean(),
            "benign_fpr": (~yb & pb).sum() / max((~yb).sum(), 1),
            "bin_f1": 2 * tpb / max(2 * tpb + fpb + fnb, 1),
            "recall": rec.tolist(), "mcc": mcc_from_confusion(C)}


def rare_class_recall(recall, train_counts, frac=0.02) -> float:
    """Mean recall over classes holding < frac of the TRAINING rows. Uses train counts, never test,
    so the set of 'rare' classes is fixed before evaluation. NaN if no class is rare."""
    tc = np.asarray(train_counts, float); r = np.asarray(recall, float)
    rare = (tc > 0) & (tc / tc.sum() < frac)
    return float(r[rare].mean()) if rare.any() else float("nan")
