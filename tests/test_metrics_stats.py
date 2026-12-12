"""Guards for src/eval (metrics and statistics). Cross-checked against sklearn / hand values."""
import numpy as np
import pytest

from src.eval.metrics import mcc_from_confusion, rare_class_recall, report, confusion
from src.eval.stats import holm, paired_compare


def test_mcc_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 2000); p = np.where(rng.random(2000) < 0.7, y, rng.integers(0, 5, 2000))
    assert np.isclose(report(y, p, 5)["mcc"], sk.matthews_corrcoef(y, p))


def test_mcc_degenerate_is_zero():
    y = np.array([0, 1, 2, 1]); p = np.zeros(4, int)
    assert mcc_from_confusion(confusion(y, p, 3)) == 0.0


def test_day1_keys_unchanged():
    y = np.array([0, 1, 1, 2]); p = np.array([0, 1, 2, 2])
    r = report(y, p, 3)
    assert {"acc", "macro_f1", "benign_fpr", "bin_f1", "recall"} <= set(r)
    assert np.isclose(r["acc"], 0.75)


def test_rare_class_recall_uses_train_counts():
    # classes 2 and 3 hold 1% each of train -> rare; recall mean = (0.2 + 0.4) / 2
    assert np.isclose(rare_class_recall([0.9, 0.8, 0.2, 0.4], [600, 380, 10, 10]), 0.3)
    assert np.isnan(rare_class_recall([0.9, 0.8], [50, 50]))


def test_paired_compare_hand_values():
    a = [0.60, 0.62, 0.61, 0.63, 0.64, 0.65]; b = [0.58, 0.60, 0.60, 0.60, 0.61, 0.62]
    r = paired_compare(a, b)
    d = np.array(a) - np.array(b)
    assert r["wins"] == 6 and np.isclose(r["mean_diff"], d.mean())
    assert np.isclose(r["d_z"], d.mean() / d.std(ddof=1))
    assert r["p_wilcoxon"] == pytest.approx(0.03125)      # 6/6 wins: smallest exact two-sided p for n = 6
    assert r["ci95"][0] > 0


def test_holm_hand_values():
    # p sorted: 0.01*3=0.03, 0.02*2=0.04, 0.04*1=0.04
    assert np.allclose(holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])
