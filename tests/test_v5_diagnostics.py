"""v5_diagnostics.py: mechanism numbers from logged per-round fields only (no new evaluation)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.v5_diagnostics as VD  # noqa: E402


def _record():
    n = [100.0, 400.0, 1600.0, 900.0]
    norms = (2.0 * np.sqrt(n)).tolist()                     # honest lengths follow sqrt(n) exactly ...
    norms_atk = list(norms); norms_atk[3] *= 10.0           # ... except site 3, a 10x attacker
    hist = [{"weights": [0.2, 0.3, 0.4, 0.1], "upd_norms": norms_atk, "cos_med": [0.9, 0.8, 0.7, -0.5]},
            {"weights": [0.2, 0.2, 0.5, 0.1], "upd_norms": norms_atk, "cos_med": [0.9, 0.8, 0.7, -0.5]}]
    return {"name": "ton_iot|a=0.5|sign_flip|ca3_v5", "seed": 100, "n_i": n, "n_reported": n, "malicious": [3],
            "hist": hist, "val": {"macro_f1": 0.8}, "test": {"macro_f1": 0.7}}


def test_run_summary_hand_values():
    s = VD.run_summary(_record())
    assert s["largest_honest_site"] == 2
    assert np.isclose(s["largest_weight"], 0.45) and np.isclose(s["fedavg_share"], 1600 / 3000)
    assert np.isclose(s["slope_median"], 0.5)                # attacker is one point in four: repeated median holds
    assert np.isclose(s["corr_logn_lognorm_honest"], 1.0)
    assert s["v5_resid_honest"] < 1e-6 and np.isclose(s["v5_resid_malicious"], np.log(10.0), atol=1e-6)
    assert s["v4_resid_honest"] > 0.1                        # v4's median-length reference penalises size
    assert np.isclose(s["cos_honest"], 0.8) and np.isclose(s["cos_malicious"], -0.5)


def test_validation_only_for_tuning_seeds():
    r = _record()
    assert VD.run_summary(r)["val_macro_f1"] == 0.8 and "test_macro_f1" not in VD.run_summary(r)
    r["seed"] = 400
    assert VD.run_summary(r)["val_macro_f1"] is None         # final seeds: performance comes from verdicts only
