"""Build the offline results dashboard (dashboard/index.html) from the journal run logs. Nothing is typed in.

  python dashboard/build_dashboard.py            # writes dashboard/index.html
  python dashboard/build_dashboard.py --paper paper

Reads (read only): results/fl_v5_main.jsonl, fl_v5_robust.jsonl (Study 1, CA3-v5) and fl_v6_main.jsonl,
fl_v6_robust.jsonl (Study 2, CA3-v6); results/v5_stats.csv and v6_stats.csv for the registered clean-data verdicts.
Same conventions as the paper: a run without a test result counts as macro-F1 0 and benign FPR 1 (scripts/verdicts.py),
intervals are paired-by-seed 95% t intervals (src/eval/stats.py). If the paper's numbers.tex / numbers2.tex are found,
every mean, spread, FPR, P1 difference, swing, parity and stop-round value they hold is compared with the values computed
here, and the build stops on any mismatch.
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verdicts import metric  # noqa: E402
from src.common.io import read_results  # noqa: E402
from src.eval.stats import paired_compare  # noqa: E402

FILES = {"fl_v5_main.jsonl": 1, "fl_v5_robust.jsonl": 1, "fl_v6_main.jsonl": 2, "fl_v6_robust.jsonl": 2}
RULES = ["fedavg_n", "fedprox", "normclip", "median", "trimmed", "multikrum", "ca3_v4", "ca3_v5", "ca3_v6"]
LABEL = {"fedavg_n": "FedAvg", "fedprox": "FedProx", "normclip": "Norm bounding", "median": "Median",
         "trimmed": "Trimmed mean", "multikrum": "Multi-Krum", "ca3_v4": "CA3-v4", "ca3_v5": "CA3-v5", "ca3_v6": "CA3-v6"}
DATASET = {"T": "TON_IoT", "E": "Edge-IIoTset"}
ATTACK = {"sign_flip": "Sign flip", "adaptive": "Adaptive", "scale": "Scale", "labelflip": "Label flip", "lie_n": "Size lie"}
SETTINGS = ["TN", "T01", "T05", "E01", "E05"] + [f"{d}.{a}" for d in "TE" for a in ATTACK]
PARITY = (5, 19)                       # rounds used for the even/odd comparison, as in the paper (every run has round 19)
PLACEHOLDER = "/*__DATA__*/null"


def setting_key(cfg: dict) -> str:
    """Paper key of a run's setting: TN, T01, T05, E01, E05 (clean) or T.sign_flip, E.adaptive, ... (attacks)."""
    d = {"ton_iot": "T", "edge_iiotset": "E"}[cfg["dataset"]]
    if cfg.get("attack"):
        return f"{d}.{cfg['attack']}"
    return d + "N" if cfg["partition"] == "natural" else d + str(cfg["alpha_dir"]).replace(".", "")


def setting_key_from_name(setting: str) -> str:
    """Same key from the '<dataset>|<partition>|<attack or model>' prefix used in run names and stats files."""
    ds, part, third = setting.split("|")[:3]
    cfg = {"dataset": ds, "partition": "natural" if part == "natural" else "dirichlet",
           "alpha_dir": float(part[2:]) if part.startswith("a=") else None, "attack": third if third in ATTACK else None}
    return setting_key(cfg)


def num(x, nd):
    """Rounded float, or None for a missing or non-finite value (keeps the JSON valid)."""
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def sig3(x):
    """Three significant digits (update lengths range from about 0.1 to several hundred)."""
    x = num(x, 12)
    return None if x is None else float(f"{x:.3g}")


def swing(rec: dict):
    """Mean |change| of validation macro-F1 between successive rounds from round 11 to the last (as verdicts_v6.swing)."""
    v = [h["val_macro_f1"] for h in rec["hist"][10:]]
    return float(np.abs(np.diff(v)).mean()) if len(v) >= 2 else None


def compact_run(rec: dict, study: int) -> dict:
    """One run as the dashboard's Explorer draws it: per-round values, sizes, attackers and test result."""
    test = rec["test"]
    recall = test.get("recall") if test else None
    return {"s": study, "k": setting_key(rec["config"]), "r": rec["name"].rpartition("|")[2], "seed": rec["seed"],
            "R": rec["config"]["rounds"], "dv": bool(rec["diverged"]),
            "f1": [num(h["val_macro_f1"], 4) for h in rec["hist"]],
            "fpr": [num(h["val_benign_fpr"], 4) for h in rec["hist"]],
            "w": [[num(x, 3) for x in h["weights"]] for h in rec["hist"]],
            "am": [num(h["attacker_mass"], 3) for h in rec["hist"]],
            "un": [[sig3(x) for x in h["upd_norms"]] for h in rec["hist"]],
            "nrep": [int(x) for x in rec["n_reported"]], "ntrue": [int(x) for x in rec["n_i"]],
            "mal": list(rec["malicious"]),
            "tf1": metric(test, "macro_f1"), "tfpr": metric(test, "benign_fpr"),
            "rec": [num(x, 3) for x in recall] if recall else None, "sw": num(swing(rec), 4)}


def paired_ci(a, b) -> dict:
    """a - b paired by position: mean, 95% t interval, wins, losses, n (src/eval/stats.paired_compare)."""
    pc = paired_compare(a, b)
    lo, hi = pc.get("ci95", [None, None])
    return {"d": pc["mean_diff"], "lo": lo, "hi": hi, "wins": pc["wins"], "losses": pc["losses"], "n": pc["n"]}


def _curve(runs, R, get):
    """Mean over runs of get(hist entry, run) for rounds 1..R; None entries are skipped."""
    m = np.array([[np.nan if (v := get(h, r)) is None else v for h in r["hist"][:R]] for r in runs], float)
    return [None if np.all(np.isnan(c)) else float(np.nanmean(c)) for c in m.T]


def _entry(rs: list, ref: dict | None, study: int) -> dict:
    """Summary of one (study, setting, rule) group; rs are the runs in seed order, ref FedAvg's runs by seed."""
    f1 = np.array([metric(r["test"], "macro_f1") for r in rs]); fp = np.array([metric(r["test"], "benign_fpr") for r in rs])
    ncls = max(len(r["classes"]) for r in rs)
    rec = np.array([(r["test"] or {}).get("recall") or [0.0] * ncls for r in rs], float)   # no test result: recall 0
    sw = [x for x in map(swing, rs) if x is not None]
    cr = [r for r in rs if not r["diverged"]]
    R = min((len(r["hist"]) for r in cr), default=0)
    out = {"n": len(rs), "mu": float(f1.mean()), "sd": float(f1.std(ddof=1)) if len(rs) > 1 else None,
           "fpr": float(fp.mean()), "sw": float(np.mean(sw)) if sw else None, "rec": rec.mean(0).tolist(),
           "cn": len(cr), "cf1": _curve(cr, R, lambda h, r: h["val_macro_f1"]),
           "cfpr": _curve(cr, R, lambda h, r: h["val_benign_fpr"]),
           "cbig": _curve(cr, R, lambda h, r: h["weights"][int(np.argmax(r["n_i"]))]),
           "cam": _curve(cr, R, lambda h, r: h["attacker_mass"]) if any(r["malicious"] for r in rs) else None,
           "par": None, "d": None, "halves": None}
    par = {"even": [], "odd": []}
    for r in cr:
        for h in r["hist"][PARITY[0] - 1:PARITY[1]]:
            par["even" if h["round"] % 2 == 0 else "odd"].append(h["val_macro_f1"])
    if par["even"] and par["odd"]:
        out["par"] = {k: float(np.mean(v)) for k, v in par.items()}
    if ref is not None and rs[0]["name"].rpartition("|")[2] != "fedavg_n":
        seeds = [r["seed"] for r in rs if r["seed"] in ref]
        mine = {r["seed"]: r for r in rs}
        a = [metric(mine[s]["test"], "macro_f1") for s in seeds]; b = [metric(ref[s]["test"], "macro_f1") for s in seeds]
        out["d"] = paired_ci(a, b)
        stops = sorted({mine[s]["config"]["rounds"] for s in seeds}, reverse=True)
        if len(stops) > 1:
            out["halves"] = {}
            for R_ in stops:
                ss = [s for s in seeds if mine[s]["config"]["rounds"] == R_]
                out["halves"][f"r{R_}"] = paired_ci([metric(mine[s]["test"], "macro_f1") for s in ss],
                                                    [metric(ref[s]["test"], "macro_f1") for s in ss])
    return out


def summarize(by_study: dict) -> dict:
    """{study: {setting: {rule: summary}}} from full-precision records; studies and keys are strings for JSON."""
    out = {}
    for study, recs in by_study.items():
        groups = defaultdict(lambda: defaultdict(dict))
        for r in recs:
            groups[setting_key(r["config"])][r["name"].rpartition("|")[2]][r["seed"]] = r
        out[str(study)] = {k: {rule: _entry([g[s] for s in sorted(g)], rules.get("fedavg_n"), study)
                               for rule, g in rules.items()} for k, rules in groups.items()}
    return out


def parse_macros(path: Path) -> dict:
    """{key: [numbers with a decimal point]} from the \\rv macro file written by the paper scripts."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.search(r"\\csname rv@(.+?)\\endcsname\{(.*)\}\s*$", line)
        if m:
            out[m.group(1)] = [float(x) for x in re.findall(r"[-+]?\d+\.\d+", m.group(2))]
    return out


def _paper_value(S: dict, key: str, study2: bool):
    """The computed value(s) a paper macro key refers to, or None if the key is not one this check covers."""
    p = key.split(".")
    if study2:
        if p[0] != "s2":
            return None
        p = p[1:]
        if p[0] in ("mu", "fpr", "sw") and len(p) >= 3 and p[1] != "other":
            return [S[".".join(p[1:-1])][p[-1]][p[0]]]
        if p[0] == "par" and len(p) == 3:
            return [S["TN"][p[1]]["par"][p[2]]]
        if p[0] == "h" and len(p) in (4, 5):
            h = S[p[1]][p[2]]["halves"][p[3]]
            return [h["d"]] if len(p) == 4 else [h["lo"], h["hi"]]
        return None
    if p[0] in ("mu", "sd", "fpr") and len(p) >= 3:
        return [S[".".join(p[1:-1])][p[-1]][p[0]]]
    if p[0] == "P1" and len(p) == 3 and p[2] in ("d", "ci"):
        d = S[p[1]]["ca3_v5"]["d"]
        return [d["d"]] if p[2] == "d" else [d["lo"], d["hi"]]
    return None


def check_against_paper(summary: dict, numbers_tex, numbers2_tex) -> int:
    """Compare every covered paper macro with the computed value at the paper's 3 decimals; stop on any mismatch."""
    bad, n = [], 0
    for path, study in ((numbers_tex, "1"), (numbers2_tex, "2")):
        if not path:
            continue
        for key, want in parse_macros(path).items():
            try:
                got = _paper_value(summary[study], key, study == "2")
            except (KeyError, TypeError):
                bad.append(f"{key}: not in the logs"); continue
            if got is None:
                continue
            n += 1
            if len(got) != len(want) or any(abs(float(f"{g:.3f}") - w) > 1e-9 for g, w in zip(got, want)):
                bad.append(f"{key}: paper {want}, logs {[round(g, 4) for g in got]}")
    assert not bad, "dashboard values differ from the paper:\n  " + "\n  ".join(bad[:20])
    return n


def read_verdicts(root: Path, summary: dict) -> dict:
    """Registered clean-data verdicts against FedAvg: Study 1 P1 (CA3-v5) and Study 2 S2 (CA3-v6), from the stats files.
    Also stops if the stored difference and interval differ from the ones computed here (full precision)."""
    out, bad = {"1": {}, "2": {}}, []

    def same(k, study, rule, d, lo, hi):                      # the stats files hold 6 significant digits
        got = summary[study][k][rule]["d"]
        if any(float(f"{got[a]:.6g}") != b for a, b in (("d", d), ("lo", lo), ("hi", hi))):
            bad.append(f"Study {study} {k} {rule}: stats file {d:.4f}, computed {got['d']:.4f}")

    with open(root / "results/v5_stats.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["rq"], r["method"], r["reference"], r["metric"]) == ("RQ2", "ca3_v5", "fedavg_n", "macro_f1"):
                k = setting_key_from_name(r["setting"]); out["1"][k] = r["verdict"]
                same(k, "1", "ca3_v5", float(r["mean_diff"]), float(r["ci_lo"]), float(r["ci_hi"]))
    from scripts.verdicts_v6 import s2_word                  # imported here: it loads the frozen job list
    rows = defaultdict(dict)
    with open(root / "results/v6_stats.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r["test"], r["method"], r["reference"]) == ("S2", "ca3_v6", "fedavg_n"):
                rows[r["setting"]][r["measure"]] = {k: float(r[k]) if r[k] else 1.0 for k in ("mean", "lo", "hi", "p_holm")}
    for s, m in rows.items():
        k = setting_key_from_name(s); out["2"][k] = s2_word(m["f1"], m["fpr"])
        same(k, "2", "ca3_v6", m["f1"]["mean"], m["f1"]["lo"], m["f1"]["hi"])
    assert not bad, "stats files differ from the logs:\n  " + "\n  ".join(bad)
    return out


def rounded(x, nd=3):
    """Round every float for the page (the paper's 3 decimals)."""
    if isinstance(x, float):
        return num(x, nd)
    if isinstance(x, dict):
        return {k: rounded(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v, nd) for v in x]
    return x


def setting_label(k: str) -> str:
    d, rest = k[0], k[1:]
    if rest.startswith("."):
        return f"{DATASET[d]} · {ATTACK[rest[1:]]}"
    return f"{DATASET[d]} · " + ("natural split" if rest == "N" else f"α = {int(rest) / 10:.1f}")


def build(root: Path, paper: Path | None, out: Path) -> dict:
    """Read the logs, check against the paper, write the page; returns the data object."""
    by_study, counts, classes = defaultdict(list), {}, {}
    for fname, study in FILES.items():
        recs = read_results(root / "results" / fname)
        keys = [(r["name"], r["seed"]) for r in recs]
        if len(set(keys)) != len(keys):
            raise SystemExit(f"{fname}: a (setting, rule, seed) appears twice; nothing written")
        for r in recs:
            d = setting_key(r["config"])[0]
            if classes.setdefault(d, r["classes"]) != r["classes"]:
                raise SystemExit(f"{fname}: class list differs within {DATASET[d]}; nothing written")
        by_study[study] += recs; counts[fname] = len(recs)
    summary = summarize(by_study)
    nt, nt2 = (paper / "numbers.tex", paper / "numbers2.tex") if paper else (None, None)
    have = nt is not None and nt.exists() and nt2.exists()
    checked = check_against_paper(summary, nt, nt2) if have else 0
    order = {k: i for i, k in enumerate(SETTINGS)}; rorder = {k: i for i, k in enumerate(RULES)}
    runs = sorted((compact_run(r, s) for s, rs in by_study.items() for r in rs),
                  key=lambda c: (c["s"], order[c["k"]], rorder[c["r"]], c["seed"]))
    data = {"meta": {"files": counts, "n_runs": sum(counts.values()), "checked": checked,
                     "rules": [{"key": k, "label": LABEL[k]} for k in RULES],
                     "settings": [{"key": k, "label": setting_label(k), "clean": "." not in k} for k in SETTINGS],
                     "classes": classes, "parity": list(PARITY)},
            "summary": rounded(summary), "verdicts": read_verdicts(root, summary), "runs": runs}
    template = (Path(__file__).parent / "template.html").read_text(encoding="utf-8")
    assert template.count(PLACEHOLDER) == 1, "template must hold the data placeholder exactly once"
    blob = json.dumps(data, allow_nan=False, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    out.write_text(template.replace(PLACEHOLDER, blob), encoding="utf-8")
    print(f"runs: {counts}; total {data['meta']['n_runs']}")
    print(f"paper values checked: {checked}" if have else "paper numbers.tex not found: paper check skipped")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--paper", type=Path, default=ROOT / "paper",
                    help="folder holding numbers.tex and numbers2.tex (skipped if missing)")
    ap.add_argument("--out", type=Path, default=ROOT / "dashboard" / "index.html")
    a = ap.parse_args()
    build(ROOT, a.paper if a.paper.exists() else None, a.out)


if __name__ == "__main__":
    main()
