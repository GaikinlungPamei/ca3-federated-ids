"""Build a small stratified subset of the preprocessed CICIoT2023 CSVs (train/val/test).

Why: the full train.csv is 5.5M rows / 1.6 GB. Free Colab (and laptops) cannot iterate on that.
We cap rows PER FINE CLASS (34 classes) so rare attacks are kept in full, then map to 8 classes
(Benign + the 7 CICIoT2023 attack categories). Features are standardized with TRAIN statistics only.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CAT = {
    "BenignTraffic": "Benign",
    "DictionaryBruteForce": "BruteForce",
    "MITM-ArpSpoofing": "Spoofing", "DNS_Spoofing": "Spoofing",
    "Recon-HostDiscovery": "Recon", "Recon-OSScan": "Recon", "Recon-PortScan": "Recon",
    "Recon-PingSweep": "Recon", "VulnerabilityScan": "Recon",
    "SqlInjection": "Web", "XSS": "Web", "CommandInjection": "Web",
    "BrowserHijacking": "Web", "Backdoor_Malware": "Web", "Uploading_Attack": "Web",
}
def to_cat(lbl):
    if lbl in CAT: return CAT[lbl]
    if lbl.startswith("DDoS"): return "DDoS"
    if lbl.startswith("DoS"): return "DoS"
    if lbl.startswith("Mirai"): return "Mirai"
    raise ValueError(lbl)
CLASSES = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce"]


# Class counts of train.csv (from one pass over the label column); val/test are scaled by file size
# because the three splits share the same class distribution. Avoids a slow second full read.
TRAIN_ROWS = 5_491_972
TRAIN_COUNTS = {
 "DDoS-ICMP_Flood":848088,"DDoS-UDP_Flood":637558,"DDoS-TCP_Flood":528499,"DDoS-PSHACK_Flood":481254,
 "DDoS-SYN_Flood":478653,"DDoS-RSTFINFlood":475441,"DDoS-SynonymousIP_Flood":422083,"DoS-UDP_Flood":390422,
 "DoS-TCP_Flood":314174,"DoS-SYN_Flood":237573,"BenignTraffic":129538,"Mirai-greeth_flood":116133,
 "Mirai-udpplain":104814,"Mirai-greip_flood":88821,"DDoS-ICMP_Fragmentation":53046,"MITM-ArpSpoofing":36316,
 "DDoS-UDP_Fragmentation":34169,"DDoS-ACK_Fragmentation":33581,"DNS_Spoofing":21214,"Recon-HostDiscovery":15737,
 "Recon-OSScan":11587,"Recon-PortScan":9648,"DoS-HTTP_Flood":8487,"VulnerabilityScan":4396,"DDoS-HTTP_Flood":3371,
 "DDoS-SlowLoris":2757,"DictionaryBruteForce":1541,"BrowserHijacking":665,"CommandInjection":620,
 "SqlInjection":590,"XSS":414,"Backdoor_Malware":392,"Recon-PingSweep":249,"Uploading_Attack":140}


def subsample(path, cap, seed, n_rows, chunk=400_000):
    rng = np.random.default_rng(seed)
    scale = n_rows / TRAIN_ROWS
    frac = {k: min(1.0, cap / (v * scale)) for k, v in TRAIN_COUNTS.items()}
    parts = []
    for ch in pd.read_csv(path, chunksize=chunk):
        keep = rng.random(len(ch)) < ch["label"].map(frac).values
        parts.append(ch[keep])
    df = pd.concat(parts, ignore_index=True)
    X = df.drop(columns=["label"]).to_numpy(np.float32)
    y = np.array([CLASSES.index(to_cat(l)) for l in df["label"]], dtype=np.int64)
    return X, y, list(df.drop(columns=["label"]).columns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=["train", "val", "test", "combine"], required=True)
    ap.add_argument("--cap_train", type=int, default=10_000)
    ap.add_argument("--cap_eval", type=int, default=3_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    r, out = Path(a.root), Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    spec = {"train": ("train/train.csv", a.cap_train, 0, 5_491_972),
            "val": ("validation/validation.csv", a.cap_eval, 1, 1_176_852),
            "test": ("test/test.csv", a.cap_eval, 2, 1_176_852)}
    if a.part != "combine":
        f, cap, off, n = spec[a.part]
        X, y, cols = subsample(r / f, cap, a.seed + off, n)
        np.savez_compressed(out.with_name(f"part_{a.part}.npz"), X=X, y=y, cols=np.array(cols))
        print(a.part, len(y), np.bincount(y, minlength=8).tolist()); return
    P = {k: np.load(out.with_name(f"part_{k}.npz")) for k in spec}
    Xtr = P["train"]["X"]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6          # TRAIN statistics only (no leakage)
    f = lambda X: np.clip((X - mu) / sd, -5, 5).astype(np.float32)
    np.savez_compressed(out, Xtr=f(Xtr), ytr=P["train"]["y"], Xva=f(P["val"]["X"]), yva=P["val"]["y"],
                        Xte=f(P["test"]["X"]), yte=P["test"]["y"], classes=np.array(CLASSES), cols=P["train"]["cols"])
    for k, n in [("train", "train"), ("val", "val"), ("test", "test")]:
        y = P[k]["y"]; print(n, len(y), dict(zip(CLASSES, np.bincount(y, minlength=8).tolist())))


if __name__ == "__main__":
    main()
