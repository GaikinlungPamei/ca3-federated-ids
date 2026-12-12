"""Raw CSV -> cleaned -> group split -> train-fitted features -> data/processed/<dataset>/.

  python scripts/prepare_dataset.py --dataset ton_iot
  python scripts/prepare_dataset.py --dataset edge_iiotset                       # ML file (dev)
  python scripts/prepare_dataset.py --dataset edge_iiotset --full --cap 20000    # DNN file, <= 20k rows/class

Outputs (all git-ignored except the log):
  data/processed/<name>/{train,val,test}.npz   X float32, y int64, src/dst endpoint strings (edges only), row_id
  data/processed/<name>/transformer.json       train-only statistics
  results/tables/prep_<name>.json              row counts after every step + per-class counts per split
Run it where the raw files are; to train on Colab, copy data/processed/<name>/ to Google Drive.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.config import load_dataset_spec  # noqa: E402
from src.data.loaders import load_raw, raw_path  # noqa: E402
from src.data.preprocess import clean, fit_transform_train, save_transformer, transform  # noqa: E402
from src.data.split import host_split, seen_vector_share, split_report, split_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--full", action="store_true", help="use raw_full (Edge-IIoTset DNN file)")
    ap.add_argument("--cap", type=int, default=None, help="max rows per class (streamed)")
    ap.add_argument("--seed", type=int, default=0, help="split seed (data seed, NOT a run seed)")
    ap.add_argument("--no-text", action="store_true", help="disable derived text-length features")
    ap.add_argument("--name", default=None, help="output folder name (default: dataset[_full])")
    ap.add_argument("--split", choices=["rows", "host"], default="rows",
                    help="host = unseen-host test set from configs/datasets/<d>.yaml:host_split_test")
    a = ap.parse_args()
    t0 = time.time()
    spec = load_dataset_spec(a.dataset)
    if a.no_text:
        spec = type(spec)(**{**spec.__dict__, "text_len_cols": [], "presence_cols": []})
    name = a.name or (a.dataset + ("_full" if a.full else ""))
    out = ROOT / "data/processed" / name; out.mkdir(parents=True, exist_ok=True)
    df = load_raw(a.dataset, raw_path(a.dataset, a.full), cap_per_class=a.cap, seed=a.seed)
    df, log = clean(df, spec)
    if a.split == "host":
        import yaml
        hosts = yaml.safe_load((ROOT / f"configs/datasets/{a.dataset}.yaml").read_text())["host_split_test"]
        parts = host_split(df, spec, hosts, seed=a.seed); log["host_split_test"] = hosts
        name = a.name or f"{a.dataset}_hostsplit"; out = ROOT / "data/processed" / name; out.mkdir(parents=True, exist_ok=True)
    else:
        parts = split_rows(df, spec, seed=a.seed)
    log['seen_vector_share'] = seen_vector_share(df, spec, parts)
    tr, va, te = (df.iloc[p] for p in parts)
    P_tr, T = fit_transform_train(tr, spec)
    P_va, P_te = transform(va, spec, T), transform(te, spec, T)
    for nm, P in [("train", P_tr), ("val", P_va), ("test", P_te)]:
        np.savez_compressed(out / f"{nm}.npz", X=P.X, y=P.y, src=P.meta["src"].astype(str),
                            dst=P.meta["dst"].astype(str), row_id=P.meta["row_id"],
                            feature_names=np.array(P.feature_names), classes=np.array(spec.classes))
    save_transformer(T, out / "transformer.json")
    y_all = np.concatenate([P_tr.y, P_va.y, P_te.y])
    log.update(split_seed=a.seed, n_features=int(P_tr.X.shape[1]), split_rows=[int(len(p)) for p in parts],
               split_class_counts=split_report(np.concatenate([P_tr.y, P_va.y, P_te.y]),
                                               [np.arange(len(P_tr.y)), len(P_tr.y) + np.arange(len(P_va.y)),
                                                len(P_tr.y) + len(P_va.y) + np.arange(len(P_te.y))], spec.classes),
               dropped_constant=T["dropped_constant"], dropped_high_cardinality=T["dropped_high_cardinality"],
               cat_cols=T["cat_cols"], text_len_cols=T["text_len_cols"], secs=round(time.time() - t0, 1),
               source_file=raw_path(a.dataset, a.full).name, cap_per_class=a.cap)
    del y_all
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / f"results/tables/prep_{name}.json").write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps({k: log[k] for k in ("raw_rows", "after_drop_classes", "after_exact_dedup", "split_rows",
                                          "n_features", "seen_vector_share", "secs")}, default=str))


if __name__ == "__main__":
    main()
