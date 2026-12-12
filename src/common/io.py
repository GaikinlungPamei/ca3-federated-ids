"""Small I/O helpers: append-only JSONL (resumable runs), npz load."""
import json
from pathlib import Path

import numpy as np

from src.common.schemas import LEGACY_DEFAULTS


def append_jsonl(path, record: dict) -> None:
    """Append ONE result line and flush. Never rewrite existing lines."""
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        fh.write(json.dumps(record) + "\n"); fh.flush()


def read_jsonl(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [{**LEGACY_DEFAULTS, **json.loads(l)} for l in p.read_text().splitlines() if l.strip()]


def load_npz(path) -> dict:
    d = np.load(path)
    return {k: d[k] for k in d.files}


def superseded_rules(root=None) -> list[dict]:
    """Entries of results/superseded.json (known-bad result lines that stay on disk but are never used)."""
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    f = root / "results/superseded.json"
    return json.loads(f.read_text())["entries"] if f.exists() else []


def is_superseded(record: dict, file_name: str, rules: list[dict]) -> bool:
    for r in rules:
        if r.get("file") != file_name:
            continue
        if all(record.get(k) == v for k, v in r.items() if k not in ("file", "reason")):
            return True
    return False


def read_results(path) -> list[dict]:
    """read_jsonl minus superseded lines. Use this for every table / resume decision."""
    p = Path(path); rules = superseded_rules(p.parents[1] if p.parent.name == "results" else None)
    return [r for r in read_jsonl(p) if not is_superseded(r, p.name, rules)]
