"""Agent B's own RAG store.

Separate from Agent A's knowledge/ (TOON stats + TF-IDF over pipeline
experiments): Agent B stores *trim observations* keyed by family, in plain
JSONL, and retrieves them by family and by alignment-feature similarity.

Rules from the brief:
  * the store is built from TRAIN families only
  * leave-one-family-out during training (a family's own records are excluded
    when that family is being predicted)
"""
import json
import math
import pathlib
from collections import defaultdict

from agent_b.core import config

STORE_FILE = "trim_observations.jsonl"

# The store is read for EVERY feature query (the RAG features are computed
# per row and per candidate, tens of thousands of times in one training
# run), so it is cached in memory and re-read only when the file changes.
_STORE_CACHE = {"mtime": None, "records": None}


def store_path() -> pathlib.Path:
    return config.RAG_DIR / STORE_FILE


def add_observation(record: dict) -> None:
    """Store one observation (family, split, action, features, outcome).

    Idempotent: a record with the same (family, replicate) REPLACES the older
    one, so re-running the label generation never leaves stale duplicates.
    """
    config.RAG_DIR.mkdir(parents=True, exist_ok=True)
    key = (record.get("family"), record.get("replicate"))
    current = load_observations()
    if any((r.get("family"), r.get("replicate")) == key for r in current):
        keep = [r for r in current
                if (r.get("family"), r.get("replicate")) != key]
        with open(store_path(), "w") as fh:
            for r in keep:
                fh.write(json.dumps(r) + "\n")
    with open(store_path(), "a") as fh:
        fh.write(json.dumps(record) + "\n")


def load_observations() -> list:
    p = store_path()
    if not p.exists():
        return []
    try:
        mtime = p.stat().st_mtime
    except OSError:
        mtime = None
    if _STORE_CACHE["records"] is not None and _STORE_CACHE["mtime"] == mtime:
        return _STORE_CACHE["records"]
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    _STORE_CACHE["mtime"] = mtime
    _STORE_CACHE["records"] = out
    return out


def build_store(records) -> int:
    """(Re)build the store from a list of records (train families only)."""
    config.RAG_DIR.mkdir(parents=True, exist_ok=True)
    with open(store_path(), "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    return len(records)


def query(features: dict, exclude_family: str | None = None,
          top_k: int = 5, split: str | None = "train") -> list:
    """Nearest observations by feature distance, leaving one family out."""
    obs = load_observations()
    if split:
        obs = [o for o in obs if o.get("split") == split]
    if exclude_family:
        obs = [o for o in obs if o.get("family") != exclude_family]
    if not obs:
        return []
    keys = [k for k in features if isinstance(features.get(k), (int, float))]
    scored = []
    for o in obs:
        of = o.get("features") or {}
        d = 0.0
        n = 0
        for k in keys:
            if isinstance(of.get(k), (int, float)):
                d += (float(features[k]) - float(of[k])) ** 2
                n += 1
        if n:
            scored.append((math.sqrt(d / n), o))
    scored.sort(key=lambda t: t[0])
    return [o for _d, o in scored[:top_k]]


def rag_features(features: dict, exclude_family: str | None = None) -> dict:
    """Aggregate the retrieved observations into features for the model."""
    hits = query(features, exclude_family=exclude_family)
    if not hits:
        return {"rag_n": 0, "rag_gain_mean": 0.0, "rag_best_gain": 0.0,
                "rag_trim_rate": 0.0}
    gains = [float(h.get("gain", 0.0)) for h in hits]
    trimmed = [g for g, h in zip(gains, hits) if h.get("action") != "none"]
    return {
        "rag_n": len(hits),
        "rag_gain_mean": sum(gains) / len(gains),
        "rag_best_gain": max(gains),
        "rag_trim_rate": (len(trimmed) / len(hits)) if hits else 0.0,
    }


def families_by_split() -> dict:
    out = defaultdict(set)
    for o in load_observations():
        out[o.get("split", "train")].add(o.get("family"))
    return {k: sorted(v) for k, v in out.items()}
