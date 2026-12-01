"""Train Agent B's decision model (Phase 6).

Data: for every (family, replicate) we have the alignment Agent A produced,
the tree score of every candidate action, and the observable features.  The
model predicts the *gain* of trimming (best action's split recovery minus the
`none` baseline); the decision fires only when the predicted gain exceeds a
margin tuned on dev.

Splits are by source_family (all replicates of a family stay together), and the
test families are TEST-ONLY (see benchmark/dataset_roles.py).
"""
import json

from . import config, rag


def action_rows(records) -> list:
    """One row per (family, replicate, action) with its score."""
    out = []
    for r in records:
        for res in r.get("results", []):
            out.append({
                "family": r.get("family"),
                "split": r.get("split"),
                "replicate": r.get("replicate"),
                "action": res.get("action"),
                "split_recovery": res.get("split_recovery", 0.0),
                "normalized_rf": res.get("normalized_rf", 1.0),
                "columns_removed_pct": res.get("columns_removed_pct", 0.0),
                "features": r.get("features") or {},
            })
    return out


def gains_by_replicate(rows) -> dict:
    """(family, replicate) -> gain of the best trimming action over `none`."""
    per = {}
    for r in rows:
        key = (r["family"], r["replicate"])
        per.setdefault(key, {})[r["action"]] = r
    out = {}
    for key, acts in per.items():
        base = acts.get("none")
        if not base:
            continue
        best = max((a["split_recovery"] for a in acts.values()
                    if a["action"] != "none"), default=base["split_recovery"])
        out[key] = best - base["split_recovery"]
    return out


def build_xy(rows, use_rag: bool = True):
    """Feature matrix / target for the gain model."""
    X, y, groups = [], [], []
    for r in rows:
        if r["action"] == "none":
            continue
        feats = dict(r["features"])
        if use_rag:
            feats.update(rag.rag_features(feats, exclude_family=r["family"]))
        X.append([float(v) for v in feats.values()])
        y.append(r["split_recovery"])
        groups.append(r["family"])
    return X, y, groups


def tune_margin(model, X, y, margins) -> float:
    """Pick the margin that maximises the dev score (ties -> smaller margin)."""
    best_margin, best_score = 0.0, None
    for m in margins:
        preds = model.predict(X)
        fire = [p > m for p in preds]
        score = sum(1 for p, f in zip(preds, fire) if f and p > 0)
        loss = sum(1 for p, f in zip(preds, fire) if f and p <= 0)
        val = score - loss
        if best_score is None or val > best_score:
            best_score, best_margin = val, m
    return best_margin
