"""Train Agent B's decision model (Phase 6).

The model is *per candidate*: each candidate strategy gets its own small
regressor that predicts the outcome of applying it to an alignment, as
{0: similar, 1: better, 2: worse} (the order used in `OUTCOME_CLASSES`).

The agent then predicts the outcome of every candidate for a new alignment and
acts only on the candidate whose predicted outcome is "better" (above the
dev-tuned threshold).  "none" is always a candidate, so "do not trim" is a
first-class decision.

Data comes from the tree pipeline (label_dataset.py) and lives in Agent B's own
RAG store; families are kept together across splits and the RAG features are
computed leave-one-family-out.
"""
import json
import pathlib
import sys

if __package__ in (None, ""):          # allow running the file directly
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from agent_b.scripts import config, rag
else:
    from . import config, rag

OUTCOME_CLASSES = ("similar", "better", "worse")
OUTCOME_INDEX = {c: i for i, c in enumerate(OUTCOME_CLASSES)}

# features used for the outcome model (observable only)
FEATURE_NAMES = ("gap_fraction", "mean_identity", "mean_conservation",
                  "high_gap_fraction_of_cols", "gap_runs_per_row_mean",
                  "gap_runs_mean_len", "n_cols", "n_rows",
                  "rag_gain_mean", "rag_best_gain", "rag_trim_rate",
                  "llm_trim_helps", "llm_confidence")


def feature_vector(features: dict, name: str) -> list:
    return [float(features.get(n, 0.0)) for n in FEATURE_NAMES]


def rows_from_records(records) -> list:
    """One row per (record, candidate) with features and the outcome label."""
    out = []
    for rec in records:
        f = dict(rec.get("features") or {})
        for res in rec.get("results", []):
            action = res.get("action")
            label = res.get("label")
            if label not in OUTCOME_INDEX:
                continue
            out.append({
                "family": rec.get("family"),
                "split": rec.get("split", "train"),
                "replicate": rec.get("replicate"),
                "action": action,
                "outcome": OUTCOME_INDEX[label],
                "label": label,
                "dlnl_site": res.get("dlnl_site"),
                "d_composite": res.get("d_composite"),
                "features": f,
            })
    return out


def build_xy(rows, action: str, use_rag: bool = True):
    """(X, y, families) for one candidate."""
    X, y, fams = [], [], []
    for r in rows:
        if r["action"] != action:
            continue
        f = dict(r["features"])
        if use_rag:
            f.update(rag.rag_features(f, exclude_family=r["family"]))
        X.append(feature_vector(f, action))
        y.append(r["outcome"])
        fams.append(r["family"])
    return X, y, fams


def fit_models(rows, actions, use_rag: bool = True, seed: int = config.SEED):
    """One classifier per candidate (sklearn GradientBoosting)."""
    from sklearn.ensemble import GradientBoostingClassifier
    models = {}
    for action in actions:
        X, y, _f = build_xy(rows, action, use_rag=use_rag)
        if len(set(y)) < 2:
            models[action] = None      # not enough signal to model it
            continue
        clf = GradientBoostingClassifier(n_estimators=60, max_depth=3,
                                        random_state=seed)
        clf.fit(X, y)
        models[action] = clf
    return models


def predict_outcome(model, features: dict, use_rag: bool = True) -> float:
    """P(better) for one candidate (0.0 when the candidate has no model)."""
    if model is None:
        return 0.0
    f = dict(features)
    if use_rag:
        f.update(rag.rag_features(f))
    x = [feature_vector(f, "")]
    try:
        probs = model.predict_proba(x)[0]
    except Exception:  # noqa: BLE001
        return 0.0
    idx = list(model.classes_).index(OUTCOME_INDEX["better"]) \
        if OUTCOME_INDEX["better"] in list(model.classes_) else None
    return float(probs[idx]) if idx is not None else 0.0


def tune_threshold(rows, models, actions, use_rag: bool = True) -> float:
    """Pick the P(better) threshold on dev: maximise 'better' predictions that
    are actually better, penalise false 'better' calls."""
    best_t, best_score = 0.5, None
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        tp = fp = 0
        for r in rows:
            if r["split"] != "dev":
                continue
            model = models.get(r["action"])
            if model is None:
                continue
            f = dict(r["features"])
            if use_rag:
                f.update(rag.rag_features(f, exclude_family=r["family"]))
            p = predict_outcome(model, f, use_rag=False)
            called = p > t
            actually_better = r["label"] == "better"
            if called and actually_better:
                tp += 1
            elif called and not actually_better:
                fp += 1
        score = tp - fp
        if best_score is None or score > best_score:
            best_score, best_t = score, t
    return best_t


def save_models(models, threshold: float, path=None, use_rag: bool = True) -> str:
    """Persist the models + threshold into Agent B's policy file."""
    import joblib
    out = pathlib.Path(path or config.RAG_DIR / "outcome_models.joblib")
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "threshold": threshold,
                 "feature_names": FEATURE_NAMES, "use_rag": use_rag}, out)
    return str(out)


# --------------------------------------------------------------------- CLI

def main() -> int:
    """Fit the per-candidate outcome models and write Agent B's policy file.

    Reads Agent B's own RAG store (the labels produced by label_dataset.py),
    fits one outcome model per candidate on the TRAIN families, tunes the
    decision threshold on the DEV families, and stores the models + threshold
    in knowledge/sim_trim_policy.json (Agent B's policy file).
    """
    import argparse
    import pathlib

    from agent_b.scripts import config, rag

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default="", help="RAG store (default: ours)")
    ap.add_argument("--use-rag", action="store_true",
                    help="include the RAG features in the models")
    ap.add_argument("--no-rag", action="store_true",
                    help="train without the RAG features (ablation)")
    ap.add_argument("--min-rows", type=int, default=5,
                    help="minimum labelled rows before a candidate gets a model")
    args = ap.parse_args()

    records = rag.load_observations()
    if not records:
        print(f"no records in {rag.store_path()} — run label_dataset.py first")
        return 1
    # family-level splits (a family never straddles two splits)
    from agent_b.scripts import splits
    for rec in records:
        rec["split"] = splits.split_of_family(rec.get("family") or "")
    splits.check_no_leak({r["family"]: r["split"] for r in records})

    rows = rows_from_records(records)
    use_rag = False if args.no_rag else args.use_rag
    actions = sorted({r["action"] for r in rows})
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    print(f"records {len(records)} | rows {len(rows)} | train {len(train_rows)} "
          f"| dev {len(dev_rows)} | use_rag {use_rag}")

    models = fit_models(train_rows, actions, use_rag=use_rag)
    fitted = [a for a, m in models.items() if m is not None]
    skipped = [a for a, m in models.items() if m is None]
    if skipped:
        print(f"  candidates without a model (too few labels): {skipped}")
    if not fitted:
        print("no candidate could be fitted — need more labels")
        return 1

    threshold = tune_threshold(dev_rows, models, actions, use_rag=use_rag) \
        if dev_rows else 0.5
    models_path = save_models(models, threshold, use_rag=use_rag)
    print(f"  models -> {models_path}")
    print(f"  decision threshold (tuned on dev): {threshold}")

    policy = {
        "version": 1,
        "owner": "agent_b",
        "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "actions": list(config.ACTIONS),
        "default_action": config.DEFAULT_ACTION,
        "default_trim_action": config.DEFAULT_ACTION,
        "margin": 0.0,
        "model": {"path": models_path, "threshold": threshold,
                  "feature_names": list(FEATURE_NAMES), "use_rag": use_rag,
                  "candidates_with_models": fitted},
        "trained": {"n_records": len(records), "n_rows": len(rows),
                    "n_train_rows": len(train_rows), "n_dev_rows": len(dev_rows),
                    "splits": "family-level, deterministic (agent_b/scripts/splits.py)"},
    }
    from agent_b.scripts import decide
    decide.save_policy(policy)
    snap = config.AGENT_B_DIR / "policies" / "sim_trim_policy.json"
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text(json.dumps(policy, indent=1))
    print(f"  policy -> {config.POLICY_FILE} (snapshot: {snap})")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
