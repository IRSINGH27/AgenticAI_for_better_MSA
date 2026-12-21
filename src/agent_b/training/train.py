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
import statistics
import sys

if __package__ in (None, ""):          # allow running the file directly
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from agent_b.core import config
    from agent_b.runtime import rag
else:
    from agent_b.core import config
    from agent_b.runtime import rag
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


def oof_predictions(trows, signal, actions, use_rag=False, folds=5, seed=42):
    """Out-of-FOLD predictions for every train row (5 folds over families).

    A threshold fitted on in-sample predictions is fitted on a model that has
    already seen the row, so it fires everywhere; the threshold has to be
    calibrated on predictions the model has NOT seen.  For every fold the
    models are re-fitted on the other families and used to predict the
    held-out ones.
    """
    import random
    from agent_b.training import thresholds as th
    families = sorted({r["family"] for r in trows if r.get("split") == "train"})
    if len(families) < 4:
        return {}
    rng = random.Random(seed)
    shuffled = families[:]
    rng.shuffle(shuffled)
    buckets = [shuffled[i::folds] for i in range(folds)]
    out = {}
    for k in range(folds):
        held = set(buckets[k])
        fit_rows = [r for r in trows
                    if r.get("split") == "train" and r["family"] not in held]
        held_rows = [r for r in trows
                     if r.get("split") == "train" and r["family"] in held]
        if not fit_rows or not held_rows:
            continue
        models = th.fit_regressors(fit_rows, signal, actions, use_rag=use_rag)
        for r in held_rows:
            p = th.predict_delta(models, r["action"], r["features"], signal)
            if p is not None:
                out[(r["family"], r.get("replicate"), r["action"])] = p
    return out


def nested_cv_estimate(trows, signal, actions, use_rag=False, folds=5, seed=42,
                       objective="decision", lam=0.0, min_fired=0):
    """Nested CV over TRAIN families: models AND thresholds are re-fitted per
    fold, so the estimate of the whole procedure is not optimistic."""
    import random
    import statistics as st
    from agent_b.training import thresholds as th
    families = sorted({r["family"] for r in trows if r.get("split") == "train"})
    folds = max(2, min(folds, len(families)))
    if len(families) < 3:
        return {"n_folds": 0, "trim_rate": 0.0, "d_recovery": 0.0,
                "ci_lo": None, "ci_hi": None, "families": len(families)}
    rng = random.Random(seed)
    shuffled = families[:]
    rng.shuffle(shuffled)
    buckets = [shuffled[i::folds] for i in range(folds)]
    per_family = {}
    trimmed = total = 0
    for k in range(folds):
        held = set(buckets[k])
        fit_rows = [r for r in trows
                    if r.get("split") == "train" and r["family"] not in held]
        held_rows = [r for r in trows
                     if r.get("split") == "train" and r["family"] in held]
        if not fit_rows or not held_rows:
            continue
        models = th.fit_regressors(fit_rows, signal, actions, use_rag=use_rag)
        oof = oof_predictions(fit_rows, signal, actions, use_rag=use_rag)
        taus = th.learn_thresholds(fit_rows, models, signal, actions,
                                   objective=objective, lam=lam,
                                   min_fired=min_fired, oof_preds=oof)
        for r in held_rows:
            action, _m = th.select(models, taus, r["features"], signal, actions,
                                   use_rag=use_rag)
            total += 1
            if action != "none":
                trimmed += 1
                per_family.setdefault(r["family"], []).append(
                    r.get("d_recovery") or 0.0)
    from agent_b.core import stats
    mean, lo, hi = stats.cluster_bootstrap_ci(per_family)
    return {"n_folds": folds, "n_rows": total, "trim_rate": round(trimmed / total, 4) if total else 0.0,
            "d_recovery": mean, "ci_lo": lo, "ci_hi": hi,
            "families": len(per_family)}


def save_models(models, threshold: float = 0.5, path=None, use_rag: bool = True) -> str:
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

    from agent_b.core import config
    from agent_b.runtime import rag
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default="", help="RAG store (default: ours)")
    ap.add_argument("--use-rag", action="store_true",
                    help="include the RAG features in the models")
    ap.add_argument("--no-rag", action="store_true",
                    help="train without the RAG features (ablation)")
    ap.add_argument("--min-rows", type=int, default=5,
                    help="minimum labelled rows before a candidate gets a model")
    ap.add_argument("--tau-objective", default="decision",
                    choices=["decision", "tree_gain"],
                    help="how the per-candidate threshold is scored: "
                         "'decision' (the original symmetric objective) or "
                         "'tree_gain' (the realised tree gain minus lam * "
                         "P(harmful trim))")
    ap.add_argument("--tau-lam", default="0.0",
                    help="comma list of lambda values to select on DEV "
                         "(only used with --tau-objective tree_gain)")
    ap.add_argument("--tau-min-fired", type=int, default=3,
                    help="a threshold must be supported by at least this many "
                         "rows to be considered (tree_gain objective)")
    args = ap.parse_args()

    records = rag.load_observations()
    if not records:
        print(f"no records in {rag.store_path()} — run label_dataset.py first")
        return 1
    # family-level splits (a family never straddles two splits)
    from agent_b.core import splits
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

    # ---- the threshold rule: learned from the TREE outcomes
    from agent_b.training import thresholds as th
    trows = th.tree_deltas(records)
    train_t = [r for r in trows if r["split"] == "train"]
    dev_t = [r for r in trows if r["split"] == "dev"]
    actions = sorted({r["action"] for r in trows if r["action"] != "none"})

    lams = [float(x) for x in str(args.tau_lam).split(",") if str(x).strip()]
    if not lams:
        lams = [0.0]
    best = None
    for signal in th.SIGNALS:
        models_sig = th.fit_regressors(train_t, signal, actions, use_rag=use_rag)
        oof = oof_predictions(train_t, signal, actions, use_rag=use_rag)
        print(f"  signal {signal:12s} out-of-fold predictions: {len(oof)}")
        for lam in lams:
            taus_sig = th.learn_thresholds(train_t, models_sig, signal, actions,
                                            objective=args.tau_objective, lam=lam,
                                            min_fired=args.tau_min_fired,
                                            oof_preds=oof)
            ev, _per = th.evaluate_selection(dev_t, models_sig, taus_sig, signal,
                                             actions, use_rag=use_rag)
            # dev quality: the tree delta the selection actually achieves
            sel_rows = [r for r in dev_t
                        if th.select(models_sig, taus_sig, r["features"], signal,
                                     actions, use_rag=use_rag)[0] != "none"]
            gains = [r["d_recovery"] for r in sel_rows
                     if r.get("d_recovery") is not None]
            dev_gain = statistics.mean(gains) if gains else 0.0
            print(f"  signal {signal:12s} lam {lam:<4} trimmed "
                  f"{ev['n_trimmed']}/{ev['n_rows']} ({ev['trim_rate']:.0%}) | "
                  f"dev Δrecovery {dev_gain:+.4f}")
            if best is None or dev_gain > best[1]:
                best = (signal, dev_gain, models_sig, taus_sig, ev, lam)
    if best is None:
        print("no signal could be evaluated — need more labels")
        return 1
    signal, dev_gain, models_sig, taus_sig, ev, lam = best
    print(f"  selected signal: {signal} (dev Δrecovery {dev_gain:+.4f}, "
          f"objective {args.tau_objective}, lam {lam})")
    fitted = [a for a, m in models_sig.items() if m is not None]
    skipped = [a for a, m in models_sig.items() if m is None]
    if skipped:
        print(f"  candidates without a model (too little signal): {skipped}")

    # nested CV over TRAIN families: the whole procedure (model + threshold)
    # is re-fitted per fold, so the estimate is not optimistic
    cv = nested_cv_estimate(trows, signal, actions, use_rag=use_rag,
                            objective=args.tau_objective, lam=lam,
                            min_fired=args.tau_min_fired)
    ci = (f"[{cv['ci_lo']:+.4f}, {cv['ci_hi']:+.4f}]"
          if cv.get("ci_lo") is not None else "[no trims selected]")
    print(f"  nested-CV (train families): trim rate {cv['trim_rate']:.0%}, "
          f"Δrecovery {cv['d_recovery']:+.4f} {ci}")

    models_path = save_models(models_sig, use_rag=use_rag)
    print(f"  models -> {models_path}")
    print(f"  learned thresholds: { {k: (round(v, 4) if v is not None else None) for k, v in taus_sig.items()} }")

    policy = {
        "version": 1,
        "owner": "agent_b",
        "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "actions": list(config.ACTIONS),
        "default_action": config.DEFAULT_ACTION,
        "default_trim_action": config.DEFAULT_ACTION,
        "margin": 0.0,
        "model": {"path": models_path,
                  "threshold": 0.5,          # legacy classifier path only
                  "rule": "threshold",
                  "feature_names": list(FEATURE_NAMES), "use_rag": use_rag,
                  "candidates_with_models": fitted},
        "threshold_rule": {"signal": signal, "taus": taus_sig,
                           "candidates": actions,
                           "objective": args.tau_objective,
                           "lam": lam,
                           "min_fired": args.tau_min_fired,
                           "description": "trim candidate c only when its "
                                          "PREDICTED tree delta clears the "
                                          "learned threshold tau_c; thresholds "
                                          "are learned from the tree outcomes "
                                          "(better/similar/worse) on train"},
        "cross_validation": cv,
        "trained": {"n_records": len(records), "n_rows": len(rows),
                    "n_train_rows": len(train_rows), "n_dev_rows": len(dev_rows),
                    "n_train_families": len({r["family"] for r in train_rows}),
                    "n_dev_families": len({r["family"] for r in dev_rows}),
                    "splits": "family-level, deterministic (src/agent_b/core/splits.py)"},
    }
    from agent_b.runtime import decide
    # keep the tuned composite settings (weight/form) in the policy
    prev = decide.load_policy() or {}
    if prev.get("composite"):
        policy["composite"] = prev["composite"]
    decide.save_policy(policy)
    snap = config.AGENT_B_DIR / "policies" / "sim_trim_policy.json"
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text(json.dumps(policy, indent=1))
    print(f"  policy -> {config.POLICY_FILE} (snapshot: {snap})")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
