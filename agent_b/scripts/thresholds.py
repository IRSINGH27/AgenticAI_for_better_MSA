"""Learn the trimming thresholds FROM THE TREE OUTCOMES.

The brief for this agent: decide whether and how to trim by asking *what happens
to the tree* — the tree is the ground truth, not the alignment.

For every (family, replicate, candidate) we measure the tree-level deltas
against the untrimmed baseline:

    d_recovery   = split_recovery(trimmed) - split_recovery(none)   (higher better)
    d_composite  = composite(trimmed)  - composite(none)             (lower better)
    d_lnl        = lnL_per_site(trimmed) - lnL_per_site(none)       (higher better)

The decision rule is a **threshold on the predicted tree delta**:

    predicted delta (from the observable features) > tau_candidate  ->  trim
                                                                    else  ->  none

`tau_candidate` is LEARNED on the train families: the threshold that best
separates "the tree got worse" from "the tree is fine or better", with a cost
for trimming when the tree actually got worse (the expensive error).

The signal (recovery / composite / lnL), the cost weighting and the model
hyper-parameters are selected on the DEV families; the test families are scored
once, at the end.
"""
import statistics
from collections import defaultdict

SIGNALS = ("d_recovery", "d_composite", "d_lnl")
LOWER_IS_BETTER = {"d_recovery": False, "d_composite": True, "d_lnl": False}


def tree_deltas(records):
    """-> rows with the tree-level deltas of every candidate vs `none`."""
    rows = []
    for rec in records:
        by_action = {r["action"]: r for r in rec.get("results", [])}
        base = by_action.get("none")
        if not base:
            continue
        for action, sc in by_action.items():
            if action == "none":
                continue
            d_rec = None
            d_comp = None
            if (sc.get("split_recovery") is not None
                    and base.get("split_recovery") is not None):
                d_rec = sc["split_recovery"] - base["split_recovery"]
            if (sc.get("composite_strict") is not None
                    and base.get("composite_strict") is not None):
                d_comp = sc["composite_strict"] - base["composite_strict"]
            d_ll = None
            if (sc.get("dlnl_site") is not None
                    and base.get("dlnl_site") is not None):
                d_ll = sc["dlnl_site"] - base["dlnl_site"]
            rows.append({
                "family": rec.get("family"), "replicate": rec.get("replicate"),
                "split": rec.get("split"), "action": action,
                "label": sc.get("label"),
                "d_recovery": d_rec, "d_composite": d_comp, "d_lnl": d_ll,
                "features": rec.get("features") or {},
                "recovery": sc.get("split_recovery"),
                "composite": sc.get("composite_strict"),
            })
    return rows


def family_means(rows, key):
    """Family-level means of a signal (replicates are clustered, so the family
    is the unit of analysis)."""
    per = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            per[r["family"]].append(r[key])
    return {f: statistics.mean(v) for f, v in per.items()}


def fit_regressors(rows, signal, actions, use_rag=False, seed=42):
    """One regressor per candidate: features -> predicted tree delta."""
    from sklearn.ensemble import GradientBoostingRegressor
    from agent_b.scripts import rag, train
    models = {}
    for action in actions:
        X, y = [], []
        for r in rows:
            if r["action"] != action or r.get(signal) is None:
                continue
            f = dict(r["features"])
            if use_rag:
                f.update(rag.rag_features(f, exclude_family=r["family"]))
            X.append(train.feature_vector(f, action))
            y.append(float(r[signal]))
        if len(set(y)) < 2 or len(y) < 8:
            models[action] = None       # not enough signal to model this candidate
            continue
        reg = GradientBoostingRegressor(n_estimators=60, max_depth=3,
                                        random_state=seed)
        reg.fit(X, y)
        models[action] = reg
    return models


def predict_delta(models, action, features, signal, use_rag=False):
    """Predicted tree delta for one candidate (0.0 when no model)."""
    model = models.get(action)
    if model is None:
        return 0.0
    from agent_b.scripts import rag, train
    f = dict(features)
    if use_rag:
        f.update(rag.rag_features(f))
    try:
        return float(model.predict([train.feature_vector(f, action)])[0])
    except Exception:  # noqa: BLE001
        return 0.0


def learn_thresholds(rows, models, signal, actions, cost=2.0):
    """Learn one threshold per candidate on the given rows.

    The threshold is searched over the observed predicted deltas; the objective
    is the decision quality:
        +1 for a correct "trim"   (the tree actually improved)
        +1 for a correct "skip"   (the tree did not get worse)
        -cost for a wrong "trim"  (the tree got worse -> the expensive error)
    """
    taus = {}
    for action in actions:
        subset = [r for r in rows if r["action"] == action]
        if not subset:
            taus[action] = None
            continue
        preds = [(r, predict_delta(models, action, r["features"], signal))
                 for r in subset]
        observed = sorted({round(p, 6) for _r, p in preds})
        best_tau, best_q = None, None
        for tau in observed:
            q = 0.0
            for r, p in preds:
                trim = (p > tau)
                if trim and r["label"] == "better":
                    q += 1.0
                elif trim and r["label"] == "worse":
                    q -= cost
                elif not trim and r["label"] != "worse":
                    q += 1.0
            if best_q is None or q > best_q:
                best_q, best_tau = q, tau
        taus[action] = best_tau
    return taus


def select(models, taus, features, signal, actions, use_rag=False):
    """The learned selection: the candidate whose predicted tree delta clears
    its learned threshold by the widest margin (else `none`)."""
    best_action, best_margin = "none", 0.0
    for action in actions:
        tau = taus.get(action)
        if tau is None:
            continue
        pred = predict_delta(models, action, features, signal, use_rag=use_rag)
        margin = (tau - pred) if LOWER_IS_BETTER[signal] else (pred - tau)
        if margin > best_margin:
            best_margin, best_action = margin, action
    return best_action, best_margin


def evaluate_selection(rows, models, taus, signal, actions, use_rag=False):
    """Outcome of the learned selection on these rows: how often it trims,
    and the tree delta it achieves (family-level means)."""
    per_family = defaultdict(list)
    trimmed = 0
    for r in rows:
        action, _margin = select(models, taus, r["features"], signal, actions,
                                use_rag=use_rag)
        if action != "none":
            trimmed += 1
            per_family[r["family"]].append(r)
    out = {"n_rows": len(rows), "n_trimmed": trimmed,
           "trim_rate": round(trimmed / len(rows), 4) if rows else 0.0,
           "families_trimmed": len(per_family)}
    return out, per_family
