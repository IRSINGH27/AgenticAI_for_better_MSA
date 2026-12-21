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

# the driving signals are TREE-level (the tree is the ground truth); the
# log-likelihood is reported as a diagnostic (how much signal a trim destroyed)
# but it no longer drives the labels or the thresholds
SIGNALS = ("d_composite", "d_recovery")
DIAGNOSTIC_SIGNALS = ("d_lnl",)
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
            if (sc.get("composite") is not None
                    and base.get("composite") is not None):
                d_comp = sc["composite"] - base["composite"]
            d_ll = None
            if (sc.get("dlnl_site") is not None
                    and base.get("dlnl_site") is not None):
                d_ll = sc["dlnl_site"] - base["dlnl_site"]
            rows.append({
                "family": rec.get("family"), "replicate": rec.get("replicate"),
                "split": rec.get("split"), "action": action,
                "label": sc.get("label"),
                "d_recovery": d_rec, "d_composite": d_comp, "d_lnl": d_ll,
                "dlnl_site": sc.get("dlnl_site"),
                "deleted_column_loglik": sc.get("deleted_column_loglik"),
                "composite": sc.get("composite"),
                "features": rec.get("features") or {},
                "recovery": sc.get("split_recovery"),
                "composite": sc.get("composite"),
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
    from agent_b.runtime import rag
    from agent_b.training import train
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
    from agent_b.runtime import rag
    from agent_b.training import train
    f = dict(features)
    if use_rag:
        f.update(rag.rag_features(f))
    try:
        return float(model.predict([train.feature_vector(f, action)])[0])
    except Exception:  # noqa: BLE001
        return 0.0


def learn_thresholds(rows, models, signal, actions, cost=2.0,
                     objective="decision", lam=0.0, min_fired=0,
                     oof_preds=None):
    """Learn one threshold per candidate on the given rows.

    objective="decision" (the original, kept for reproducibility):
        +1 for a correct "trim"   (the tree actually improved)
        +1 for a correct "skip"   (the tree did not get worse)
        -cost for a wrong "trim"  (the tree got worse -> the expensive error)
        Ties are broken by the REALISED tree gain of the fired subset (the
        mean delta-recovery of the cases that would be trimmed), i.e. the
        threshold is judged by what the resulting trees actually look like.

    objective="tree_gain":
        J(tau) = mean realised <signal> of the rows it would trim
                 - lam * P(the trim made the tree worse)
        The threshold is judged ONLY by the tree gain it buys, with lam
        pricing a harmful trim; skipping is free (the baseline scores 0).
        The symmetric "decision" objective scores a correct skip as highly as
        a correct trim, which pushes tau into the unreachable tail of the
        prediction distribution (measured: tau 0.12-0.15 against predictions
        of +-0.06 -> the trimmers could never fire).  This objective asks the
        question we actually care about: does trimming this alignment make
        the tree better?

    `min_fired` skips thresholds that would fire on fewer rows (a threshold
    supported by a single case is not a rule).

    `oof_preds` maps (family, replicate, action) to an OUT-OF-FOLD prediction.
    Thresholds MUST be calibrated on out-of-fold predictions: the model that
    produced the in-sample predictions has seen those rows, so a threshold
    fitted on them fires almost everywhere (measured: 100 % of the dev rows,
    d_recovery -0.0102).
    """
    import bisect
    taus = {}
    for action in actions:
        subset = [r for r in rows if r["action"] == action]
        if not subset:
            taus[action] = None
            continue
        preds = []
        for r in subset:
            if oof_preds is not None:
                key = (r.get("family"), r.get("replicate"), action)
                p = oof_preds.get(key)
                if p is None:
                    p = predict_delta(models, action, r["features"], signal)
            else:
                p = predict_delta(models, action, r["features"], signal)
            preds.append((r, p))
        observed = sorted({round(p, 6) for _r, p in preds})
        # the signal direction matters: for a DISTANCE (lower is better) the
        # trim fires when the predicted delta falls BELOW the threshold
        lower_better = LOWER_IS_BETTER.get(signal, False)
        # The fired rows are always a contiguous block of the rows sorted by
        # their prediction (a suffix for "higher is better", a prefix for
        # "lower is better"), so the threshold search uses prefix sums
        # instead of rescanning every row for every candidate threshold.
        order = sorted(range(len(preds)), key=lambda i: preds[i][1])
        raw = [preds[i][1] for i in order]
        n = len(order)
        # the signal's direction decides what "the tree got worse" means:
        # for d_recovery (higher is better) a negative delta is bad, for
        # d_composite (a distance, lower is better) a positive delta is bad
        sgn = -1.0 if lower_better else 1.0
        p_gain = [0.0] * (n + 1)
        p_neg = [0] * (n + 1)
        p_better = [0] * (n + 1)
        p_worse = [0] * (n + 1)
        for i, idx in enumerate(order):
            r = preds[idx][0]
            g = float(r.get(signal) or 0.0)
            p_gain[i + 1] = p_gain[i] + g
            p_neg[i + 1] = p_neg[i] + (1 if sgn * g < 0 else 0)
            p_better[i + 1] = p_better[i] + (1 if r.get("label") == "better" else 0)
            p_worse[i + 1] = p_worse[i] + (1 if r.get("label") == "worse" else 0)
        best_tau, best_key = None, None
        for tau in observed:
            if lower_better:
                # fires when the prediction is BELOW tau -> the first rows
                end = bisect.bisect_left(raw, tau)
                start = 0
            else:
                # fires when the prediction is ABOVE tau -> the last rows
                start = bisect.bisect_right(raw, tau)
                end = n
            n_fired = end - start
            g_sum = p_gain[end] - p_gain[start]
            n_neg = p_neg[end] - p_neg[start]
            n_better = p_better[end] - p_better[start]
            n_worse = p_worse[end] - p_worse[start]
            if objective == "tree_gain":
                if n_fired and n_fired < min_fired:
                    # a threshold supported by too few rows is not a rule
                    continue
                # the signal's direction decides what "gain" means: for
                # d_recovery (higher is better) the gain is the signal
                # itself, for d_composite (a distance, lower is better) it is
                # its negation
                mean_gain = (sgn * g_sum / n_fired) if n_fired else 0.0
                p_worse_rate = (n_neg / n_fired) if n_fired else 0.0
                # the empty subset means "do not trim": it scores 0 (the
                # baseline) and is always allowed, so the rule only fires when
                # some subset of the rows actually gains something
                q = mean_gain - lam * p_worse_rate
                gain = mean_gain
            else:
                q = float(n_better) - cost * n_worse
                # the skipped rows count as correct skips unless their label
                # is "worse"
                n_skipped = n - n_fired
                n_skipped_worse = (p_worse[n] - n_worse)
                q += n_skipped - n_skipped_worse
                # tie-break: the realised tree gain of the trimmed subset
                gain = (g_sum / n_fired) if n_fired else -9.9
            key = (round(q, 6), round(gain, 6))
            if best_key is None or key > best_key:
                best_key, best_tau = key, tau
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
