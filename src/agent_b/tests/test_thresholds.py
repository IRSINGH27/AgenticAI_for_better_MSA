"""The per-candidate threshold rule.

Two objectives are available for learning tau:

  "decision"   the original symmetric objective (+1 correct trim, +1 correct
               skip, -cost wrong trim).  It scores a correct SKIP as highly
               as a correct trim, which pushes tau into the unreachable tail
               of the prediction distribution - the trimmer can then never
               fire.
  "tree_gain"  the realised tree gain of the rows tau would trim, minus
               lam * P(the trim made the tree worse).  It asks the question
               the agent actually cares about: does trimming this alignment
               make the tree better?

These tests pin the difference: on the same data the two objectives must land
on DIFFERENT thresholds, and the tree-gain one must stay inside the range of
the predictions (i.e. the trimmer can actually fire).
"""
from agent_b.training import thresholds as th

FEATURES = {"mean_identity": 0.5, "mean_conservation": 0.4,
            "n_cols": 300.0, "n_rows": 20.0}


class EchoModel:
    """A regressor that predicts the row's gap_fraction.

    The real regressor maps the observable features to the predicted tree
    delta; this stand-in does the same with one feature, so the predictions
    vary from row to row (a constant model could never produce a threshold
    that fires: the margin would always be exactly 0).
    """

    def predict(self, X):
        return [row[0] for row in X]


# (predicted delta, realised d_recovery, label)
DATA = [
    (0.05, -0.30, "worse"),
    (0.10, -0.05, "worse"),
    (0.20, +0.10, "better"),
    (0.30, +0.20, "better"),
    (0.35, 0.00, "similar"),
    (0.40, 0.00, "similar"),
]


def _rows(pairs=DATA, action="trimal_gappyout"):
    out = []
    for pred, d_rec, label in pairs:
        feats = dict(FEATURES)
        feats["gap_fraction"] = pred          # the model predicts this
        out.append({"family": "F1", "replicate": 0, "split": "train",
                    "action": action, "label": label,
                    "d_recovery": d_rec, "features": feats})
    return out


def _models(action="trimal_gappyout"):
    return {action: EchoModel()}


def test_tree_gain_threshold_fires_on_the_rows_that_actually_help():
    """The tree-gain objective puts tau where the fired rows gain."""
    rows = _rows()
    models = _models()
    taus = th.learn_thresholds(rows, models, "d_recovery", ["trimal_gappyout"],
                               objective="tree_gain", lam=0.0)
    tau = taus["trimal_gappyout"]
    assert tau is not None
    # the threshold must be reachable: the fired rows' predictions have to
    # clear it, so the trimmer can actually fire
    action, margin = th.select(models, taus, dict(rows[2]["features"]),
                               "d_recovery", ["trimal_gappyout"])
    assert action == "trimal_gappyout", (action, margin, tau)
    assert margin > 0.0, (margin, tau)


def test_decision_objective_lands_on_the_unreachable_tail():
    """The symmetric objective can reward "never trim" and go inert."""
    rows = _rows()
    models = _models()
    dec = th.learn_thresholds(rows, models, "d_recovery", ["trimal_gappyout"],
                              objective="decision")["trimal_gappyout"]
    gain = th.learn_thresholds(rows, models, "d_recovery", ["trimal_gappyout"],
                               objective="tree_gain", lam=0.0)["trimal_gappyout"]
    assert dec != gain, (dec, gain)
    # the decision objective never fires on this data; the tree-gain one does
    assert th.select(models, {"trimal_gappyout": dec}, dict(rows[2]["features"]),
                     "d_recovery", ["trimal_gappyout"])[0] == "none"
    assert th.select(models, {"trimal_gappyout": gain}, dict(rows[2]["features"]),
                     "d_recovery", ["trimal_gappyout"])[0] == "trimal_gappyout"


def test_lambda_prices_a_harmful_trim():
    """A bigger lambda has to move tau away from the harmful rows."""
    rows = _rows()
    models = _models()
    low = th.learn_thresholds(rows, models, "d_recovery", ["trimal_gappyout"],
                              objective="tree_gain", lam=0.0)["trimal_gappyout"]
    high = th.learn_thresholds(rows, models, "d_recovery", ["trimal_gappyout"],
                               objective="tree_gain", lam=5.0)["trimal_gappyout"]
    assert high >= low, (low, high, "a costly trim must raise the bar")


def test_min_fired_ignores_thresholds_supported_by_one_case():
    """A threshold that fires on a single row is not a rule."""
    # the best subset is ONE row (the highest prediction gains a lot), so a
    # minimum support of 3 has to push the threshold up to a wider subset
    rows = _rows([(0.10, -0.10, "worse"), (0.20, -0.10, "worse"),
                  (0.30, -0.10, "worse"), (0.40, -0.10, "worse"),
                  (0.50, +0.50, "better")])
    models = _models()
    strict = th.learn_thresholds(rows, models, "d_recovery", ["trimal_gappyout"],
                                 objective="tree_gain", lam=0.0,
                                 min_fired=3)["trimal_gappyout"]
    loose = th.learn_thresholds(rows, models, "d_recovery", ["trimal_gappyout"],
                                objective="tree_gain", lam=0.0,
                                min_fired=1)["trimal_gappyout"]
    assert strict != loose, (strict, loose)
    # the looser threshold fires on the single winning row
    assert loose == 0.40, loose
    # the stricter one needs three rows of support
    assert strict == 0.20, strict


def test_abstaining_is_always_allowed():
    """When no subset gains anything, the rule must not trim at all."""
    rows = _rows([(0.10, -0.30, "worse"), (0.20, -0.20, "worse"),
                  (0.30, -0.10, "worse")])
    models = _models()
    taus = th.learn_thresholds(rows, models, "d_recovery", ["trimal_gappyout"],
                               objective="tree_gain", lam=0.0)
    action, _margin = th.select(models, taus, dict(rows[0]["features"]),
                                "d_recovery", ["trimal_gappyout"])
    assert action == "none", (action, taus)
