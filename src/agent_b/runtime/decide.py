"""Agent B's decision: none | trimal_gappyout | trimal_automated1 |
bmge_default | esm_trim.

Contract (from the brief):
  * input  : Agent A's untrimmed alignment + observable features only
  * output : one action; the output alignment is a column subset of the input
  * decide() takes NO tree argument and never imports the tree evaluator
  * default is `none`; a trimmer fires only when its P(better) beats the
    threshold tuned on dev

The decision is a *selection*: every candidate strategy is scored by its own
model (predicting better / similar / worse), and the candidate with the best
predicted outcome wins.  `none` is always a candidate, so "do not trim" is a
first-class choice.  The RAG features and the LLM opinion are inputs to the
models, never the decision itself.
"""
import json

from agent_b.core import config
from agent_b.core import features as feat_mod
from agent_b.runtime import llm_client
from agent_b.runtime import rag

CANDIDATES = ("none", "trimal_gappyout", "trimal_automated1", "bmge_default",
              "esm_trim")


def load_policy() -> dict:
    path = config.policy_file()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_policy(policy: dict) -> None:
    path = config.policy_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(policy, indent=1))


def alignment_summary(alignment_text: str) -> str:
    """Compact, observable-only summary for the LLM feature."""
    f = feat_mod.alignment_features(alignment_text)
    keys = ("n_rows", "n_cols", "gap_fraction", "mean_identity",
            "mean_conservation", "high_gap_fraction_of_cols",
            "gap_runs_per_row_mean")
    return "\n".join(f"{k}: {f.get(k)}" for k in keys if k in f)


def _load_models(policy: dict):
    path = (policy.get("model") or {}).get("path")
    if not path:
        return None, 0.5
    try:
        import joblib
        blob = joblib.load(path)
        return blob.get("models"), float(blob.get("threshold", 0.5))
    except Exception:  # noqa: BLE001
        return None, 0.5


def predict_outcomes(features: dict, models, threshold: float,
                     use_rag: bool = True) -> dict:
    """P(better) per candidate."""
    from agent_b.training import train
    out = {}
    for cand in CANDIDATES:
        model = (models or {}).get(cand)
        if model is None:
            out[cand] = 0.0
            continue
        f = dict(features)
        if use_rag:
            f.update(rag.rag_features(f))
        try:
            probs = model.predict_proba([train.feature_vector(f, cand)])[0]
            classes = list(model.classes_)
            idx = classes.index(train.OUTCOME_INDEX["better"]) \
                if train.OUTCOME_INDEX["better"] in classes else None
            out[cand] = float(probs[idx]) if idx is not None else 0.0
        except Exception:  # noqa: BLE001
            out[cand] = 0.0
    return out


def decide(alignment_text: str, fasta_text: str = "",
           family: str | None = None, use_llm: bool = True,
           use_rag: bool = True) -> dict:
    """Choose an action for this alignment (no ground truth involved)."""
    policy = load_policy()
    f = feat_mod.alignment_features(alignment_text)
    if family:
        f["family"] = family
    if use_rag:
        f.update(rag.rag_features(f, exclude_family=family))
    if use_llm:
        opinion = llm_client.trim_opinion(alignment_summary(alignment_text))
        f["llm_trim_helps"] = 1.0 if opinion.get("trim_helps") else 0.0
        f["llm_confidence"] = float(opinion.get("confidence", 0.0))

    models, threshold = _load_models(policy)
    rule = policy.get("threshold_rule") or {}
    if models and rule.get("taus"):
        action, margin, reasons = _select_by_threshold(models, rule, f,
                                                      use_rag=use_rag)
        return {"action": action,
                "reason": reasons,
                "predicted_outcomes": {},
                "threshold": margin,
                "features": f, "confidence": "medium"}
    if not models:
        # no trained model yet -> default is `none` (never trim blind)
        return {"action": config.DEFAULT_ACTION,
                "reason": "no trained model yet -> none",
                "predicted_outcomes": {}, "threshold": threshold,
                "features": f, "confidence": "low"}

    outcomes = predict_outcomes(f, models, threshold, use_rag=use_rag)
    ranked = sorted(outcomes.items(), key=lambda kv: -kv[1])
    best, best_p = ranked[0]
    runner_up = ranked[1][0] if len(ranked) > 1 else None
    if best == config.DEFAULT_ACTION or best_p <= threshold:
        return {"action": config.DEFAULT_ACTION,
                "reason": (f"no candidate beats the threshold "
                           f"(best {best} P(better)={best_p:.2f} "
                           f"<= {threshold:.2f})"),
                "predicted_outcomes": {k: round(v, 4) for k, v in outcomes.items()},
                "threshold": threshold, "features": f, "confidence": "medium"}
    return {"action": best,
            "reason": (f"selected {best} (P(better)={best_p:.2f} > "
                       f"{threshold:.2f}; runner-up {runner_up})"),
            "predicted_outcomes": {k: round(v, 4) for k, v in outcomes.items()},
            "threshold": threshold, "features": f, "confidence": "medium"}


def _select_by_threshold(models, rule, features, use_rag=True):
    """The learned selection: the candidate whose PREDICTED tree delta clears
    its learned threshold by the widest margin (otherwise `none`).

    The thresholds are learned from the tree outcomes (better/similar/worse) on
    the train families; the signal and the cost weighting are selected on dev.
    """
    from agent_b.training import thresholds as th
    signal = rule.get("signal") or "d_recovery"
    taus = rule.get("taus") or {}
    candidates = rule.get("candidates") or []
    best_action, best_margin, preds = "none", 0.0, {}
    for action in candidates:
        tau = taus.get(action)
        if tau is None:
            continue
        pred = th.predict_delta(models, action, features, signal, use_rag=use_rag)
        preds[action] = round(pred, 5)
        margin = (tau - pred) if th.LOWER_IS_BETTER.get(signal) else (pred - tau)
        if margin > best_margin:
            best_margin, best_action = margin, action
    reasons = (f"learned threshold rule ({signal}): "
               f"{best_action} (margin {best_margin:+.4f}; "
               f"predicted deltas {preds})")
    return best_action, best_margin, reasons


def apply_action(action: str, alignment_text: str, fasta_text: str = "") -> str:
    """Run the chosen trimmer (column subset guaranteed)."""
    from agent_b.core import trimmers
    if action == config.DEFAULT_ACTION:
        return alignment_text
    return trimmers.apply(action, alignment_text, fasta_text)
