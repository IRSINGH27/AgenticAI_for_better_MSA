"""Agent B's decision: none | trimal_gappyout | trimal_automated1 |
bmge_default | esm_trim.

Contract (from the brief):
  * input  : Agent A's untrimmed alignment + observable features only
  * output : one action; the output alignment is a column subset of the input
  * decide() takes NO tree argument and never imports the tree evaluator
  * default is `none`; a trimmer fires only when the predicted gain beats a
    margin that was tuned on dev
"""
import json

from . import config, features as feat_mod, llm_client, rag


def load_policy() -> dict:
    if not config.POLICY_FILE.exists():
        return {}
    try:
        return json.loads(config.POLICY_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_policy(policy: dict) -> None:
    config.POLICY_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.POLICY_FILE.write_text(json.dumps(policy, indent=1))


def alignment_summary(alignment_text: str) -> str:
    """Compact, observable-only summary for the LLM feature."""
    f = feat_mod.alignment_features(alignment_text)
    keys = ("n_rows", "n_cols", "gap_fraction", "mean_identity",
            "mean_conservation", "high_gap_fraction_of_cols",
            "gap_runs_per_row_mean")
    return "\n".join(f"{k}: {f.get(k)}" for k in keys if k in f)


def decide(alignment_text: str, fasta_text: str = "",
           family: str | None = None, use_llm: bool = True,
           use_rag: bool = True) -> dict:
    """Choose an action for this alignment (no ground truth involved)."""
    policy = load_policy()
    margin = float(policy.get("margin", config.DEFAULT_MARGIN))
    f = feat_mod.alignment_features(alignment_text)

    if family:
        f["family"] = family
    if use_rag:
        f.update(rag.rag_features(f, exclude_family=family))
    if use_llm:
        opinion = llm_client.trim_opinion(alignment_summary(alignment_text))
        f["llm_trim_helps"] = 1.0 if opinion.get("trim_helps") else 0.0
        f["llm_confidence"] = float(opinion.get("confidence", 0.0))

    model_info = policy.get("model") or {}
    predicted_gain = 0.0
    if model_info.get("path"):
        predicted_gain = _predict_gain(model_info, f)
    else:
        # no trained model yet -> default is `none` (never trim blind)
        return {"action": config.DEFAULT_ACTION,
                "reason": "no trained model yet -> none",
                "predicted_gain": 0.0, "margin": margin,
                "features": f, "confidence": "low"}

    if predicted_gain > margin:
        action = policy.get("default_trim_action", config.TRIMAL_GAPPYOUT)
        return {"action": action,
                "reason": f"predicted gain {predicted_gain:.4f} > margin {margin:.4f}",
                "predicted_gain": predicted_gain, "margin": margin,
                "features": f, "confidence": "medium"}
    return {"action": config.DEFAULT_ACTION,
            "reason": f"predicted gain {predicted_gain:.4f} <= margin {margin:.4f}",
            "predicted_gain": predicted_gain, "margin": margin,
            "features": f, "confidence": "medium"}


def _predict_gain(model_info: dict, features: dict) -> float:
    """Predicted tree-quality gain of trimming (model trained in Phase 6)."""
    try:
        import joblib
        model = joblib.load(model_info["path"])
        names = model_info.get("feature_names") or []
        x = [[float(features.get(n, 0.0)) for n in names]]
        return float(model.predict(x)[0])
    except Exception:  # noqa: BLE001
        return 0.0


def apply_action(action: str, alignment_text: str, fasta_text: str = "") -> str:
    """Run the chosen trimmer (column subset guaranteed)."""
    from . import trimmers
    if action == config.DEFAULT_ACTION:
        return alignment_text
    return trimmers.apply(action, alignment_text, fasta_text)
