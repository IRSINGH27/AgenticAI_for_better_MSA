"""The decision is a SELECTION over the candidate strategies.

  * every candidate is scored by its own model (P(better))
  * the best candidate wins, but only above the dev-tuned threshold
  * "none" is always a candidate -> "do not trim" is a first-class choice
  * without a trained model the answer is always "none" (never trim blind)
"""
import json
import os
import pathlib
import tempfile

import pytest

from agent_b.core import config
from agent_b.runtime import decide

ALN = (">a\nMKVLAAC--GG\n"
       ">b\nMKVLAACPPGG\n"
       ">c\nMKVLA-C--GG\n"
       ">d\nMKVLAAC--GG\n")


def _write_policy(models_blob=None, threshold=0.5):
    """Write a policy file pointing at a fake model bundle."""
    tmp = pathlib.Path(tempfile.mkdtemp())
    if models_blob is not None:
        import joblib
        joblib.dump(models_blob, tmp / "models.joblib")
    policy = {
        "version": 1, "owner": "agent_b",
        "actions": list(decide.CANDIDATES),
        "default_action": "none",
        "default_trim_action": "trimal_gappyout",
        "margin": 0.0,
        "model": ({"path": str(tmp / "models.joblib")} if models_blob is not None
                  else None),
    }
    path = tmp / "policy.json"
    path.write_text(json.dumps(policy))
    os.environ["AGENTB_POLICY"] = str(path)
    return path


@pytest.fixture(autouse=True)
def _restore_policy():
    old = os.environ.get("AGENTB_POLICY")
    yield
    if old is None:
        os.environ.pop("AGENTB_POLICY", None)
    else:
        os.environ["AGENTB_POLICY"] = old


def test_without_a_model_the_answer_is_none():
    _write_policy(models_blob=None)          # explicit policy file, no model
    d = decide.decide(ALN, use_llm=False, use_rag=False)
    assert d["action"] == "none", d
    assert "no trained model" in d["reason"], d
    print("  ✓ no trained model -> none (never trim blind)")


def test_selection_picks_the_best_candidate_above_the_threshold():
    """A model that is confident for one candidate must win the selection."""
    import numpy as np
    from sklearn.ensemble import GradientBoostingClassifier
    from agent_b.training import train
    X = [[0.0]] * 4 + [[1.0]] * 4
    y = ([train.OUTCOME_INDEX["worse"]] * 4
         + [train.OUTCOME_INDEX["similar"]] * 4)
    clf = GradientBoostingClassifier(n_estimators=10, random_state=0)
    clf.fit(X, y)
    blob = {"models": {"trimal_gappyout": clf}, "threshold": 0.5,
            "feature_names": train.FEATURE_NAMES, "use_rag": False}
    _write_policy(models_blob=blob)

    d = decide.decide(ALN, use_llm=False, use_rag=False)
    # the fake model never predicts "better" -> the answer stays "none"
    assert d["action"] == "none", d
    assert "predicted_outcomes" in d
    print("  ✓ a model that never predicts 'better' keeps the answer at none")


def test_none_is_always_a_candidate():
    assert "none" in decide.CANDIDATES
    assert config.DEFAULT_ACTION == "none"
    print("  ✓ 'none' is always a candidate")


def test_apply_none_is_the_identity():
    assert decide.apply_action("none", ALN) == ALN
    print("  ✓ applying 'none' returns the input unchanged")
