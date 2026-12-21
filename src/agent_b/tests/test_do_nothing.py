"""`none` must be a strict no-op: the output is Agent A's alignment, unchanged."""
from agent_b.runtime import decide
from agent_b.core import trimmers

ALN = (">a\nMKVLAAC--GG\n"
       ">b\nMKVLAACPPGG\n"
       ">c\nMKVLA-C--GG\n"
       ">d\nMKVLAAC--GG\n")


def test_none_is_the_identity():
    assert trimmers.apply("none", ALN) == ALN
    assert decide.apply_action("none", ALN) == ALN


def test_decide_defaults_to_none_without_a_trained_model():
    # point the policy at an empty temp file: the decision must be "none"
    import os
    import pathlib
    import tempfile
    old = os.environ.get("AGENTB_POLICY")
    tmp = pathlib.Path(tempfile.mkdtemp()) / "policy.json"
    tmp.write_text("{}")
    os.environ["AGENTB_POLICY"] = str(tmp)
    try:
        d = decide.decide(ALN, use_llm=False, use_rag=False)
    finally:
        if old is None:
            os.environ.pop("AGENTB_POLICY", None)
        else:
            os.environ["AGENTB_POLICY"] = old
    assert d["action"] == "none", d
    assert d["action"] in decide.config.ACTIONS
