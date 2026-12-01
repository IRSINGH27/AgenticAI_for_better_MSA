"""`none` must be a strict no-op: the output is Agent A's alignment, unchanged."""
from agent_b.scripts import decide, trimmers

ALN = (">a\nMKVLAAC--GG\n"
       ">b\nMKVLAACPPGG\n"
       ">c\nMKVLA-C--GG\n"
       ">d\nMKVLAAC--GG\n")


def test_none_is_the_identity():
    assert trimmers.apply("none", ALN) == ALN
    assert decide.apply_action("none", ALN) == ALN


def test_decide_defaults_to_none_without_a_trained_model():
    d = decide.decide(ALN, use_llm=False, use_rag=False)
    assert d["action"] == "none", d
    assert d["action"] in decide.config.ACTIONS
