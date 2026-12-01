"""Every trimmer must return a COLUMN SUBSET of its input.

Same rows, same names, same order, same residue content per row — only whole
columns may be dropped.  No realignment, no residue moves.
"""
import pytest

from agent_b.scripts import trimmers

ALN = (">a\nMKVLAAC--GG\n"
       ">b\nMKVLAACPPGG\n"
       ">c\nMKVLA-C--GG\n"
       ">d\nMKVLAAC--GG\n")


def _subset_or_skip(action):
    out = trimmers.apply(action, ALN)
    if out == ALN:
        if action == "esm_trim":
            pytest.skip("esm_trim is a no-op until Phase 5 (learned importance)")
        pytest.skip(f"{action} produced no change on this alignment")
    return out


@pytest.mark.parametrize("action", ["trimal_gappyout", "trimal_automated1",
                                    "bmge_default", "esm_trim"])
def test_trimmer_is_column_subset(action):
    out = _subset_or_skip(action)
    assert trimmers.is_column_subset(ALN, out), f"{action} broke the column-subset rule"


def test_detects_a_moved_residue():
    moved = ">a\nMKVLA-ACG\n>b\nMKVLAACPPGG\n>c\nMKVLA-C--GG\n>d\nMKVLAAC--GG\n"
    assert not trimmers.is_column_subset(ALN, moved)


def test_detects_an_extra_column():
    longer = ">a\nMKVLAAC--GGX\n>b\nMKVLAACPPGGX\n>c\nMKVLA-C--GGX\n>d\nMKVLAAC--GGX\n"
    assert not trimmers.is_column_subset(ALN, longer)


def test_none_action_returns_input_unchanged():
    assert trimmers.apply("none", ALN) == ALN
