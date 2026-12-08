"""The metric layer: identities, direction and the labelling rule.

All distance-like metrics are "lower is better": 0 means the trimmed tree is
indistinguishable from the reference.  dlnl_site is the primary signal and is
"higher is better" (positive = trimming preserved signal).
"""
import pytest

from agent_b.scripts import tree_eval

REF = "((a:0.1,b:0.2):0.3,(c:0.15,d:0.25):0.05,(e:0.1,f:0.12):0.08);"
SAME = REF
OTHER_TOPO = "((a:0.1,c:0.2):0.3,(b:0.15,d:0.25):0.05,(e:0.1,f:0.12):0.08);"
OTHER_LEN = "((a:0.5,b:0.9):1.4,(c:0.7,d:1.2):0.2,(e:0.4,f:0.6):0.3);"


def test_identical_trees_are_perfect():
    c = tree_eval.score_trees(REF, SAME)
    assert c["nrf"] == 0.0, c
    assert c["d_mantel"] == 0.0, c
    assert c["composite"] == 0.0, c
    assert c["ari"] == 1.0, c
    assert c["split_recovery"] == 1.0, c
    print("  ✓ identical trees: nRF=0, d_mantel=0, composite=0, ARI=1")


def test_different_topology_is_worse():
    a = tree_eval.score_trees(REF, SAME)
    b = tree_eval.score_trees(REF, OTHER_TOPO)
    assert b["composite"] > a["composite"], (a, b)
    assert b["nrf"] > a["nrf"], (a, b)
    assert b["split_recovery"] < a["split_recovery"], (a, b)
    print(f"  ✓ other topology: composite {b['composite']} > {a['composite']}")


def test_branch_length_change_is_visible_in_mantel():
    """Same topology, different branch lengths -> nRF stays 0, d_mantel > 0.

    The weighted SUM keeps the distance contribution, so "right topology, wrong
    distances" is still distinguishable from "perfect" -- and it stays 0 only
    when both components are 0.
    """
    c = tree_eval.score_trees(REF, OTHER_LEN)
    assert c["nrf"] == 0.0, c            # topology identical
    assert c["d_mantel"] > 0.0, c        # distances differ
    assert c["composite"] > 0.0, c       # the distance part still counts
    print(f"  ✓ same topology, other lengths: d_mantel={c['d_mantel']}, "
          f"composite={c['composite']}")


def test_composite_is_the_weighted_sum_and_stays_bounded():
    """composite = w*nRF + (1-w)*(1-mantel)/2; it can never exceed 1.

    The Mantel statistic is signed (r in [-1, +1]), so the raw distance 1 - r
    spans [0, 2] and is used as the modulus over that interval: r = +1 -> 0,
    r = 0 -> 0.5, r = -1 -> 1.0 (worst).  Nothing is clamped away.
    """
    w = tree_eval.COMPOSITE_WEIGHT
    nrf, d = 0.4, 0.6
    expected = w * nrf + (1 - w) * (d / 2.0)
    assert abs(tree_eval.composite_score(nrf, d) - expected) < 1e-9
    # 0 only when BOTH components are 0
    assert tree_eval.composite_score(0.0, 0.0) == 0.0
    assert tree_eval.composite_score(0.0, 0.5) > 0.0
    assert tree_eval.composite_score(0.5, 0.0) > 0.0
    # bounded for every combination (including the raw distance's upper end)
    for a in (0.0, 0.25, 0.5, 0.75, 1.0):
        for b in (0.0, 0.25, 0.5, 0.75, 1.0, 2.0):
            v = tree_eval.composite_score(a, b)
            assert 0.0 <= v <= 1.0, (a, b, v)
    # an anti-correlated distance matrix (r = -1 -> d = 2) is the WORST value
    # and must stay distinguishable from "no correlation" (r = 0 -> d = 1)
    assert tree_eval.composite_score(1.0, 2.0) == 1.0
    assert tree_eval.composite_score(1.0, 1.0) < 1.0
    print(f"  ✓ composite = {w}*nRF + {1-w:.1f}*(1-mantel)/2, bounded in [0,1]")


def test_tree_level_composite_decides_and_lnl_is_only_reported():
    """The tree-level composite decides; the lnL is reported, not decisive."""
    floor = {"composite_spread": 0.05}
    base = {"loglik_per_site": -6.0, "composite": 0.30}
    scores = {
        "none": base,
        # the tree moved closer AND the lnL dropped -> the tree decides "better"
        "trimal_gappyout": {"loglik_per_site": -6.5, "composite": 0.20},
        # the tree did not move (inside the band) -> similar
        "bmge_default": {"loglik_per_site": -5.9, "composite": 0.31},
        # the tree moved away -> worse
        "esm_trim": {"loglik_per_site": -5.9, "composite": 0.45},
    }
    labels = tree_eval.label_candidates(scores, epsilon=0.002, floor=floor)
    assert labels["trimal_gappyout"]["label"] == "better", labels
    assert labels["trimal_gappyout"]["lnl_diagnostic"] == "signal destroyed"
    assert labels["bmge_default"]["label"] == "similar", labels
    assert labels["esm_trim"]["label"] == "worse", labels
    assert labels["none"]["label"] == "similar", labels
    print("  ✓ the tree-level composite decides; the lnL is reported only")


def test_no_mantel_p_value_is_produced():
    """The Mantel permutation test is invalid for trees -> never computed.

    The check looks at CODE only (docstrings may explain why it is not used).
    """
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(tree_eval))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc is not None:
                docstrings.add(doc)
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and node.value not in docstrings:
            names.append(node.value)
    joined = " ".join(names).lower()
    assert "permut" not in joined, \
        "the Mantel permutation test must not be used for tree comparison"
    assert "p_value" not in joined, "no Mantel p-value in the metric layer"
    print("  ✓ no Mantel p-value anywhere in the metric code")
