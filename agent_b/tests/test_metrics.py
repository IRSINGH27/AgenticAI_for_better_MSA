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
    assert c["composite_strict"] == 0.0, c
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

    The geometric mean collapses to 0 when nRF = 0, so the STRICT composite
    (max of the two distances) is what distinguishes "perfect" from "right
    topology, wrong distances" -- that is the variant the labels use.
    """
    c = tree_eval.score_trees(REF, OTHER_LEN)
    assert c["nrf"] == 0.0, c            # topology identical
    assert c["d_mantel"] > 0.0, c        # distances differ
    assert c["composite_strict"] > 0.0, c
    assert c["composite"] == 0.0, c      # geometric mean collapses (documented)
    print(f"  ✓ same topology, other lengths: d_mantel={c['d_mantel']}, "
          f"composite_strict={c['composite_strict']}")


def test_composite_is_the_geometric_mean():
    nrf, r = 0.4, 0.6
    expected = (nrf * (1 - r)) ** 0.5
    assert abs(tree_eval.composite_score(nrf, r) - expected) < 1e-9
    assert tree_eval.composite_score(0.0, 1.0) == 0.0
    print("  ✓ composite = sqrt(nRF * (1 - r))")


def test_label_requires_both_signals():
    """Labels are relative to the 'none' baseline and need both signals."""
    floor = {"composite_spread": 0.05}
    base = {"loglik_per_site": -6.0, "composite_strict": 0.30}
    scores = {
        "none": base,
        # better: signal up, tree closer to the reference
        "trimal_gappyout": {"loglik_per_site": -5.9, "composite_strict": 0.20},
        # similar: signal up but the tree did not move (inside the band)
        "bmge_default": {"loglik_per_site": -5.9, "composite_strict": 0.31},
        # worse: signal destroyed
        "esm_trim": {"loglik_per_site": -6.5, "composite_strict": 0.31},
    }
    labels = tree_eval.label_candidates(scores, epsilon=0.002, floor=floor)
    assert labels["trimal_gappyout"]["label"] == "better", labels
    assert labels["bmge_default"]["label"] == "similar", labels
    assert labels["esm_trim"]["label"] == "worse", labels
    assert labels["none"]["label"] == "similar", labels
    print("  ✓ better/similar/worse is baseline-relative and needs both signals")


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
