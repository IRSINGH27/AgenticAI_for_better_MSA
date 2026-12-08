#!/usr/bin/env python3
"""TREE-FREE proxy features for Agent B's trim decision.

Agent B's decision rule is trained on tree supervision: the label of a trim
comes from comparing the trimmed alignment's inferred tree with the GENERATING
tree.  A new MSA has no generating tree, so nothing about it can be labelled
at runtime.

This module computes proxies that need no reference tree at all: they compare
the TRIMMED alignment with the tree that the UNTRIMMED alignment implies
(the current best estimate of the truth).  They are therefore computable for
any new MSA, and they are what an online (tree-free) Agent B would have to
rely on.

Proxies
-------
P1 self_consistency   split_recovery(T0, T_c): how much of the baseline
                      topology survives the trim (1.0 = the trim changed
                      nothing; 0.0 = it changed everything)
P2 support_retention  SH-aLRT-weighted overlap of T0's and T_c's splits:
                      the *confidence* the trees assign to the shared splits
P3 seed_stability     spread of the pairwise tree agreement over 3 inference
                      seeds: how REPRODUCIBLE the topology is (lower = more
                      stable).  The baseline's spread comes from the stored
                      noise floor, so only the trimmed side is recomputed.
P4 lnl_under_baseline fixed-topology log-likelihood of the trimmed alignment
                      under T0 (`iqtree2 -te`): how much of the baseline
                      topology's signal the trim destroyed (per site)
P5 alignment_only     columns removed, gap fraction, conservation, relative
                      composition variability - all straight from the two
                      alignments
P6 observables        the 12 features the shipped model already uses

None of these look at the generating tree, so they can be computed for a new
MSA.  Whether they are any GOOD is the question agent_b/scripts/proxy_eval.py
answers, using the labelled store (where the generating tree IS known).
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parent.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent.parent))

from agent_b.scripts import config, tree_eval, trimmers  # noqa: E402

SEEDS = (config.SEED, 1, 2)      # the same three the noise floor uses


# ------------------------------------------------------------------ trees

def _leaf_name(leaf):
    """The taxon's name (dendropy keeps leaf labels in the namespace)."""
    taxon = getattr(leaf, "taxon", None)
    if taxon is not None:
        return taxon.label
    return leaf.label


def split_supports(newick: str) -> dict:
    """{bipartition -> SH-aLRT support} for the internal nodes of a tree.

    The support values are the internal-node labels IQ-TREE writes with
    `-alrt 1000`; `tree_eval.split_set` drops them, so this is a separate
    (small) parser.
    """
    if not newick:
        return {}
    import dendropy
    tree = dendropy.Tree.get_from_string(newick, schema="newick")
    taxa = list(tree.taxon_namespace)
    all_taxa = frozenset(t.label for t in taxa)
    out = {}
    for node in tree.preorder_node_iter():
        if node.is_leaf():
            continue
        # dendropy moves the leaf names into the taxon namespace, so
        # leaf.label is None for a parsed newick - take the taxon label
        side = frozenset(_leaf_name(leaf) for leaf in node.leaf_iter())
        other = all_taxa - side
        if len(side) < 2 or len(other) < 2:      # trivial split
            continue
        try:
            sup = float(node.label)
        except (TypeError, ValueError):
            sup = 0.0
        out[frozenset({side, other})] = sup
    return out


def support_retention(sup_a: dict, sup_b: dict) -> float:
    """Weighted Jaccard of the two trees' supported splits (0..1).

    Shared splits contribute min(s_a, s_b); the union contributes max(s_a,
    s_b).  A trim that keeps the baseline's well-supported splits scores
    higher than one that destroys them.
    """
    if not sup_a:
        return 0.0
    shared = 0.0
    total = 0.0
    for key in set(sup_a) | set(sup_b):
        a = sup_a.get(key, 0.0)
        b = sup_b.get(key, 0.0)
        total += max(a, b)
        shared += min(a, b)
    return round(shared / total, 6) if total else 0.0


def pairwise_spread(newicks) -> float:
    """Spread of the pairwise tree agreement over several inferred trees.

    Uses the same composite as the scorer (nRF + Mantel distance) but between
    INFERRED trees, so no reference is needed.  0.0 = the three seeds always
    agree, i.e. the topology is reproducible.
    """
    trees = [n for n in newicks if n]
    if len(trees) < 2:
        return 0.0
    comps = []
    for i in range(len(trees)):
        for j in range(i + 1, len(trees)):
            nrf = tree_eval.normalized_rf(trees[i], trees[j])
            d_m = tree_eval.mantel_distance(trees[i], trees[j])
            comps.append(tree_eval.composite_score(nrf, d_m))
    if not comps:
        return 0.0
    return round(max(comps) - min(comps), 6)


def rcv(rows) -> float:
    """Relative composition variability (a tree-free "signal" proxy).

    Mean over columns of the total-variation distance between the column's
    amino-acid composition and the family average.  A trim that removes
    columns pushes this around; it is reported, not optimised.
    """
    counts = {}
    n = 0
    for row in rows:
        n += 1
        for ch in row:
            counts[ch] = counts.get(ch, 0) + 1
    if not n:
        return 0.0
    total = sum(counts.values())
    base = {a: c / total for a, c in counts.items()}
    out = []
    for row in rows:
        col = {}
        for ch in row:
            col[ch] = col.get(ch, 0) + 1
        m = len(row) or 1
        tv = 0.5 * sum(abs(col.get(a, 0) / m - base.get(a, 0.0)) for a in set(col) | set(base))
        out.append(tv)
    return round(sum(out) / len(out), 6) if out else 0.0


# ------------------------------------------------------------------ proxies

def alignment_rows(alignment_text: str):
    from agent_b.scripts import features as feat_mod
    _headers, rows = feat_mod.parse_alignment(alignment_text)
    return rows


def proxy_features(alignment_text: str, fasta_text: str, action: str,
                   baseline_tree: str, baseline_noise_spread: float,
                   threads: int = 2) -> dict:
    """All tree-free proxies for one (alignment, candidate) pair.

    `baseline_tree` is the tree inferred from the UNTRIMMED alignment (T0);
    `baseline_noise_spread` is the baseline's seed-to-seed spread (from the
    stored noise floor), so only the trimmed side has to be recomputed.
    """
    out = {"action": action}
    trimmed = trimmers.apply(action, alignment_text, fasta_text)
    out["columns_removed_pct"] = round(
        100.0 * (1 - (len(trimmed) / max(1, len(alignment_text)))), 4)

    # P1/P2: how much of the baseline topology survives the trim
    tc = tree_eval.infer_tree(trimmed, seed=SEEDS[0], threads=threads)
    out["tree_ok"] = bool(tc)
    out["self_consistency"] = tree_eval.split_recovery(baseline_tree, tc) if tc else 0.0
    sup0 = split_supports(baseline_tree)
    supc = split_supports(tc)
    out["support_retention"] = support_retention(sup0, supc)

    # P3: seed stability of the trimmed topology (3 seeds)
    seeds_trees = [tc]
    for s in SEEDS[1:]:
        seeds_trees.append(tree_eval.infer_tree(trimmed, seed=s, threads=threads))
    out["seed_spread"] = pairwise_spread(seeds_trees)
    out["seed_spread_delta"] = round(out["seed_spread"] - float(baseline_noise_spread or 0.0), 6)

    # P4: how much of the baseline topology's signal did the trim destroy?
    ll = tree_eval.loglik_fixed_topology(trimmed, baseline_tree, threads=threads)
    out["lnl_per_site_under_baseline"] = ll.get("loglik_per_site")
    out["lnl_under_baseline_failed"] = bool(ll.get("failed"))

    # P5: alignment-only signals
    rows_t = alignment_rows(trimmed)
    rows_0 = alignment_rows(alignment_text)
    out["rcv"] = rcv(rows_t)
    out["rcv_baseline"] = rcv(rows_0)
    out["rcv_delta"] = round(out["rcv"] - out["rcv_baseline"], 6)
    out["n_cols_trimmed"] = len(rows_t[0]) if rows_t else 0
    return out
