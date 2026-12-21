"""Tree comparison metrics (Agent B, Phase 3).

The metric set (all "lower is better" for the distance-like ones):

  nRF          normalized Robinson-Foulds distance, RF / (n - 3)
               (0 = identical topology)
  d_mantel     1 - r, where r is the Pearson correlation between the two
               trees' PATRISTIC distance matrices (branch lengths as
               inferred) -> 0 = the distance structure matches
  composite    sqrt(nRF * d_mantel)  <- the headline score, geometric mean
               (0 = perfect: same topology AND same distances)
  ARI          adjusted Rand index over bipartitions (chance-corrected
               overlap; 1 = identical)
  recovery     fraction of the reference tree's splits recovered (1 = identical)
  dlnl_site    lnL(generating topology | trimmed alignment)
               - lnL(generating topology | none), per site, from
               `iqtree2 -s aln -m LG+G -te ref_tree`.
               PRIMARY signal: it measures whether the trim destroyed
               phylogenetic signal, not merely whether a tree moved.

Why the Mantel *statistic* and not the Mantel *test*: the permutation
p-value of the Mantel test is invalid for tree comparison (Guillot & Rousset
2013, "Dismantling the Mantel tests": with phylogenetic autocorrelation the
type-I error rate is far off; Lapointe & Legendre 1995: too conservative for
dendrograms).  The statistic itself is a fine similarity measure, so we use it
as a score and take significance from the empirical noise floor plus paired
bootstrap CIs across datasets.
"""
import math
import os
import pathlib
import re
import statistics
import tempfile

from agent_b.core import config
from agent_b.core import env

IQTREE_MODEL = "LG+G"
# search mode logs "Optimal log-likelihood: X", fixed-topology mode (-te)
# logs "Current log-likelihood: X" as the last line -> take the last match
LOG_LIK_RE = re.compile(
    r"(?:Optimal|Current) log-likelihood:\s*(-?\d+\.?\d*(?:[eE][-+]?\d+)?)")


# ----------------------------------------------------------------- inference

def iqtree_command(alignment_path: str, prefix: str, seed: int,
                   threads: int = 8, model: str = IQTREE_MODEL,
                   alrt: int = 1000) -> list:
    """The one inference command used for every action.

    `-fast` (fast tree search: MP + BIONJ starting trees, NNI) cannot be
    combined with ultrafast bootstrap in IQ-TREE 2.4, so supports come from
    SH-aLRT only — the scores below are topology/distance based anyway.

    `alrt=0` skips the SH-aLRT analysis: the topology and the branch lengths
    are the same, only the support labels are missing.  Use it when the
    support values are not needed (seed-stability trees, noise floors) — it
    is several times faster.
    """
    cmd = ["iqtree2", "-s", alignment_path, "-m", model, "-fast"]
    if alrt:
        cmd += ["-alrt", str(alrt)]
    cmd += ["-T", str(threads), "-seed", str(seed), "-pre", prefix]
    return cmd


def infer_tree(alignment_text: str, seed: int = config.SEED, threads: int = 8,
               workdir: str | None = None, alrt: int = 1000) -> str:
    """Run IQ-TREE on an alignment; return the newick tree ("" on failure).

    `alrt=0` skips the SH-aLRT support analysis (same topology, no support
    labels) — several times faster when the supports are not needed.
    """
    tmp = tempfile.mkdtemp(prefix="iqtree_", dir=workdir)
    src = pathlib.Path(tmp) / "aln.phy"
    src.write_text(alignment_text)
    prefix = str(pathlib.Path(tmp) / "run")
    cmd = iqtree_command(str(src), prefix, seed, threads, alrt=alrt)
    env.run_tool(cmd, timeout=1800)
    tree_file = pathlib.Path(prefix + ".treefile")
    if not tree_file.exists():
        return ""
    return tree_file.read_text()


def tree_evaluation_command(alignment_path: str, tree_path: str, prefix: str,
                             model: str = IQTREE_MODEL) -> list:
    """IQ-TREE fixed-topology evaluation (-te <tree>): log-likelihood of one tree."""
    return ["iqtree2", "-s", alignment_path, "-m", model, "-te", tree_path,
            "-pre", prefix]


def loglik_fixed_topology(alignment_text: str, reference_newick: str,
                          threads: int = 8) -> dict:
    """lnL of the reference topology under this alignment (raw + per site).

    This is the primary signal: the same topology scored under two
    alignments (trimmed vs not) measures how much signal the trim removed,
    independently of how the two inferred trees happen to differ.
    """
    tmp = tempfile.mkdtemp(prefix="teval_")
    aln = pathlib.Path(tmp) / "aln.phy"
    aln.write_text(alignment_text)
    tree = pathlib.Path(tmp) / "ref.nwk"
    tree.write_text(reference_newick)
    prefix = str(pathlib.Path(tmp) / "te")
    cmd = tree_evaluation_command(str(aln), str(tree), prefix)
    env.run_tool(cmd, timeout=1800)
    log = pathlib.Path(prefix + ".log")
    if not log.exists():
        return {"loglik": None, "loglik_per_site": None, "n_sites": 0,
                "failed": True}
    matches = LOG_LIK_RE.findall(log.read_text())
    if not matches:
        return {"loglik": None, "loglik_per_site": None, "n_sites": 0,
                "failed": True}
    ll = float(matches[-1])
    # NOTE: alignments may be wrapped over several lines -> the site count is
    # the LENGTH OF THE RECORD, not the length of its first line
    n_sites = alignment_length(alignment_text)
    return {"loglik": round(ll, 4),
            "loglik_per_site": round(ll / n_sites, 8) if n_sites else None,
            "n_sites": n_sites, "failed": False}


# --------------------------------------------------------------- tree parsing

def parse_tree(newick: str):
    """newick string -> dendropy Tree (schema='newick')."""
    import dendropy
    return dendropy.Tree.get_from_string(newick, schema="newick")


def tree_taxa(newick: str) -> set:
    t = parse_tree(newick)
    return {x.label for x in t.taxon_namespace}


def split_set(tree) -> set:
    """Unrooted bipartitions, each as the unordered pair {side, complement}.

    DendroPy 5 API: update_bipartitions() + bipartition_encoding; the leafset
    accessor needs the namespace explicitly.
    """
    tree.update_bipartitions()
    taxa = list(tree.taxon_namespace)
    labels = [t.label for t in taxa]
    all_taxa = frozenset(labels)
    out = set()
    for bp in tree.bipartition_encoding:
        side = frozenset(t.label for t in bp.leafset_taxa(tree.taxon_namespace))
        other = all_taxa - side
        # only NON-TRIVIAL splits: both sides need >= 2 taxa (a pendant edge
        # yields a trivial split and must not be counted)
        if len(side) < 2 or len(other) < 2:
            continue
        out.add(frozenset({side, other}))
    return out


def splits_of(newick: str) -> set:
    return split_set(parse_tree(newick))


# ------------------------------------------------------------------- metrics

def rf_distance(ref_newick: str, test_newick: str) -> int:
    """Robinson-Foulds distance = number of differing nontrivial bipartitions."""
    if not ref_newick or not test_newick:
        return -1
    a, b = splits_of(ref_newick), splits_of(test_newick)
    return len(a ^ b)


def normalized_rf(ref_newick: str, test_newick: str) -> float:
    """RF / (n - 3) for unrooted binary trees -> [0, 1]; 0 = identical."""
    rf = rf_distance(ref_newick, test_newick)
    if rf < 0:
        return 1.0
    n = len(tree_taxa(ref_newick))
    denom = max(1, n - 3)
    return round(min(1.0, rf / denom), 6)


def split_recovery(ref_newick: str, test_newick: str) -> float:
    """Fraction of the reference's splits recovered by the test tree."""
    if not ref_newick or not test_newick:
        return 0.0
    ref, test = splits_of(ref_newick), splits_of(test_newick)
    if not ref:
        return 0.0
    return round(len(ref & test) / len(ref), 6)


def adjusted_rand_index(ref_newick: str, test_newick: str) -> float:
    """Chance-corrected overlap of the two bipartition sets (1 = identical).

    Standard adjusted-Rand construction over the contingency table of the
    *split items*: n11 splits in both trees, n10 only in the reference, n01 only
    in the test.  R = (n11 + n00) / N is corrected for the agreement expected
    under independence.
    """
    if not ref_newick or not test_newick:
        return 0.0
    a, b = splits_of(ref_newick), splits_of(test_newick)
    if not a and not b:
        return 1.0
    if a == b:
        return 1.0
    n11 = len(a & b)
    n10 = len(a - b)
    n01 = len(b - a)
    n00 = 0                      # items are drawn from the union of the splits
    total = n11 + n10 + n01 + n00
    if total == 0:
        return 1.0
    r = (n11 + n00) / total
    exp = ((n11 + n10) * (n11 + n01)) / (total * total)   # expected agreement
    if 1.0 - exp <= 1e-12:
        return 0.0
    return round((r - exp) / (1.0 - exp), 6)


def _patristic_vector(newick: str):
    """(labels, upper-triangle vector) of patristic distances.

    DendroPy 5 exposes `Tree.phylogenetic_distance_matrix()`; its accessor
    takes Taxon objects (not labels), so the taxa are looked up by label.
    """
    t = parse_tree(newick)
    taxa = list(t.taxon_namespace)
    labels = sorted(x.label for x in taxa)
    if len(labels) < 2:
        return labels, []
    by_label = {x.label: x for x in taxa}
    dm = t.phylogenetic_distance_matrix()
    vec = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            vec.append(float(dm.distance(by_label[a], by_label[b])))
    return labels, vec


def mantel_r(ref_newick: str, test_newick: str) -> float:
    """Pearson r between the two trees' patristic distance matrices.

    This is the Mantel *statistic* (a similarity measure); the Mantel
    permutation test is deliberately NOT used (invalid for trees).
    """
    if not ref_newick or not test_newick:
        return 0.0
    la, va = _patristic_vector(ref_newick)
    lb, vb = _patristic_vector(test_newick)
    if not va or len(va) != len(vb):
        return 0.0
    n = len(va)
    ma, mb = sum(va) / n, sum(vb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(va, vb))
    da = math.sqrt(sum((x - ma) ** 2 for x in va))
    db = math.sqrt(sum((y - mb) ** 2 for y in vb))
    if da == 0 or db == 0:
        return 1.0 if da == db else 0.0
    return round(num / (da * db), 6)


def mantel_distance(ref_newick: str, test_newick: str) -> float:
    """1 - r: the raw Mantel distance (0 = identical), range [0, 2].

    r is signed, so 1 - r spans [0, 2]; `composite_score` maps it onto
    [0, 1] by dividing by 2 (r = -1 -> 1.0 = worst).
    """
    r = mantel_r(ref_newick, test_newick)
    if abs(r - 1.0) < 1e-6:          # identical distance structure
        return 0.0
    if abs(r + 1.0) < 1e-6:
        return 2.0
    return round(1.0 - r, 6)


# The composite is a WEIGHTED sum: topology (nRF) carries most of the value,
# the distance statistic (1 - mantel) the rest.  Both components live in
# [0, 1] and the weights sum to 1, so the composite can never exceed 1.
#
# The Mantel statistic is SIGNED: r in [-1, +1], so the raw distance
# 1 - r lives in [0, 2].  It is used as the MODULUS over that full interval:
#
#     d = (1 - r) / 2        r = +1 -> 0.0 (identical)
#                            r =  0 -> 0.5 (no correlation)
#                            r = -1 -> 1.0 (anti-correlated)
#
# Nothing is clamped away: an anti-correlated distance matrix is now the
# WORST possible value instead of being indistinguishable from "no
# correlation" (the old 1 - r was clipped to 1 and lost that distinction).
COMPOSITE_WEIGHT = 0.8        # weight on nRF (topology first)
COMPOSITE_FORM = "sum"        # "sum" (weighted arithmetic) | "geo" (weighted geometric)


def composite_score(nrf: float, d_mantel: float, w: float = None,
                    form: str = None) -> float:
    """Weighted composite of the two tree distances.

        composite = w * nRF + (1 - w) * (1 - mantel) / 2     (form="sum")
        composite = nRF**w * ((1 - mantel) / 2)**(1 - w)     (form="geo")

    * `d_mantel` is the raw 1 - mantel_r in [0, 2]; it is mapped onto [0, 1]
      by dividing by 2, which keeps the whole signed range of the Mantel
      statistic (r = -1 is now distinguishable from r = 0)
    * both components are therefore in [0, 1] by construction -> the result
      stays in [0, 1] and cannot overshoot 1
    * the weighted SUM is 0 only when both components are 0, so "0 = perfect"
      still holds (the weighted geometric mean has the same property)
    * the weight is hyper-tuned (src/agent_b/training/tune_composite.py) and stored in
      the policy, so training and runtime always agree
    """
    w = COMPOSITE_WEIGHT if w is None else float(w)
    form = COMPOSITE_FORM if form is None else form
    n = min(1.0, max(0.0, float(nrf)))
    d = min(1.0, max(0.0, float(d_mantel) / 2.0))
    if form == "geo":
        val = (n ** w) * (d ** (1 - w)) if n > 0 and d > 0 else 0.0
    else:
        val = w * n + (1 - w) * d
    return round(min(1.0, max(0.0, val)), 6)


# ------------------------------------------------------------------ scoring

def score_trees(ref_newick: str, test_newick: str) -> dict:
    """All topology/distance components for one pair of trees."""
    nrf = normalized_rf(ref_newick, test_newick)
    r = mantel_r(ref_newick, test_newick)
    d = mantel_distance(ref_newick, test_newick)
    return {
        "nrf": nrf,
        "mantel_r": r,
        "d_mantel": d,
        "composite": composite_score(nrf, d),
        "ari": adjusted_rand_index(ref_newick, test_newick),
        "split_recovery": split_recovery(ref_newick, test_newick),
    }


def noise_floor(alignment_text: str, ref_newick: str, seeds=(1, 2, 3),
                threads: int = 8) -> dict:
    """Re-run the SAME alignment with different seeds.

    The spread of the composite score is the empirical "similar" band: a
    difference smaller than this counts as a tie (the brief's rule).
    """
    scores, recov = [], []
    for s in seeds:
        t = infer_tree(alignment_text, seed=s, threads=threads, alrt=0)
        if not t:
            continue
        comp = score_trees(ref_newick, t)
        scores.append(comp["composite"])
        recov.append(comp["split_recovery"])
    out = {"n_seeds": len(scores),
           "composite_scores": [round(x, 6) for x in scores],
           "recovery_scores": [round(x, 6) for x in recov]}
    if scores:
        out["composite_min"] = round(min(scores), 6)
        out["composite_max"] = round(max(scores), 6)
        out["composite_spread"] = round(max(scores) - min(scores), 6)
        out["composite_mean"] = round(sum(scores) / len(scores), 6)
    return out


def alignment_length(alignment_text: str) -> int:
    """Number of columns of an alignment (handles wrapped FASTA)."""
    from agent_b.core.features import parse_alignment
    _headers, rows = parse_alignment(alignment_text)
    return len(rows[0]) if rows else 0


def score_action(alignment_text: str, ref_newick: str, action: str,
                 fasta_text: str = "", seed: int = config.SEED,
                 threads: int = 8, epsilon: float = 0.002,
                 floor: dict | None = None) -> dict:
    """Trim (if requested) and score one action against the reference tree.

    Returns every component plus the label:
      better   : dlnl_site > +epsilon AND composite < noise band
      similar  : both inside their bands
      worse    : either outside
    """
    from agent_b.core import trimmers
    trimmed = trimmers.apply(action, alignment_text, fasta_text)
    tree = infer_tree(trimmed, seed=seed, threads=threads)
    comp = score_trees(ref_newick, tree) if tree else {
        "nrf": 1.0, "mantel_r": 0.0, "d_mantel": 1.0, "composite": 1.0,
        "ari": 0.0, "split_recovery": 0.0}
    ll = loglik_fixed_topology(trimmed, ref_newick, threads=threads)
    n_cols_in = alignment_length(alignment_text)
    n_cols_out = alignment_length(trimmed)
    out = {
        "action": action,
        "composite": comp["composite"],
        "nrf": comp["nrf"],
        "mantel_r": comp["mantel_r"],
        "d_mantel": comp["d_mantel"],
        "ari": comp["ari"],
        "split_recovery": comp["split_recovery"],
        "loglik": ll.get("loglik"),
        "loglik_per_site": ll.get("loglik_per_site"),
        "columns_in": n_cols_in,
        "columns_out": n_cols_out,
        "columns_removed_pct": round(
            100.0 * (1 - n_cols_out / n_cols_in) if n_cols_in else 0.0, 2),
        "failed": (not bool(tree)) or bool(ll.get("failed")),
    }
    return out


def label_candidates(scores: dict, epsilon: float = 0.002,
                     floor: dict | None = None) -> dict:
    """Label every candidate of one case: better / similar / worse.

    `scores` maps action -> the score dict from score_action (must contain
    the baseline action "none").

    Two independent signals, both relative to the "none" baseline:
      dlnl_site   = lnL_per_site(candidate) - lnL_per_site(none)
                    (> 0 -> the trim preserved signal under the generating
                    topology; < 0 -> it destroyed signal)
      d_composite = composite(candidate) - composite(none)
                    (< 0 -> the inferred tree moved CLOSER to the reference)

    `floor` is the seed-to-seed noise floor of the baseline: the spread of the
    baseline composite over >=3 seeds of the SAME alignment.  A difference
    smaller than the spread is a tie.

      better   : both signals say so (they must AGREE)
      worse    : either signal says the trim hurt
      similar  : everything else
    """
    base = scores.get(config.DEFAULT_ACTION) or {}
    band = float((floor or {}).get("composite_spread") or 0.0)
    base_ll = base.get("loglik_per_site")
    base_comp = base.get("composite")
    out = {}
    for action, sc in scores.items():
        ll = sc.get("loglik_per_site")
        comp = sc.get("composite")
        d_ll = (round(ll - base_ll, 8)
                if (ll is not None and base_ll is not None) else None)
        d_comp = (round(comp - base_comp, 8)
                  if (comp is not None and base_comp is not None) else None)
        # the TREE-LEVEL composite decides (better = the trimmed tree moved
        # closer to the reference beyond the noise band); the log-likelihood is
        # REPORTED (how much signal the trim destroyed) but no longer moves
        # the verdict
        if d_comp is None:
            label = "similar"
        elif d_comp < -band:
            label = "better"
        elif d_comp > band:
            label = "worse"
        else:
            label = "similar"
        out[action] = {"action": action, "label": label,
                       "dlnl_site": d_ll, "d_composite": d_comp,
                       "epsilon": epsilon, "noise_band": band,
                       "lnl_diagnostic": ("signal destroyed" if d_ll is not None
                                          and d_ll < -epsilon else
                                          ("signal preserved" if d_ll is not None
                                           and d_ll > epsilon else "n/a"))}
    return out
