"""Tree evaluator (LABEL MODE ONLY).

This module may look at the reference tree — it produces the *labels* Agent B
learns from and scores its decisions.  `decide()` must never import it: the
import-boundary test enforces that (agent_b/tests/test_import_boundary.py).

Settings are identical for every action (the brief's "one inferer" rule):

    iqtree2 -s aln.phy -m LG+G -fast -alrt 1000 -T <threads> -seed <seed> -pre <prefix>

  * LG+G            : the fixed, documented restricted model set
  * -fast           : fast tree search (MP + BIONJ starting trees, NNI).
                      IQ-TREE refuses ultrafast bootstrap (-B) together with
                      -fast, so branch supports come from SH-aLRT only; the
                      scores below are topology-only, which is what split
                      recovery needs.
  * -alrt 1000      : SH-aLRT supports
  * -seed <seed>    : pinned; the noise floor re-runs with different seeds
"""
import math
import os
import pathlib
import tempfile

from . import config, env

IQTREE_MODEL = "LG+G"


def iqtree_command(alignment_path: str, prefix: str, seed: int,
                   threads: int = 8, model: str = IQTREE_MODEL) -> list:
    """The one inference command used for every action."""
    return ["iqtree2", "-s", alignment_path, "-m", model, "-fast",
            "-alrt", "1000", "-T", str(threads), "-seed", str(seed),
            "-pre", prefix]


def infer_tree(alignment_text: str, seed: int = config.SEED, threads: int = 8,
               workdir: str | None = None) -> str:
    """Run IQ-TREE on an alignment; return the newick tree ("" on failure)."""
    tmp = tempfile.mkdtemp(prefix="iqtree_", dir=workdir)
    src = pathlib.Path(tmp) / "aln.phy"
    src.write_text(alignment_text)
    prefix = str(pathlib.Path(tmp) / "run")
    cmd = iqtree_command(str(src), prefix, seed, threads)
    r = env.run_tool(cmd, timeout=1800)
    tree_file = pathlib.Path(prefix + ".treefile")
    if not tree_file.exists():
        return ""
    return tree_file.read_text()


def parse_tree(newick: str):
    """newick string -> dendropy Tree (schema='newick')."""
    import dendropy
    return dendropy.Tree.get_from_string(newick, schema="newick")


def split_set(tree) -> set:
    """Unrooted bipartitions of a tree.

    Each internal edge gives an unordered pair {side, complement}; the pair is
    the canonical representation, so the same split is recognised no matter
    which side a tree roots it on.  (DendroPy 5 API: update_bipartitions() +
    bipartition_encoding.)
    """
    tree.update_bipartitions()
    taxa = list(tree.taxon_namespace)
    labels = [t.label for t in taxa]
    all_taxa = frozenset(labels)
    out = set()
    for bp in tree.bipartition_encoding:
        taxa = bp.leafset_taxa(tree.taxon_namespace)   # dendropy 5 signature
        side = frozenset(t.label for t in taxa)
        if not side or side == all_taxa:
            continue
        out.add(frozenset({side, all_taxa - side}))
    return out


def split_recovery(ref_newick: str, test_newick: str) -> float:
    """Fraction of the reference's splits that the test tree recovers."""
    if not ref_newick or not test_newick:
        return 0.0
    ref = split_set(parse_tree(ref_newick))
    test = split_set(parse_tree(test_newick))
    if not ref:
        return 0.0
    return len(ref & test) / len(ref)


def normalized_rf(ref_newick: str, test_newick: str) -> float:
    """Normalised Robinson-Foulds distance (0 = identical, 1 = all splits differ)."""
    if not ref_newick or not test_newick:
        return 1.0
    ref = split_set(parse_tree(ref_newick))
    test = split_set(parse_tree(test_newick))
    n = len(tree_taxa(ref_newick))
    if n < 4:
        return 1.0
    max_rf = n - 3               # unrooted binary trees: n-3 internal edges
    rf = len(ref - test) + len(test - ref)
    return min(1.0, rf / max_rf) if max_rf else 1.0


def tree_taxa(newick: str) -> set:
    t = parse_tree(newick)
    return {t.label for t in t.taxon_namespace}


def noise_floor(alignment_text: str, seeds=(1, 2, 3), threads: int = 8,
                ref_newick: str | None = None) -> dict:
    """Re-run the SAME alignment with different seeds.

    Returns the spread of the recovered-split fraction: a difference smaller
    than this spread counts as a tie (the brief's rule).
    """
    scores = []
    trees = []
    for s in seeds:
        t = infer_tree(alignment_text, seed=s, threads=threads)
        if not t:
            continue
        trees.append(t)
        if ref_newick:
            scores.append(split_recovery(ref_newick, t))
    out = {"n_seeds": len(trees), "scores": [round(x, 4) for x in scores]}
    if len(scores) > 1:
        out["min"] = round(min(scores), 4)
        out["max"] = round(max(scores), 4)
        out["spread"] = round(max(scores) - min(scores), 4)
        mean = sum(scores) / len(scores)
        sd = math.sqrt(sum((x - mean) ** 2 for x in scores) / (len(scores) - 1))
        out["mean"] = round(mean, 4)
        out["sd"] = round(sd, 4)
    return out


def score_action(alignment_text: str, ref_newick: str, action: str,
                 fasta_text: str = "", seed: int = config.SEED,
                 threads: int = 8) -> dict:
    """Trim (if requested) and score one action against the reference tree."""
    from . import trimmers
    trimmed = trimmers.apply(action, alignment_text, fasta_text)
    tree = infer_tree(trimmed, seed=seed, threads=threads)
    n_cols_in = len(alignment_text.splitlines()[1]) if alignment_text else 0
    n_cols_out = len(trimmed.splitlines()[1]) if trimmed else 0
    return {
        "action": action,
        "split_recovery": round(split_recovery(ref_newick, tree), 4),
        "normalized_rf": round(normalized_rf(ref_newick, tree), 4),
        "columns_in": n_cols_in,
        "columns_out": n_cols_out,
        "columns_removed_pct": round(
            100.0 * (1 - n_cols_out / n_cols_in) if n_cols_in else 0.0, 2),
        "failed": not bool(tree),
    }
