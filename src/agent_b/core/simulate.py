"""Simulate alignments on real trees (AliSim, inside IQ-TREE 2).

Pipeline (per the brief):
  * take a real tree, scale branch lengths so the simulated sets match
    BAliBASE / SABRE on identity and gap fraction
  * subsample tips (10..200)
  * simulate an alignment with AliSim at a given indel rate, then strip gaps
  * the reference tree for scoring is the generating tree, with internal
    branches collapsed when length x alignment length < 1
"""
import math
import os
import pathlib
import random
import tempfile

from agent_b.core import config
from agent_b.core import env
from agent_b.core.trees import edges_of as _edges, to_newick


def scale_tree(tree, factor: float):
    """Scale all branch lengths by `factor` (dendropy).

    With the trees' own rates (factor = 1.0, the default) nothing changes —
    the pilot keeps the source trees' divergence, as decided.
    """
    for edge in _edges(tree):
        edge.length = (edge.length or 0.0) * factor
    return tree


def mean_pairwise_distance(tree) -> float:
    """EXACT mean pairwise patristic distance (substitutions/site).

    The earlier total_length/n_tips approximation was wrong enough to change
    which families passed the identity filter (67 vs 57 families), so this
    now uses the tree's real distance matrix.
    """
    taxa = list(tree.taxon_namespace)
    if len(taxa) < 2:
        return 0.0
    dm = tree.phylogenetic_distance_matrix()
    vals = [float(dm.distance(taxa[i], taxa[j]))
            for i in range(len(taxa)) for j in range(i + 1, len(taxa))]
    return sum(vals) / len(vals) if vals else 0.0


def tree_difficulty(tree) -> dict:
    """How divergent is this family (as-is, no rescaling)?

    The expected identity follows from the tree's own branch lengths under a
    Poisson model:  identity ~ exp(-mean pairwise distance).  Used to keep
    degenerate families (essentially unrelated sequences) out of the pilot and
    to document the regime the pilot covers.
    """
    d = mean_pairwise_distance(tree)
    return {"mean_pairwise_distance": round(d, 4),
            "expected_identity": round(math.exp(-d), 4) if d else 0.0}


def subsample_tips(tree, n_tips: int, seed: int = config.SEED):
    """Keep n_tips taxa (random, seeded)."""
    import dendropy
    taxa = list(tree.taxon_namespace)
    if len(taxa) <= n_tips:
        return tree
    rng = random.Random(seed)
    keep = set(rng.sample(taxa, n_tips))
    pruned = tree.copy()
    pruned.prune_taxa_with_labels([t.label for t in taxa if t.label not in keep])
    return pruned


def expected_substitutions(tree, alignment_length: int, threshold: float = 1.0):
    """Collapse internal branches whose expected substitutions are < threshold."""
    import dendropy
    t = tree.copy()
    for edge in _edges(t):
        if edge.is_terminal():
            continue
        if (edge.length or 0.0) * alignment_length < threshold:
            edge.collapse()
    return t


# AliSim needs the substitution model by NAME for protein data: without -m it
# falls back to HKY and looks for a "HKY" file, which the conda package does
# not ship.  LG is the protein model used for the simulated sets.
ALISIM_MODEL = "LG"


def alisim_command(tree_file: str, out_alignment: str, length: int,
                   indel_rate: float = 0.1, seed: int = config.SEED,
                   num_alignments: int = 1, seqtype: str = "AA",
                   model: str = ALISIM_MODEL) -> list:
    """The AliSim command (documented flags only)."""
    cmd = ["iqtree2", "--alisim", out_alignment, "-t", tree_file,
           "--length", str(length), "--num-alignments", str(num_alignments),
           "--seqtype", seqtype, "--seed", str(seed), "-af", "fasta",
           "-m", model]
    if indel_rate:
        cmd += ["--indel", f"{indel_rate},{indel_rate}"]
    return cmd


def simulate_alignment(tree_newick: str, length: int = 500,
                       indel_rate: float = 0.1, seed: int = config.SEED,
                       workdir: str | None = None, scale: float = 1.0) -> str:
    """Simulate one alignment; return its fasta text ("" on failure).

    `scale` multiplies the tree's branch lengths (1.0 = the tree's own rates,
    which is what the pilot uses).
    """
    tmp = tempfile.mkdtemp(prefix="alisim_", dir=workdir)
    tree_file = pathlib.Path(tmp) / "tree.nwk"
    if scale != 1.0:
        try:
            import dendropy
            t = dendropy.Tree.get_from_string(tree_newick, schema="newick")
            scale_tree(t, scale)
            tree_newick = to_newick(t)
        except Exception:  # noqa: BLE001
            pass
    tree_file.write_text(tree_newick)
    # AliSim treats the argument as a PREFIX and appends the format
    # extension itself ("sim" -> "sim.fa"), so pass it without one.
    prefix = str(pathlib.Path(tmp) / "sim")
    cmd = alisim_command(str(tree_file), prefix, length, indel_rate, seed)
    r = env.run_tool(cmd, timeout=1800)
    out_afa = pathlib.Path(prefix + ".fa")
    if not out_afa.exists():
        return ""
    text = out_afa.read_text()
    # strip the gaps (the brief: simulate, then strip gaps)
    return strip_gaps(text)


def strip_gaps(fasta_text: str) -> str:
    """Remove all-gap columns from a fasta alignment."""
    from agent_b.core.features import parse_alignment
    headers, rows = parse_alignment(fasta_text)
    if not rows:
        return fasta_text
    keep = [c for c in range(len(rows[0]))
            if any(r[c] != "-" for r in rows)]
    out = []
    for h, r in zip(headers, rows):
        out.append(f">{h}")
        out.append("".join(r[c] for c in keep))
    return "\n".join(out) + "\n"


def alignment_stats(fasta_text: str) -> dict:
    """Identity and gap fraction of a simulated set (for scaling checks)."""
    from agent_b.core.features import parse_alignment
    headers, rows = parse_alignment(fasta_text)
    if not rows:
        return {}
    n_cols = len(rows[0])
    gap_cells = sum(r.count("-") for r in rows)
    # pairwise identity over ungapped columns
    ids = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            a, b = rows[i], rows[j]
            same = sum(1 for x, y in zip(a, b) if x == y and x != "-")
            ungapped = sum(1 for x, y in zip(a, b) if x != "-" and y != "-")
            if ungapped:
                ids.append(same / ungapped)
    return {"n_rows": len(rows), "n_cols": n_cols,
            "gap_fraction": gap_cells / max(1, len(rows) * n_cols),
            "mean_identity": (sum(ids) / len(ids)) if ids else 0.0}
