"""ESM-2 column trimmer (Phase 5) — column deletion only, no residue moves.

Scheme (documented, fixed seed):
  1. sample sequences from the distribution of per-sequence gap scores
  2. per sampled sequence: ESM-2 residue probabilities and contact map
     (respecting the 1022-residue context limit)
  3. map to alignment columns and aggregate into per-column scores
  4. importance = learned combination of those scores
  5. delete a column when its gap fraction is high, its importance is low, and
     it is not adjacent (in contact space) to a high-importance column

The importance combination is learned in Phase 6; until then the module
returns the input alignment unchanged (no blind trimming).
"""
import os

from . import config


def column_scores(alignment_text: str, fasta_text: str = "",
                  n_sampled: int = 4, seed: int = config.SEED) -> dict:
    """Per-column ESM-derived scores (sampled sequences only)."""
    from . import agent_a_shared
    from .features import parse_alignment
    headers, rows = parse_alignment(alignment_text)
    if not rows or not fasta_text:
        return {}
    import random
    rng = random.Random(seed)
    gap_scores = sorted((r.count("-") / max(1, len(r)) for r in rows))
    idx = [min(len(gap_scores) - 1, int(rng.betavariate(2, 2) * len(gap_scores)))
           for _ in range(n_sampled)]
    chosen = sorted({gap_scores[i] for i in idx})
    picks = [min(rows, key=lambda r: abs(r.count("-") / max(1, len(r)) - g))
             for g in chosen]
    try:
        emb = agent_a_shared.residue_embeddings(fasta_text)
    except Exception:  # noqa: BLE001
        return {}
    by_seq = {}
    for e in emb:
        key = (e.get("sequence") or "").replace("-", "").upper()
        if key and key not in by_seq:
            by_seq[key] = e["embeddings"]
    out = {}
    for row in picks:
        key = row.replace("-", "").upper()
        embs = by_seq.get(key)
        if embs is None:
            continue
        ungapped = row.replace("-", "")
        n = min(len(ungapped), embs.shape[0])
        for c, ch in enumerate(row):
            if ch == "-" or c >= len(ungapped):
                continue
            k = ungapped[:c].count(ungapped[0]) if False else None
            # residue index in the ungapped sequence
            ridx = sum(1 for x in row[:c] if x != "-")
            if ridx >= n:
                continue
            vec = embs[ridx]
            out.setdefault(c, []).append(float(vec.norm()))
    return {c: (sum(v) / len(v)) for c, v in out.items() if v}


def trim_columns(alignment_text: str, fasta_text: str = "") -> str:
    """Column deletion guided by ESM importance.

    Until the learned importance model exists (Phase 6), this is a no-op: the
    module never deletes columns on an untrained heuristic.
    """
    return alignment_text
