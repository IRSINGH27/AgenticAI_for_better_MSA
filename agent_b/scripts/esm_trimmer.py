"""ESM-2 column trimmer (Phase 5) — column deletion only, no residue moves.

Scheme (documented, fixed seed):
  1. sample sequences from the distribution of per-sequence gap scores
     (empirical CDF, beta(2,2) draws, seed = config.SEED)
  2. ESM-2 per sampled sequence: per-residue probabilities (MLM head) and
     residue embeddings — the 1022-residue context limit is respected by
     Agent A's chunked loader
  3. map to alignment columns and aggregate into per-column importance
     (conservation: 1 - entropy/log(20); contact space: a column's sequence
     neighbours, the structural-adjacency proxy available from one sequence)
  4. importance = learned combination of those scores (Phase 6 replaces the
     provisional combination below)
  5. delete a column when its gap fraction is high, its importance is low, and
     it is not next to a high-importance column

Judged on real data only (BAliBASE core-block membership), per the brief.
"""
import math
import random

from . import config
from .features import column_gap_fractions, parse_alignment

# provisional combination (Phase 6 learns the real one)
GAP_THRESHOLD = 0.5        # a column with >= 50 % gaps is a candidate
IMPORTANCE_QUANTILE = 0.25  # below this quantile of column importances -> low


def sample_rows(rows, n_sampled: int = 4, seed: int = config.SEED):
    """Sample rows from the distribution of per-row gap scores."""
    if not rows:
        return []
    gap_scores = sorted(r.count("-") / max(1, len(r)) for r in rows)
    rng = random.Random(seed)
    picks = []
    for _ in range(n_sampled):
        u = rng.betavariate(2, 2)
        picks.append(gap_scores[min(len(gap_scores) - 1, int(u * len(gap_scores)))])
    out, seen = [], set()
    for g in picks:
        for i, r in enumerate(rows):
            if i not in seen and abs(r.count("-") / max(1, len(r)) - g) < 1e-9:
                seen.add(i)
                out.append(r)
                break
    return out


def residue_stats(fasta_text: str) -> dict:
    """{sequence_upper: {'entropy': [...], 'p_true': [...]}} from ESM-2."""
    from . import agent_a_shared
    try:
        probs = agent_a_shared.residue_probabilities(fasta_text)
    except Exception as e:  # noqa: BLE001
        # never fail silently: an empty result disables the whole trimmer
        print(f"  [esm_trim] residue probabilities failed: {type(e).__name__}: {e}")
        return {}
    out = {}
    for p in probs:
        key = (p.get("sequence") or "").replace("-", "").upper()
        if key:
            out[key] = {"entropy": p.get("entropy") or [],
                        "p_true": p.get("p_true") or []}
    return out


def column_conservation(rows) -> list:
    """Per-column agreement of the alignment's own residues (0..1)."""
    out = []
    for c in range(len(rows[0])):
        res = [r[c] for r in rows if r[c] != "-"]
        if not res:
            out.append(0.0)
            continue
        top = max(res.count(x) for x in set(res))
        out.append(top / len(res))
    return out


# provisional weights of the importance combination; Phase 6 learns them
W_ESM = 0.5
W_ALIGN = 0.5


def column_importance(alignment_text: str, fasta_text: str,
                       n_sampled: int = 4, seed: int = config.SEED) -> dict:
    """Per-column importance (higher = more likely to be a real column).

    Provisional combination (Phase 6 learns the weights):
        importance = w_esm * (1 - ESM entropy / log 20)
                   + w_align * the alignment's own column agreement
    The alignment term is what protects conserved blocks: an ESM-only score
    deleted 54 BAliBASE core columns vs 13 non-core ones in the first
    validation run.
    """
    headers, rows = parse_alignment(alignment_text)
    if not rows:
        return {}
    sampled = sample_rows(rows, n_sampled, seed)
    stats = residue_stats(fasta_text)
    per_col = {}
    for row in sampled:
        st = stats.get(row.replace("-", "").upper())
        if not st:
            continue
        ridx = 0
        for c, ch in enumerate(row):
            if ch == "-":
                continue
            if ridx < len(st["entropy"]):
                ent = st["entropy"][ridx]
                # conserved residue (low entropy) -> high importance
                imp = 1.0 - min(1.0, float(ent) / math.log(20))
                per_col.setdefault(c, []).append(imp)
            ridx += 1
    # a column that is a gap in EVERY row carries no information -> importance 0
    # (safe to delete: it holds no residue); a column with residues we did not
    # sample stays unknown -> the caller treats it as important (conservative)
    for c in range(len(rows[0])):
        if all(r[c] == "-" for r in rows):
            per_col[c] = [0.0]
    cons = column_conservation(rows)
    out = {}
    for c, v in per_col.items():
        esm_imp = sum(v) / len(v)
        out[c] = W_ESM * esm_imp + W_ALIGN * cons[c]
    return out


def _quantile(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    i = min(len(s) - 1, max(0, int(q * len(s))))
    return s[i]


def trim_columns(alignment_text: str, fasta_text: str = "",
                 gap_threshold: float = GAP_THRESHOLD,
                 importance_quantile: float = IMPORTANCE_QUANTILE) -> str:
    """Delete low-importance, mostly-gap columns (column subset only)."""
    headers, rows = parse_alignment(alignment_text)
    if not rows or not fasta_text:
        return alignment_text
    imp = column_importance(alignment_text, fasta_text)
    if not imp:
        return alignment_text
    thr = _quantile(list(imp.values()), importance_quantile)
    gaps = column_gap_fractions(rows)
    L = len(rows[0])

    cons = column_conservation(rows)
    drop = set()
    for c in range(L):
        if gaps[c] < gap_threshold:
            continue
        # hard protection: a column every row agrees on (no gaps, same
        # residue) is a real column whatever ESM says
        if cons[c] >= 1.0 and gaps[c] == 0.0:
            continue
        if imp.get(c, 1.0) >= thr:
            continue
        # not next to a high-importance column (sequence adjacency = the
        # contact-space proxy available from a single sequence)
        neigh = [imp.get(n, 0.0) for n in (c - 1, c + 1) if 0 <= n < L]
        if neigh and max(neigh) >= thr:
            continue
        drop.add(c)
    if not drop:
        return alignment_text
    keep = [c for c in range(L) if c not in drop]
    out = []
    for h, r in zip(headers, rows):
        out.append(f">{h}")
        out.append("".join(r[c] for c in keep))
    return "\n".join(out) + "\n"


def columns_removed(original: str, trimmed: str) -> int:
    _, r1 = parse_alignment(original)
    _, r2 = parse_alignment(trimmed)
    if not r1 or not r2:
        return 0
    return len(r1[0]) - len(r2[0])
