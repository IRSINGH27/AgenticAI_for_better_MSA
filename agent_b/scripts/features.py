"""Observable-only features of an alignment (no reference, no tree).

Everything here is computable from the alignment alone, so Agent B's decision
never sees ground truth.  Feature groups:

  * column profile : gap fraction per column, conservation per column
  * global         : gap fraction, alignment length, n rows, mean identity
  * run structure  : number/length of gap runs per row (how much the rows
                     disagree about where the gaps are)
  * optional ESM   : per-column importance (agent_b/scripts/esm_trimmer.py)
"""
import math
from collections import Counter

from . import agent_a_shared


def parse_alignment(text: str):
    """-> (headers, rows) with rows as lists of characters (same length)."""
    headers, rows = [], []
    cur = None
    for line in text.splitlines():
        if line.startswith(">"):
            cur = line[1:].strip()
            headers.append(cur)
            rows.append([])
        elif cur is not None:
            rows[-1].append(line.strip())
    rows = ["".join(r) for r in rows]
    return headers, rows


def column_gap_fractions(rows) -> list:
    n = len(rows)
    if not n:
        return []
    out = []
    for c in range(len(rows[0])):
        gaps = sum(1 for r in rows if r[c] == "-")
        out.append(gaps / n)
    return out


def column_conservation(rows) -> list:
    """1 - H/Hmax per column (gaps excluded); 1.0 = fully conserved."""
    out = []
    for c in range(len(rows[0])):
        counts = Counter(r[c] for r in rows if r[c] != "-")
        tot = sum(counts.values())
        if tot < 2:
            out.append(1.0)
            continue
        h = -sum((v / tot) * math.log(v / tot, 2) for v in counts.values())
        hmax = math.log2(min(len(counts), 20))
        out.append(1.0 if hmax <= 0 else max(0.0, 1.0 - h / hmax))
    return out


def gap_runs(row: str):
    """[(start, end_exclusive)] of maximal '-' runs in a row."""
    runs, c = [], 0
    while c < len(row):
        if row[c] == "-":
            s = c
            while c < len(row) and row[c] == "-":
                c += 1
            runs.append((s, c))
        else:
            c += 1
    return runs


def alignment_features(alignment_text: str) -> dict:
    """Observable feature vector for one alignment."""
    headers, rows = parse_alignment(alignment_text)
    if not rows:
        return {}
    gap_by_col = column_gap_fractions(rows)
    cons_by_col = column_conservation(rows)
    runs = [gap_runs(r) for r in rows]
    all_runs = [g for rs in runs for g in rs]
    n_cols = len(rows[0])
    # a column is "removable" if it is mostly gaps (gap fraction >= 0.5)
    high_gap_cols = sum(1 for g in gap_by_col if g >= 0.5)
    # how much the rows disagree about gap placement (fragmentation signal)
    run_counts = [len(rs) for rs in runs]
    return {
        "n_rows": len(rows),
        "n_cols": n_cols,
        "gap_fraction": sum(r.count("-") for r in rows) / max(1, len(rows) * n_cols),
        "mean_identity": 1.0 - (sum(gap_by_col) / n_cols if n_cols else 0.0),
        "mean_conservation": (sum(cons_by_col) / n_cols) if n_cols else 0.0,
        "high_gap_columns": high_gap_cols,
        "high_gap_fraction_of_cols": high_gap_cols / n_cols if n_cols else 0.0,
        "gap_runs_total": len(all_runs),
        "gap_runs_mean_len": (sum(e - s for s, e in all_runs) / len(all_runs)
                              if all_runs else 0.0),
        "gap_runs_per_row_mean": (sum(run_counts) / len(run_counts)
                                  if run_counts else 0.0),
        "columns_with_gaps": sum(1 for g in gap_by_col if g > 0),
        "n_headers": len(headers),
    }


def ext_metrics(alignment_text: str) -> dict:
    """Agent A's extended metrics (gap/identity/hill) for the alignment."""
    try:
        return agent_a_shared.extended_metrics(alignment_text)
    except Exception:  # noqa: BLE001
        return {}
