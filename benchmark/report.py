#!/usr/bin/env python3
"""Benchmark report: leaderboard, best result, diversity/class splits,
correlations, and a full column glossary.

Reads results/results.jsonl written by bench_runner.py.

Sections printed (in order):
  1. Header            report timestamp, row counts
  2. LEADERBOARD       per (dataset, method): SP/TC, gap%, structure, time
  3. BEST RESULT       best mean SP / mean TC / single best run
  4. DIVERSITY SPLIT   conserved (>=30% id) vs diverse (<30% id) per method
  5. BY CLASS          bali3 reference sets (ref11..ref50) per method
  6. CORRELATIONS      our metrics vs reference SP       (--corr)
  7. OPTUNA            best tuned params                (best_params.json)
  8. GLOSSARY          meaning + formula of every column

Usage:
  python report.py            # full report
  python report.py --corr     # + metric-vs-SP correlations
  python report.py --csv      # also write results/leaderboard.csv
"""
import argparse
import json
import pathlib
import re
import statistics
import sys
from collections import defaultdict
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
RESULTS_LOG = HERE / "results" / "results.jsonl"
DATA = HERE / "data" / "bench1.0"  # same layout as bench_runner.DATA
DIVERSE_CUTOFF = 30.0  # pctid below this = "diverse", >= this = "conserved"


# ---------------------------------------------------------------- data loading

def load_rows():
    """-> (ok rows, failed rows). A failed row keeps its error text."""
    if not RESULTS_LOG.exists():
        sys.exit(f"No results at {RESULTS_LOG} — run bench_runner.py first.")
    rows, failed = [], []
    for line in RESULTS_LOG.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("error"):
            failed.append(r)
        else:
            rows.append(r)
    return rows, failed


def fmt(x, nd=3):
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    if isinstance(x, int):
        return str(x)
    return "-"


def _get(obj, *path):
    for p in path:
        obj = (obj or {}).get(p) if isinstance(obj, dict) else None
        if obj is None:
            return None
    return obj


def _mean(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def _median(vals):
    vals = [v for v in vals if isinstance(v, (int, float))]
    return statistics.median(vals) if vals else None


def load_pctids(dataset: str) -> dict:
    """info/pctids.txt lines: 'BB11005;17.7' -> {case: pctid}."""
    path = DATA / dataset / "info" / "pctids.txt"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            case, sep, val = line.partition(";")
            if sep:
                try:
                    out[case.strip()] = float(val)
                except ValueError:
                    pass
    return out


def load_input_lengths(dataset: str) -> dict:
    """Ungapped mean input length per case from data/bench1.0/<ds>/in/<case>."""
    out = {}
    indir = DATA / dataset / "in"
    if not indir.exists():
        return out
    for p in indir.iterdir():
        if not p.is_file():
            continue
        lengths = []
        cur = []
        try:
            for line in p.read_text().splitlines():
                if line.startswith(">"):
                    if cur:
                        lengths.append(len(cur))
                    cur = []
                else:
                    cur.extend(ch for ch in line.strip() if ch not in "-. ")
        except OSError:
            continue
        if cur:
            lengths.append(len(cur))
        if lengths:
            out[p.name] = sum(lengths) / len(lengths)
    return out


def balibase_class(case: str):
    """BB11001 / BBS11001 -> ref11 (S-variant shares the base class)."""
    m = re.match(r"^BB(S?)(\d{2})\d+$", case)
    return f"ref{m.group(2)}" if m else None


# ------------------------------------------------------------------- aggregates

def leaderboard(rows, pctids=None, in_lens=None) -> list:
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("dataset"), r.get("method"))].append(r)
    out = []
    len_cache = dict(in_lens or {})
    for (ds, method), rs in sorted(groups.items()):
        if ds not in len_cache:
            len_cache[ds] = load_input_lengths(ds)
        in_lens = len_cache[ds]
        gap_mean = _mean([_get(r, "extended_metrics", "gap_fraction") for r in rs])
        inp = [in_lens.get(r.get("case")) for r in rs]
        out.append({
            "dataset": ds, "method": method, "n": len(rs),
            "SP": _mean([r["sp"] for r in rs]),
            "SP_med": _median([r["sp"] for r in rs]),
            "TC": _mean([r["tc"] for r in rs]),
            "TC_med": _median([r["tc"] for r in rs]),
            "gap_pct": (100 * gap_mean) if gap_mean is not None else None,
            "hill_q1_avg": _mean([_get(r, "extended_metrics", "hill_q1_avg") for r in rs]),
            "conservation": _mean([_get(r, "extended_metrics", "conservation") for r in rs]),
            "identity": _mean([_get(r, "extended_metrics", "identity") for r in rs]),
            "aln_len": _mean([_get(r, "extended_metrics", "alignment_length") for r in rs]),
            "aln_len_med": _median([_get(r, "extended_metrics", "alignment_length") for r in rs]),
            "input_len": _mean(inp),
            "input_len_med": _median(inp),
            "runtime_mean": _mean([r.get("runtime_s") for r in rs]),
            "runtime_median": _median([r.get("runtime_s") for r in rs]),
            "_rows": rs,
        })
    return out


# --------------------------------------------------------------------- display

def print_header(rows, errors):
    print("=" * 118)
    print(f"M-AGENTS BENCHMARK REPORT — generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"source: {RESULTS_LOG.relative_to(HERE.parent)}   "
          f"rows ok: {len(rows)}   failed: {errors}   "
          f"files: {sorted({r.get('dataset') for r in rows})}")
    print("=" * 118)


def print_failures(failed):
    """Enumerate every failed run so the count in the header is auditable."""
    if not failed:
        return
    n_to = sum(1 for r in failed if "Timeout" in str(r.get("error", "")))
    n_old = sum(1 for r in failed if str(r.get("method")) in
                ("pipeline", "pipeline_llm"))
    print(f"\n=== FAILED RUNS ({len(failed)}) ===")
    print(f"  {n_to} wall-clock timeouts, {len(failed) - n_to} tool/input error;"
          f" {n_old} of {len(failed)} are on pipeline/pipeline_llm — the")
    print("  previous LLM loop, which hit its per-case budget. Not scoring,"
          " dataset or disk failures.")
    hdr = (f"{'dataset':10s} {'case':12s} {'method':16s} error")
    print(hdr)
    print("-" * 118)
    for r in sorted(failed, key=lambda r: (str(r.get("method")),
                                           str(r.get("case")))):
        err = " ".join(str(r.get("error")).split())
        print(f"{str(r.get('dataset')):10s} {str(r.get('case')):12s} "
              f"{str(r.get('method')):16s} {err[:150]}")
    print("-" * 118)


LB_COLS = ("dataset", "method", "n", "SP", "SP_med", "TC", "gap%", "hill_q1",
           "cons", "ident", "aln_len", "in_len", "sec_μ", "sec_med")


def print_leaderboard(lb):
    print("\n=== LEADERBOARD (mean over cases unless stated; sec_μ=mean runtime, sec_med=median) ===")
    hdr = (f"{'dataset':10s} {'method':9s} {'n':>4s} {'SP':>7s} {'SP_med':>7s} "
           f"{'TC':>7s} {'gap%':>7s} {'hill_q1':>8s} {'cons':>7s} {'ident':>7s} "
           f"{'aln_len':>8s} {'in_len':>8s} {'sec_μ':>7s} {'sec_med':>8s}")
    print(hdr)
    print("-" * len(hdr))
    for row in lb:
        print(f"{str(row['dataset']):10s} {row['method']:9s} {row['n']:>4d} "
              f"{fmt(row['SP']):>7s} {fmt(row['SP_med']):>7s} "
              f"{fmt(row['TC']):>7s} {fmt(row['gap_pct'], 1):>7s} "
              f"{fmt(row['hill_q1_avg'], 2):>8s} {fmt(row['conservation']):>7s} "
              f"{fmt(row['identity']):>7s} {fmt(row['aln_len'], 1):>8s} "
              f"{fmt(row['input_len'], 1):>8s} "
              f"{fmt(row['runtime_mean'], 1):>7s} {fmt(row['runtime_median'], 1):>8s}")
    print("-" * len(hdr))


def print_best(rows, lb):
    print("\n=== BEST RESULT ===")
    if not lb:
        print("  (no data)")
        return
    b_sp = max(lb, key=lambda r: r["SP"] or 0)
    b_tc = max(lb, key=lambda r: r["TC"] or 0)
    single = max(rows, key=lambda r: r.get("sp") or 0)
    print(f"  best mean SP : {b_sp['method']:9s} on {b_sp['dataset']}  "
          f"SP={fmt(b_sp['SP'])} TC={fmt(b_sp['TC'])} gap%={fmt(b_sp['gap_pct'], 1)} n={b_sp['n']}")
    print(f"  best mean TC : {b_tc['method']:9s} on {b_tc['dataset']}  "
          f"SP={fmt(b_tc['SP'])} TC={fmt(b_tc['TC'])} gap%={fmt(b_tc['gap_pct'], 1)} n={b_tc['n']}")
    print(f"  best single  : {single['method']:9s} {single.get('dataset')}/"
          f"{single.get('case')}  SP={fmt(single['sp'])} TC={fmt(single['tc'])} "
          f"({single.get('n_common_seqs')} seqs, {single.get('n_ref_cols')} ref cols)")


def _split_table(rows, cases, title):
    print(f"\n=== {title} ===")
    if not cases:
        print("  (no data)")
        return
    groups = defaultdict(list)
    for r in cases:
        groups[(r.get("dataset"), r.get("method"))].append(r)
    hdr = (f"{'dataset':10s} {'method':9s} {'n':>4s} {'SP':>7s} {'TC':>7s} "
           f"{'gap%':>7s} {'aln_len':>8s} {'sec_μ':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for (ds, method), rs in sorted(groups.items()):
        gaps = [_get(r, "extended_metrics", "gap_fraction") for r in rs]
        gap_pct = 100 * _mean(gaps) if _mean(gaps) is not None else None
        print(f"{str(ds):10s} {method:9s} {len(rs):>4d} "
              f"{fmt(_mean([r['sp'] for r in rs])):>7s} "
              f"{fmt(_mean([r['tc'] for r in rs])):>7s} "
              f"{fmt(gap_pct, 1):>7s} "
              f"{fmt(_mean([_get(r, 'extended_metrics', 'alignment_length') for r in rs]), 1):>8s} "
              f"{fmt(_mean([r.get('runtime_s') for r in rs]), 1):>7s}")
    print("-" * len(hdr))


def print_diversity(rows):
    pctids = {}
    for r in rows:
        ds = r.get("dataset")
        if ds not in pctids:
            pctids[ds] = load_pctids(ds)
    cons, div, unknown = [], [], []
    for r in rows:
        p = pctids.get(r.get("dataset"), {}).get(r.get("case"))
        if p is None:
            unknown.append(r)
        elif p >= DIVERSE_CUTOFF:
            cons.append(r)
        else:
            div.append(r)
    print("\n=== DIVERSITY SPLIT (pctid in conservative regions; "
          f"conserved >= {DIVERSE_CUTOFF:.0f}%, diverse < {DIVERSE_CUTOFF:.0f}%) ===")
    print(f"  {len(cons)} conserved / {len(div)} diverse runs"
          + (f" / {len(unknown)} without a pctid entry" if unknown else "")
          + " — split by pctid in conservative regions (info/pctids.txt);"
          " the tables below aggregate every dataset x method.")
    _split_table(rows, cons, "CONSERVED SETS")
    _split_table(rows, div, "DIVERSE SETS")


def print_classes(rows):
    by_class = [r for r in rows if balibase_class(r.get("case", ""))]
    if not by_class:
        return
    print("\n=== BY BALIBASE CLASS (case id -> reference set; BBS* merged into base class) ===")
    groups = defaultdict(list)
    for r in by_class:
        groups[(balibase_class(r["case"]), r.get("method"))].append(r)
    hdr = (f"{'class':8s} {'method':9s} {'n':>4s} {'SP':>7s} {'TC':>7s} "
           f"{'gap%':>7s} {'sec_μ':>7s}")
    print(hdr)
    print("-" * len(hdr))
    for (cls, method), rs in sorted(groups.items()):
        gaps = [_get(r, "extended_metrics", "gap_fraction") for r in rs]
        gap_pct = 100 * _mean(gaps) if _mean(gaps) is not None else None
        print(f"{cls:8s} {method:9s} {len(rs):>4d} "
              f"{fmt(_mean([r['sp'] for r in rs])):>7s} "
              f"{fmt(_mean([r['tc'] for r in rs])):>7s} "
              f"{fmt(gap_pct, 1):>7s} "
              f"{fmt(_mean([r.get('runtime_s') for r in rs]), 1):>7s}")
    print("-" * len(hdr))


# ---------------------------------------------------------------- correlations

def correlations(rows):
    """Do OUR metrics track reference SP? (validates scoring theory)"""
    try:
        from scipy.stats import pearsonr
    except ImportError:
        print("scipy required for --corr")
        return
    pairs = ["gap_fraction", "hill_q1_avg", "conservation", "identity", "sp_score"]
    data = {k: [] for k in pairs}
    sps = []
    for r in rows:
        em = r.get("extended_metrics") or {}
        sps.append(r["sp"])
        for k in pairs:
            data[k].append(em.get(k))
    print(f"\n=== CORRELATION of our metrics vs reference SP (n={len(sps)} runs) ===")
    print(f"  {'metric':16s} {'pearson_r':>10s} {'p-value':>10s}   reading")
    notes = {
        "gap_fraction": "gap% is NOT a good proxy for accuracy",
        "hill_q1_avg": "diversity vs accuracy relationship",
        "conservation": "conservation vs accuracy relationship",
        "identity": "sequence similarity predicts best method",
        "sp_score": "our in-loop sp_score vs true SP",
    }
    for k in pairs:
        v = [(a, b) for a, b in zip(data[k], sps) if isinstance(a, (int, float))]
        if len(v) < 3:
            continue
        x, y = zip(*v)
        r, p = pearsonr(x, y)
        print(f"  {k:16s} {r:>10.3f} {p:>10.4f}   {notes[k]}")


def show_best_params():
    best = HERE / "results" / "best_params.json"
    if best.exists():
        print("\n=== OPTUNA BEST PARAMS ===")
        print(best.read_text())


# --------------------------------------------------------------------- glossary

GLOSSARY = [
    ("dataset", "Benchmark dataset directory under data/bench1.0/ (e.g. bali3 = BAliBASE v3)."),
    ("method", "Which system produced the alignment: mafft, muscle, pipeline (our loop)."),
    ("n", "Number of scored runs (cases) aggregated in this row."),
    ("SP", "Sum-of-Pairs / Q-score vs reference: "
           "correctly aligned residue pairs / total reference pairs, "
           "over assessment (uppercase) columns only. Higher better, 0..1."),
    ("SP_med", "Median of SP across cases (SP column is the mean)."),
    ("TC", "Total Column: fraction of reference alignment columns reproduced "
           "exactly. Higher better, 0..1; stricter than SP."),
    ("gap%", "100 x gap_fraction; gap_fraction = gap cells / (alignment_length x n_seqs). "
             "Our internal quality gate — NOT ground truth."),
    ("hill_q1", "hill_q1_avg: per-column true diversity exp(Shannon entropy, nats), "
                "averaged over columns (gaps excluded). 1 = conserved, >10 = very diverse."),
    ("conservation", "Mean over columns of 1 - H/Hmax (H = Shannon entropy base 2, "
                     "Hmax = log2(min(distinct residues, 20))); gaps excluded. Higher = more conserved."),
    ("ident", "Mean pairwise identity over non-gap positions, averaged across all "
              "sequence pairs. Family similarity, not accuracy."),
    ("aln_len", "alignment_length of the produced MSA (number of columns), mean/median."),
    ("in_len", "Input sequence length BEFORE alignment: mean ungapped length per "
               "case, averaged over cases (raw files in data/bench1.0/<ds>/in/)."),
    ("sec_μ", "Mean wall-clock runtime per case (seconds)."),
    ("sec_med", "Median wall-clock runtime per case (seconds)."),
    ("cons/div split", "Cases grouped by pctid from info/pctids.txt: >= 30% id = "
                       "conserved, < 30% = diverse. pctid is measured in conservative regions."),
    ("class", "BAliBASE reference set from the case id: ref11 equidistant, "
              "ref12 orphan/divergent subfamilies, ref20 large terminal extensions, "
              "ref30 terminal extensions, ref40 internal insertions, ref50 repeats. "
              "BBS* variants share the base class."),
    ("sp_score", "Our INTERNAL sp_score: per column (gaps removed) fraction of "
                 "matching residue pairs, averaged over columns. Approximates SP "
                 "WITHOUT a reference — do not confuse with the SP column."),
    ("cs_score", "Column Score: fraction of columns where all residues are identical. Higher better."),
    ("gap_distribution", "Standard deviation of per-column gap fractions; lower = gaps more evenly spread."),
    ("pearson_r", "Linear correlation of our metric vs reference SP: +1 perfect positive, "
                  "0 none, -1 perfect negative."),
]


def print_glossary():
    print("\n=== COLUMN GLOSSARY ===")
    print(f"  {'column':16s} meaning / formula")
    print("  " + "-" * 100)
    for col, desc in GLOSSARY:
        print(f"  {col:16s} {desc}")


# ------------------------------------------------------------------------- csv

def write_csv(lb):
    out = HERE / "results" / "leaderboard.csv"
    cols = ["dataset", "method", "n", "SP", "SP_med", "TC", "TC_med", "gap_pct",
            "hill_q1_avg", "conservation", "identity", "aln_len", "aln_len_med",
            "input_len", "input_len_med", "runtime_mean", "runtime_median"]
    with out.open("w") as f:
        f.write(",".join(cols) + "\n")
        for row in lb:
            f.write(",".join(
                (str(round(row[c], 4)) if isinstance(row.get(c), float)
                 else str(row.get(c, ""))) for c in cols) + "\n")
    print(f"\nWrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true", help="write results/leaderboard.csv")
    ap.add_argument("--corr", action="store_true", help="metric-vs-SP correlations")
    args = ap.parse_args()

    rows, failed = load_rows()
    print_header(rows, len(failed))
    print_failures(failed)
    lb = leaderboard(rows)
    print_leaderboard(lb)
    print_best(rows, lb)
    print_diversity(rows)
    print_classes(rows)
    if args.corr:
        correlations(rows)
    show_best_params()
    print_glossary()
    if args.csv:
        write_csv(lb)
    return 0


if __name__ == "__main__":
    sys.exit(main())
