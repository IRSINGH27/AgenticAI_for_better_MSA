#!/usr/bin/env python3
"""P1: per-case features for the learned policy (input-only + one cached MAFFT).

Feature families (ALL computable before choosing a tool — that is the point,
the policy must decide from what is observable at iteration 1):

  size/shape    nseqs, len mean/median/sd/cv/min/max, len_max/len_median
  composition   pooled AA entropy (normalised to log2 20), per-seq entropy mean/min
  low-complexity  fraction of 5-res windows with Shannon H < 2.0 bits (mean over seqs)
  similarity    mean pairwise Jaccard over 3-mer sets (sampled to <=64 seqs)
  class         balibase_class + base_case (label only, NOT a runtime feature)
  mafft_probe   one cached `mafft --auto` run scored with production metrics:
                gap_fraction, sp_score, identity, conservation, hill_q1_avg,
                alignment_length, gap_distribution, cs_score + runtime

Cached in results/features.jsonl keyed (dataset, case) — rerun skips unless --force.

Usage:
  python features.py --dataset bali3 --resume
  python features.py --dataset bali3 --force --limit 20
"""
import argparse
import json
import math
import pathlib
import statistics
import sys
import tempfile
import time
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "scripts"
DATA = HERE / "data" / "bench1.0"
RESULTS = HERE / "results"
FEATURES_LOG = RESULTS / "features.jsonl"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))

from bench_runner import bench_env, run_subprocess  # noqa: E402
from labels import balibase_class, base_case  # noqa: E402

AA = set("ACDEFGHIKLMNPQRSTVWY")


# ---------------------------------------------------------------- input features

def read_fasta(path: pathlib.Path) -> list:
    seqs, cur = [], []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
            cur = []
        else:
            cur.extend(ch for ch in line.strip().upper() if ch != "*")
    if cur:
        seqs.append("".join(cur))
    return seqs


def _shannon(counts) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c:
            p = c / total
            h -= p * math.log(p)
    return h


def kmer3_jaccard(seqs: list, max_seqs: int = 64) -> float:
    step = max(1, len(seqs) // max_seqs)
    sampled = [s.replace("-", "") for s in seqs[::step]][:max_seqs]
    kmers = [{s[i:i + 3] for i in range(len(s) - 2)} for s in sampled if len(s) >= 3]
    if len(kmers) < 2:
        return 0.0
    total, n = 0.0, 0
    for i in range(len(kmers)):
        for j in range(i + 1, len(kmers)):
            a, b = kmers[i], kmers[j]
            union = len(a | b)
            if union:
                total += len(a & b) / union
                n += 1
    return total / n if n else 0.0


def low_complexity_frac(seqs: list, window: int = 5, thresh: float = 2.0) -> float:
    """Mean over sequences of fraction of windows with Shannon H < thresh bits."""
    vals = []
    for s in seqs:
        s = s.replace("-", "")
        if len(s) < window:
            continue
        bad = sum(
            1 for i in range(len(s) - window + 1)
            if _shannon(Counter(s[i:i + window]).values()) < thresh
        )
        vals.append(bad / (len(s) - window + 1))
    return sum(vals) / len(vals) if vals else 0.0


def input_features(seqs: list) -> dict:
    ungapped = [s.replace("-", "").replace(".", "") for s in seqs]
    lens = [len(s) for s in ungapped]
    if not lens:
        return {}
    pooled = Counter("".join(ungapped))
    seq_h = [_shannon(Counter(s).values()) / math.log(20) for s in ungapped if s]
    mean_len = statistics.fmean(lens)
    sd = statistics.pstdev(lens) if len(lens) > 1 else 0.0
    med = statistics.median(lens)
    return {
        "nseqs": len(lens),
        "len_mean": round(mean_len, 1),
        "len_median": med,
        "len_sd": round(sd, 1),
        "len_cv": round(sd / mean_len, 4) if mean_len else 0.0,
        "len_min": min(lens),
        "len_max": max(lens),
        "len_ratio": round(max(lens) / min(lens), 3) if min(lens) else 0.0,
        "len_spread": round((max(lens) - med) / med, 4) if med else 0.0,
        "aa_entropy": round(_shannon(pooled.values()) / math.log(20), 4) if pooled else 0.0,
        "seq_entropy_mean": round(statistics.fmean(seq_h), 4) if seq_h else 0.0,
        "seq_entropy_min": round(min(seq_h), 4) if seq_h else 0.0,
        "low_complexity": round(low_complexity_frac(ungapped), 4),
        "kmer3_jaccard": round(kmer3_jaccard(ungapped), 4),
    }


# ------------------------------------------------------------------ mafft probe

METRIC_KEYS = ("gap_fraction", "sp_score", "cs_score", "conservation", "identity",
               "hill_q0_avg", "hill_q1_avg", "hill_q2_avg", "gap_distribution",
               "alignment_length")


def mafft_probe(fasta_path: pathlib.Path, timeout: float) -> tuple:
    """Return (metrics dict, runtime_s, error or None) for `mafft --auto`."""
    from extended_metrics import compute_extended_metrics

    t0 = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".fa", delete=False) as fh:
        fh.write(fasta_path.read_text())
        tmp_in = fh.name
    try:
        cmd = ["conda", "run", "-n", "seqTools", "mafft", "--auto", tmp_in]
        r = run_subprocess(cmd, timeout=timeout, env=bench_env())
        runtime = round(time.time() - t0, 2)
        if r["returncode"] != 0 or r["timed_out"]:
            err = (f"timeout after {timeout}s" if r["timed_out"]
                   else f"rc={r['returncode']}: {r['stderr'][-300:]}")
            return {}, runtime, err
        full = compute_extended_metrics(r["stdout"])
        return ({k: full.get(k) for k in METRIC_KEYS}, runtime, None)
    except Exception as e:  # noqa: BLE001
        return {}, round(time.time() - t0, 2), f"{type(e).__name__}: {e}"
    finally:
        pathlib.Path(tmp_in).unlink(missing_ok=True)


# ------------------------------------------------------------------------ main

def load_done(path: pathlib.Path = FEATURES_LOG) -> set:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add((r.get("dataset"), r.get("case")))
            except json.JSONDecodeError:
                continue
    return done


def run_case(dataset: str, case: str, timeout: float) -> dict:
    seqs = read_fasta(DATA / dataset / "in" / case)
    feats = input_features(seqs)
    mafft, runtime, err = mafft_probe(DATA / dataset / "in" / case, timeout)
    return {
        "dataset": dataset,
        "case": case,
        "base_case": base_case(case),
        "class": balibase_class(case),
        "features": feats,
        "mafft": mafft,
        "mafft_runtime_s": runtime,
        "mafft_error": err,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", dest="datasets",
                    help="dataset(s); default bali3")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true",
                    help="recompute cases already in features.jsonl")
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()
    datasets = args.datasets or ["bali3"]

    done = set() if args.force else load_done()
    RESULTS.mkdir(exist_ok=True)
    n_ok = n_err = n_skip = 0

    with FEATURES_LOG.open("a") as out:
        for ds in datasets:
            ids_file = DATA / ds / "info" / "ids.txt"
            cases = [l.strip() for l in ids_file.read_text().splitlines() if l.strip()]
            if args.limit:
                cases = cases[: args.limit]
            for case in cases:
                if (ds, case) in done:
                    n_skip += 1
                    continue
                row = run_case(ds, case, args.timeout)
                out.write(json.dumps(row) + "\n")
                out.flush()
                if row["mafft_error"]:
                    n_err += 1
                    print(f"  FAIL {ds}/{case}: {row['mafft_error'][:120]}")
                else:
                    n_ok += 1
                    f = row["features"]
                    m = row["mafft"]
                    print(f"  ok   {ds}/{case} n={f.get('nseqs')} "
                          f"len={f.get('len_median')} cid={f.get('aa_entropy'):.2f} "
                          f"jacc={f.get('kmer3_jaccard'):.2f} | "
                          f"mafft gap={m['gap_fraction']:.3f} "
                          f"aln={m['alignment_length']} ({row['mafft_runtime_s']}s)")

    print(f"\nDone: {n_ok} ok, {n_err} failed, {n_skip} cached -> {FEATURES_LOG}")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
