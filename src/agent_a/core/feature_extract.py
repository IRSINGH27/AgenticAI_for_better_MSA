"""Shared input-sequence feature extraction (runtime + benchmark).

FEATURE_KEYS defines the canonical feature-vector order used by
benchmark/learn_policy.py (training), benchmark/features.py (bench env) and
scripts/learned_policy.py (runtime, AI env). Keep them in sync — the policy
JSON stores this list under constraints.feature_names.

Pure python (math/statistics/collections only): importable from both envs.
"""
import math
from collections import Counter
from typing import Dict, List

FEATURE_KEYS = ["nseqs", "len_mean", "len_sd", "len_cv", "len_min", "len_max",
                "len_ratio", "len_spread", "aa_entropy", "seq_entropy_mean",
                "seq_entropy_min", "low_complexity", "kmer3_jaccard",
                "m_gap_fraction", "m_identity", "m_conservation",
                "m_hill_q1_avg", "m_alignment_length"]

# metrics consumed from compute_extended_metrics() output
PROBE_KEYS = ["gap_fraction", "identity", "conservation", "hill_q0_avg",
              "hill_q1_avg", "hill_q2_avg", "alignment_length"]


def read_fasta(text: str) -> List[str]:
    seqs, cur = [], []
    for line in text.splitlines():
        if line.startswith(">"):
            if cur:
                seqs.append("".join(cur))
            cur = []
        else:
            cur.extend(ch for ch in line.strip().upper() if ch != "*")
    if cur:
        seqs.append("".join(cur))
    return seqs


def shannon(counts) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c:
            p = c / total
            h -= p * math.log(p)
    return h


def kmer3_jaccard(seqs: List[str], max_seqs: int = 64) -> float:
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


def low_complexity_frac(seqs: List[str], window: int = 5, thresh: float = 2.0) -> float:
    """Mean over sequences of fraction of windows with Shannon H < thresh bits."""
    vals = []
    for s in seqs:
        s = s.replace("-", "")
        if len(s) < window:
            continue
        bad = sum(
            1 for i in range(len(s) - window + 1)
            if shannon(Counter(s[i:i + window]).values()) < thresh
        )
        vals.append(bad / (len(s) - window + 1))
    return sum(vals) / len(vals) if vals else 0.0


def input_features(seqs: List[str]) -> Dict:
    """Input-only features (ungapped, pre-alignment)."""
    ungapped = [s.replace("-", "").replace(".", "") for s in seqs]
    lens = [len(s) for s in ungapped]
    if not lens:
        return {}
    pooled = Counter("".join(ungapped))
    seq_h = [shannon(Counter(s).values()) / math.log(20) for s in ungapped if s]
    mean_len = sum(lens) / len(lens)
    sd = (sum((l - mean_len) ** 2 for l in lens) / len(lens)) ** 0.5
    med = float(sorted(lens)[len(lens) // 2]) if len(lens) % 2 else \
        (sorted(lens)[len(lens) // 2 - 1] + sorted(lens)[len(lens) // 2]) / 2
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
        "aa_entropy": round(shannon(pooled.values()) / math.log(20), 4) if pooled else 0.0,
        "seq_entropy_mean": round(sum(seq_h) / len(seq_h), 4) if seq_h else 0.0,
        "seq_entropy_min": round(min(seq_h), 4) if seq_h else 0.0,
        "low_complexity": round(low_complexity_frac(ungapped), 4),
        "kmer3_jaccard": round(kmer3_jaccard(ungapped), 4),
    }


def feature_vector(fasta_text: str, probe_metrics: Dict,
                   feature_names: List[str] = None) -> List:
    """Canonical vector for tree walking: input features + probe metrics."""
    names = feature_names or FEATURE_KEYS
    feats = input_features(read_fasta(fasta_text))
    probe = {k: probe_metrics.get(k) for k in PROBE_KEYS}
    out = []
    for k in names:
        if k.startswith("m_"):
            out.append(probe.get(k[2:]))
        else:
            out.append(feats.get(k))
    return out
