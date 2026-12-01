"""Statistics for the trimming agent.

The unit of analysis is the **family**: replicates of one family are
clustered, so every statistic is computed on family-level means (a naive
per-record test would understate the standard errors).

Provided:
  * family-level paired differences (candidate vs `none`)
  * cluster bootstrap confidence intervals (resample FAMILIES, average their
    replicates) -- the honest CI for a clustered design
  * Wilcoxon signed-rank test (paired, family level) with Holm correction
    across the candidates
  * effect sizes: median paired difference, rank-biserial correlation,
    Cliff's delta
  * minimum detectable difference (power) for a given number of families
  * Wilson intervals for the better/similar/worse label distribution
"""
import math
import random
import statistics
from collections import defaultdict


def family_differences(rows, key):
    """{family: mean delta of `key` vs the baseline} for every candidate."""
    per = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get(key) is None:
            continue
        per[r["action"]][r["family"]].append(r[key])
    out = {}
    for action, fams in per.items():
        out[action] = {f: statistics.mean(v) for f, v in fams.items()}
    return out


def paired_differences(rows, key, baseline="none"):
    """{action: [per-record delta vs baseline]} (record level)."""
    by_rec = defaultdict(dict)
    for r in rows:
        by_rec[(r["family"], r["replicate"])][r["action"]] = r
    out = defaultdict(list)
    for _key, acts in by_rec.items():
        base = acts.get(baseline)
        if not base:
            continue
        for action, sc in acts.items():
            if action == baseline:
                continue
            if sc.get(key) is None or base.get(key) is None:
                continue
            out[action].append(sc[key] - base[key])
    return dict(out)


def cluster_bootstrap_ci(values_by_family, n_boot=4000, seed=42, alpha=0.05):
    """Bootstrap over FAMILIES (clusters), averaging their replicates."""
    fams = list(values_by_family.values())
    if not fams:
        return (None, None, None)
    rng = random.Random(seed)
    n = len(fams)
    means = []
    for _ in range(n_boot):
        picks = [fams[rng.randrange(n)] for _ in range(n)]
        flat = [v for p in picks for v in p]
        means.append(statistics.mean(flat))
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot)]
    return (round(statistics.mean([v for f in fams for v in f]), 6),
            round(lo, 6), round(hi, 6))


def wilcoxon_signed_rank(diffs):
    """Two-sided Wilcoxon signed-rank p-value (normal approximation with a
    continuity correction) for paired differences."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n < 6:
        return None
    try:
        from scipy.stats import wilcoxon
    except Exception:  # noqa: BLE001
        return None
    try:
        return float(wilcoxon(d, zero_method="wilcox",
                               alternative="two-sided").pvalue)
    except Exception:  # noqa: BLE001
        return None


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (dict in, dict out)."""
    items = [(k, v) for k, v in pvalues.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out, prev = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        adj = max(adj, prev)          # keep them monotone
        out[k] = adj
        prev = adj
    return out


def rank_biserial(diffs):
    """Matched-pairs rank-biserial correlation (effect size in [-1, 1])."""
    d = [x for x in diffs if x != 0]
    if not d:
        return 0.0
    order = sorted(range(len(d)), key=lambda i: abs(d[i]))
    ranks = [0.0] * len(d)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    r_plus = sum(r for r, x in zip(ranks, d) if x > 0)
    r_minus = sum(r for r, x in zip(ranks, d) if x < 0)
    return round((r_plus - r_minus) / (r_plus + r_minus), 4) if (r_plus + r_minus) else 0.0


def sign_dominance(diffs):
    """Sign-based dominance of paired differences: (n_pos - n_neg) / n.

    Cliff's delta is defined for TWO INDEPENDENT groups; applied to a paired
    difference list it always yields 0 (every unequal pair counts once in each
    direction).  For paired data the matching effect sizes are the
    rank-biserial correlation and this sign dominance.
    """
    d = [x for x in diffs if x != 0]
    if not d:
        return 0.0
    pos = sum(1 for x in d if x > 0)
    neg = sum(1 for x in d if x < 0)
    return round((pos - neg) / len(diffs), 4)


def minimum_detectable_difference(sd, n_families, alpha=0.05, power=0.80):
    """Smallest effect detectable with n families at the given power
    (two-sided normal approximation)."""
    if not n_families or not sd:
        return None
    z_alpha = 1.959963985
    z_beta = 0.8416212336
    return round((z_alpha + z_beta) * sd / math.sqrt(n_families), 6)


def wilson_interval(k, n, alpha=0.05):
    """Wilson score interval for a binomial proportion."""
    if not n:
        return (None, None)
    z = 1.959963985
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def label_distribution(rows):
    """better/similar/worse counts with Wilson intervals."""
    counts = defaultdict(int)
    n = 0
    for r in rows:
        if r.get("label") in ("better", "similar", "worse"):
            counts[r["label"]] += 1
            n += 1
    out = {}
    for lab in ("better", "similar", "worse"):
        lo, hi = wilson_interval(counts.get(lab, 0), n)
        out[lab] = {"n": counts.get(lab, 0), "frac": round(counts.get(lab, 0) / n, 4) if n else 0.0,
                     "ci95": [lo, hi]}
    out["total"] = n
    return out
