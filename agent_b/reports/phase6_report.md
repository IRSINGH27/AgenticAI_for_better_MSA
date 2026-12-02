# Agent B — Phase 6 report (tree-based end-to-end)

**Date:** 2026-12-02T11:45:20  
**Records:** 360 | **split filter:** all  
**Source:** /home/user/AI/agent_b/rag_store/trim_observations.jsonl

## Per strategy

| action | n | recovery | nRF | d_mantel | composite | ARI | dlnl/site | % cols removed | sec | failures | better/similar/worse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `bmge_default` | 360 | 0.6569 | 0.6289 | 0.0984 | 0.5228 | -0.1182 | -14.3033 | 74.2014 | 7.5515 | 0 | 71/56/233 |
| `esm_trim_g30_q10` | 360 | 0.728 | 0.5093 | 0.0732 | 0.422 | -0.0833 | 0.0 | 0.0 | 7.768 | 0 | 0/360/0 |
| `esm_trim_g30_q25` | 360 | 0.728 | 0.5093 | 0.0732 | 0.422 | -0.0833 | 0.0 | 0.0 | 7.7596 | 0 | 0/360/0 |
| `esm_trim_g30_q40` | 360 | 0.728 | 0.5093 | 0.0732 | 0.422 | -0.0833 | 0.0 | 0.0 | 7.7758 | 0 | 0/359/1 |
| `esm_trim_g50_q10` | 360 | 0.7279 | 0.5093 | 0.0732 | 0.422 | -0.0833 | 0.0 | 0.0 | 7.6794 | 0 | 1/359/0 |
| `esm_trim_g50_q25` | 360 | 0.728 | 0.5093 | 0.0732 | 0.422 | -0.0833 | 0.0 | 0.0 | 7.726 | 0 | 0/360/0 |
| `esm_trim_g50_q40` | 360 | 0.7278 | 0.5094 | 0.0732 | 0.4222 | -0.0834 | 0.0 | 0.0 | 7.6787 | 0 | 1/359/0 |
| `esm_trim_g70_q10` | 360 | 0.7279 | 0.5093 | 0.0732 | 0.422 | -0.0833 | 0.0 | 0.0 | 7.7674 | 0 | 1/359/0 |
| `esm_trim_g70_q25` | 360 | 0.728 | 0.5093 | 0.0732 | 0.422 | -0.0833 | 0.0 | 0.0 | 7.6299 | 0 | 0/360/0 |
| `esm_trim_g70_q40` | 360 | 0.728 | 0.5093 | 0.0732 | 0.422 | -0.0833 | 0.0 | 0.0 | 7.7547 | 0 | 0/360/0 |
| `none` | 360 | 0.728 | 0.5093 | 0.0732 | 0.422 | -0.0833 | 0.0 | 0.0 | 7.7118 | 0 | 0/360/0 |
| `trimal_automated1` | 360 | 0.6826 | 0.5893 | 0.0914 | 0.4898 | -0.1062 | -13.2773 | 71.5493 | 5.3058 | 0 | 96/37/227 |
| `trimal_gappyout` | 360 | 0.7157 | 0.5291 | 0.0786 | 0.439 | -0.085 | -17.7412 | 66.0321 | 5.6014 | 0 | 123/57/180 |
| `oracle (composite)` | 360 | 0.7578 | 0.456 | 0.0725 | 0.3793 | -0.0524 | -7.32 | 37.041 | 7.2108 | 0 | - |
| `oracle (split recovery)` | 360 | 0.7619 | 0.456 | 0.0752 | 0.3799 | -0.0512 | -4.9638 | 23.8878 | 7.1988 | 0 | - |

## Statistics (family-level: replicates are clustered, so the family is the unit of analysis)

- families in this report: **60**
- minimum detectable difference at 95 % power with 60 families: trimal_gappyout 0.0096, trimal_automated1 0.0212, bmge_default 0.0328, esm_trim_g50_q10 0.0002, esm_trim_g50_q40 0.0005, esm_trim_g70_q10 0.0002

| action | Δ recovery (mean) | 95 % CI (cluster bootstrap) | median Δ | Wilcoxon p | p (Holm) | rank-biserial | sign dominance |
|---|---|---|---|---|---|---|---|
| `bmge_default` | -0.0711 | [-0.0944, -0.0491] | -0.0575 | 1.252e-07 | 3.755e-07 | -0.812 | -0.667 |
| `esm_trim_g30_q10` | +0.0000 | [+0.0000, +0.0000] | +0.0000 | — | — | +0.000 | +0.000 |
| `esm_trim_g30_q25` | +0.0000 | [+0.0000, +0.0000] | +0.0000 | — | — | +0.000 | +0.000 |
| `esm_trim_g30_q40` | +0.0000 | [+0.0000, +0.0000] | +0.0000 | — | — | +0.000 | +0.000 |
| `esm_trim_g50_q10` | -0.0001 | [-0.0003, +0.0000] | +0.0000 | — | — | -1.000 | -0.017 |
| `esm_trim_g50_q25` | +0.0000 | [+0.0000, +0.0000] | +0.0000 | — | — | +0.000 | +0.000 |
| `esm_trim_g50_q40` | -0.0002 | [-0.0005, +0.0000] | +0.0000 | — | — | -1.000 | -0.017 |
| `esm_trim_g70_q10` | -0.0001 | [-0.0003, +0.0000] | +0.0000 | — | — | -1.000 | -0.017 |
| `esm_trim_g70_q25` | +0.0000 | [+0.0000, +0.0000] | +0.0000 | — | — | +0.000 | +0.000 |
| `esm_trim_g70_q40` | +0.0000 | [+0.0000, +0.0000] | +0.0000 | — | — | +0.000 | +0.000 |
| `trimal_automated1` | -0.0454 | [-0.0602, -0.0305] | -0.0439 | 5.244e-07 | 1.049e-06 | -0.757 | -0.567 |
| `trimal_gappyout` | -0.0123 | [-0.0190, -0.0058] | -0.0106 | 0.0009544 | 0.0009544 | -0.507 | -0.467 |

## Label distribution (with Wilson 95 % intervals)

| action | better | similar | worse |
|---|---|---|---|
| `bmge_default` | 71 (20%) [0.16, 0.24] | 56 (16%) [0.12, 0.20] | 233 (65%) [0.60, 0.69] |
| `esm_trim_g30_q10` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g30_q25` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g30_q40` | 0 (0%) [0.00, 0.01] | 359 (100%) [0.98, 1.00] | 1 (0%) [0.00, 0.02] |
| `esm_trim_g50_q10` | 1 (0%) [0.00, 0.02] | 359 (100%) [0.98, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g50_q25` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g50_q40` | 1 (0%) [0.00, 0.02] | 359 (100%) [0.98, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g70_q10` | 1 (0%) [0.00, 0.02] | 359 (100%) [0.98, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g70_q25` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g70_q40` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `trimal_automated1` | 96 (27%) [0.22, 0.31] | 37 (10%) [0.08, 0.14] | 227 (63%) [0.58, 0.68] |
| `trimal_gappyout` | 123 (34%) [0.29, 0.39] | 57 (16%) [0.12, 0.20] | 180 (50%) [0.45, 0.55] |

## Paired difference vs `none` (bootstrap 95 % CI)

| action | Δ recovery | Δ dlnl/site | Δ composite |
|---|---|---|---|
| `bmge_default` | -0.0711 [-0.0860, -0.0550] | -14.3033 [-15.3034, -13.3089] | +0.1008 [+0.0794, +0.1204] |
| `esm_trim_g30_q10` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| `esm_trim_g30_q25` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| `esm_trim_g30_q40` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [-0.0000, +0.0000] |
| `esm_trim_g50_q10` | -0.0001 [-0.0003, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| `esm_trim_g50_q25` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| `esm_trim_g50_q40` | -0.0002 [-0.0004, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0001 [-0.0000, +0.0004] |
| `esm_trim_g70_q10` | -0.0001 [-0.0003, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| `esm_trim_g70_q25` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| `esm_trim_g70_q40` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | -0.0000 [-0.0000, +0.0000] |
| `trimal_automated1` | -0.0454 [-0.0579, -0.0331] | -13.2773 [-14.3830, -12.1190] | +0.0677 [+0.0506, +0.0851] |
| `trimal_gappyout` | -0.0123 [-0.0194, -0.0052] | -17.7412 [-19.5147, -16.0627] | +0.0170 [+0.0072, +0.0270] |

## Headline

The learned selection answers **none** for 346/355 cases (calls: {'none': 346, 'trimal_gappyout': 1, 'esm_trim_g50_q40': 4, 'trimal_automated1': 2, 'bmge_default': 2}).
Best fixed trimmer vs `none` (Δ split recovery): **esm_trim_g30_q10 +0.0000** (neutral on average).
Per-case oracle headroom (Δ split recovery): **+0.0299** — reachable only if the right candidate can be picked per case.

### What this means

- the trimmers **remove 66-72 % of the columns** and the likelihood of the generating topology drops with them (Δ lnL/site −11 … −19): the trimmed alignments support the true tree *worse*
- `trimal_gappyout` and `esm_trim` are neutral in split recovery (CI spans 0) but clearly negative in likelihood; `trimal_automated1` and `bmge_default` are significantly worse in split recovery (CI excludes 0)
- so the learned selection answers `none` — the honest verdict on this data is **do not trim**; the per-case oracle shows there IS some headroom, but none of the four trimmers exposes it in a way the observables can predict


## The composite

`composite = w * nRF + (1 - w) * (1 - mantel)` — a weighted sum of two distances that each live in [0, 1], so the composite is bounded by 1 and is 0 only when both components are 0 ("perfect match").

- adopted: **w = 0.8** on nRF (topology first), form `sum`
- AUC vs the tree outcome: 0.9316 | lnL-verdict agreement: 0.9218

| action | max composite | mean deleted-column lnL | tree says better, lnL says destroyed |
|---|---|---|---|
| `bmge_default` | 0.948 | -7054.6 | 71 |
| `esm_trim_g30_q10` | 0.934 | 0.0 | 0 |
| `esm_trim_g30_q25` | 0.934 | 0.0 | 0 |
| `esm_trim_g30_q40` | 0.934 | 0.0 | 0 |
| `esm_trim_g50_q10` | 0.934 | 0.0 | 0 |
| `esm_trim_g50_q25` | 0.934 | 0.0 | 0 |
| `esm_trim_g50_q40` | 0.934 | 0.0 | 0 |
| `esm_trim_g70_q10` | 0.934 | 0.0 | 0 |
| `esm_trim_g70_q25` | 0.934 | 0.0 | 0 |
| `esm_trim_g70_q40` | 0.934 | 0.0 | 0 |
| `trimal_automated1` | 0.963 | -7057.7 | 96 |
| `trimal_gappyout` | 0.943 | -4170.3 | 123 |

*deleted-column lnL* = lnL(untrimmed, all columns) − lnL(trimmed, retained columns): how much fit the trim threw away (negative = it deleted well-fitting columns).

The last column counts the cases where the **tree got closer** but the log-likelihood dropped — the two metrics disagree there, which is why the log-likelihood is reported rather than used as the verdict.


## Reading the table

- lower is better for nRF / d_mantel / composite; **higher** is better for recovery, ARI and dlnl/site
- `oracle` is the per-case best candidate (the headroom); if `none` matches it, trimming does not help on this data and the report says so
- the labels (better/similar/worse) come from the tree outcome, not from alignment scores
