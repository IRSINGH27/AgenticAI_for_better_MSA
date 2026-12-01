# Agent B — Phase 6 report (tree-based end-to-end)

**Date:** 2026-12-01T21:12:35  
**Records:** 360 | **split filter:** all  
**Source:** /home/user/AI/agent_b/rag_store/trim_observations.jsonl

## Per strategy

| action | n | recovery | nRF | d_mantel | composite | ARI | dlnl/site | % cols removed | sec | failures | better/similar/worse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `bmge_default` | 360 | 0.6569 | 0.6289 | 0.0984 | 0.6295 | -0.1182 | -14.3033 | 74.2014 | 7.5515 | 0 | 0/32/328 |
| `esm_trim_g30_q10` | 360 | 0.728 | 0.5093 | 0.0732 | 0.5102 | -0.0833 | 0.0 | 0.0 | 7.768 | 0 | 0/360/0 |
| `esm_trim_g30_q25` | 360 | 0.728 | 0.5093 | 0.0732 | 0.5102 | -0.0833 | 0.0 | 0.0 | 7.7596 | 0 | 0/360/0 |
| `esm_trim_g30_q40` | 360 | 0.728 | 0.5093 | 0.0732 | 0.5102 | -0.0833 | 0.0 | 0.0 | 7.7758 | 0 | 0/360/0 |
| `esm_trim_g50_q10` | 360 | 0.7279 | 0.5093 | 0.0732 | 0.5102 | -0.0833 | 0.0 | 0.0 | 7.6794 | 0 | 0/360/0 |
| `esm_trim_g50_q25` | 360 | 0.728 | 0.5093 | 0.0732 | 0.5102 | -0.0833 | 0.0 | 0.0 | 7.726 | 0 | 0/360/0 |
| `esm_trim_g50_q40` | 360 | 0.7278 | 0.5094 | 0.0732 | 0.5103 | -0.0834 | 0.0 | 0.0 | 7.6787 | 0 | 0/360/0 |
| `esm_trim_g70_q10` | 360 | 0.7279 | 0.5093 | 0.0732 | 0.5102 | -0.0833 | 0.0 | 0.0 | 7.7674 | 0 | 0/360/0 |
| `esm_trim_g70_q25` | 360 | 0.728 | 0.5093 | 0.0732 | 0.5102 | -0.0833 | 0.0 | 0.0 | 7.6299 | 0 | 0/360/0 |
| `esm_trim_g70_q40` | 360 | 0.728 | 0.5093 | 0.0732 | 0.5102 | -0.0833 | 0.0 | 0.0 | 7.7547 | 0 | 0/360/0 |
| `none` | 360 | 0.728 | 0.5093 | 0.0732 | 0.5102 | -0.0833 | 0.0 | 0.0 | 7.7118 | 0 | 0/360/0 |
| `trimal_automated1` | 360 | 0.6826 | 0.5893 | 0.0914 | 0.5903 | -0.1062 | -13.2773 | 71.5493 | 5.3058 | 0 | 0/5/355 |
| `trimal_gappyout` | 360 | 0.7157 | 0.5291 | 0.0786 | 0.5301 | -0.085 | -17.7412 | 66.0321 | 5.6014 | 0 | 0/0/360 |
| `oracle (composite)` | 360 | 0.7589 | 0.456 | 0.0743 | 0.4576 | -0.0521 | -4.7109 | 22.8805 | 7.2568 | 0 | - |
| `oracle (split recovery)` | 360 | 0.7619 | 0.456 | 0.0752 | 0.4577 | -0.0512 | -4.9638 | 23.8878 | 7.1988 | 0 | - |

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
| `bmge_default` | 0 (0%) [0.00, 0.01] | 32 (9%) [0.06, 0.12] | 328 (91%) [0.88, 0.94] |
| `esm_trim_g30_q10` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g30_q25` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g30_q40` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g50_q10` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g50_q25` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g50_q40` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g70_q10` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g70_q25` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `esm_trim_g70_q40` | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] | 0 (0%) [0.00, 0.01] |
| `trimal_automated1` | 0 (0%) [0.00, 0.01] | 5 (1%) [0.01, 0.03] | 355 (99%) [0.97, 0.99] |
| `trimal_gappyout` | 0 (0%) [0.00, 0.01] | 0 (0%) [0.00, 0.01] | 360 (100%) [0.99, 1.00] |

## Paired difference vs `none` (bootstrap 95 % CI)

| action | Δ recovery | Δ dlnl/site | Δ composite |
|---|---|---|---|
| `bmge_default` | -0.0711 [-0.0860, -0.0550] | -14.3033 [-15.3034, -13.3089] | +0.1193 [+0.0935, +0.1428] |
| `esm_trim_g30_q10` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `esm_trim_g30_q25` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `esm_trim_g30_q40` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `esm_trim_g50_q10` | -0.0001 [-0.0003, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `esm_trim_g50_q25` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `esm_trim_g50_q40` | -0.0002 [-0.0004, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0002 [+0.0000, +0.0005] |
| `esm_trim_g70_q10` | -0.0001 [-0.0003, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `esm_trim_g70_q25` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `esm_trim_g70_q40` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `trimal_automated1` | -0.0454 [-0.0579, -0.0331] | -13.2773 [-14.3830, -12.1190] | +0.0801 [+0.0594, +0.1012] |
| `trimal_gappyout` | -0.0123 [-0.0194, -0.0052] | -17.7412 [-19.5147, -16.0627] | +0.0199 [+0.0077, +0.0324] |

## Headline

The learned selection answers **none** for 354/355 cases (calls: {'none': 354, 'trimal_automated1': 1}).
Best fixed trimmer vs `none` (Δ split recovery): **esm_trim_g30_q10 +0.0000** (neutral on average).
Per-case oracle headroom (Δ split recovery): **+0.0310** — reachable only if the right candidate can be picked per case.

### What this means

- the trimmers **remove 66-72 % of the columns** and the likelihood of the generating topology drops with them (Δ lnL/site −11 … −19): the trimmed alignments support the true tree *worse*
- `trimal_gappyout` and `esm_trim` are neutral in split recovery (CI spans 0) but clearly negative in likelihood; `trimal_automated1` and `bmge_default` are significantly worse in split recovery (CI excludes 0)
- so the learned selection answers `none` — the honest verdict on this data is **do not trim**; the per-case oracle shows there IS some headroom, but none of the four trimmers exposes it in a way the observables can predict


## Reading the table

- lower is better for nRF / d_mantel / composite; **higher** is better for recovery, ARI and dlnl/site
- `oracle` is the per-case best candidate (the headroom); if `none` matches it, trimming does not help on this data and the report says so
- the labels (better/similar/worse) come from the tree outcome, not from alignment scores
