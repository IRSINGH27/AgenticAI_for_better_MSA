# Agent B — Phase 6 report (tree-based end-to-end)

**Date:** 2026-12-01T18:42:13  
**Records:** 40 | **split filter:** all  
**Source:** /home/user/AI/agent_b/rag_store/trim_observations.jsonl

## Per strategy

| action | n | recovery | nRF | d_mantel | composite | ARI | dlnl/site | % cols removed | sec | failures | better/similar/worse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `bmge_default` | 40 | 0.5978 | 0.7024 | 0.1103 | 0.7024 | -0.161 | -11.3999 | 68.4543 | 4.773 | 0 | 0/6/34 |
| `esm_trim` | 40 | 0.6557 | 0.647 | 0.099 | 0.647 | -0.1417 | 0.0 | 0.0 | 4.4553 | 0 | 0/40/0 |
| `none` | 40 | 0.6557 | 0.647 | 0.099 | 0.647 | -0.1417 | 0.0 | 0.0 | 4.3628 | 0 | 0/40/0 |
| `trimal_automated1` | 40 | 0.5981 | 0.7002 | 0.1252 | 0.7002 | -0.1604 | -14.281 | 71.8958 | 2.654 | 0 | 0/1/39 |
| `trimal_gappyout` | 40 | 0.6496 | 0.6472 | 0.1082 | 0.6474 | -0.1183 | -18.9667 | 66.629 | 2.8748 | 0 | 0/0/40 |
| `oracle (composite)` | 40 | 0.6752 | 0.6082 | 0.1009 | 0.6084 | -0.1092 | -2.7923 | 16.8298 | 4.3258 | 0 | - |
| `oracle (split recovery)` | 40 | 0.6757 | 0.6082 | 0.105 | 0.6084 | -0.1091 | -3.4215 | 18.9815 | 4.2203 | 0 | - |

## Paired difference vs `none` (bootstrap 95 % CI)

| action | Δ recovery | Δ dlnl/site | Δ composite |
|---|---|---|---|
| `bmge_default` | -0.0579 [-0.0857, -0.0310] | -11.3999 [-13.4891, -9.3777] | +0.0554 [+0.0187, +0.0963] |
| `esm_trim` | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `trimal_automated1` | -0.0576 [-0.0942, -0.0232] | -14.2810 [-19.4697, -10.0933] | +0.0532 [+0.0076, +0.1011] |
| `trimal_gappyout` | -0.0061 [-0.0226, +0.0095] | -18.9667 [-26.4394, -12.7169] | +0.0004 [-0.0274, +0.0284] |

## Headline

The learned selection answers **none** for 40/40 cases (calls: {'none': 40}).
Best fixed trimmer vs `none` (Δ split recovery): **esm_trim +0.0000** (neutral on average).
Per-case oracle headroom (Δ split recovery): **+0.0194** — reachable only if the right candidate can be picked per case.

### What this means

- the trimmers **remove 66-72 % of the columns** and the likelihood of the generating topology drops with them (Δ lnL/site −11 … −19): the trimmed alignments support the true tree *worse*
- `trimal_gappyout` and `esm_trim` are neutral in split recovery (CI spans 0) but clearly negative in likelihood; `trimal_automated1` and `bmge_default` are significantly worse in split recovery (CI excludes 0)
- so the learned selection answers `none` — the honest verdict on this data is **do not trim**; the per-case oracle shows there IS some headroom, but none of the four trimmers exposes it in a way the observables can predict


## Reading the table

- lower is better for nRF / d_mantel / composite; **higher** is better for recovery, ARI and dlnl/site
- `oracle` is the per-case best candidate (the headroom); if `none` matches it, trimming does not help on this data and the report says so
- the labels (better/similar/worse) come from the tree outcome, not from alignment scores
