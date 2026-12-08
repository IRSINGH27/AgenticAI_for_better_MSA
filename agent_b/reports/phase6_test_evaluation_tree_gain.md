# Agent B — held-out evaluation (test families, scored once)

**Date:** 2026-12-08T14:41:39  
**Test families:** 7 (RefOG003, RefOG008, RefOG014, RefOG036, RefOG039, RefOG041, RefOG055)  
**Signal:** d_composite | **thresholds learned on:** train families (signal selected on dev)

## The learned selection vs `none`

- rows evaluated: 504 | **trimmed 72 (14%)**
- families where a trim was chosen: 3/7
- Δ split recovery: **-0.0073** (95 % CI [-0.0217, +0.0312], cluster bootstrap over families)
- Wilcoxon signed-rank p = 0.2891 | rank-biserial -0.359 | sign dominance -0.083
- minimum detectable difference at 95 % power with 7 families: 0.049372

## What the selection chose

| action | times chosen |
|---|---|
| `none` | 432 |
| `bmge_default` | 48 |
| `trimal_automated1` | 24 |

## Every candidate vs `none` on the same test families

| action | Δ recovery | 95 % CI | Wilcoxon p |
|---|---|---|---|
| `bmge_default` | -0.0957 | [-0.1622, -0.0436] | 0.01562 |
| `esm_trim_g30_q10` | +0.0000 | [+0.0000, +0.0000] | — |
| `esm_trim_g30_q25` | +0.0000 | [+0.0000, +0.0000] | — |
| `esm_trim_g30_q40` | +0.0000 | [+0.0000, +0.0000] | — |
| `esm_trim_g50_q10` | +0.0000 | [+0.0000, +0.0000] | — |
| `esm_trim_g50_q25` | +0.0000 | [+0.0000, +0.0000] | — |
| `esm_trim_g50_q40` | +0.0000 | [+0.0000, +0.0000] | — |
| `esm_trim_g70_q10` | +0.0000 | [+0.0000, +0.0000] | — |
| `esm_trim_g70_q25` | +0.0000 | [+0.0000, +0.0000] | — |
| `esm_trim_g70_q40` | +0.0000 | [+0.0000, +0.0000] | — |
| `trimal_automated1` | -0.0479 | [-0.0673, -0.0283] | 0.01562 |
| `trimal_gappyout` | -0.0108 | [-0.0250, +0.0001] | 0.1562 |

---

The test families were not used for fitting: models and thresholds come from the train families, the signal was chosen on dev, and these labels were produced after the model was frozen.
