# Agent B — Phase 5 report (ESM trimmer + validation on real data)

**Date:** 2026-12-01 · **Status:** implemented + validated · **Learned importance:** still provisional (Phase 6)

## 1. The trimmer (`src/agent_b/runtime/esm_trimmer.py`)

Scheme as specified in the brief:

1. **Sampling** — sequences are sampled from the distribution of per-sequence
   gap scores (empirical CDF, beta(2,2) draws, fixed seed = `config.SEED`).
2. **ESM-2 per sampled sequence** — per-residue probabilities (MLM head) and
   residue embeddings, via Agent A's chunked loader (1022-residue context limit
   respected). The GPU is shared with the LLM, so the run falls back to CPU
   (`MSA_ESM_DEVICE`).
3. **Column mapping** — residues are mapped to alignment columns; a column that
   is a gap in *every* row scores 0 (it holds no residue → safe to delete).
4. **Importance** — provisional combination
   `0.5 * (1 − ESM entropy / log 20) + 0.5 * (the alignment's own column
   agreement)`; Phase 6 learns the weights.
5. **Deletion rule** — delete a column when its gap fraction ≥ 0.5, its
   importance is below the 25th percentile, and it is not next to a
   high-importance column (sequence adjacency = the contact-space proxy
   available from a single sequence). A column every row agrees on is
   hard-protected.

Column deletion only — the output is a column subset (guaranteed and tested).

## 2. Validation on real data — BAliBASE core-block membership

`src/agent_b/evaluation/verify_tools.py` aligns the case with MAFFT (Agent A's
default tool), maps alignment columns → reference columns with the SP/TC
scorer's residue anchoring, and counts how many deleted columns were **core**
(lowercase in the BAliBASE reference) versus non-core.

| case | removed | core deleted | non-core deleted |
|---|---|---|---|
| BB11002 | 4 / 288 (1.4 %) | 4 | 0 |
| BB11003 | 1 / 613 (0.2 %) | 1 | 0 |
| BB11004 | 0 / 590 (0 %) | 0 | 0 |
| BB11005 | 8 / 740 (1.1 %) | 7 | 1 |
| BB11006 | 6 / 471 (1.3 %) | 6 | 0 |
| **total** | **0.8 % of columns** | **19** | **1** |

### Finding 1 — the ESM trimmer is far gentler than trimAl

- ESM trimmer: **0.8 %** of columns removed (median case 1.3 %)
- trimAl `-gappyout` on the same kind of input: **88 %** removed
- BMGE `-i/-t AA`: ~53 % removed

### Finding 2 — the first version deleted *more* core than non-core columns

The ESM-only importance (without the alignment's own conservation term) deleted
**54 core vs 13 non-core** columns. Adding the alignment's own column agreement
(W_ALIGN = 0.5) reduced that to **19 vs 1**. The lesson: ESM conservation alone
is not a protection signal — the alignment's own agreement must be part of it.

### Finding 3 — on BAliBASE, gap-rich columns *are* the core columns

This is a property of the data, not of the trimmer:

| case | gap-rich columns (gap ≥ 0.5) | of which core | mean gap | mean conservation |
|---|---|---|---|---|
| BB11005 | 378 / 740 | **303 (80 %)** | 0.76 | 0.62 |
| BB11006 | 261 / 471 | **219 (84 %)** | 0.71 | 0.69 |
| BB11002 | 225 / 288 | **221 (98 %)** | 0.82 | 0.88 |

Consequence: **any gap-based trimmer — trimAl, BMGE or ours — preferentially
deletes exactly the columns that define the family's core blocks.** That is the
mechanism behind Agent A's measured trim deltas on BAliBASE (SP −0.008…−0.036
per band): trimming removes the informative columns. It also predicts that
trimming will not help tree accuracy on this kind of data — which Phase 3
measures directly, and which the brief asks us to report as a negative result
if it holds.

**Implication for Agent B**: a trimmer that only knows "gap-rich ⇒ drop" cannot
beat `none` on BAliBASE-like data. To ever be useful it must learn, from tree
outcomes (Phase 6), *which* gap-rich columns are safe to drop — i.e. the
importance model has to be learned, not hand-designed. The provisional
combination above is only a placeholder for that.

## 3. Still open

- the importance weights are provisional (Phase 6 learns them from tree scores)
- the decision margin is not tuned yet (dev)
- `esm_trim` stays a no-op until the learned model exists (the gating test
  records this as a skip, so the module can never trim blind)
