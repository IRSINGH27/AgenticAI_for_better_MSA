# Agent B — Phase 3 report: the tree-comparison metric layer

**Date:** 2026-12-01 · **Status:** implemented + tested · **Data:** none yet (trees pending)

## 1. Why not the Mantel test?

The brief asked for a normalized-RF × Mantel composite. The research changes
one detail:

- **Guillot & Rousset 2013** (*Dismantling the Mantel tests*, Methods in Ecology
  and Evolution): the simple and partial Mantel tests do **not** achieve their
  target type-I error rate when both matrices are autocorrelated — and
  phylogenetic distance matrices are autocorrelated by construction. Their
  verdict: *"the Mantel tests are not validated statistical methods and any
  result based on them is dubious."*
- **Lapointe & Legendre 1995** (dendrogram comparison, *J. Classification*): the
  Mantel procedure is **too conservative** for trees (it under-rejects); the
  binary-tree comparison methods do better.

The **statistic** itself (the correlation between two distance matrices) is a
perfectly good *similarity measure* — only the permutation p-value is invalid.
So Agent B uses the Mantel **statistic as a score component** and never
computes a Mantel p-value. Significance comes from

1. the **empirical noise floor** — the same alignment re-run with ≥3 seeds, and
2. **paired bootstrap CIs / Wilcoxon** across datasets (the brief's requirement).

## 2. The metric set

| component | definition | direction |
|---|---|---|
| `nRF` | RF distance / (n−3) (unrooted binary trees) | 0 = same topology |
| `d_mantel` | 1 − r, r = Pearson r between the two trees' **patristic** distance matrices (inferred branch lengths kept) | 0 = same distances |
| `composite` | **sqrt(nRF × d_mantel)** — geometric mean (as requested) | 0 = perfect (best) |
| `composite_strict` | max(nRF, d_mantel) | 0 only if **both** are 0 |
| `ARI` | chance-corrected overlap of the bipartition sets | 1 = identical |
| `split_recovery` | fraction of the reference's splits recovered | 1 = identical |
| `dlnl_site` | lnL(generating topology \| trimmed) − lnL(… \| none), per site, from `iqtree2 -s aln -m LG+G -te ref_tree` | **positive = signal preserved** → **primary signal** |

### Two properties worth stating

- **The geometric mean cannot express "perfect".** `geoMean(0, x) = 0` for any
  x, so a tree with the *right topology but wrong branch lengths* would also
  score 0. `composite_strict` (the max) is therefore used for the
  better/similar/worse band, while the geometric mean stays the headline number
  in the report. Both are reported.
- **The primary signal is the likelihood, not the tree distance.** The two
  trees come from *different* alignments (trimmed vs not), so tree-comparison
  metrics conflate "fewer sites" with "worse tree". Scoring the *same*
  (generating) topology under each alignment isolates the signal that was lost.
  That is why ΔlnL/site is primary and the composite is the corroborating
  measurement.

## 3. Labelling (the brief's "worse or similar" criterion)

Relative to the `none` baseline, with the band = the seed-to-seed noise floor of
the baseline composite:

| label | condition |
|---|---|
| **better** | ΔlnL/site > +ε **and** Δcomposite < −band (both signals must agree) |
| **worse** | ΔlnL/site < −ε **or** Δcomposite > +band |
| **similar** | everything else |

ε (the ΔlnL tolerance) is tuned on dev, default **0.002 per site**.

## 4. What the tests check

`src/agent_b/tests/test_metrics.py`

- identical trees → nRF 0, d_mantel 0, composite 0, composite_strict 0, ARI 1,
  recovery 1
- a different topology → higher composite, higher nRF, lower recovery
- same topology but different branch lengths → nRF stays 0 **but** d_mantel and
  composite_strict rise (the geometric mean collapses to 0 — the documented
  caveat)
- composite == sqrt(nRF × (1 − r)); composite(0, 1) == 0
- the labelling is baseline-relative and needs both signals
- **no Mantel p-value** anywhere in the code (checked on the AST, so the
  explanation in the docstrings does not trip the guard)

## 5. Bugs found while implementing (all fixed)

- trivial (pendant) splits were counted in the RF set → 15 splits for 10 taxa
  instead of 7; both sides of a split must have ≥2 taxa
- `iqtree2 -te` needs the tree file as its **argument** (`-te <tree>`), not as a
  bare flag
- in `-te` mode IQ-TREE logs *"Current log-likelihood"*, while the search mode
  logs *"Optimal log-likelihood"* → the parser accepts both and takes the last
- the Mantel p-value guard initially matched its own explanatory docstring → it
  now inspects the AST (code only)
- the first labelling compared **absolute** lnL instead of a difference against
  the `none` baseline, and compared the composite against 0 instead of against
  the baseline's composite

## 6. Live check (synthetic tree, no user trees needed)

AliSim (LG, seed 42) on a 10-taxon tree → 483 columns:

| action | composite_strict | nRF | d_mantel | recovery | ΔlnL/site | columns | label |
|---|---|---|---|---|---|---|---|
| `none` | 0.286 | 0.286 | 0.128 | 1.000 | baseline | 483 → 483 | similar |
| `trimal_gappyout` | 0.286 | 0.286 | 0.133 | 1.000 | −34.94 | 483 → 60 | worse |
| `bmge_default` | 0.286 | 0.286 | 0.180 | 1.000 | −2.65 | 483 → 229 | worse |

On this synthetic case both trimmers keep the topology (recovery 1.0) but the
**likelihood of the generating topology drops** — trimAl's 88 % column cut
costs ~35 lnL per site. That is exactly the signal the primary metric is there
to catch, and it points the same way as the BAliBASE finding (trimming removes
the informative columns).

## 7. Still needed

- the real trees → Phase 1 validation → the pilot labels (Phase 3/4) → the
  trained per-candidate models and the dev-tuned threshold (Phase 6)
- the report table (Phase 6): rows = `none`, each fixed candidate, the learned
  selection, the per-candidate oracle; columns = n, composite, nRF, d_mantel,
  ARI, recovery, ΔlnL/site, % columns removed, sec, failures + the
  better/similar/worse distribution per candidate + paired bootstrap CIs
