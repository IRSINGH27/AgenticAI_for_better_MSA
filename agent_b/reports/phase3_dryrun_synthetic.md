# Agent B — Phase 3 dry run on a synthetic tree (pipeline validation)

**Date:** 2026-12-01 · **Status:** machinery validated; the real pilot waits for
the tree folder.

## What was exercised (no real trees needed)

A synthetic 10-taxon tree was scaled, simulated with AliSim and pushed through
the whole evaluator chain:

```
AliSim (LG, seed 42, length 300, indel 0.1)
  -> alignment: 10 seqs x 483 cols, gap fraction 0.42, mean identity 0.71
  -> IQ-TREE 2.4.0:  -m LG+G -fast -alrt 1000 -T 4 -seed 1
  -> scoring: split recovery + normalized RF against the generating tree
```

| action | split recovery | nRF | columns | removed |
|---|---|---|---|---|
| `none` | 1.000 | 0.286 | 483 → 483 | 0 % |
| `trimal_gappyout` | 1.000 | 0.286 | 483 → 60 | **88 %** |
| `bmge_default` | 1.000 | 0.286 | 483 → 229 | 53 % |

## What this proves

- the simulator → inference → scoring chain runs end to end
- IQ-TREE's fast search + SH-aLRT produces a usable tree from a simulated set
- the trimmers are wired correctly (both produce column subsets; BMGE needs
  `-of` to keep the headers)
- the evaluator's numbers behave sensibly: self-comparison gives recovery 1.0
  and nRF 0.0, a different topology gives recovery 0.8 / nRF 1.0

## What it also shows (and it matters)

`trimal_gappyout` removed **88 % of the columns** and still recovered the
reference splits — on an easy synthetic case. On real BAliBASE-like data the
same trimmer removes the *core* columns (see `phase5_esm_trimmer.md`). The
hypothesis that trimming helps tree accuracy must therefore be tested
properly on the real trees (Phase 3 pilot), not assumed from the synthetic case.

## Still needed for the real pilot

- the tree folder (families with ≥ 10 independent families, per the brief)
- scaling of branch lengths so the simulated sets match BAliBASE / SABRE on
  identity and gap fraction (helpers exist: `simulate.scale_tree`,
  `simulate.subsample_tips`, `simulate.expected_substitutions`)
- ~50 datasets per regime, 3+ seeds per dataset for the noise floor
