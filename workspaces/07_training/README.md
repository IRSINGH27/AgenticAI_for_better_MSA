# 07 — Training: the two offline learning pipelines

Both run **offline** and produce a tracked policy; the runtime only reads it.

## Agent A — the policy from reference alignments (BAliBASE)

```bash
python src/benchmark/sweep.py --dataset bali3        # every action x every case -> SP/TC
python src/benchmark/split.py --dataset bali3        # 233 train / 77 dev / 76 test (group-aware)
python src/benchmark/learn_policy.py --dataset bali3 # -> knowledge/bali_policy.json
```

- the **sweep** scores every action on every train+dev case (5 843 rows) → the
  action quality table
- the **split** is group-aware (a `BBS*` case never lands in a different split
  from its `BB*` base) and stratified by class
- the **learner** fits, on train only: the per-class action table, the two
  decision trees, and the thresholds (a coordinate search over
  `PARAM_GRID`, scored by the mean SP on **dev**)
- the signal and the cost weighting are chosen on **dev**; the **test** cases
  are scored once, at the end
- `benchmark/tune_composite.py` tunes the scorer's weight; `src/benchmark/opt_tune.py`
  tunes the ESM parameters (Optuna); `src/benchmark/report.py` writes the leaderboard

## Agent B — the trimmer from real trees (Open_Orthobench)

```bash
python src/agent_b/cli/run_workflow.py --all
# fetch -> assemble -> validate -> labels -> train -> labels-test -> evaluate -> report
```

- **assemble** (`build_training_trees.py`): the reference tree + the matching
  sequences per family, filtered to 10–200 tips and expected identity ≥ 0.10
  → 60 usable families of 70
- **labels** (`label_dataset.py`): per family and replicate, simulate the
  sequences along the tree (AliSim via IQ-TREE 2), let Agent A align them, trim
  them 13 ways, infer a tree per candidate (IQ-TREE 2) and score it against the
  generating tree → the labels *better / similar / worse* (the tree-level
  composite decides; the log-likelihood is reported only)
- **train** (`train.py`): the per-candidate regressors + the thresholds τ →
  `outcome_models.joblib` + `sim_trim_policy.json`
- **evaluate** (`evaluate_holdout.py`): the held-out test families, scored once
- `--no-agent-a` labels the *true simulated MSA* instead (the second arm)

## The measurement that decides what is learnable

`src/agent_b/evaluation/proxy_eval.py` asks whether anything predicts the trim outcome
**without a generating tree** (a new MSA has none) — the proxies are the
self-consistency with the untrimmed topology, the SH-aLRT support retention,
the 3-seed topology stability, the fixed-topology log-likelihood under the
untrimmed tree, and the composition drift.  **Verdict 2026-12-08: NO-GO**
(every rule ≤ 0 on dev against an oracle of +0.0354) → trimming is learnable
only with tree supervision.

`train.py --tau-objective tree_gain` calibrates the thresholds on
**out-of-fold** predictions against the realised tree gain; it fires on 14 % of
the rows and still loses → the conservative policy stays shipped.

## The proxies are the next round's work

A proxy criterion **validated against SP on BAliBASE** (tree branch length per
column, parsimony-informative sites retained, …) would let the threshold rule
be re-fitted for Pfam-like families, where the BAliBASE-fitted thresholds have
no evidence to stand on.
