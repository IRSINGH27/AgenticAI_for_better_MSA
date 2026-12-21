# 04 — Models: the fitted artefacts

## Agent A's policy — `knowledge/bali_policy.json` (tracked, 19 KB)

Fitted by `src/benchmark/learn_policy.py` on the BAliBASE train+dev split
(233 train / 77 dev; the 76 test cases were never seen).  Blocks:

| block | content |
|---|---|
| `thresholds` | the conservative layer: `default_tool mafft:--auto`, `id_cut 0.45` → `low_id_tool muscle:align`, `gap_cut 0.40` → `high_gap_tool muscle:align`, `hill_tool esm2:local` (inactive: `hill_cut` is null), `trim_strategy -gappyout` |
| `class_action_table` | per BAliBASE class (ref11…ref50): the best action, its mean SP, the **margin over the runner-up**, and the case count |
| `sequence_type_tree` | a decision tree: the 18 observable features → the BAliBASE class (train accuracy **0.781**) |
| `action_tree` | a decision tree: the same features → the best action directly (train accuracy **0.528** — barely better than chance) |
| `actions` | the measured action vocabulary (11 actions) |
| `expected` | the fit quality: the dev SP, the best fixed action, the fixed-action SP |
| `constraints` | the feature names |

**The two trees are exported as raw JSON** (no sklearn at runtime) and are walked
by a pure-Python reader (`src/agent_a/runtime/learned_policy.py::walk_tree`).

## Agent B's policy — `knowledge/sim_trim_policy.json` (tracked, 2 KB)

Fitted by `src/agent_b/training/train.py` from the tree outcomes.

| block | content |
|---|---|
| `model` | the path to `outcome_models.joblib`, the 13 feature names, `use_rag`, the 6 candidates that have a model |
| `threshold_rule` | the signal (`d_recovery`), the 12 candidates and their **τ** (the learned thresholds), the objective used to learn them |
| `composite` | the scorer's weight and form (`0.8` on nRF, `sum`), its AUC against the tree outcome (0.9316) and the lnL-verdict agreement (92.2 %) |
| `cross_validation` | the nested-CV estimate (5 folds over the train families): the trim rate and Δ recovery with the cluster-bootstrap CI |
| `trained` | the counts: 360 records, 4 680 rows, 39 train / 14 dev families |

## The outcome models — `agent_b/rag_store/outcome_models.joblib`

One GradientBoostingRegressor per candidate (60 estimators, depth 3) mapping the
13 observable features → the predicted tree delta.  Six candidates have a model;
the other six (the ESM grid, whose effect is ±0.0000) are empty and predict
0.0 → they can never be selected.

**Pickled with scikit-learn 1.9.1** — load it with the `seqTools` environment
(or the warning is harmless but noisy).

## How the artefacts are loaded

| artefact | loader | override |
|---|---|---|
| `bali_policy.json` | `src/agent_a/runtime/learned_policy.py::load_policy` (mtime-cached) | `$MSA_BALI_POLICY` |
| `sim_trim_policy.json` | `src/agent_b/runtime/decide.py::load_policy` | `$AGENTB_POLICY` |
| `outcome_models.joblib` | `src/agent_b/runtime/decide.py::_load_models` | the path in the policy's `model.path` |
| the trim observations | `src/agent_b/runtime/rag.py::load_observations` (mtime-cached) | `$AGENTB_RAG_DIR` |

## The rule that selects

```
the learned rule = for each candidate c:
      predicted Δ(tree gain)   (the regressor)
      margin_c = predicted − τ_c          (τ_c learned per candidate)
      pick the candidate with the widest POSITIVE margin, otherwise `none`
```
τ is **not a probability**: it is a threshold in Δ split-recovery units
(0.1497 for `trimal_gappyout`, 0.1295 for `bmge_default`, 0.1187 for
`trimal_automated1`).  Because the shipped τ objective rewards *skipping* as
highly as trimming, τ drifted into the unreachable tail of the prediction
distribution (predictions ±0.06) → the trimmers could fire on 1–2 rows in 234.
A recalibrated objective (`train.py --tau-objective tree_gain`, out-of-fold
calibration) fires on 14 % of the rows and still loses (−0.0073) → the
conservative policy stays shipped.
