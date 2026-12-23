# Agent B — trimming decision (separate agent, separate env, separate RAG)

> **The single report for the whole pipeline (both agents, every statistic) is
> [PIPELINE_REPORT.md](../PIPELINE_REPORT.md).**

Agent A (`src/agent_a/`, `knowledge/bali_policy.json`) is **frozen**: it is an
aligner-chooser that selects the best tool + parameters and produces one
alignment (probe → select → run → accept). Agent B decides **whether and how to
trim** that alignment — and it never touches BAliBASE.

> **Why no BAliBASE?** Agent B is trained and judged on **trees**: sequences are
> simulated on real trees, and every trimming decision is scored by what happens
> to the *inferred tree*. The BAliBASE-derived knowledge stays on Agent A's side
> (Agent A runs as shipped, with its learned policy); Agent B reads none of it.

---

## 1. What it does

| | |
|---|---|
| **Input** | Agent A's untrimmed alignment + observable features only (gap profile, conservation, run structure) |
| **Output** | one of `none`, `trimal_gappyout`, `trimal_automated1`, `bmge_default`, `esm_trim` — the result is always a **column subset** of the input |
| **Never** | sees the true tree, the true alignment, SP/TC, or Agent A's RAG/KB files |
| **Default** | `none`; a trimmer fires only when its P(better) beats the dev-tuned threshold |

The decision is a **selection**: every candidate strategy is scored by its own
model (predicting *better / similar / worse*), and the best candidate wins.
`none` is always a candidate, so "do not trim" is a first-class choice.

## 2. Layout

```
src/
  shared/
    agent_a_shared.py   the ONLY bridge to Agent A (utilities only)
    protein_embeddings.py  the ESM-2 encoder (both agents use it)
    workspace.py        the workspace loader (the prompt reads a workspace)
  agent_b/
    core/
      config.py         paths, seeds, action set
      env.py            tool resolution (everything runs in the seqTools env)
      features.py       observable-only alignment features
      tree_eval.py      the metric layer (nRF, Mantel statistic, composite, lnL)
      trimmers.py       trimAl / BMGE wrappers (column subset guaranteed)
      trees.py          reading/validating trainingTrees/
      simulate.py       AliSim + tree scaling/subsampling
      stats.py          bootstrap / Wilcoxon helpers
      splits.py         the deterministic family-level split
    runtime/
      decide.py         the selection (no tree argument, no tree_eval import)
      rag.py            Agent B's own store (JSONL), leave-one-family-out queries
      llm_client.py     Agent B's own ollama client (qwen3.5:4b, keep_alive=0)
      memory.py         unload a finished agent's model (GPU/RAM hygiene)
      esm_trimmer.py    ESM-2 column importance -> column deletion
    training/
      build_training_trees.py  assembling the tree folder
      label_dataset.py  Phase 3/4 label generation (trees -> candidates -> labels)
      train.py          per-candidate outcome models + threshold tuning
      thresholds.py     the threshold rule (its two objectives)
      relabel.py        re-label with the tuned composite
      tune_composite.py the composite weight sweep
    evaluation/
      phase1_validate.py Phase 1 report (family count, tips, branch lengths)
      evaluate_holdout.py  the held-out scoring
      report.py         the full statistics report
      proxy_features.py  the tree-free proxies
      proxy_eval.py     their evaluation (the NO-GO verdict)
      verify_tools.py   tool verification -> results/tool_versions.txt
    cli/
      run_workflow.py   the stage runner (fetch -> ... -> report)
    tests/              column subset, import boundary, do-nothing, split
                        leakage, metrics, decision, thresholds
agent_b/
  reports/            phase0_plan, phase2_report, phase3_dryrun_synthetic,
                      phase5_esm_trimmer, phase1_trees, phase6_report
  results/            tool_versions.txt
  policies/           tracked snapshot of knowledge/sim_trim_policy.json
trainingTrees/         the real trees (one folder per family)
```

## 3. Environment — one env for everything

All tools live in the **`seqTools`** conda env (Agent A's aligners *and* Agent B's
tools): `envs/seqTools.yml` is the single machine truth and also carries the
Agent-B runtime notes (model names, IQ-TREE flags, memory policy).

```bash
conda env create -n seqTools -f envs/seqTools.yml
conda run -n seqTools python -m pip install torch==2.15.0 \
    --index-url https://download.pytorch.org/whl/cu132
conda run -n seqTools python -m pip install transformers==5.7.0 requests

conda run -n seqTools python src/agent_b/evaluation/verify_tools.py   # versions + tiny tests
conda run -n seqTools python -m pytest agent_b/tests -q         # the gating tests
```

## 4. The metric set

| component | definition | direction |
|---|---|---|
| `nRF` | Robinson–Foulds distance / (n−3) | 0 = same topology |
| `d_mantel` | 1 − r, r = Pearson correlation of the two trees' **patristic** distance matrices (inferred branch lengths kept) | 0 = same distances |
| `composite` | **w·nRF + (1−w)·d_mantel/2**, w = **0.8** on nRF (topology first) | **0 = perfect (best)**, bounded ≤ 1 |
| `composite_strict` | max(nRF, d_mantel) | 0 only if **both** are 0 |
| `ARI` | chance-corrected bipartition overlap | 1 = identical |
| `split_recovery` | fraction of the reference's splits recovered | 1 = identical |
| `dlnl_site` | lnL(generating topology \| alignment) − lnL(… \| none), per site (`iqtree2 -te`) | **reported** (signal destroyed / preserved) — not the verdict |
| `deleted-column lnL` | lnL(untrimmed, all columns) − lnL(trimmed, retained columns) | how much fit the trim threw away (negative = it deleted well-fitting columns) |

**Labelling** (relative to the `none` baseline; both signals must agree for
*better*; the band is the seed-to-seed noise floor):

- **better** — Δcomposite < −band (the trimmed tree moved closer to the reference)
- **worse** — either signal says the trim hurt
- **similar** — everything else (ε tuned on dev, default 0.002)

**No Mantel p-value is ever computed**: the Mantel permutation test is invalid
for tree comparison (Guillot & Rousset 2013; too conservative for dendrograms —
Lapointe & Legendre 1995). Significance comes from the empirical noise floor
plus paired bootstrap CIs across datasets.

## 5. The tree folder

`trainingTrees/<family>/original_tree/<family>.nwk` (Newick). The loader also
writes `generated_tree/`, `generated_msa/`, `generated_seqs/` per family. Data is
local-only for now; Phase 1 records a SHA256 per tree so runs stay traceable.

## 6. Pipeline status: proven end-to-end (on a synthetic tree)

The whole chain was dry-run on a synthetic 10-taxon tree before any real tree
arrived:

```
AliSim (LG, seed 42) → generated_seqs/ → Agent A aligns (pipeline_case.py
--policy learned) → generated_msa/agentA_*.afa → every candidate trimmed
→ IQ-TREE per candidate → scored against the generating tree → labels →
agent_b/rag_store/trim_observations.jsonl → per-candidate models → threshold
→ decision → Phase 6 report
```

Labels produced by that run (1 family × 1 replicate):

| candidate | label | why |
|---|---|---|
| `none` | similar | baseline |
| `trimal_gappyout` | **worse** | removes ~88 % of the columns; the likelihood of the generating topology drops sharply (ΔlnL/site ≈ −35) |
| `trimal_automated1` | **worse** | same story, slightly gentler |
| `bmge_default` | similar | keeps the topology (recovery 1.0) and the signal (ΔlnL/site ≈ −2.7) |
| `esm_trim` | similar | conservative (column deletion only) |

That is the behaviour the metric set is meant to catch: **the aggressive trimmers
remove the informative columns**, and the fixed-topology likelihood sees it even
when the inferred topology is unchanged.

Bugs this dry run caught (all fixed): DendroPy 5 dropped
`preorder_node_edges()` / `Tree.newick`; the label generator trimmed the
simulated MSA instead of **Agent A's** alignment; the split was a flat flag
instead of family-level; a duplicate `--length` CLI flag.

The dry-run records are **not** kept — the RAG store is regenerated from the
real trees.

## 7. The full workflow

```bash
python src/agent_b/cli/run_workflow.py --all
# or stage by stage
python src/agent_b/cli/run_workflow.py --stages labels,train,report
```

| stage | what it does |
|---|---|
| `fetch` | downloads Open_Orthobench into `agent_b/data/` (git-ignored) |
| `assemble` | builds `trainingTrees/<family>/` (reference tree + sequences) |
| `validate` | Phase 1: families, tips, branch lengths, SHA256 → report |
| `labels` | tree-based labels for the **train + dev** families (N replicates, parallel) |
| `train` | learns the **threshold rule from the tree outcomes** (train), selects the signal on dev |
| `labels-test` | labels for the **test** families only — generated *after* the model is frozen |
| `evaluate` | scores the learned selection once on the test families |
| `report` | the full statistical report |

Each stage writes a marker in `agent_b/results/workflow/`, so an interrupted run
continues where it stopped; `--force` re-runs them.

### The decision rule (thresholds learned from the tree)

For every (family, replicate, candidate) the **tree** is the ground truth:

```
d_recovery  = split_recovery(trimmed) - split_recovery(none)     higher is better
d_composite = composite(trimmed)    - composite(none)             lower is better
d_lnl       = lnL_per_site(trimmed) - lnL_per_site(none)         REPORTED only
```

A regressor per candidate predicts that delta from the observable features, and a
**threshold τ per candidate is learned on the train families**. Two objectives are
available (`train.py --tau-objective`):

| objective | what it scores | why |
|---|---|---|
| `decision` (original) | `+1` correct trim, `+1` correct **skip**, `−2` wrong trim; tie-break by the realised tree gain | scores a correct skip as highly as a correct trim, so τ drifts into the *unreachable* tail of the prediction distribution (measured: τ 0.12–0.15 against predictions of ±0.06 → the trimmers could fire on 1–2 rows in 234) |
| `tree_gain` | `J(τ) = mean realised Δrecovery of the rows it would trim − λ · P(the trim made the tree worse)`, λ selected on **dev** | asks the question we actually care about — *does trimming this alignment make the tree better?* — and keeps τ inside the prediction distribution |

The driving signal (composite / recovery) is selected on **dev**; the **test**
families are scored once. A threshold supported by fewer than
`--tau-min-fired` rows is not considered a rule.

**The tree-level composite decides the labels**; the log-likelihood is reported
but no longer moves the verdict — the two metrics genuinely disagree in 71–123
cases per candidate, and the tree is the ground truth for this agent.

**The composite weight is hyper-tuned** (`src/agent_b/training/tune_composite.py`):
w ∈ [0.5, 1.0] × {weighted sum, weighted geometric}, scored by the AUC against
the tree outcome, constrained to w ≥ 0.5 and composite ≤ 1. The adopted
**w = 0.8, weighted sum** reaches AUC **0.9316** (the old unweighted geometric
mean scored 0.7468; pure nRF would be 0.9480 but drops the lnL-verdict
agreement to 86.6 %, which is why 20 % stays on the distance statistic). The lnL
agreement is flat (91.7–92.2 % for every w) — a **sanity check**, not a
selector, because the Mantel permutation test is invalid for trees.
`--store` adds a second RAG store to the sweep, so the scorer can be tuned on
two arms at once.

At runtime the policy picks the candidate whose *predicted* tree delta clears its
learned threshold by the widest margin — otherwise the answer is `none`.

### The two arms (and why the answer is usually `none`)

`label_dataset.py --no-agent-a` labels the **true simulated MSA** instead of
Agent A's alignment of it; the two stores are kept apart with
`AGENTB_RAG_DIR` (`agent_b/rag_store` vs `agent_b/rag_store_sim`) and
`relabel.py --input agent_a|sim` picks the matching alignment. Comparing the
arms separates "trimming hurts" from "Agent A's alignment is what hurts".

**A new MSA has no generating tree, so nothing about it can be labelled at
runtime.** That is why the rule abstains: the honest runtime answer is `none`.
`src/agent_b/evaluation/proxy_eval.py` asks whether any **tree-free** signal (self
consistency with the untrimmed topology, SH-aLRT support retention, seed
stability, the fixed-topology log-likelihood under the untrimmed tree) predicts
the tree-based outcome well enough to act on — see
`agent_b/reports/proxy_validation.md`.

### Statistics

The unit of analysis is the **family** (replicates are clustered):

- cluster bootstrap CIs (resample families, average their replicates)
- Wilcoxon signed-rank per candidate with **Holm** correction
- effect sizes: median paired difference, rank-biserial correlation, Cliff's delta
- **minimum detectable difference** at 95 % power for the family count at hand
- Wilson intervals for the better/similar/worse label distribution
- oracle ceiling (per-case best candidate) with a CI
- nested CV over the train families (models *and* thresholds re-fitted per fold) so
  the headline estimate is not optimistic

## 8. Final results (57 Open_Orthobench families, 360 records, 13 candidates)

**Setup**: 60 usable families (10–200 tips, expected identity ≥ 0.10), split
train 39 / dev 14 / test 7 (deterministic, family-level), 6 replicates per
family (360 records × 13 candidates), thresholds learned from the **tree
outcomes** (better/similar/worse vs the untrimmed baseline).

**The learned rule** trims on **2 % of rows** (nested CV) and **5 % on the
held-out test** — i.e. it is conservative, because trimming's *average* effect is
negative even though it helps in a minority of cases.

**Three more experiments (2026-12-08) close the question** — full detail in
`agent_b/reports/proxy_validation.md` and [BENCHMARK_STATS.md §9b](../BENCHMARK_STATS.md):

| experiment | result |
|---|---|
| **tree-free proxy validation** — can anything predict the trim outcome without a generating tree? | **NO**: every rule ≤ 0 on dev (best −0.0013), the per-case oracle is **+0.0354** [+0.0212, +0.0543]; the proxy-augmented model raises the AUC 0.604 → 0.688 but not enough. A new MSA has no generating tree, so nothing about it can be labelled → `none` **by design** |
| **two arms** — Agent A's alignment vs the true simulated MSA (53 families × 2 replicates) | trimming the *more faithful* alignment is **worse** (bmge −0.1245 vs −0.0662, worse on 35/53 families) and halves the oracle headroom (+0.0144 vs +0.0288) → the trimmers are the problem, not Agent A's alignment |
| **reachable threshold** — `train.py --tau-objective tree_gain` (out-of-fold calibrated) | the shipped τ objective is symmetric and pushes τ out of reach (τ 0.12–0.15 vs predictions ±0.06); the recalibrated rule trims 14 % of the test rows and still loses (−0.0073) → the conservative policy **stays shipped** (`agent_b/policies/sim_trim_policy_2026-12-07_conservative.json`) |

| candidate | Δ split recovery (family-level) | 95 % CI (cluster bootstrap) | Wilcoxon p | p (Holm) | labels (better/similar/worse) | deleted-column lnL |
|---|---|---|---|---|---|---|
| `bmge_default` | −0.0711 | [−0.0944, −0.0491] | 1.3e-07 | 3.8e-07 | 71 / 56 / 233 | −7055 |
| `trimal_automated1` | −0.0454 | [−0.0602, −0.0305] | 5.2e-07 | 1.0e-06 | 96 / 37 / 227 | −7058 |
| `trimal_gappyout` | −0.0123 | [−0.0190, −0.0058] | 9.5e-04 | 9.5e-04 | 123 / 57 / 180 | −4170 |
| `esm_trim_g{30,50,70}_q{10,25,40}` | ±0.0000 | [0, 0] | — | — | ~1 / ~359 / ~1 | ~0 |

**Reading the two verdicts side by side:** trimming moved the tree *closer* to the
reference in 71–123 cases per candidate, yet in **exactly those cases** the
log-likelihood dropped (−2079 nats of fit deleted in RefOG001 alone) — the trims
deleted the columns that the model fits best. The tree-level composite is the
verdict; the lnL is the explanation.

- **Minimum detectable difference** at 95 % power with 60 families: 0.0096–0.033 → the
  harmful effects are 1.3–7× the detectable size, so the conclusion is well powered
- **Held-out test families** (7, scored once): the rule trimmed 24/504 rows (all
  `esm_trim_g50_q40`) → Δ recovery −0.0087; on the same families `bmge_default` is
  −0.0957 [−0.1622, −0.0436], p = 0.016
- **Per-case oracle headroom**: **+0.0299** Δ split recovery — real headroom exists,
  but no trimmer exposes it in a way the observables can predict (dev AUC 0.53)
- The ESM variants barely change the tree (0–10 % of the columns) → their outcome
  models mostly cannot be fitted; only `esm_trim_g50_q40` got one

## 9. Phases

| phase | state |
|---|---|
| 0 tools + plan | **done** (`reports/phase0_plan.md`) |
| 1 tree validation | **done** — 60 usable families, 0 parse failures, 0 duplicates (`reports/phase1_trees.md`) |
| 2 skeleton + gating tests | **done** (`reports/phase2_report.md`) |
| 3 evaluator + labels | **done** — metric layer (`src/agent_b/core/tree_eval.py`) + 360 real labels |
| 4 trimmer wrappers | **done** (trimAl ×2, BMGE, ESM) |
| 5 ESM trimmer | **done** + validated on real data (`reports/phase5_esm_trimmer.md`); its thresholds became *learned candidates* (9 grid variants) |
| 6 train + report | **done** — thresholds learned from the tree outcomes, nested CV, one-shot test, full statistics (`reports/phase6_report.md`, `phase6_test_evaluation.md`); verdict: do not trim |

## 10. Memory policy (4 GB GPU)

- Agent A is finished → its `llama3` stays unloaded (`ollama stop llama3`)
- Agent B's `qwen3.5:4b` is called with `keep_alive: 0` → released right after
  each call, so the GPU is free for ESM-2 in between (`src/agent_b/runtime/memory.py`)
- ESM falls back to CPU when the GPU is busy (`MSA_ESM_DEVICE=cpu`)

## 11. Rules the tests enforce

- every trimmer returns a **column subset** (no residue moves, no realignment)
- Agent B imports **no** Agent A decision module and never reads
  `knowledge/bali_policy.json` or Agent A's RAG files
- `decide()` has **no tree argument** and never imports the tree evaluator
- `none` is the identity, and the answer without a trained model is `none`
- no family appears in two splits; `sabre` stays test-only
