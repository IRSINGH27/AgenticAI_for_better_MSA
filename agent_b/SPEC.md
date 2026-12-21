# Agent B: trimming decision for the MSA pipeline

> **Status of the whole pipeline (both agents, every statistic):
> [PIPELINE_REPORT.md](../PIPELINE_REPORT.md).**

> **Status — 2026-12-01 (spec + implementation status)**
>
> The brief is unchanged in intent; where the work has since refined it, the
> refinement is listed here so the spec and the code stay in sync.
>
> **Implemented**
> - Phases 0, 2, 4, 5 — see `agent_b/reports/` (phase0_plan, phase2_report,
>   phase3_dryrun_synthetic, phase3_metrics, phase5_esm_trimmer)
> - the metric layer (`src/agent_b/core/tree_eval.py`): normalized RF, the
>   Mantel **statistic** as a distance (`1 - r`, patristic distances with the
>   inferred branch lengths), the composite `sqrt(nRF × d_mantel)` (0 = best),
>   a strict variant, ARI, split recovery, and the fixed-topology
>   log-likelihood (`iqtree2 -te`) as the **primary** signal
> - the decision is a **selection** over the candidate strategies (per-candidate
>   P(better) models), `none` always being a candidate
> - the tree pipeline: `trainingTrees/<family>/{original_tree,generated_tree,
>   generated_msa,generated_seqs}` + loader + Phase 1 validation
>
> **Superseded by the owner's instructions**
> - *"judge this trimmer on real data only: BAliBASE core-block membership"* →
>   Agent B **must not interact with BAliBASE**; the ESM trimmer is now judged
>   on tree outcomes only (the earlier BAliBASE observation — that gap-rich
>   columns *are* the core columns — is kept in Agent A's documentation and in
>   `agent_b/reports/phase5_esm_trimmer.md`, but it is not Agent B's evidence)
> - the "Mantel test" wording → the Mantel **statistic** is used as a score; no
>   Mantel p-value is computed (its permutation test is invalid for trees:
>   Guillot & Rousset 2013; Lapointe & Legendre 1995)
> - *"Run frozen Agent A"* → Agent A runs **as shipped** (it keeps its
>   BAliBASE-learned policy); Agent B's own RAG store is separate and never
>   reads Agent A's
>
> **Decisions taken**
> - catalogue: the **5 coarse actions** (`none`, `trimal_gappyout`,
>   `trimal_automated1`, `bmge_default`, `esm_trim`); parameter variants only
>   if the coarse ones show promise
> - composite = geometric mean, `0` = best; the *strict* max variant is used
>   for the labels (a geometric mean is 0 when either factor is 0)
> - labelling: **both** signals must agree for "better"; ε (ΔlnL/site tolerance)
>   tuned on dev, default 0.002
> - two separate backups (`backups/knowledge_<ts>/`, `backups/agentb_<ts>/`),
>   trees are **not tracked in git** for now
> - Agent B lives on its own branch `feat/agent-b-trimmer` (to be merged into
>   `feat/balibase-learned-policy` later)
>
> **Blocking input**: the real trees (Newick, one folder per family) — Phase 1
> stops and asks if there are fewer than ~10 independent families.

## Goal
Agent A (alignment design) is finished and frozen. Do not modify it. Build Agent B, which decides only whether and how to trim the alignment Agent A produces. Test whether trimming helps tree accuracy, using simulated alignments on real trees.

Read `REVIEW_BRIEF.md`, `HANDOFF.md`, `src/benchmark/sp_tc.py` and `src/benchmark/dataset_roles.py` first and reuse their conventions.

## What Agent B does
- Input: Agent A's untrimmed alignment, plus observable features only. Never the true tree or true alignment.
- Output: one of `none`, `trimal_gappyout`, `trimal_automated1`, `bmge_default`, `esm_trim`.
- Output must be a column subset of the input alignment. No realignment, no moving residues.
- Default is `none`. Trim only when predicted gain beats a margin tuned on dev.
- Own package `agent_b/`: own scripts, own RAG store, own policy file `knowledge/sim_trim_policy.json`. A test fails if it imports from Agent A.

## Tools (one per purpose)
| Purpose | Tool |
|---|---|
| Trimming | trimAl, BMGE (needs Java), custom ESM trimmer |
| Protein language model | ESM-2 (reuse repo loading code, CPU fallback via `MSA_ESM_DEVICE`) |
| Tree handling, scaling, distances | DendroPy |
| Simulation | IQ-TREE 2 AliSim |
| Tree inference | IQ-TREE 2 with ModelFinder (restricted model set, documented) |
| Learning + RAG | scikit-learn |
| Tests | pytest |

Run `--version`, `--help` and a tiny test before using each tool. Do not guess flags. Save versions to `results/tool_versions.txt`.

## Data
- Will provide tree in a seperate folder
- Subsample tips (10 to 200) and scale branch lengths so simulated sets match BAliBASE and SABRE on identity and gap fraction.
- Simulate alignments with AliSim along the scaled tree, varying indel rate. Strip the gaps. Run frozen Agent A. Agent B only sees A's alignment.
- Reference tree for scoring: the generating tree, with internal branches collapsed when expected substitutions (length x alignment length) fall below 1.

## Tree Evaluator (`agent_b/tree_eval.py`)
For each trimming action: trim, infer a tree with IQ-TREE 2, compare to the reference.
- Primary metric: fraction of reference splits recovered. Also report normalized Robinson-Foulds.
- Noise floor: rerun the untrimmed alignment with at least 3 seeds. A difference smaller than that counts as a tie.
- Same inference settings for every action. Failed trims or failed inference are recorded as failures, never dropped.

Two modes:
- `label`: evaluator sees the reference tree. Used only to make training data and headroom numbers.
- `decide`: Agent B sees only the alignment. `decide()` has no tree argument and must not import `tree_eval.py`. A test enforces this.

Test scoring: Agent B chooses in `decide` mode, then the evaluator scores its choice against the true tree. Never feed test results back.

## ESM trimmer (column deletion only)
1. Sample sequences from the distribution of per-sequence gap scores (documented scheme, fixed seed).
2. ESM-2 per sampled sequence: per-residue probability and contact map. Respect the context limit.
3. Map to alignment columns and aggregate into per-column scores.
4. Importance score: learned combination of those scores.
5. Delete a column when gap fraction is high, importance is low, and it is not near a high-importance column in contact space. Tune thresholds on train, select on dev.

AliSim sequences have no structural constraints, so judge this trimmer on real data only: BAliBASE core-block membership and, later, real gene families with a trusted species tree.

## Splits
- Split by `source_family`. All trees, scalings, subsamples and replicates of one family go to the same split. A test asserts no family appears in two splits.
- Test families are TEST-ONLY with a guard and regression test. Score test once.
- RAG store: built from train families only, leave-one-family-out during training.

## Experiments
1. Headroom: oracle action vs `none` vs each fixed trimmer, per regime. If `none` is the oracle in most regimes, say so and stop.
2. Train Agent B (decision tree or gradient boosting), with and without RAG. Tune margin on dev. Test once.
3. End to end: A + none, A + each fixed trimmer, A + B, and B with an oracle A.

## Report
Table: rows are the actions above plus Agent B and the oracle. Columns: n, split recovery, normalized RF, difference vs `none` with paired bootstrap 95% CI, percent of columns removed, runtime, failures. Break down by regime.

State in every report:
- One simulator and one inferer. Empirical trees are IQ-TREE estimates and carry its biases.
- Simulated alignments on real trees are not real alignments.

## Phases (stop and report after each; wait for my review)
0. Inspect repo, find Agent A's policy, plan, verify tools.
1. Validate the tree folder: number of independent families (stop and ask me if fewer than about 10), tip counts, branch-length distributions.
2. Environment, `agent_b/` skeleton, column-subset test, import-boundary test, do-nothing test (`none` must equal Agent A's output exactly).
3. Tree Evaluator, noise floor, pilot of about 50 datasets per regime. Report noise floor, pilot headroom and time per dataset.
4. Trimmer wrappers and full label set.
5. ESM trimmer and its validation on real data.
6. Train Agent B, test once, end-to-end report.

## Rules
- No ground truth at decision time. No performance claim without held-out numbers. Report negative results as they are and flag anything that looks too good.
- Pin versions and seeds. Single workstation.
