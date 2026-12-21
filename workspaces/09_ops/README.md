# 09 — Ops: running things

## The environments

| env | file | holds |
|---|---|---|
| `seqTools` | `envs/seqTools.yml` | MAFFT, MUSCLE, trimAl, BMGE, IQ-TREE 2, the java runtime, scikit-learn 1.9.1, torch, transformers, seqkit, Optuna |
| `ai` | `envs/ai.yml` | the ESM-2 stack (the larger torch build) |

Everything is invoked as `conda run -n seqTools <tool>` — except when the
process already runs inside that env, where `src/agent_b/core/env.py` calls the
binary directly (no activation overhead).

## The runs

| command | what it does |
|---|---|
| `python run_pipeline.py <fasta> --out-dir out/` | one family, end to end |
| `./demo.sh` / `./demo_full.sh` | the scripted demonstration on the bundled test FASTAs |
| `python src/ops/make_pfam_testset.py --n 100 --sample 50` | build the Pfam test set (dedup + sample) |
| `python src/ops/run_pfam_testset.py --workers 2 --timeout 1200` | run the whole test set (2 workers = the right setting: 4 workers makes the LLM prefills contend) |
| `python src/ops/report_pfam_testset.py --baseline` | the report + the `mafft --auto` comparison |
| `./build.sh --resume` | the knowledge-base batch over the Pfam families (`src/agent_a/build/build_knowledge.py`) |
| `python src/agent_b/cli/run_workflow.py --all` | the Agent B workflow (fetch → … → report) |
| `python src/ops/gen_workspace_rules.py` | regenerate the learned-knowledge block in `05_runtime` |

## The long runs and their budgets

| run | cost | the wall |
|---|---|---|
| one family (LLM path) | ~500-650 s | the LLM's prefill (60-75 s per call on the CPU half) |
| one family (`--policy learned`) | ~20 s | no LLM call |
| the 100-family Pfam run | ~7-11 h (2 workers) | the LLM |
| the Agent B labelling (360 records × 13 candidates) | ~1.1 h (8 workers) | IQ-TREE 2 |
| the BAliBASE held-out re-run (76 cases) | ~25 min | the LLM |

## The git state

`main` is the trunk; `feat/agent-b-trimmer` carries the Agent B work and is
kept in sync.  `knowledge/bali_policy.json` and `knowledge/sim_trim_policy.json`
are tracked (the frozen policies); the knowledge bases, the stores, the models
and the data are not.

## The hygiene rules

- the corpus directories (`data/`, `agent_b/data/`, `knowledge/` except the two
  policies) are git-ignored
- the tree folder keeps only its skeleton (`.gitkeep` per family) — the trees
  themselves are local
- every run's artefacts (the logs, the test sets, the run outputs) are local;
  only the reports and the manifests are tracked
