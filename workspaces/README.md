# Workspaces — the agent's map of this repository

The repository is organised by **technical layer**.  Each layer has one
workspace: a short markdown file that tells an agent (human or LLM) what that
layer is, which modules belong to it, what it consumes and produces, and how to
run it.  **Read the map, then read one workspace — never explore the tree.**

`workspaces/index.yaml` is the machine-readable version of this page: the
layers, their paths, the tasks they answer and the entry points.

| # | layer | workspace | what lives there |
|---|---|---|---|
| 01 | context | [01_context](01_context/README.md) | the problem, the two agents, the division of labour, the three data regimes |
| 02 | data | [02_data](02_data/README.md) | every input: Pfam, BAliBASE, Open_Orthobench, the tree folder, the test sets |
| 03 | knowledge | [03_knowledge](03_knowledge/README.md) | what the system has learned: the knowledge bases, the stores, the statistics |
| 04 | models | [04_models](04_models/README.md) | the fitted artefacts: the policy, the outcome models, and how they are loaded |
| 05 | runtime | [05_runtime](05_runtime/README.md) | the pipeline loop, the decision engine, **what BAliBASE taught us** |
| 06 | tools | [06_tools](06_tools/README.md) | the external binaries (MAFFT, MUSCLE, trimAl, BMGE, IQ-TREE, ESM-2) and the memory policy |
| 07 | training | [07_training](07_training/README.md) | the offline learning pipelines (sweep → policy; label → models → thresholds) |
| 08 | evaluation | [08_evaluation](08_evaluation/README.md) | the benchmarks, the tests, the reports, and how to reproduce them |
| 09 | ops | [09_ops](09_ops/README.md) | running things: the batch builders, the environments, the git state |
| 10 | slides | [10_slides](10_slides/README.md) | the slide material: the stats sheet, the diagrams, the verdicts |

## The reading rules (so nobody has to explore)

1. **Start from `index.yaml`.** It maps a *task* to the workspace that answers it.
2. **Read only that workspace.** Each one is short on purpose (≤ ~120 lines).
3. **The workspaces are the contract.** If a workspace and the code disagree, the
   code is wrong — fix it, then regenerate the generated blocks
   (`python src/ops/gen_workspace_rules.py`).
4. **Generated blocks** are marked `<!-- BEGIN GENERATED: … -->` / `<!-- END -->`.
   Never hand-edit inside them; the generator owns them.

## Where the code is

The layers have a matching place in the code:

| layer | code |
|---|---|
| 02 data, 03 knowledge, 04 models | `src/shared/`, `knowledge/`, `agent_b/rag_store/` |
| 05 runtime | `src/agent_a/runtime/`, `src/agent_a/llm/`, `src/agent_b/runtime/` |
| 06 tools | `src/agent_a/align/`, `src/agent_b/core/env.py`, `src/shared/protein_embeddings.py` |
| 07 training | `src/agent_b/training/`, `src/benchmark/learn_policy.py` |
| 08 evaluation | `src/agent_b/evaluation/`, `src/benchmark/`, `src/agent_a/tests/`, `src/agent_b/tests/` |
| 09 ops | `src/ops/`, `build.sh`, `demo.sh` |

`src/` is on `sys.path` (the entry points add it themselves; `conftest.py`
does it for pytest), so the packages are imported as `agent_a.core.config`,
`agent_b.training.train`, and so on.

## The data flow in one line

```
sequences → (01 context) → probe alignment → metrics → decision (05 runtime,
the LLM reasons from the learned knowledge in 04 models) → alignment →
ESM-2 conservation → Agent B's trim decision (05 runtime) → tree (06 tools)
→ every run is stored in the knowledge base (03 knowledge) → the next run
reads it back as context
```

## The one-sentence answer to "what does the system do?"

> Agent A chooses the aligner (MAFFT or MUSCLE) from what it learned on
> BAliBASE; Agent B decides whether to trim the alignment, learned from real
> phylogenetic trees; both record their outcomes, and the next run reads them.
