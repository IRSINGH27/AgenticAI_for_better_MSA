# Trash — the dead and the superseded

Everything here still exists; it is simply **not part of the pipeline any more**.
Nothing was deleted: the tracked files keep their history (`git log -- <path>`
still works), and the bulk under `local/` stays on disk.

## What is here and why

| path | what it was | why it moved | the live version |
|---|---|---|---|
| `docs/REVIEW_BRIEF.md` | the reviewer's brief for the BAliBASE-learned policy (2026-08) | superseded by the full reports; it still carried "57 families" and the old composite formula | [BENCHMARK_STATS.md](../BENCHMARK_STATS.md), [PIPELINE_REPORT.md](../PIPELINE_REPORT.md) |
| `docs/FutureUpdates.md` | the roadmap | superseded by the open items in PIPELINE_REPORT §8 | [PIPELINE_REPORT.md](../PIPELINE_REPORT.md) §8 |
| `docs/ALIGNMENT_SCORING.md` | the design note for the alignment metrics | superseded: the metrics live in `src/agent_a/core/extended_metrics.py`, and the composite is now `0.8·nRF + 0.2·(1−mantel)/2` | [PIPELINE_REPORT.md](../PIPELINE_REPORT.md) §3.2 |
| `docs/ContactPairMapping.md` | an idea: protect contact regions from trimming | never implemented | [workspaces/07_training](../workspaces/07_training/README.md) |
| `docs/LINKEDIN_POST.md` | a post for an earlier gap-reduction experiment ("local only — not pushed") | its numbers are from an experiment that no longer exists | [BENCHMARK_STATS.md](../BENCHMARK_STATS.md) |
| `docs/WORKSTATION_REQUIREMENTS.md` | the workstation notes (Nov) | superseded by the environment files | [workspaces/09_ops](../workspaces/09_ops/README.md), `envs/` |
| `scripts/PLAN.md` | the benchmark harness's plan | done — the harness is `src/benchmark/` | [src/benchmark/README.md](../src/benchmark/README.md) |
| `scripts/migration/` | the one-shot scripts that moved the code into `src/<package>/<layer>/` | they have run; the tree they produced is the live one | the layout in [workspaces/README.md](../workspaces/README.md) |
| `reports/phase3_metrics.md` | the metric design report | superseded by the metric reference | [PIPELINE_REPORT.md](../PIPELINE_REPORT.md) §3.2 |
| `local/` | the regenerable bulk: the old knowledge-base backups, the isolated-KB leftovers, the pilot's knowledge base and the run outputs | dead weight; **kept on disk**, never tracked (`.gitignore`) | regenerate with `src/ops/make_pfam_testset.py` and `src/ops/run_pfam_testset.py` |

## The rule

If it is not on the path of a run, it goes here — not into the repository's
history. The live material is listed in [workspaces/index.yaml](../workspaces/index.yaml).
