# 08 — Evaluation: the benchmarks, the tests, the reports

## The tests

```bash
python src/agent_a/tests/test_pipeline.py                    # Agent A: 122 checks
python -m pytest agent_b/tests -q                  # Agent B: 33 passed, 1 skipped
```

The Agent B suite pins the rules that must not break: the column-subset
guarantee, the do-nothing path, the import boundary (Agent B never reads
Agent A), the split leakage, the metric definitions (including the full-range
Mantel) and the threshold objectives.

## The benchmark harnesses

| harness | what it measures |
|---|---|
| `src/benchmark/evaluate.py` | the held-out BAliBASE test (76 cases): SP, TC, the win/tie/loss, the oracle, the regret |
| `src/benchmark/cv_policy.py` | the 5-fold CV of the threshold selection (the overfitting gap) |
| `src/benchmark/report.py` → `report.txt` | the full leaderboard + the failed runs + the correlations + the Optuna best params |
| `src/agent_b/evaluation/evaluate_holdout.py` | the held-out tree families (7): the trim rate, the Δ recovery with the cluster-bootstrap CI, the Wilcoxon test, the MDD |
| `src/agent_b/evaluation/proxy_eval.py` | the tree-free proxy validation (the NO-GO verdict) |
| `src/ops/report_pfam_testset.py` | the 100-family Pfam run: the per-family table, the tool mix, the transfer comparison against `mafft --auto` |

## The reports (tracked)

| file | content |
|---|---|
| `BENCHMARK_STATS.md` | **every** statistic with its source artefact and date (§1 Agent A test … §9d the gap-vs-SP evidence) |
| `SLIDE_STATS.md` | the slide-ready sheet: one table per agent, the glossary, the verdicts |
| `PIPELINE_REPORT.md` | the narrative + the methods + the metric reference + the open items |
| `agent_b/reports/phase*.md` | the per-phase Agent B reports (**authoritative** for §6–§7 of BENCHMARK_STATS) |
| `agent_b/reports/proxy_validation.md` | the tree-free proxy verdict |
| `reports/pfam_testset_report.md` | the 100-family run |
| `HANDOFF.md` | the state of the work, phase by phase |

## The rules of evidence

- **the family is the unit of analysis** (replicates are clustered) → the
  confidence intervals are a cluster bootstrap over families
- **the test split is scored once** — models and thresholds are frozen before
  the test labels are generated
- **a number without its source artefact is not a number** → every table in
  BENCHMARK_STATS names the file it came from
- **the MDD matters**: with 7 test families the minimum detectable difference
  is 0.054 → a +0.01 effect is *not* detectable there; the dev split carries
  the decision
- **a negative result is a result**: trimming hurts the tree (stable across
  train/dev/test) and nothing predicts when it helps (AUC 0.53, chance)
