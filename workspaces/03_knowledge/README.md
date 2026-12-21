# 03 — Knowledge: what the system has learned so far

Two independent stores.  Agent A's is **self-supervised** (every finished run
becomes a retrievable experiment).  Agent B's is **supervised by trees** (only
built offline, where a generating tree exists).

## Agent A's knowledge base — `knowledge/`

| artefact | what it holds | size |
|---|---|---|
| `experiments.jsonl.gz` | one record per finished run: the metrics, the actions tried, the outcome (success / partial / no_improvement), the alignment, the TF-IDF signature | 2 700+ records, 45 MB |
| `tfidf_index.npz` + `tfidf_index_vocab.json` | the sparse index over those signatures (used for warm start + retrieval) | 14 MB + 108 MB |
| `strategy_stats.toon.gz` | per-strategy success statistics (what worked, how often) | small |
| `esm_gap_stats.toon.gz` / `esm_post_stats.toon.gz` | the ESM-2 bands: which gap ranges benefit from the ESM pass / the ESM post | small |
| `type_stats.toon.gz` | per-problem-type statistics | small |
| `bali_policy.json` | Agent A's fitted policy (the *model*, see `04_models`) | 19 KB, **tracked** |
| `sim_trim_policy.json` | Agent B's fitted policy (the *model*, see `04_models`) | 2 KB, **tracked** |

**The loop:** a run finishes → the record is stored → the next run retrieves the
similar past experiments (warm start: TF-IDF ≥ 0.8) and the weighted strategy
recommendations (confidence × time decay) → they enter the prompt as context →
the next run is better informed.  This is the only *online* learning in the
system.

**The dedup rule:** a run whose signature is ≥ 0.7 similar to a stored one is
**not** stored again (it would teach the same lesson twice).

## Agent B's store — `agent_b/rag_store/`

| artefact | what it holds |
|---|---|
| `trim_observations.jsonl` | 360 records (60 families × 6 replicates): the observable features + **13 candidate results** each (the tree metrics vs the generating tree, the labels, the column counts) |
| `outcome_models.joblib` | 12 per-candidate GradientBoostingRegressors (6 with a model, 6 empty) + the feature names + the legacy threshold |

The store carries the **top-level `action` and `gain`** of each record: the
action that would have maximised the tree gain and how much that gain was.
Those two fields are what make the RAG feature block meaningful — without them
`rag_features()` returns a degenerate all-zero block.

**Agent B's store is written only by the offline labelling workflow**
(`src/agent_b/training/label_dataset.py`); a runtime run never adds to it.

## The other arm's store

`agent_b/rag_store_sim/` holds the "ideal alignment" arm (106 records: the true
simulated MSA trimmed instead of Agent A's alignment).  Local, git-ignored —
it exists to answer "does trimming hurt, or does Agent A's alignment hurt?".
The answer (2026-12-08): trimming the *more faithful* alignment is worse, so
the trimmers are the problem.

## Where the statistics live

`BENCHMARK_STATS.md` (§6–§9d, with the source artefact of every number) ·
`agent_b/reports/` (the per-phase reports, authoritative for Agent B) ·
`reports/pfam_testset_report.md` (the 100-family run) ·
`agent_b/results/proxy_validation.json` (the tree-free proxy validation).
