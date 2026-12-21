# 02 — Data: every input the system consumes

| input | where | what it is | how it is used |
|---|---|---|---|
| **Pfam-A** | `data/pfam/families/` (30 007 files, `PF*.faa`), `data/pfam/Pfam-A.fasta` | per-family protein FASTA | the runtime regime: raw sequences in, MSA + tree out |
| **Pfam test set** | `data/pfam_test100/cases/<PF>.fasta` (100), `manifest.tsv` | 100 random families (≥40 sequences), deduplicated with `seqkit rmdup -s -P`, sampled to ≤50 with `seqkit sample2 -n 50` | the end-to-end run (`src/ops/run_pfam_testset.py`) |
| **Pfam run outputs** | `data/pfam_test100_run/<PF>/` (the last run's outputs are in `trash/local/`) | `alignment.afa`, `trimmed.afa`, `tree.nwk`, `trimmed_tree.nwk`, `decision.json` | the results of the 100-family run (`reports/pfam_testset_report.md`) |
| **BAliBASE 3** | fetched by `src/agent_a/build/build_knowledge.py`; the *labels/sweep* live in `benchmark/results/` | reference alignments for the 6 classes | Agent A's supervision: SP/TC per case, per action |
| **Open_Orthobench** | `agent_b/data/orthobench/` (the source), assembled into `trainingTrees/` | 70 reference trees + the matching sequences | Agent B's supervision: the generating tree is the ground truth |
| **the tree folder** | `trainingTrees/<RefOG>/` | 60 usable families (10–200 tips, expected identity ≥ 0.10): `original_tree/<fam>.nwk`, `original_seqs/<fam>.fasta`, and the generated `sim_*` / `agentA_*` alignments | the tree-level labels, the models, the thresholds |

## The tree folder in detail

```
trainingTrees/<RefOG>/
  original_tree/<RefOG>.nwk   the reference tree (the ground truth)
  original_tree/raw.nwk        the raw tree, kept for reference
  original_seqs/<RefOG>.fasta  the family's sequences (tip names = Species_GeneID)
  generated_msa/sim_<rep>.afa  the simulated MSA along the tree (AliSim via IQ-TREE 2)
  generated_seqs/sim_<rep>.fasta
  generated_msa/agentA_<rep>.afa  Agent A's alignment of those sequences
```

The split is family-level and deterministic (`src/agent_b/core/splits.py`):
**39 train / 14 dev / 7 test** (60 families, 6 replicates each → 360 records ×
13 candidates = 4 680 rows).

## Ground rules

- **A new MSA has no reference and no tree** → nothing about it can be labelled.
  Agent B therefore answers `none` (see `05_runtime`).
- The Pfam corpus contains **no exact duplicate sequences** (verified over
  2.06 M sequences in 60 families) — the `seqkit rmdup` step is a safety net,
  not a filter that changes the data.
- The tree folder is **git-ignored** except its skeleton; the Pfam corpus is
  git-ignored entirely.  Only the manifests and the reports are tracked.
