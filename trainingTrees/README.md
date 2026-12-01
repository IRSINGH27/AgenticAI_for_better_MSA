# `trainingTrees/` — the real trees Agent B learns from

Agent B (the trimming agent) **never touches BAliBASE**. Its training data is
made from *real trees*: sequences are simulated on a scaled tree, Agent A
aligns them, and the trimming decision is judged by what happens to the
**inferred tree** (split recovery, RF, the Mantel distance statistic, and the
log-likelihood of the generating topology) — not by alignment scores.

## Layout — one folder per family

```
trainingTrees/
  family_001/                      <- family id = the folder name
    original_tree/                 <- YOUR input:  original_tree/<family>.nwk  (Newick)
      .gitkeep
    generated_tree/                <- ours: scaled + subsampled tree (generated_tree/scaled.nwk)
      .gitkeep
    generated_msa/                 <- ours: simulated alignment (generated_msa/sim_<rep>.afa)
      .gitkeep
    generated_seqs/                <- ours: ungapped sequences (generated_seqs/sim_<rep>.fasta)
      .gitkeep
```

- **Family identity** = the folder name directly under `trainingTrees/`
  (a family whose tree sits directly at `trainingTrees/<family>.nwk` is also accepted)
- **Tree format**: Newick (`(a:0.1,b:0.1):0.1;`)
- **Data is local-only for now** — `original_tree/`, `generated_tree/`,
  `generated_msa/` and `generated_seqs/` contents are git-ignored; the skeleton
  and this README are tracked. Tracking the trees themselves is a later decision.
- **Reproducibility**: Phase 1 records a SHA256 per family's tree file in
  `agent_b/reports/phase1_trees.md`, so a run can be tied back to its inputs
  even while the trees are untracked.

## What the pipeline does with a family

1. **Phase 1 (validate)** — family count (we stop and ask if there are fewer
   than ~10 independent families), tips per family (10–200 useful), branch
   length statistics, duplicate detection → `agent_b/reports/phase1_trees.md`
2. **Scale + subsample** — branch lengths scaled so the simulated sets match
   BAliBASE/SABRE statistics on identity and gap fraction; internal branches
   collapsed when `length x alignment_length < 1` → `generated_tree/scaled.nwk`
3. **Simulate** — AliSim (IQ-TREE 2, model LG, fixed seed) → `generated_msa/`
   (aligned) and `generated_seqs/` (ungapped)
4. **Align** — the frozen Agent A aligns the generated sequences
5. **Trim & judge** — Agent B picks a trimming strategy; the resulting tree is
   compared with `generated_tree/scaled.nwk` (that comparison is the label)

## Adding a family

Create `trainingTrees/<family_id>/original_tree/` and drop the Newick file in
(e.g. `trainingTrees/my_family_001/original_tree/my_family_001.nwk`). The
loader creates the other three folders on demand.
