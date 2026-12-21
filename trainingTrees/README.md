# `trainingTrees/` — the real trees Agent B learns from

Agent B (the trimming agent) **never touches BAliBASE**. Its training data is
made from *real trees*: sequences are simulated on a scaled tree, Agent A
aligns them, and the trimming decision is judged by what happens to the
**inferred tree** (split recovery, RF, the Mantel distance statistic, and the
log-likelihood of the generating topology) — not by alignment scores.

## Source of the trees (as of 2026-12-01)

The families currently here come from **Open_Orthobench**
(`davidemms/Open_Orthobench`, master) — Robert Edgar's *Orthobench* dataset:
70 curated ortholog families with **tight reference trees** (Newick, tip labels
`Species_GeneID`, branch lengths in substitutions/site) and the matching
gene assignments, plus 17 species proteomes (primary transcripts + full
proteomes) from which the per-family sequences are assembled.

- local copy: `agent_b/data/` (git-ignored; the upstream tarball is ~340 MB)
- assembled by `src/agent_b/training/build_training_trees.py` → manifest in
  `agent_b/reports/build_training_trees.json` / `.md`
- the trees keep their **own rates** (no rescaling): the pilot therefore covers
  the *ortholog* regime (expected identity 0.13–0.82 across the pilot), **not**
  the BAliBASE/SABRE regime (~0.27–0.31) — Agent A's sweep remains the
  evidence for the BAliBASE regime (trimming was net negative there)
- the data itself stays local: `original_tree/` and `original_seqs/` contents
  are git-ignored (only the folder skeleton is tracked)

## Layout — one folder per family

```
trainingTrees/
  family_001/                      <- family id = the folder name
    original_tree/                 <- YOUR input:  original_tree/<family>.nwk  (Newick)
      .gitkeep                     <- plus raw.nwk (the fuller per-family tree)
    original_seqs/                 <- YOUR input:  original_seqs/<family>.fasta
      .gitkeep                        (the family's sequences, one per tree tip)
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
- **Sequence naming**: the assembled FASTA keeps the **species prefix**
  (`Species_GeneID`) so the records match the tree tips exactly; the species is
  derived from the proteome *filename*, never by splitting a tip at `_`
  (gene ids like `Smp_090870` contain underscores themselves)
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
