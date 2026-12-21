# 01 — Context: what this system is for

## The problem

Given a set of **homologous protein sequences** (a family), produce

1. a **multiple sequence alignment** (MSA) — the columns are the homologous
   positions, the gaps are the missing data, and
2. a **phylogenetic tree** inferred from that alignment.

Both steps are error-prone in a way that is hard to detect: an MSA can look
fine and still destroy the tree signal, and a tree can look fine and still be
topologically wrong.  The reference alignment (and therefore the reference SP/TC
scores) usually **does not exist** for novel sequences — so every runtime
decision has to come from *observable* signals.

## The two agents

| | Agent A — the aligner chooser | Agent B — the trimmer |
|---|---|---|
| decides | which aligner and which parameters | whether to trim, and with which trimmer |
| learns from | **BAliBASE** (reference alignments → SP/TC scores) | **real phylogenetic trees** (the generating tree is the ground truth) |
| runs at | every alignment, before the tree | after the alignment, before the tree |
| runtime inputs | observables only (gap, identity, conservation, Hill numbers) | the alignment only — never a tree, never BAliBASE |
| output | the alignment | a trimmed alignment (a column subset) + the trees |
| typical verdict | beats the fixed default by **+0.0084 SP** (held-out, 76 cases) | **do not trim** — trimming damages the tree |

**Division of labour.**  Agent A never trims; trimming belongs to Agent B.
The only exception is the legacy `--policy heuristic` mode, which keeps an
in-loop trim.

**Agent B never touches BAliBASE** and never reads Agent A's policy or Agent A's
knowledge base — enforced by `src/agent_b/tests/test_import_boundary.py`.

## The three data regimes (they behave differently)

| regime | what it is | what we know |
|---|---|---|
| **BAliBASE 3** | reference alignments for 6 classes (ref11…ref50) | the supervised regime: SP/TC exist, the policy is fitted and measured here |
| **Open_Orthobench** | 60 real gene families with their trees | the tree-supervised regime: the trimmer is fitted and measured here |
| **Pfam** | 30 007 families of unaligned sequences, no reference, no tree | the *runtime* regime: neither SP nor a tree exists → the honest answer is "do not trim" |

The learned policy was fitted in the **BAliBASE** regime and the trimmer in the
**Open_Orthobench** regime; both are applied in the **Pfam** regime, where
there is no evidence either way.  That gap is the open research question
(next round: a proxy criterion validated against SP, then re-fit for Pfam-like
families).

## Where the numbers live

`SLIDE_STATS.md` (the slide sheet) · `BENCHMARK_STATS.md` (everything, with
sources) · `PIPELINE_REPORT.md` (the narrative + methods) · `HANDOFF.md` (the
state of the work).
