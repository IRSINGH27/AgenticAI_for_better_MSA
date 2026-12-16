# 10 — Slides: the material

| file | what it is |
|---|---|
| `SLIDE_STATS.md` | the slide-ready **numbers**: one table per agent (train / dev / test rows), the column glossary, the verdicts |
| `SLIDE_DIAGRAMS.md` | three **mermaid diagrams**, wide (left-to-right) for a 16:9 slide: the pipeline (Agent A, the 4 policy modes), the learning loop (both agents), the trimmer at runtime (Agent B) |
| `BENCHMARK_STATS.md` | the exhaustive source for every number on the slides |
| `PIPELINE_REPORT.md` | the narrative behind the slides (the methods, the caveats, the open items) |

## The three headlines

1. **Agent A** — the learned chooser beats the fixed default by **+0.0084 SP**
   on 76 unseen cases, with a **+0.0001** selection-overfitting gap, in 1.92
   decisions per case; the remaining regret is 0.0102.
2. **Agent B** — trimming is **not worth it** on this data: it helps the tree in
   123/360 cases but deletes the best-fitting columns, the harm is stable
   across train/dev/test, and the helpful subset is unpredictable (AUC 0.53) →
   the rule answers **none**. With **no generating tree** (a new MSA) nothing
   can be labelled at all → the tree-free proxy validation is a **NO-GO**.
3. **The transfer** — on 100 real Pfam families the whole chain runs (100/100
   alignments + trees), the LLM and the learned policy **agree on 99/100**, and
   the learned thresholds still encode "BAliBASE prefers MUSCLE" — a regime
   where we have no evidence either way. The open work: a proxy criterion
   validated against SP, then a re-fit for Pfam-like families.
4. **The generalisation check** — on **SABRE** (test-only, 40 cases, a dataset
   the system never learned from) the decision engine reaches **SP 0.7472 /
   TC 0.5605**: better than MUSCLE (0.7401), better than the learned policy
   alone (0.7465), and **+0.096 SP above the previous LLM loop** (0.6513,
   which collapsed because its fallback trimmed the alignment).

## Exporting the diagrams

Copy a ```mermaid block into [mermaid.live](https://mermaid.live) → export
**PNG at 2×** (or SVG) → *Insert → Pictures*.  Keep one diagram per slide; all
three are drawn wide on purpose.  (PowerPoint's own Mermaid add-in works too.)

## The caveat worth saying out loud

The gap fraction is **not** an alignment-quality criterion: on 310 BAliBASE
cases the SP-optimal alignment has a *higher* gap than the lowest-gap one, and
picking by gap costs **0.155 SP**.  So no slide may claim "lower gap = better
alignment" — the quality claims must come from SP (BAliBASE) or from the tree
(Open_Orthobench).
