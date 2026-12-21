# The gap fraction is not an alignment-quality criterion

Measured on the 310 BAliBASE 3 cases with at least two aligner actions (`src/benchmark/gap_vs_sp.py`).

| | |
|---|---|
| the lowest-gap action IS the highest-SP action | **9/310** (3%) |
| mean SP when choosing by gap | 0.7284 |
| mean SP when choosing by SP | **0.8806** |
| the cost of choosing by gap | **+0.1522 SP** |
| mean gap of the lowest-gap action | 0.0436 |
| mean gap of the highest-SP action | **0.3847** |

The better alignment usually has **more** gaps: trimming removes gap columns but also the signal in them, so the gap fraction moves the wrong way.  No component may therefore arbitrate between alignments by the gap fraction - the arbiter has to be the learned policy (the thresholds, the class table and the trees fitted on BAliBASE).
