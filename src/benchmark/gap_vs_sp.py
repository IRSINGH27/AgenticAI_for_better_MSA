#!/usr/bin/env python3
"""Is the gap fraction an alignment-quality criterion?  (No.)

A pipeline that keeps "the alignment with the lowest gap fraction" looks
sensible and is wrong: on BAliBASE the alignment with the **highest** Sum-of-
Pairs score has a *higher* gap fraction than the lowest-gap one, and choosing
by gap costs a large amount of SP.  Aggressive trimming lowers the gap
fraction while destroying the tree signal, so the gap moves in the opposite
direction to quality.

This script measures that on the BAliBASE sweep, so the number can be
regenerated rather than trusted:

    python benchmark/gap_vs_sp.py --out reports/gap_vs_sp.md
"""
import argparse
import json
import pathlib
import statistics
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
SWEEP = REPO / "src" / "benchmark" / "results" / "sweep.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", default=str(SWEEP))
    ap.add_argument("--out", default=str(REPO / "reports" / "gap_vs_sp.md"))
    args = ap.parse_args()

    path = pathlib.Path(args.sweep)
    if not path.exists():
        print(f"no sweep at {path} (run benchmark/sweep.py first)", file=sys.stderr)
        return 1

    by_case = defaultdict(dict)
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("dataset") != "bali3":
                continue
            by_case[r["case"]][(r["action"], r.get("base"))] = r

    same = diff = 0
    sp_gap, sp_best, gap_gap, gap_best = [], [], [], []
    for case, acts in by_case.items():
        cand = [a for a in acts.values()
                if a.get("sp") is not None and a.get("gap_fraction") is not None
                and (a["action"], a.get("base")) not in
                (("trim", None), ("esm_post", None), ("esm2", None))]
        if len(cand) < 2:
            continue
        best_sp = max(cand, key=lambda a: a["sp"])
        best_gap = min(cand, key=lambda a: a["gap_fraction"])
        if best_sp is best_gap:
            same += 1
        else:
            diff += 1
        sp_gap.append(best_gap["sp"])
        sp_best.append(best_sp["sp"])
        gap_gap.append(best_gap["gap_fraction"])
        gap_best.append(best_sp["gap_fraction"])

    n = same + diff
    agree = same / n if n else 0.0
    cost = statistics.mean(sp_best) - statistics.mean(sp_gap)
    lines = [
        "# The gap fraction is not an alignment-quality criterion", "",
        f"Measured on the {n} BAliBASE 3 cases with at least two aligner "
        "actions (`benchmark/gap_vs_sp.py`).", "",
        "| | |", "|---|---|",
        f"| the lowest-gap action IS the highest-SP action | **{same}/{n}** "
        f"({agree:.0%}) |",
        f"| mean SP when choosing by gap | {statistics.mean(sp_gap):.4f} |",
        f"| mean SP when choosing by SP | **{statistics.mean(sp_best):.4f}** |",
        f"| the cost of choosing by gap | **{cost:+.4f} SP** |",
        f"| mean gap of the lowest-gap action | {statistics.mean(gap_gap):.4f} |",
        f"| mean gap of the highest-SP action | **{statistics.mean(gap_best):.4f}** |",
        "", "The better alignment usually has **more** gaps: trimming removes "
        "gap columns but also the signal in them, so the gap fraction moves "
        "the wrong way.  No component may therefore arbitrate between "
        "alignments by the gap fraction - the arbiter has to be the learned "
        "policy (the thresholds, the class table and the trees fitted on "
        "BAliBASE).", ""]
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print("\n".join(lines[4:12]))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
