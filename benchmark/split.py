#!/usr/bin/env python3
"""P1: stratified, group-aware train/dev/test split for policy learning.

  stratify : BAliBASE class (ref11..ref50) so every split sees every problem type
  group    : cases sharing a base_case (BB11001 + BBS11001) always land on the
             same side — they are the SAME input sequences scored against two
             different reference alignments (leakage otherwise)
  ratio    : 60/20/20 by default, deterministic with --seed 42

Writes results/split.json:
  {created, dataset, seed, ratios, groups: {train:[case...], dev:[...], test:[...]},
   group_counts, case_counts, class_counts: {split: {class: n}}}

Usage:
  python split.py --dataset bali3
  python split.py --dataset bali3 --train 0.7 --dev 0.15 --test 0.15
"""
import argparse
import sys

from dataset_roles import assert_learnable
import json
import pathlib
import random
import sys
from collections import defaultdict
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
LABELS_LOG = RESULTS / "labels.jsonl"
SPLIT_OUT = RESULTS / "split.json"


def load_labels(dataset: str) -> list:
    if not LABELS_LOG.exists():
        sys.exit(f"{LABELS_LOG} missing — run labels.py first.")
    rows = []
    for line in LABELS_LOG.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("dataset") == dataset:
            rows.append(r)
    if not rows:
        sys.exit(f"no labels for dataset '{dataset}' — run labels.py --dataset {dataset}")
    return rows


def make_split(rows: list, seed: int, ratios: dict) -> dict:
    # group cases by base_case (BB + BBS stay together)
    groups = defaultdict(list)
    strata = {}
    for r in rows:
        groups[r["base_case"]].append(r["case"])
        strata[r["base_case"]] = r.get("class") or "unclassified"

    by_class = defaultdict(list)
    for gid, cls in strata.items():
        by_class[cls].append(gid)

    assignments = {}
    rng = random.Random(seed)
    total_groups = sum(len(v) for v in by_class.values())
    for cls in sorted(by_class):
        gids = sorted(by_class[cls])
        rng.shuffle(gids)
        n = len(gids)
        n_train = round(ratios["train"] * n)
        n_dev = round(ratios["dev"] * n)
        if n >= 3:                       # tiny strata still get >=1 dev/test
            n_train = min(n_train, n - 2)
            n_dev = max(1, n_dev)
        n_test = n - n_train - n_dev
        if n_test < 0:
            n_train = max(1, n_train + n_test)
            n_test = n - n_train - n_dev
        for i, gid in enumerate(gids):
            if i < n_train:
                assignments[gid] = "train"
            elif i < n_train + n_dev:
                assignments[gid] = "dev"
            else:
                assignments[gid] = "test"

    out_groups = {"train": [], "dev": [], "test": []}
    class_counts = {s: defaultdict(int) for s in out_groups}
    for gid, cases in groups.items():
        split = assignments[gid]
        out_groups[split].extend(sorted(cases))
        class_counts[split][strata[gid]] += 1
    for s in out_groups:
        out_groups[s].sort()

    return {
        "created": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "ratios": ratios,
        "n_groups": len(groups),
        "group_counts": {s: sum(1 for v in assignments.values() if v == s)
                         for s in out_groups},
        "case_counts": {s: len(v) for s, v in out_groups.items()},
        "class_counts": {s: dict(sorted(v.items())) for s, v in class_counts.items()},
        "groups": out_groups,
        "group_id_by_case": {c: g for g, cs in groups.items() for c in cs},
    }


def report(split: dict, dataset: str) -> None:
    print(f"\nSplit for {dataset} (seed={split['seed']}, "
          f"ratios={split['ratios']}, groups={split['n_groups']})")
    hdr = f"  {'split':6s} {'cases':>6s} {'groups':>7s}  class breakdown"
    print(hdr)
    for s in ("train", "dev", "test"):
        cls = split["class_counts"][s]
        cls_str = " ".join(f"{k}:{v}" for k, v in cls.items())
        print(f"  {s:6s} {split['case_counts'][s]:>6d} "
              f"{split['group_counts'][s]:>7d}  {cls_str}")


def sanity_check(split: dict) -> list:
    problems = []
    seen = {}
    for s, cases in split["groups"].items():
        for c in cases:
            if c in seen:
                problems.append(f"case {c} in {seen[c]} AND {s}")
            seen[c] = s
    gid_split = {}
    for s, cases in split["groups"].items():
        for c in cases:
            gid = split["group_id_by_case"][c]
            if gid in gid_split and gid_split[gid] != s:
                problems.append(f"group {gid} split across {gid_split[gid]}/{s}")
            gid_split[gid] = s
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bali3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=float, default=0.60)
    ap.add_argument("--dev", type=float, default=0.20)
    ap.add_argument("--test", type=float, default=0.20)
    args = ap.parse_args()

    assert_learnable(args.dataset)

    ratios = {"train": args.train, "dev": args.dev, "test": args.test}
    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        sys.exit(f"--train/--dev/--test must sum to 1.0 (got {total})")

    rows = load_labels(args.dataset)
    split = make_split(rows, args.seed, ratios)
    problems = sanity_check(split)
    if problems:
        print("SANITY CHECK FAILED:")
        for p in problems:
            print(f"  {p}")
        return 1

    report(split, args.dataset)
    RESULTS.mkdir(exist_ok=True)

    # keep splits of other datasets if present
    out = {}
    if SPLIT_OUT.exists():
        try:
            out = json.loads(SPLIT_OUT.read_text())
        except json.JSONDecodeError:
            out = {}
    out[args.dataset] = split
    SPLIT_OUT.write_text(json.dumps(out, indent=1))
    print(f"\nWrote {SPLIT_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
