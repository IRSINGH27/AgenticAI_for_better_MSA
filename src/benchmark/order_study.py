#!/usr/bin/env python3
"""Offline ordering study on DEV: where should learned predictions sit
relative to the dev-tuned thresholds?

Simulates the full multi-step runtime policy (policy_action + the same
decision->action mapping evaluate.py uses) against sweep.jsonl rows — no
alignments are run, so all candidates cost seconds.

probe approximation: gap_fraction + alignment_length come from the executed
sweep row; identity/conservation/hill_q1 stay at the mafft --auto probe
values (they are nearly input-determined; the same approximation is used for
features.jsonl).

Modes
  thresholds  thresholds only        (what learn_policy's search tuned)
  learned     tree/class overrides   (previous default)
  tree        action tree only
  class       class table only
  agree       tree and class must agree

Usage:
  python order_study.py --dataset bali3 --split dev
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "scripts"
RESULTS = HERE / "results"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from sweep import DATA, select_cases                      # noqa: E402
from agent_a.runtime.learned_policy import load_policy, policy_action     # noqa: E402
from evaluate import decision_to_kind                     # noqa: E402

MODES = ["thresholds", "learned", "tree", "class", "agree"]
MAX_STEPS = 3


def load_features(path: pathlib.Path = RESULTS / "features.jsonl") -> dict:
    out = {}
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        out[r["case"]] = r
    return out


def load_sweep(path: pathlib.Path = RESULTS / "sweep.jsonl") -> dict:
    out = {}
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("sp") is None:
            continue
        out[(r["case"], r["action"], r["strategy"], r.get("base"))] = r
    return out


def cycle_base(kind: str) -> str:
    """Trimmed kinds keep the base after '@' (mirrors evaluate.py)."""
    return kind.split("@")[-1]


def sim(case: str, mode: str, sweep: dict, feats: dict,
        fasta_text: str, max_steps: int = MAX_STEPS):
    """Multi-step runtime simulation on sweep rows. Returns (sp, steps, path)."""
    base_row = sweep.get((case, "mafft", "--auto", None))
    if base_row is None:
        return None, 0, []
    fm = feats.get(case, {}).get("mafft") or {}
    probe = dict(fm)                       # gap/identity/conservation/hill/alen
    probe["gap_fraction"] = base_row.get("gap_fraction")

    kind = "mafft:--auto"
    cur_sp = base_row["sp"]
    state = {"tool": "mafft", "iteration": 1, "esm_tried": False,
             "trim_tried": []}
    path = [f"start:mafft:--auto={cur_sp:.3f}"]

    for step in range(max_steps):
        dec = policy_action(fasta_text, probe, state, override=mode)
        nxt = decision_to_kind(dec, cycle_base(kind))
        if nxt is None:
            path.append(f"{step}:{dec.get('action')} stop")
            break
        if nxt == "trim":
            strat = dec.get("extra_args") or "-gappyout"
            base = cycle_base(kind)
            row = sweep.get((case, "trim", strat, base))
            if row is None:
                path.append(f"{step}:trim {strat}@{base} missing -> stop")
                break
            if strat in state["trim_tried"]:
                path.append(f"{step}:trim {strat} already tried -> stop")
                break
            state["trim_tried"].append(strat)
            kind = f"trim:{strat}@{base}"
        else:
            if nxt == kind:
                path.append(f"{step}:{nxt} unchanged -> stop")
                break
            tool, _, strat = nxt.partition(":")
            row = sweep.get((case, tool, strat, None))
            if row is None:
                path.append(f"{step}:{nxt} missing -> stop")
                break
            if nxt == kind:
                path.append(f"{step}:{nxt} unchanged -> stop")
                break
            kind = nxt
            state["tool"] = tool
            state["strategy"] = strat
        cur_sp = row["sp"]
        probe["gap_fraction"] = row.get("gap_fraction")
        path.append(f"{step}:{kind}={cur_sp:.3f} ({dec.get('action')})")
    return cur_sp, len(path), path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bali3")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = ap.parse_args()

    if not load_policy():
        sys.exit("knowledge/bali_policy.json missing — run learn_policy.py first")

    cases = select_cases(args.dataset, args.split.split(","), None)
    feats = load_features()
    sweep = load_sweep()
    cases = [c for c in cases
             if (c, "mafft", "--auto", None) in sweep and c in feats]
    print(f"split={args.split} cases={len(cases)} max_steps={args.max_steps}\n")

    results = {}
    for mode in MODES:
        sps, misses = [], 0
        for c in cases:
            fasta = (DATA / args.dataset / "in" / c).read_text()
            sp, _, _ = sim(c, mode, sweep, feats, fasta, args.max_steps)
            if sp is None:
                misses += 1
            else:
                sps.append(sp)
        mean = sum(sps) / len(sps) if sps else 0.0
        results[mode] = mean
        print(f"  {mode:12s} dev SP={mean:.4f}  n={len(sps)} miss={misses}")

    best = max(results, key=results.get)
    print(f"\nbest mode: {best} ({results[best]:.4f})")
    print("vs thresholds baseline: "
          + ", ".join(f"{m}={results[m] - results['thresholds']:+.4f}"
                      for m in MODES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
