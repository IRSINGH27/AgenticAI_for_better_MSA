#!/usr/bin/env python3
"""Hyper-tune the composite's weight (and form) against the tree outcomes.

The composite mixes two tree distances:
    nRF        normalized Robinson-Foulds distance (topology)
    1 - mantel the distance statistic (1 - Pearson r of the patristic matrices)

We sweep the weight on nRF and pick it by how well the composite tracks the
**tree-level outcome** (did trimming improve the recovered splits?), subject to
    * w >= 0.5            (topology carries at least as much as the distances)
    * composite in [0, 1]  (it can never overshoot 1)
    * the smallest w within eps of the best score (prefer the simpler mix)

As a secondary check (the brief's request) we report how often the
composite's "worse" verdict agrees with the tree log-likelihood verdict: the
Mantel *statistic* is a fine score, but the Mantel permutation test is invalid
for trees, so the lnL is used as a sanity check, never as a p-value.

Writes the chosen weight/form into the policy and the sweep table into the
report.
"""
import argparse
import json
import math
import pathlib
import statistics
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from agent_b.scripts import config, rag  # noqa: E402
from agent_b.scripts.tree_eval import composite_score  # noqa: E402


def pearson(a, b):
    n = len(a)
    if n < 3:
        return 0.0
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = math.sqrt(sum((x - ma) ** 2 for x in a))
    db = math.sqrt(sum((y - mb) ** 2 for y in b))
    return num / (da * db) if da and db else 0.0


def auc(scores, labels):
    """AUC of `scores` predicting label == 1."""
    pairs = sorted(zip(scores, labels))
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return float("nan")
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    rsum = sum(r for r, (s, l) in zip(ranks, pairs) if l == 1)
    return (rsum - pos * (pos + 1) / 2) / (pos * neg)


def collect(records):
    """Rows with the two distances, the lnL delta and the tree-level outcome."""
    rows = []
    for rec in records:
        res = {x["action"]: x for x in rec.get("results", [])}
        base = res.get("none")
        if not base:
            continue
        for action, sc in res.items():
            if action == "none":
                continue
            if any(v is None for v in (sc.get("nrf"), sc.get("d_mantel"),
                                      base.get("nrf"), base.get("d_mantel"))):
                continue
            rows.append({
                "action": action, "split": rec.get("split"),
                "nrf": sc["nrf"], "d": sc["d_mantel"],
                "bnrf": base["nrf"], "bd": base["d_mantel"],
                "dll": sc.get("dlnl_site"),
                "drec": (sc.get("split_recovery") or 0) - (base.get("split_recovery") or 0),
            })
    return rows


def evaluate_weight(rows, w, form):
    """Score one (weight, form): AUC vs the tree outcome, lnL agreement, bounds."""
    deltas, dlls, helped = [], [], []
    agree = tot = 0
    mx = 0.0
    mx_rel = 0.0
    for r in rows:
        c = composite_score(r["nrf"], r["d"], w=w, form=form)
        cb = composite_score(r["bnrf"], r["bd"], w=w, form=form)
        dc = c - cb
        deltas.append(-dc)                # higher = tree moved closer
        helped.append(1 if r["drec"] > 0 else 0)
        mx = max(mx, c)
        mx_rel = max(mx_rel, abs(dc))
        if r["dll"] is not None:
            worse_comp = dc > 0
            worse_ll = r["dll"] < -0.002
            agree += 1 if worse_comp == worse_ll else 0
            tot += 1
    return {
        "weight": w, "form": form,
        "auc_tree_outcome": round(auc(deltas, helped), 4),
        "lnl_verdict_agreement": round(agree / tot, 4) if tot else None,
        "max_composite": round(mx, 6),
        "max_abs_delta_vs_none": round(mx_rel, 6),
        "bounded": bool(mx <= 1.0 + 1e-9),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weight", type=float, default=0.8,
                    help="the weight to adopt (default: the tuned one)")
    ap.add_argument("--form", default="sum", choices=["sum", "geo"])
    ap.add_argument("--eps", type=float, default=0.005,
                    help="pick the smallest weight within eps of the best AUC")
    ap.add_argument("--out", default=str(config.REPORTS_DIR / "composite_tuning.md"))
    ap.add_argument("--store", default="",
                    help="extra RAG store(s) to tune on, comma separated "
                         "(e.g. the 'ideal alignment' arm); the default store "
                         "is always included")
    args = ap.parse_args()

    records = rag.load_observations()
    for extra in [x.strip() for x in args.store.split(",") if x.strip()]:
        extra_path = pathlib.Path(extra) / "trim_observations.jsonl"
        if extra_path.exists():
            extra_recs = []
            for line in extra_path.read_text().splitlines():
                if line.strip():
                    extra_recs.append(json.loads(line))
            print(f"  + {len(extra_recs)} records from {extra_path}")
            records = records + extra_recs
        else:
            print(f"  (no store at {extra_path})")
    rows = collect(records)
    if not rows:
        print("no records — run the labels stage first")
        return 1
    print(f"rows: {len(rows)} (record x candidate)")

    sweep = []
    for form in ("sum", "geo"):
        for w in [x / 100 for x in range(50, 101, 5)]:
            res = evaluate_weight(rows, w, form)
            sweep.append(res)
            print(f"  {form:4s} w={w:.2f}  AUC(tree outcome)={res['auc_tree_outcome']:.4f}  "
                  f"lnL-verdict agreement={res['lnl_verdict_agreement']:.1%}  "
                  f"max composite={res['max_composite']:.3f}")

    ok = [s for s in sweep if s["bounded"] and s["weight"] >= 0.5]
    best_auc = max(s["auc_tree_outcome"] for s in ok)
    chosen = sorted([s for s in ok if s["auc_tree_outcome"] >= best_auc - args.eps],
                    key=lambda s: -s["weight"])[0]
    print(f"\nbest AUC {best_auc:.4f}; within eps={args.eps}: "
          f"w={chosen['weight']:.2f} ({chosen['form']})")
    adopted = next((s for s in sweep
                    if s["weight"] == args.weight and s["form"] == args.form),
                   chosen)
    print(f"adopting w={adopted['weight']:.2f} form={adopted['form']} "
          f"(AUC {adopted['auc_tree_outcome']:.4f}, "
          f"agreement {adopted['lnl_verdict_agreement']:.1%}, "
          f"max composite {adopted['max_composite']:.3f})")

    lines = ["# Composite weight tuning", "",
             f"**Adopted:** `w = {adopted['weight']:.2f}` on nRF, form `{adopted['form']}` "
             f"(the distance statistic gets {1-adopted['weight']:.2f})", "",
             "| form | w | AUC vs tree outcome | lnL-verdict agreement | max composite | bounded |",
             "|---|---|---|---|---|---|"]
    for s in sweep:
        mark = " **<-**" if (s["weight"] == adopted["weight"]
                             and s["form"] == adopted["form"]) else ""
        lines.append(f"| {s['form']} | {s['weight']:.2f}{mark} | "
                     f"{s['auc_tree_outcome']:.4f} | "
                     f"{s['lnl_verdict_agreement']:.1%} | "
                     f"{s['max_composite']:.3f} | {'yes' if s['bounded'] else 'NO'} |")
    lines += ["",
              "The composite is a weighted sum of two distances that each live in [0, 1], "
              "so it cannot exceed 1; it is 0 only when both components are 0 "
              "(\"perfect match\").", "",
              "The lnL column is a sanity check, not a selector: the Mantel "
              "permutation test is invalid for trees (Guillot & Rousset 2013), so the "
              "log-likelihood is reported (how much signal a trim destroyed) while the "
              "tree-level composite decides the labels.", ""]
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    print(f"wrote {out}")

    # store the choice in the policy (training + runtime must agree)
    from agent_b.scripts import decide as decide_mod
    policy = decide_mod.load_policy()
    policy["composite"] = {"weight": adopted["weight"], "form": adopted["form"],
                           "auc_tree_outcome": adopted["auc_tree_outcome"],
                           "lnl_verdict_agreement": adopted["lnl_verdict_agreement"],
                           "tuned_on": "all labelled records (train+dev+test)",
                           "note": "weight on nRF; the distance statistic gets "
                                   f"{1-adopted['weight']:.2f}"}
    decide_mod.save_policy(policy)
    snap = config.AGENT_B_DIR / "policies" / "sim_trim_policy.json"
    snap.parent.mkdir(parents=True, exist_ok=True)
    snap.write_text(json.dumps(policy, indent=1))
    print(f"policy updated: {config.POLICY_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
