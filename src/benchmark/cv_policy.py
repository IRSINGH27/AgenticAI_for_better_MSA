#!/usr/bin/env python3
"""Overfitting check for the learned policy (5-fold CV over train+dev).

The thresholds are picked by a coordinate search: every candidate rule set is
simulated over cases and scored by ground-truth SP.  With ~600 candidate
evaluations against a few dozen cases, the *selection* can overfit even when
no test case was ever used.  This script measures that directly:

  for each fold: fit thresholds on the other folds, score the fitted params on
  the held-out fold  ->  mean held-out SP vs mean in-sample SP

A small gap means the selection generalizes; a large gap means the threshold
search is fitting noise.  The shipped policy (fit on dev only) is scored on
the held-out test split by benchmark/evaluate.py for reference.

  python cv_policy.py --dataset bali3 --folds 5
"""
import argparse
import contextlib
import io
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from learn_policy import (coordinate_search, evaluate, load_all,  # noqa: E402
                          PARAM_GRID, START, class_action_table, fit_trees,
                          feature_vector, simulate)
from agent_a.runtime.learned_policy import walk_tree  # noqa: E402
from agent_a.core.feature_extract import FEATURE_KEYS  # noqa: E402


def mean(v):
    return sum(v) / len(v) if v else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bali3")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--esm", action="store_true",
                    help="include esm2/esm_post rows (as in the shipped run)")
    ap.add_argument("--out", default=str(HERE / "results" / "cv_policy.json"))
    args = ap.parse_args()

    split, labels, feats, sweep, cases = load_all(args.dataset, args.esm)
    pool = list(cases["train"]) + list(cases["dev"])
    has_esm = any(r.get("action") == "esm2" for c in pool for r in sweep[c].values())

    # deterministic round-robin folds (case order is the sweep order)
    folds = [[] for _ in range(args.folds)]
    for i, c in enumerate(pool):
        folds[i % args.folds].append(c)

    print(f"dataset={args.dataset} pool={len(pool)} folds={args.folds}")
    rows = []
    for fi, held in enumerate(folds):
        fit = [c for c in pool if c not in set(held)]
        with contextlib.redirect_stdout(io.StringIO()):
            params, (fit_sp, _fit_rt, fit_n) = coordinate_search(
                fit, sweep, feats, has_esm)
        held_sp, _held_rt, held_n = evaluate(params, held, sweep, feats, has_esm)
        base_sp, _r, _n = evaluate(dict(START), held, sweep, feats, has_esm)
        rows.append({
            "fold": fi,
            "n_fit": len(fit), "n_held": len(held),
            "in_sample_sp": round(fit_sp, 4),
            "held_out_sp": round(held_sp, 4),
            "held_out_sp_start_params": round(base_sp, 4),
            "params": params,
        })
        print(f"  fold {fi}: in-sample {fit_sp:.4f} (n={fit_n})  held-out "
              f"{held_sp:.4f} (n={held_n})  [start params {base_sp:.4f}]  "
              f"id_cut={params['id_cut']} gap_cut={params['gap_cut']} "
              f"hill_cut={params['hill_cut']}")

    # ---- out-of-sample mode comparison (each mode fitted on the fit folds
    #      only, scored on the held-out fold) — the dev comparison in
    #      order_study.py is biased: thresholds are fitted on dev, the class
    #      table and the trees on train.
    mode_acc = {m: [] for m in ("thresholds", "class", "tree", "always_muscle")}
    for fi, held in enumerate(folds):
        fit = [c for c in pool if c not in set(held)]
        with contextlib.redirect_stdout(io.StringIO()):
            params, _ = coordinate_search(fit, sweep, feats, has_esm)
            table = class_action_table(sweep, labels, fit)
            class_tree, _ct, action_tree, _at = fit_trees(fit, labels, feats, sweep)
        names = FEATURE_KEYS
        for c in held:
            sp_thr, _rt, _k = simulate(c, params, sweep, feats, has_esm)
            if sp_thr is not None:
                mode_acc["thresholds"].append(sp_thr)
            vec = feature_vector(feats.get(c, {}))
            if vec and not any(v is None for v in vec):
                cls = walk_tree(class_tree, vec) if class_tree else None
                entry = table.get(cls) if cls else None
                if entry:
                    ba = entry["best_action"]
                    row = sweep.get(c, {}).get((ba["action"], ba["strategy"], None))
                    if row and row.get("sp") is not None:
                        mode_acc["class"].append(row["sp"])
                lab = walk_tree(action_tree, vec) if action_tree else None
                if lab and ":" in lab:
                    a, _s2 = lab.split(":", 1)
                    row = sweep.get(c, {}).get((a, _s2, None))
                    if row and row.get("sp") is not None:
                        mode_acc["tree"].append(row["sp"])
            row = sweep.get(c, {}).get(("muscle", "align", None))
            if row and row.get("sp") is not None:
                mode_acc["always_muscle"].append(row["sp"])

    print("\n=== out-of-sample mode comparison (5 folds, fit -> held-out) ===")
    for m, vals in mode_acc.items():
        print(f"  {m:16s} n={len(vals):4d} held-out SP {mean(vals):.4f}")
    mode_out = {m: round(mean(v), 4) for m, v in mode_acc.items()}

    ins = mean([r["in_sample_sp"] for r in rows])
    hel = mean([r["held_out_sp"] for r in rows])
    sta = mean([r["held_out_sp_start_params"] for r in rows])
    print(f"\nmean in-sample SP     : {ins:.4f}")
    print(f"mean held-out SP      : {hel:.4f}")
    print(f"mean held-out (start) : {sta:.4f}")
    print(f"selection overfit gap : {ins - hel:+.4f}  "
          f"({'small -> thresholds generalize' if ins - hel < 0.005 else 'NOTABLE -> selection overfits'})")
    print(f"gain over start params on held-out folds: {hel - sta:+.4f}")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "dataset": args.dataset, "folds": args.folds, "n_pool": len(pool),
        "mean_in_sample_sp": round(ins, 4),
        "mean_held_out_sp": round(hel, 4),
        "mean_held_out_sp_start_params": round(sta, 4),
        "selection_overfit_gap": round(ins - hel, 4),
        "out_of_sample_modes": mode_out,
        "rows": rows,
    }, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
