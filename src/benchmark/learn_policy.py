#!/usr/bin/env python3
"""P3: learn the MSA decision policy from BAliBASE SP/TC ground truth.

Inputs (all under results/):
  sweep.jsonl   SP/TC per action per case  (sweep.py)
  features.jsonl input-only features + mafft probe metrics (features.py)
  labels.jsonl  balibase class + oracle scores (labels.py)
  split.json     train/dev/test grouping   (split.py)

What it learns:
  1. class action table   : ref11..ref50 -> action with best mean SP on train
                            (tool/param/strategy table = "what works for what
                            type of alignment")
  2. threshold rules      : coordinate search over runtime-observable knobs
                            (accept_gap, id_cut, gap_cut, trim trigger, esm band)
                            evaluated on DEV by simulating the policy on sweep rows
  3. sequence_type tree   : DecisionTree(features -> balibase class), exported as
                            JSON so the runtime needs no sklearn (runs when the
                            real family's class is unknown)
  4. action tree          : DecisionTree(features -> best action) as a second
                            opinion for novel sequences
  5. esm/post bands       : per 0.05 gap band, mean delta-SP of esm2 / esm_post

Output: knowledge/bali_policy.json (active) + benchmark/policies/<date>.json
        (committed snapshot) — same JSON.

Usage:
  python learn_policy.py --dataset bali3
  python learn_policy.py --dataset bali3 --esm        # include esm-stage rows
"""
import argparse
import json
import pathlib
import sys
from collections import defaultdict
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "scripts"
RESULTS = HERE / "results"
POLICIES = HERE / "policies"
KB = ROOT / "knowledge"
KB_ACTIVE = KB / "bali_policy.json"

sys.path.insert(0, str(HERE.parent))
from dataset_roles import assert_learnable
from agent_a.core.feature_extract import FEATURE_KEYS, feature_vector as _vec  # noqa: E402

ESM_GAP_BAND = 0.05


# ------------------------------------------------------------------- loading

def load_jsonl(path: pathlib.Path) -> list:
    if not path.exists():
        sys.exit(f"{path} missing")
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def load_all(dataset: str, include_esm: bool):
    split_all = json.loads((RESULTS / "split.json").read_text())
    split = split_all.get(dataset)
    if not split:
        sys.exit(f"no split for {dataset} — run split.py first")

    labels = {r["case"]: r for r in load_jsonl(RESULTS / "labels.jsonl")
              if r.get("dataset") == dataset}
    feats = {r["case"]: r for r in load_jsonl(RESULTS / "features.jsonl")
             if r.get("dataset") == dataset}

    sweep = defaultdict(dict)   # case -> (action, strategy, base) -> row
    for r in load_jsonl(RESULTS / "sweep.jsonl"):
        if r.get("dataset") != dataset or r.get("sp") is None:
            continue
        if not include_esm and r.get("action") in ("esm2", "esm_post"):
            continue
        sweep[r["case"]][(r["action"], r["strategy"], r.get("base"))] = r

    cases = {s: [c for c in split["groups"][s] if c in sweep] for s in
             ("train", "dev", "test")}
    return split, labels, feats, sweep, cases


# this agent selects an aligner + parameters only; trim rows and ESM rows are
# measured but belong to the trim/ESM agent (they are exported separately)
ALIGNER_ACTIONS = ("mafft", "muscle")


def _is_aligner(key) -> bool:
    action, _strategy, base = key
    return action in ALIGNER_ACTIONS and base is None


def best_key(d: dict):
    return max(d.items(), key=lambda kv: (kv[1]["sp"], kv[1]["tc"]))


def best_aligner_key(d: dict):
    """Best *aligner* (mafft/muscle, no base) for a case."""
    cand = [(k, v) for k, v in d.items()
            if _is_aligner(k) and v.get("sp") is not None]
    if not cand:
        return None, None
    return max(cand, key=lambda kv: (kv[1]["sp"], kv[1]["tc"]))


def mean(v):
    return sum(v) / len(v) if v else 0.0


# ------------------------------------------------------- 1. class action table

def class_action_table(sweep, labels, train_cases):
    per_class = defaultdict(list)
    for c in train_cases:
        cls = labels.get(c, {}).get("class") or "unclassified"
        per_class[cls].append(c)
    table = {}
    for cls, cs in sorted(per_class.items()):
        agg = defaultdict(list)
        for c in cs:
            for key, row in sweep[c].items():
                if not _is_aligner(key) or row.get("sp") is None:
                    continue
                agg[key].append(row["sp"])
        ranked = sorted(agg.items(), key=lambda kv: -mean(kv[1]))
        if not ranked:
            continue
        top, tops = ranked[0]
        second = mean(ranked[1][1]) if len(ranked) > 1 else 0.0
        table[cls] = {
            "n_cases": len(cs),
            "best_action": {"action": top[0], "strategy": top[1], "base": top[2]},
            "best_sp_mean": round(mean(tops), 4),
            "best_sp_n": len(tops),
            "margin_over_2nd": round(mean(tops) - second, 4),
            "runner_up": ({"action": ranked[1][0][0], "strategy": ranked[1][0][1],
                           "base": ranked[1][0][2],
                           "sp_mean": round(mean(ranked[1][1]), 4)}
                          if len(ranked) > 1 else None),
        }
    return table


# -------------------------------------------------------- 2. threshold search

def _pick(sweep_row, action, strategy, base=None):
    row = sweep_row.get((action, strategy, base))
    if row is None and base is not None:
        row = sweep_row.get((action, strategy, None))
    return row


def simulate(case, p, sweep, feats, has_esm):
    """Return (sp, runtime_s, chosen_key) for the parameter set p."""
    rows = sweep[case]
    base = _pick(rows, "mafft", "--auto")
    if base is None:
        return None, 0.0, None
    fm = (feats.get(case, {}).get("mafft") or {})
    identity = fm.get("identity") or 0.5
    gap = base["gap_fraction"] or 0.0

    tool, t_strat = "mafft", p["default_tool"]
    if identity < p["id_cut"]:
        tool, t_strat = p["low_id_tool"].split(":", 1)
    if gap > p["gap_cut"]:
        tool, t_strat = p["high_gap_tool"].split(":", 1)
    # Hill-number threshold (column diversity learned from BAliBASE):
    # high Hill q1/q2 = columns still diverse after alignment -> poor
    hill_metric = p.get("hill_metric") or "hill_q1_avg"
    hill = fm.get(hill_metric)
    if p.get("hill_cut") is not None and hill is not None \
            and float(hill) > float(p["hill_cut"]):
        tool, t_strat = p["hill_tool"].split(":", 1)
    if has_esm and p.get("esm_gap") is not None and gap >= p["esm_gap"]:
        tool, t_strat = "esm2", "local"

    chosen = _pick(rows, tool, t_strat)
    if chosen is None:                      # unavailable -> base
        chosen = base
    sp, rt = chosen["sp"], chosen["runtime_s"] or 0.0
    key = (tool, t_strat, chosen.get("base"))

    if p.get("trim_gap") is not None and gap > p["trim_gap"]:
        t_base = f"{tool}:{t_strat}"
        t_row = _pick(rows, "trim", p["trim_strategy"], t_base)
        if t_row is not None:               # trim exists for this base
            # SP/TC-preserving guard uses only pre-trim observables
            sp, rt = t_row["sp"], (rt + (t_row["runtime_s"] or 0))
            key = ("trim", p["trim_strategy"], t_base)
    return sp, rt, key


PARAM_GRID = {
    "default_tool": ["mafft:--auto", "mafft:--localpair", "mafft:--retree 1",
                     "mafft:--auto|--op 2 --ep 0.123",
                     "mafft:--localpair|--op 2 --ep 0.123",
                     "mafft:--globalpair|--op 2 --ep 0.123",
                     "muscle:align", "muscle:super5"],
    "id_cut": [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60],
    "low_id_tool": ["muscle:align", "mafft:--localpair"],
    "gap_cut": [0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40],
    "high_gap_tool": ["muscle:align", "muscle:super5", "mafft:--genafpair",
                      "mafft:--genafpair|--op 2 --ep 0.123",
                      "mafft:--retree 1"],
    "trim_gap": [None, 0.15, 0.20, 0.25, 0.30, 0.40],
    "trim_strategy": ["-gappyout", "-automated1"],
    "esm_gap": [None, 0.15, 0.25, 0.35, 0.45],
    "hill_metric": ["hill_q1_avg", "hill_q2_avg"],
    # hill_q1 on this data: min 1.04 / med 2.93 / max 6.08 -> cuts live below 7
    "hill_cut": [None, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0],
    "hill_tool": ["esm2:local", "muscle:align", "mafft:--auto", "mafft:--genafpair"],
}
START = {
    "default_tool": "mafft:--auto", "id_cut": 0.30,
    "low_id_tool": "muscle:align", "gap_cut": 0.15,
    "high_gap_tool": "muscle:align", "trim_gap": None,
    "trim_strategy": "-gappyout", "esm_gap": None,
    "hill_metric": "hill_q1_avg", "hill_cut": None, "hill_tool": "esm2:local",
}


def evaluate(p, cases, sweep, feats, has_esm):
    sps, rts, n_ok = [], [], 0
    for c in cases:
        sp, rt, _ = simulate(c, p, sweep, feats, has_esm)
        if sp is not None:
            sps.append(sp)
            rts.append(rt)
            n_ok += 1
    if not sps:
        return (0.0, 0.0, 0)
    return (mean(sps), mean(rts), n_ok)


def coordinate_search(dev_cases, sweep, feats, has_esm, passes=4):
    p = dict(START)
    best = evaluate(p, dev_cases, sweep, feats, has_esm)
    print(f"  start: SP={best[0]:.4f} sec={best[1]:.1f} {p}")
    for pass_no in range(passes):
        improved = False
        for name, options in PARAM_GRID.items():
            for cand in options:
                if p[name] == cand:
                    continue
                q = dict(p)
                q[name] = cand
                sc = evaluate(q, dev_cases, sweep, feats, has_esm)
                if sc[0] > best[0] + 1e-9:
                    p, best, improved = q, sc, True
        if not improved:
            break
    print(f"  best : SP={best[0]:.4f} sec={best[1]:.1f} {p}")
    return p, best


# --------------------------------------------- 3/4. trees (features -> label)

def feature_vector(feats_row, sweep_row=None):
    """Cached bench features row -> canonical FEATURE_KEYS vector."""
    f = feats_row.get("features") or {}
    m = feats_row.get("mafft") or {}
    return [(m.get(k[2:]) if k.startswith("m_") else f.get(k))
            for k in FEATURE_KEYS]


def _fit_tree(X, y, names, max_depth=5, min_leaf=10):
    from sklearn.tree import DecisionTreeClassifier, export_text
    if len(set(y)) < 2:
        return None, None
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_leaf,
                                  random_state=42)
    tree.fit(X, y)
    model = {
        "max_depth": max_depth, "min_samples_leaf": min_leaf,
        "n_samples": len(X), "n_classes": int(tree.n_classes_),
        "feature_names": names,
        "classes": [str(c) for c in tree.classes_],
        "children_left": tree.tree_.children_left.tolist(),
        "children_right": tree.tree_.children_right.tolist(),
        "feature": tree.tree_.feature.tolist(),
        "threshold": tree.tree_.threshold.tolist(),
        "value": tree.tree_.value.reshape(
            tree.tree_.value.shape[0], -1).tolist(),
    }
    try:
        acc = float(tree.score(X, y))
    except Exception:  # noqa: BLE001
        acc = None
    model["train_accuracy"] = round(acc, 4) if acc is not None else None
    return model, export_text(tree, feature_names=names, max_depth=3)


def fit_trees(train_cases, labels, feats, sweep):
    Xc, yc, Xa, ya = [], [], [], []
    for c in train_cases:
        fr = feats.get(c)
        if not fr:
            continue
        vec = feature_vector(fr, sweep.get(c, {}))
        if any(v is None for v in vec):
            continue
        Xc.append(vec)
        yc.append(labels.get(c, {}).get("class") or "unclassified")
        # action label = best *aligner* for this case on the train sweep
        # (trim / ESM labels are out of scope for this agent)
        if sweep.get(c):
            (a, s, b), _row = best_aligner_key(sweep[c])
            if a:
                Xa.append(vec)
                ya.append(f"{a}:{s}")
    class_tree, class_txt = _fit_tree(Xc, yc, FEATURE_KEYS)
    action_tree, action_txt = _fit_tree(Xa, ya, FEATURE_KEYS)
    return class_tree, class_txt, action_tree, action_txt


# ------------------------------------------------------------- 5. esm bands

def esm_band_stats(sweep, cases):
    bands = defaultdict(list)
    for c in cases:
        base = sweep[c].get(("mafft", "--auto", None))
        if base is None:
            continue
        gap = base["gap_fraction"] or 0.0
        lo = int(gap / ESM_GAP_BAND) * ESM_GAP_BAND
        key = f"{lo:.2f}-{lo + ESM_GAP_BAND:.2f}"
        esm = sweep[c].get(("esm2", "local", None))
        if esm is not None:
            bands[("esm2", key)].append(esm["sp"] - base["sp"])
        for b in ("mafft:--auto", "muscle:align"):
            act, st = b.split(":", 1)
            post = sweep[c].get(("esm_post", "", act + ":" + st))
            own = sweep[c].get((act, st, None))
            if post is not None and own is not None:
                bands[("esm_post", key)].append(post["sp"] - own["sp"])
    out = {}
    for (kind, band), deltas in sorted(bands.items()):
        if len(deltas) < 2:
            continue
        out.setdefault(kind, {})[band] = {
            "n": len(deltas),
            "mean_delta_sp": round(mean(deltas), 4),
            "frac_positive": round(sum(1 for d in deltas if d > 0) / len(deltas), 3),
        }
    return out


def trim_candidate_stats(sweep, cases) -> dict:
    """Measured trim candidates for the trim agent.

    This agent does not trim, but the sweep measured every gentle trim on
    every base — the result is exported so the trim agent can learn from it
    instead of re-running the sweep.
    """
    out = defaultdict(list)
    for c in cases:
        rows = sweep.get(c, {})
        for (action, strategy, base), row in rows.items():
            if action != "trim" or not base or row.get("sp") is None:
                continue
            bt, _, bs = base.partition(":")
            base_row = rows.get((bt, bs, None))
            if not base_row or base_row.get("sp") is None:
                continue
            out[f"{base}|{strategy}"].append(row["sp"] - base_row["sp"])
    return {k: {"n": len(v),
                "mean_delta_sp": round(mean(v), 4),
                "frac_positive": round(sum(1 for x in v if x > 0) / len(v), 3)}
            for k, v in sorted(out.items())}


def action_vocabulary(sweep, cases) -> list:
    """Every aligner action (tool:parameters) measured for these cases."""
    vocab = set()
    for c in cases:
        for (action, strategy, base) in sweep.get(c, {}):
            if _is_aligner((action, strategy, base)):
                vocab.add(f"{action}:{strategy}")
    return sorted(vocab)


def probe_band_from(band_stats: dict, kind: str):
    """(lo, hi) of contiguous bands with mean_delta_sp > 0, n>=3."""
    stats = band_stats.get(kind) or {}
    ok = [b for b, d in sorted(stats.items()) if d["n"] >= 3 and d["mean_delta_sp"] > 0]
    if not ok:
        return None
    lo = float(ok[0].split("-")[0])
    hi = float(ok[-1].split("-")[1])
    return [lo, hi]


# ------------------------------------------------------------------ reporting

def baseline_rows(dev_cases, sweep):
    agg = defaultdict(list)
    for c in dev_cases:
        for key, row in sweep[c].items():
            agg[f"{key[0]}:{key[1]}"].append(row["sp"])
    return sorted(((k, mean(v), len(v)) for k, v in agg.items()),
                  key=lambda t: -t[1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bali3")
    ap.add_argument("--esm", action="store_true",
                    help="include esm2/esm_post rows (run sweep --stage esm first)")
    ap.add_argument("--thresholds-split", dest="thresholds_split",
                    choices=["dev", "train+dev"], default="dev",
                    help="cases the coordinate search fits thresholds on. "
                         "dev = strict protocol (held-out dev); "
                         "train+dev = declared final refit on all non-test "
                         "cases (test is never included)")
    args = ap.parse_args()

    assert_learnable(args.dataset)

    split, labels, feats, sweep, cases = load_all(args.dataset, args.esm)
    train, dev = cases["train"], cases["dev"]
    fit_cases = train + dev if args.thresholds_split == "train+dev" else dev
    print(f"dataset={args.dataset} train={len(train)} dev={len(dev)} "
          f"(cases with sweep rows) thresholds_split={args.thresholds_split}")

    print("\n[1] class action table (train)")
    table = class_action_table(sweep, labels, train)
    for cls, d in table.items():
        ba = d["best_action"]
        print(f"  {cls:14s} n={d['n_cases']:3d} -> {ba['action']}:{ba['strategy']}"
              f"{' @' + ba['base'] if ba['base'] else ''}  "
              f"SP={d['best_sp_mean']:.3f} (+{d['margin_over_2nd']:.3f})")

    print(f"\n[2] threshold coordinate search ({args.thresholds_split})")
    has_esm = any(r.get("action") == "esm2"
                  for c in fit_cases for r in sweep[c].values())
    has_esm_dev = any(r.get("action") == "esm2"
                      for c in dev for r in sweep[c].values())
    params, (fit_sp, fit_rt, fit_n) = coordinate_search(
        fit_cases, sweep, feats, has_esm)
    fixed = baseline_rows(dev, sweep)
    print("  dev baselines (mean SP, all actions):")
    for k, sp, n in fixed[:6]:
        print(f"    {k:28s} SP={sp:.4f} (n={n})")
    # dev metrics for the final params (held-out unless fit split includes dev)
    dev_sp, dev_rt, dev_n = evaluate(params, dev, sweep, feats, has_esm_dev)

    print("\n[3] trees")
    class_tree, class_txt, action_tree, action_txt = fit_trees(train, labels, feats, sweep)
    if class_tree:
        print(f"  sequence_type tree: acc={class_tree['train_accuracy']} "
              f"n={class_tree['n_samples']} classes={class_tree['n_classes']}")
    if action_tree:
        print(f"  action tree: acc={action_tree['train_accuracy']} "
              f"n={action_tree['n_samples']} classes={action_tree['n_classes']}")

    print("\n[4] esm band stats (delta-SP vs mafft --auto)")
    band_stats = esm_band_stats(sweep, train + dev)
    for kind, bands in band_stats.items():
        print(f"  {kind}:")
        for b, d in sorted(bands.items()):
            print(f"    {b}  n={d['n']:3d} dSP={d['mean_delta_sp']:+.3f} "
                  f"pos={d['frac_positive']:.0%}")
    esm_probe = probe_band_from(band_stats, "esm2")
    post_probe = probe_band_from(band_stats, "esm_post")

    # handoff data for the trim/ESM agent + the selectable action vocabulary
    trim_stats = trim_candidate_stats(sweep, train + dev)
    vocab = action_vocabulary(sweep, train + dev)
    print("\n[5] handoff blocks")
    print(f"  selectable actions ({len(vocab)}): {', '.join(vocab)}")
    print("  trim candidates (owner: trim agent):")
    for k, v in trim_stats.items():
        print(f"    {k:42s} n={v['n']:3d} dSP={v['mean_delta_sp']:+.4f} "
              f"pos={v['frac_positive']:.0%}")

    # what we promise: fit-split metrics + dev reference
    in_sample = args.thresholds_split != "dev"
    print(f"\n  policy fit SP={fit_sp:.4f} (n={fit_n}, split={args.thresholds_split})")
    print(f"  policy dev SP={dev_sp:.4f} (n={dev_n}, "
          f"{'in-sample' if in_sample else 'held-out'}) vs best fixed action "
          f"{fixed[0][1]:.4f} ({fixed[0][0]})")

    policy = {
        "version": 1,
        "created": datetime.now().isoformat(timespec="seconds"),
        "dataset": args.dataset,
        "source": "bali3 sweep (SP/TC supervised)",
        "split": {"seed": split["seed"],
                  "n_train": len(train), "n_dev": len(dev),
                  "n_test": len(cases["test"]),
                  "thresholds_fit": args.thresholds_split},
        "expected": {"thresholds_fit": args.thresholds_split,
                     "fit_sp_mean": round(fit_sp, 4),
                     "fit_runtime_mean_s": round(fit_rt, 1),
                     "n_fit": fit_n,
                     "dev_sp_mean": round(dev_sp, 4),
                     "dev_runtime_mean_s": round(dev_rt, 1),
                     "n_dev": dev_n,
                     "dev_in_sample": in_sample,
                     "best_fixed_dev_sp": round(fixed[0][1], 4),
                     "best_fixed_action": fixed[0][0]},
        "thresholds": params,
        "class_action_table": table,
        "sequence_type_tree": class_tree,
        "action_tree": action_tree,
        "esm": {"probe_band": esm_probe, "post_band": post_probe,
                "bands": band_stats},
        "trim": {"strategy": params.get("trim_strategy") or "-gappyout",
                 "trigger_gap": params.get("trim_gap"),
                 "policy": ("SP/TC-preserving: only trim when base gap > trigger; "
                            "gentle strategies only (-gappyout/-automated1)"),
                 "candidates": trim_stats,
                 "owner": "trim agent (this agent never trims)"},
        "actions": vocab,
        "constraints": {
            "gentle_trim_only": ["-gappyout", "-automated1"],
            "forbidden_trim": ["-strict", "-strictplus", "-nogaps"],
            "feature_names": FEATURE_KEYS,
        },
    }

    POLICIES.mkdir(exist_ok=True)
    snap = POLICIES / f"{args.dataset}_{datetime.now():%Y%m%d}.json"
    snap.write_text(json.dumps(policy, indent=1))
    KB.mkdir(exist_ok=True)
    KB_ACTIVE.write_text(json.dumps(policy, indent=1))
    print(f"\nWrote {snap}")
    print(f"Wrote {KB_ACTIVE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
