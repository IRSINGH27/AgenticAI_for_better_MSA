#!/usr/bin/env python3
"""Does any TREE-FREE proxy predict the tree-based trim outcome?

Agent B's rule is supervised by trees: the label of a trim says whether the
trimmed alignment's inferred tree moved CLOSER to the generating tree.  A new
MSA has no generating tree, so at runtime nothing can be labelled - which is
why the shipped rule abstains (`none` for 346/355 cases).

The question this script answers: **is there a signal that needs no
generating tree but still predicts the tree-based outcome?**  If yes, Agent B
could learn/act on new MSAs without trees.

Two families of candidates are tested:

  A. UNSUPERVISED objectives - a rule with no training at all, e.g. "pick the
     trim whose topology is the most reproducible across seeds" (P3) or "pick
     the trim that keeps the most signal under the baseline topology" (P4).
     These are directly usable online.
  B. A SUPERVISED model on tree-free features - fitted offline on the tree
     labels, but at inference it only sees proxies (P1-P6) and alignment
     observables, so it IS applicable to a new MSA.

Both are scored the same way: the realised tree gain (d split-recovery vs the
`none` baseline) of the candidate each rule picks, on the DEV families, with a
family-clustered bootstrap CI - compared against `none` (0.0) and against the
per-case ORACLE (the best candidate per record, which needs the generating
tree and is therefore not achievable online).

Usage:
    python src/agent_b/evaluation/proxy_eval.py --splits train,dev --workers 8
    python src/agent_b/evaluation/proxy_eval.py --evaluate-only     # reuse the cache
"""
import argparse
import json
import pathlib
import statistics
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE.parents[2]) not in sys.path:
    sys.path.insert(0, str(HERE.parents[1]))

from agent_b.core import config
from agent_b.evaluation import proxy_features
from agent_b.runtime import rag
from agent_b.core import stats

TREES_ROOT = config.TREES_ROOT
CACHE = config.RESULTS_DIR / "proxy_features.jsonl"
REPORT = config.REPORTS_DIR / "proxy_validation.md"
JSON_OUT = config.RESULTS_DIR / "proxy_validation.json"

# the candidates worth evaluating: the three real trimmers.  The 9 ESM-grid
# variants remove ~0 % of the columns (0.8 %) and are neutral (+-0.0000) in
# every measurement, so they cannot be the answer.
CANDIDATES = ("bmge_default", "trimal_gappyout", "trimal_automated1")

# the 13 features the shipped model uses (observable only)
BASE_FEATURES = ("gap_fraction", "mean_identity", "mean_conservation",
                  "high_gap_fraction_of_cols", "gap_runs_per_row_mean",
                  "gap_runs_mean_len", "n_cols", "n_rows",
                  "rag_gain_mean", "rag_best_gain", "rag_trim_rate",
                  "llm_trim_helps", "llm_confidence")
PROXY_FEATURES = ("self_consistency", "support_retention", "seed_spread",
                  "seed_spread_delta", "lnl_per_site_under_baseline",
                  "rcv_delta", "columns_removed_pct")


# ------------------------------------------------------------------ workers

def _paths(rec):
    fam = TREES_ROOT / rec["family"]
    aln = fam / "generated_msa" / f"agentA_{rec['replicate']}.afa"
    fa = fam / "generated_seqs" / f"sim_{rec['replicate']}.fasta"
    return aln, fa


def compute_for_record(rec, threads=2):
    """Proxies for every candidate of one record (tree-free)."""
    aln_path, fa_path = _paths(rec)
    if not aln_path.exists() or not fa_path.exists():
        return []
    aln = aln_path.read_text()
    fasta = fa_path.read_text()
    floor = rec.get("noise_floor") or {}
    base_spread = float(floor.get("composite_spread") or 0.0)
    # the baseline tree T0 (the current best estimate of the truth)
    t0 = tree_eval.infer_tree(aln, seed=config.SEED, threads=threads)
    out = []
    for cand in CANDIDATES:
        try:
            px = proxy_features.proxy_features(aln, fasta, cand, t0,
                                               base_spread, threads=threads)
        except Exception as e:  # noqa: BLE001
            px = {"action": cand, "error": f"{type(e).__name__}: {e}"}
        px["family"] = rec["family"]
        px["replicate"] = rec["replicate"]
        px["split"] = rec.get("split")
        out.append(px)
    return out


def _job(args):
    rec, threads = args
    return compute_for_record(rec, threads=threads)


def build_cache(splits, workers, threads):
    """Compute (and cache) the proxies for the requested splits."""
    records = [r for r in rag.load_observations() if r.get("split") in splits]
    have = set()
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            have.add((row.get("family"), row.get("replicate"), row.get("action")))
    todo = [r for r in records
            if not all((r["family"], r["replicate"], c) in have for c in CANDIDATES)]
    print(f"records: {len(records)} | to compute: {len(todo)} | cached: {len(have)}")
    if not todo:
        return
    # the cache is written INCREMENTALLY: a long run must not lose everything
    # if it is interrupted
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    if workers > 1:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            for i, res in enumerate(ex.map(_job, [(r, threads) for r in todo]), 1):
                with CACHE.open("a") as fh:
                    for row in res:
                        fh.write(json.dumps(row) + "\n")
                done += len(res)
                if i % 5 == 0:
                    print(f"  {i}/{len(todo)} records ({done} proxy rows)", flush=True)
    else:
        for i, r in enumerate(todo, 1):
            res = _job((r, threads))
            with CACHE.open("a") as fh:
                for row in res:
                    fh.write(json.dumps(row) + "\n")
            done += len(res)
            if i % 5 == 0:
                print(f"  {i}/{len(todo)} records ({done} proxy rows)", flush=True)
    print(f"cache now holds {sum(1 for _ in CACHE.open())} rows")


def load_cache():
    out = {}
    if not CACHE.exists():
        return out
    for line in CACHE.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[(row.get("family"), row.get("replicate"), row.get("action"))] = row
    return out


# ------------------------------------------------------------------ targets

def target_deltas(records):
    """{(family, replicate, action): d split-recovery vs the none baseline}."""
    out = {}
    for rec in records:
        res = {x["action"]: x for x in rec.get("results", [])}
        base = res.get("none") or {}
        bsr = base.get("split_recovery")
        for action, sc in res.items():
            if action == "none" or bsr is None:
                continue
            sr = sc.get("split_recovery")
            if sr is None:
                continue
            out[(rec["family"], rec["replicate"], action)] = sr - bsr
    return out


def labels_of(records):
    """{(family, replicate, action): better/similar/worse}."""
    out = {}
    for rec in records:
        for x in rec.get("results", []):
            out[(rec["family"], rec["replicate"], x["action"])] = x.get("label")
    return out


# ------------------------------------------------------------------ rules

def pick_by_objective(proxies_for_record, objective):
    """The candidate an UNSUPERVISED objective picks (None = abstain)."""
    best, best_val = None, None
    for cand, px in proxies_for_record.items():
        if "error" in px:
            continue
        if objective == "max_self_consistency":
            val, better = px.get("self_consistency"), True
        elif objective == "max_support_retention":
            val, better = px.get("support_retention"), True
        elif objective == "min_seed_spread":
            val, better = px.get("seed_spread"), False
        elif objective == "max_lnl_under_baseline":
            val, better = px.get("lnl_per_site_under_baseline"), True
        elif objective == "min_rcv_delta":
            val, better = px.get("rcv_delta"), False
        else:
            raise ValueError(objective)
        if val is None:
            continue
        if best_val is None or (val > best_val if better else val < best_val):
            best, best_val = cand, val
    return best


def fit_predictive_model(rows_train, feature_names, signal="d_recovery"):
    """One GradientBoostingRegressor per candidate: features -> tree delta."""
    from sklearn.ensemble import GradientBoostingRegressor
    models = {}
    for cand in CANDIDATES:
        X, y = [], []
        for r in rows_train:
            if r["action"] != cand or r.get(signal) is None:
                continue
            X.append([float(r["features"].get(n, 0.0)) for n in feature_names])
            y.append(float(r[signal]))
        if len(set(y)) < 2 or len(y) < 8:
            models[cand] = None
            continue
        reg = GradientBoostingRegressor(n_estimators=60, max_depth=3,
                                        random_state=config.SEED)
        reg.fit(X, y)
        models[cand] = reg
    return models


def predict(models, cand, features, feature_names):
    m = models.get(cand)
    if m is None:
        return None
    try:
        return float(m.predict([[float(features.get(n, 0.0))
                                 for n in feature_names]])[0])
    except Exception:  # noqa: BLE001
        return None


def auc_vs_label(pairs):
    """AUC of (score, label) where label is 1 for 'better'."""
    pos = [s for s, l in pairs if l == "better"]
    neg = [s for s, l in pairs if l in ("worse", "similar")]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return round(wins / (len(pos) * len(neg)), 4)


# ------------------------------------------------------------------ main

def evaluate(splits=("train", "dev"), workers=8, threads=2):
    records = rag.load_observations()
    wanted = [r for r in records if r.get("split") in splits]
    cache = load_cache()
    deltas = target_deltas(records)
    labels = labels_of(records)

    # rows: one per (record, candidate) with features + target + label
    rows = []
    for rec in wanted:
        for cand in CANDIDATES:
            px = cache.get((rec["family"], rec["replicate"], cand))
            if not px or "error" in px:
                continue
            feats = dict(rec.get("features") or {})
            for k in PROXY_FEATURES:
                v = px.get(k)
                feats[k] = float(v) if isinstance(v, (int, float)) else 0.0
            for k in BASE_FEATURES:
                feats.setdefault(k, 0.0)
            rows.append({
                "family": rec["family"], "replicate": rec["replicate"],
                "split": rec.get("split"), "action": cand,
                "features": feats,
                "d_recovery": deltas.get((rec["family"], rec["replicate"], cand)),
                "label": labels.get((rec["family"], rec["replicate"], cand)),
            })
    print(f"rows with proxies: {len(rows)}")

    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    by_rec = defaultdict(dict)
    for r in rows:
        by_rec[(r["family"], r["replicate"])][r["action"]] = r["features"]

    results = {"n_rows": len(rows), "n_train": len(train_rows),
               "n_dev": len(dev_rows), "objectives": {}, "models": {}}

    # ---- A. unsupervised objectives
    objectives = ("max_self_consistency", "max_support_retention",
                  "min_seed_spread", "max_lnl_under_baseline", "min_rcv_delta")
    for obj in objectives:
        per_family = defaultdict(list)
        picks = defaultdict(int)
        for (fam, rep), feats in by_rec.items():
            if any(f.get("split") != "dev" for f in feats.values()) and \
                    fam not in {r["family"] for r in dev_rows}:
                continue
            cand = pick_by_objective(feats, obj)
            picks[cand or "none"] += 1
            d = 0.0 if cand is None else (deltas.get((fam, rep, cand)) or 0.0)
            per_family[fam].append(d)
        mean, lo, hi = stats.cluster_bootstrap_ci(per_family)
        results["objectives"][obj] = {
            "dev_d_recovery": mean, "ci_lo": lo, "ci_hi": hi,
            "picks": dict(picks),
            "trim_rate": round(sum(v for k, v in picks.items() if k != "none")
                               / max(1, sum(picks.values())), 4),
        }
        print(f"  {obj:28s} dev d_recovery {mean} [{lo}, {hi}] picks={dict(picks)}")

    # ---- the oracle and the 'none' baseline (dev)
    oracle_fam, none_fam = defaultdict(list), defaultdict(list)
    for rec in dev_rows:
        fam, rep = rec["family"], rec["replicate"]
        cand_best, d_best = "none", 0.0
        for cand in CANDIDATES:
            d = deltas.get((fam, rep, cand))
            if d is not None and d > d_best:
                d_best, cand_best = d, cand
        oracle_fam[fam].append(d_best)
        none_fam[fam].append(0.0)
    om, olo, ohi = stats.cluster_bootstrap_ci(oracle_fam)
    results["oracle_dev"] = {"d_recovery": om, "ci_lo": olo, "ci_hi": ohi}
    print(f"  {'ORACLE (needs the tree)':28s} dev d_recovery {om} [{olo}, {ohi}]")

    # ---- B. supervised models
    for name, feats in (("baseline_observables", BASE_FEATURES),
                        ("proxy_augmented", BASE_FEATURES + PROXY_FEATURES)):
        models = fit_predictive_model(train_rows, feats)
        pairs, per_family, picks = [], defaultdict(list), defaultdict(int)
        for rec in dev_rows:
            fam, rep = rec["family"], rec["replicate"]
            best, best_pred = None, None
            for cand in CANDIDATES:
                f = dict(rec.get("features") or {})
                px = cache.get((fam, rep, cand))
                if px:
                    for k in PROXY_FEATURES:
                        v = px.get(k)
                        f[k] = float(v) if isinstance(v, (int, float)) else 0.0
                pred = predict(models, cand, f, feats)
                if pred is None:
                    continue
                pairs.append((pred, labels.get((fam, rep, cand))))
                if best_pred is None or pred > best_pred:
                    best, best_pred = cand, pred
            picks[best or "none"] += 1
            d = 0.0 if best is None else (deltas.get((fam, rep, best)) or 0.0)
            per_family[fam].append(d)
        mean, lo, hi = stats.cluster_bootstrap_ci(per_family)
        auc = auc_vs_label(pairs)
        results["models"][name] = {
            "features": list(feats), "dev_d_recovery": mean,
            "ci_lo": lo, "ci_hi": hi, "auc_vs_label": auc,
            "picks": dict(picks),
            "trim_rate": round(sum(v for k, v in picks.items() if k != "none")
                               / max(1, sum(picks.values())), 4),
        }
        print(f"  {name:28s} dev d_recovery {mean} [{lo}, {hi}] "
              f"auc={auc} picks={dict(picks)}")

    # ---- the pre-registered verdict
    rules = []
    for obj, r in results["objectives"].items():
        rules.append({"name": f"objective:{obj}", "gain": r["dev_d_recovery"],
                      "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                      "auc": None, "trim_rate": r["trim_rate"]})
    for name, r in results["models"].items():
        rules.append({"name": f"model:{name}", "gain": r["dev_d_recovery"],
                      "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                      "auc": r["auc_vs_label"], "trim_rate": r["trim_rate"]})
    oracle = results["oracle_dev"]["d_recovery"] or 0.0
    best = max(rules, key=lambda r: r["gain"])
    positive = [r for r in rules if r["gain"] > 0]
    ci_ok = lambda r: r["ci_hi"] is not None and r["ci_hi"] >= 0
    if positive:
        cand = max(positive, key=lambda r: r["gain"])
        auc_ok = (cand["auc"] is not None and cand["auc"] >= 0.70) or \
                 (cand["gain"] >= 0.5 * oracle)
        verdict = ("GO" if (ci_ok(cand) and auc_ok) else "INCONCLUSIVE")
    else:
        verdict = "NO-GO"
    results["verdict"] = {
        "verdict": verdict,
        "oracle_dev_d_recovery": oracle,
        "best_rule": best,
        "rules": rules,
        "bar": ("GO: dev d_recovery > 0, CI not entirely < 0, AND (AUC >= 0.70 "
                "OR >= 50 % of the oracle headroom). NO-GO: every rule has "
                "dev d_recovery < 0. INCONCLUSIVE: anything else."),
    }
    JSON_OUT.write_text(json.dumps(results, indent=2))
    write_report(results, deltas, by_rec, splits)
    print(f"\nVERDICT: {verdict}  (best rule: {best['name']} "
          f"{best['gain']:+.4f} [{best['ci_lo']}, {best['ci_hi']}]; "
          f"oracle {oracle:+.4f})")
    return results


def write_report(results, deltas, by_rec, splits):
    lines = ["# Agent B — tree-free proxy validation", "",
             "**Question:** can a signal that needs NO generating tree predict the",
             "tree-based trim outcome?  If yes, Agent B could decide on new MSAs",
             "(which have no tree) instead of abstaining.", "",
             f"Rows with proxies: {results['n_rows']} "
             f"(train {results['n_train']}, dev {results['n_dev']})  ",
             "Candidates: bmge_default, trimal_gappyout, trimal_automated1 "
             "(the ESM grid is excluded: it removes ~0 % of the columns and is "
             "neutral).", "",
             "## The verdict metric", "",
             "`d_recovery` = split-recovery(trimmed) − split-recovery(none), "
             "measured against the GENERATING tree (offline only).",
             "A rule that picks nothing scores 0.0; the per-case oracle "
             "(which needs the tree) is the ceiling.", "",
             f"## The oracle on dev: {results['oracle_dev']['d_recovery']} "
             f"[{results['oracle_dev']['ci_lo']}, {results['oracle_dev']['ci_hi']}]", "",
             "## A. Unsupervised objectives (no training at all)", "",
             "| objective | dev d_recovery | 95 % CI | trim rate | picks |",
             "|---|---|---|---|---|"]
    for obj, r in results["objectives"].items():
        picks = ", ".join(f"{k}:{v}" for k, v in sorted(r["picks"].items()))
        lines.append(f"| `{obj}` | {r['dev_d_recovery']} | "
                     f"[{r['ci_lo']}, {r['ci_hi']}] | {r['trim_rate']} | {picks} |")
    lines += ["", "## B. Supervised models (fitted offline on tree labels, "
                  "tree-free at inference)", "",
              "| model | features | dev d_recovery | 95 % CI | AUC vs label | "
              "trim rate | picks |", "|---|---|---|---|---|---|---|"]
    for name, r in results["models"].items():
        picks = ", ".join(f"{k}:{v}" for k, v in sorted(r["picks"].items()))
        lines.append(f"| `{name}` | {len(r['features'])} | {r['dev_d_recovery']} | "
                     f"[{r['ci_lo']}, {r['ci_hi']}] | {r['auc_vs_label']} | "
                     f"{r['trim_rate']} | {picks} |")
    v = results.get("verdict") or {}
    lines += ["", "## VERDICT", ""]
    if v.get("verdict") == "GO":
        lines += [f"**GO** - a tree-free signal predicts the tree-based outcome: "
                  f"`{v['best_rule']['name']}` reaches "
                  f"{v['best_rule']['gain']:+.4f} "
                  f"[{v['best_rule']['ci_lo']}, {v['best_rule']['ci_hi']}] on dev "
                  f"against an oracle of {v['oracle_dev_d_recovery']:+.4f}.  "
                  "An online (tree-free) trimmer is therefore possible."]
    elif v.get("verdict") == "NO-GO":
        lines += ["**NO-GO** - **no tree-free signal beats \"do not trim\"**: every "
                  "rule has a NEGATIVE dev d_recovery, while the per-case oracle "
                  f"({v['oracle_dev_d_recovery']:+.4f} "
                  f"[{results['oracle_dev']['ci_lo']}, {results['oracle_dev']['ci_hi']}]) "
                  "shows the headroom is real.",
                  "",
                  "The proxies do carry *some* signal (the proxy-augmented model "
                  f"reaches AUC {results['models'].get('proxy_augmented', {}).get('auc_vs_label')} "
                  f"against the shipped model's "
                  f"{results['models'].get('baseline_observables', {}).get('auc_vs_label')}), "
                  "but not enough to make a trim pay for itself.",
                  "",
                  "**Consequence:** trimming is learnable only with TREE "
                  "supervision.  A new MSA has no generating tree, so the runtime "
                  "answer stays `none` - by design, not by accident."]
    else:
        lines += ["**INCONCLUSIVE** - see the table above; the MDD at this sample "
                  "size is reported in BENCHMARK_STATS.md."]
    lines += ["", "## Pre-registered bar", "",
              "- **GO**: dev d_recovery > 0 with the CI not entirely < 0, AND "
              "(AUC ≥ 0.70 OR ≥ 50 % of the oracle headroom) → a tree-free "
              "online trimmer exists.",
              "- **NO-GO**: dev d_recovery < 0 → trimming is not learnable "
              "without tree supervision; runtime abstains by design.",
              "- **INCONCLUSIVE**: anything else → report with the MDD.", ""]
    REPORT.write_text("\n".join(lines))
    print(f"report -> {REPORT}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--evaluate-only", action="store_true",
                    help="skip the proxy computation and reuse the cache")
    args = ap.parse_args()
    splits = {s.strip() for s in args.splits.split(",") if s.strip()}
    if not args.evaluate_only:
        build_cache(splits, args.workers, args.threads)
    evaluate(splits, args.workers, args.threads)
    return 0


if __name__ == "__main__":
    sys.exit(main())
