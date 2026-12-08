#!/usr/bin/env python3
"""Re-label the stored records with the tuned composite (no re-alignment).

Everything needed is already in the RAG store: per candidate `nrf`,
`d_mantel`, `split_recovery`, `loglik_per_site` and the column counts.  This
script

  1. recomputes the NOISE FLOOR for the tuned composite (the stored floor was
     measured with the old geometric-mean formula): 3 IQ-TREE runs per record
     on the *baseline* alignment, no trimming, no ESM
  2. recomputes each candidate's composite and labels it with the TREE-LEVEL
     rule (better = the trimmed tree moved closer to the reference beyond the
     noise band); the log-likelihood is reported as a diagnostic
  3. adds the "deleted-column likelihood": how much fit the trim threw away
  4. rewrites the store idempotently
"""
import argparse
import concurrent.futures as cf
import json
import pathlib
import sys
import time
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from agent_b.scripts import config, rag  # noqa: E402
from agent_b.scripts.tree_eval import composite_score, noise_floor  # noqa: E402


def _one_record(args):
    rec, weight, form, epsilon, threads, source = args
    fam, rep = rec.get("family"), rec.get("replicate")
    # which alignment was trimmed: Agent A's own alignment (the production
    # case) or the TRUE simulated MSA (the "ideal alignment" arm)
    prefix = "agentA" if source == "agent_a" else "sim"
    aln_path = (config.AGENT_B_DIR.parent / "trainingTrees" / fam / "generated_msa" /
                f"{prefix}_{rep}.afa")
    ref_path = (config.AGENT_B_DIR.parent / "trainingTrees" / fam /
                "generated_tree" / "reference.nwk")
    if not aln_path.exists() or not ref_path.exists():
        return rec, None
    try:
        floor = noise_floor(aln_path.read_text(), ref_path.read_text(),
                            seeds=(1, 2, 3), threads=threads)
    except Exception as e:  # noqa: BLE001
        print(f"  {fam} rep{rep}: noise floor failed: {e}")
        return rec, None
    return rec, floor


def relabel(rec, floor, weight, form, epsilon):
    """New composites, tree-level labels, lnL diagnostics."""
    res = {x["action"]: x for x in rec.get("results", [])}
    base = res.get("none")
    if not base:
        return rec
    band = float((floor or {}).get("composite_spread") or 0.0)
    base_comp = composite_score(base.get("nrf"), base.get("d_mantel"),
                                w=weight, form=form)
    n_all = base.get("columns_out") or 0
    ll_all = (base.get("loglik_per_site") or 0.0) * n_all
    new_results = []
    for sc in rec.get("results", []):
        sc = dict(sc)
        sc.pop("composite_strict", None)
        comp = composite_score(sc.get("nrf"), sc.get("d_mantel"),
                              w=weight, form=form)
        sc["composite"] = comp
        sc["composite_weight"] = weight
        if sc["action"] == "none":
            base_comp = comp
            new_results.append(sc)
            continue
        d_comp = round(comp - base_comp, 8)
        d_ll = sc.get("dlnl_site")
        label = ("better" if d_comp < -band else
                 "worse" if d_comp > band else "similar")
        # how much fit did the trim throw away?  (negative = it deleted
        # well-fitting columns)
        n_out = sc.get("columns_out") or 0
        ll_kept = (sc.get("loglik_per_site") or 0.0) * n_out
        deleted_ll = round(ll_all - ll_kept, 4)
        sc["d_composite"] = d_comp
        sc["label"] = label
        sc["noise_band"] = band
        sc["epsilon"] = epsilon
        sc["deleted_column_loglik"] = deleted_ll
        sc["lnl_diagnostic"] = ("signal destroyed" if d_ll is not None
                                and d_ll < -epsilon else
                                ("signal preserved" if d_ll is not None
                                 and d_ll > epsilon else "n/a"))
        new_results.append(sc)
    out = dict(rec)
    out["results"] = new_results
    out["noise_floor"] = floor
    out["relabelled"] = datetime.now().isoformat(timespec="seconds")
    out["composite"] = {"weight": weight, "form": form}
    # Backfill the top-level RAG outcome (which action maximised the TREE
    # gain here, and by how much) so `rag.rag_features` sees real numbers.
    # d_recovery is split-recovery based and independent of the composite.
    base_sr = base.get("split_recovery")
    best_action, best_gain = "none", 0.0
    if base_sr is not None:
        for sc in new_results:
            if sc["action"] == "none":
                continue
            sr = sc.get("split_recovery")
            if sr is None:
                continue
            d_rec = sr - base_sr
            if d_rec > best_gain:
                best_gain, best_action = d_rec, sc["action"]
    if best_gain <= 0.0:
        best_action, best_gain = "none", 0.0
    out["action"] = best_action
    out["gain"] = round(best_gain, 6)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weight", type=float, default=0.8)
    ap.add_argument("--input", default="agent_a", choices=["agent_a", "sim"],
                    help="which alignment the trims were applied to: Agent A's "
                         "alignment (production case) or the true simulated MSA")
    ap.add_argument("--form", default="sum", choices=["sum", "geo"])
    ap.add_argument("--epsilon", type=float, default=0.002)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    records = rag.load_observations()
    if not records:
        print("no records — run the labels stage first")
        return 1
    print(f"records: {len(records)} | weight {args.weight} form {args.form}")

    t0 = time.time()
    jobs = [(r, args.weight, args.form, args.epsilon, args.threads, args.input)
            for r in records]
    out_records = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (rec, floor) in enumerate(ex.map(_one_record, jobs), 1):
            out_records.append(relabel(rec, floor, args.weight, args.form,
                                      args.epsilon))
            if i % 25 == 0:
                print(f"  {i}/{len(records)} ({time.time()-t0:.0f}s)", flush=True)

    # rewrite the store
    path = rag.store_path()
    with open(path, "w") as fh:
        for r in out_records:
            fh.write(json.dumps(r) + "\n")

    import collections
    mix = collections.Counter()
    for r in out_records:
        for x in r.get("results", []):
            mix[(x["action"], x.get("label"))] += 1
    print("\nnew label mix:")
    for (action, label), n in sorted(mix.items(), key=lambda kv: -kv[1]):
        if label:
            print(f"  {action:20s} {label:8s} {n:4d}")
    print(f"\nrewrote {path} ({len(out_records)} records) in {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
