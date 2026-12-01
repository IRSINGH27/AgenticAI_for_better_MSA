#!/usr/bin/env python3
"""Phase 3/4 — generate Agent B's training labels from the tree pipeline.

For every family and replicate:
  1. simulate sequences on the family's scaled tree (AliSim) -> generated_seqs/
  2. let the frozen Agent A align them                       -> the input MSA
  3. apply every candidate trimming strategy                -> candidate MSAs
  4. infer a tree per candidate and score it against the scaled tree
  5. label better / similar / worse relative to the "none" baseline

Everything is tree-based: no BAliBASE alignment, no reference alignment, no
ground truth beyond the *generating* tree (used only for labelling).

Records are appended to Agent B's own RAG store
(agent_b/rag_store/trim_observations.jsonl) and can be re-used for training.
"""
import argparse
import json
import pathlib
import statistics
import sys
import time
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from agent_b.scripts import (config, features as feat_mod, rag, simulate,  # noqa: E402
                              tree_eval, trees)

# the 5 coarse actions (the catalogue the learner scores individually)
CANDIDATES = ["none", "trimal_gappyout", "trimal_automated1", "bmge_default",
               "esm_trim"]


def build_records(family: str, replicate: int, scaled_newick: str,
                  threads: int = 8, epsilon: float = 0.002,
                  n_seeds: int = 3) -> dict | None:
    """One record: every candidate's scores + the labels + the features."""
    aln = simulate.simulate_alignment(scaled_newick, length=300,
                                      indel_rate=0.1,
                                      seed=config.SEED + replicate)
    if not aln:
        return None
    # keep the simulated files with the family (the documented layout)
    fam = trees.ensure_skeleton(family)
    (fam / "generated_msa" / f"sim_{replicate}.afa").write_text(aln)
    (fam / "generated_seqs" / f"sim_{replicate}.fasta").write_text(
        simulate.strip_gaps(aln))

    floor = tree_eval.noise_floor(aln, scaled_newick,
                                  seeds=tuple(range(1, n_seeds + 1)),
                                  threads=threads)
    scores = {}
    for cand in CANDIDATES:
        t0 = time.time()
        sc = tree_eval.score_action(aln, scaled_newick, cand,
                                    fasta_text=aln, threads=threads)
        sc["runtime_s"] = round(time.time() - t0, 2)
        scores[cand] = sc
    labels = tree_eval.label_candidates(scores, epsilon=epsilon, floor=floor)
    f = feat_mod.alignment_features(aln)
    rec = {
        "family": family,
        "replicate": replicate,
        "split": "train",              # split assignment is done by the trainer
        "features": {k: v for k, v in f.items() if isinstance(v, (int, float))},
        "noise_floor": floor,
        "results": [{"action": c, **{k: v for k, v in scores[c].items()},
                     **labels[c]} for c in CANDIDATES],
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default="", help="comma list (default: all)")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--length", type=int, default=300)
    ap.add_argument("--indel-rate", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epsilon", type=float, default=0.002)
    ap.add_argument("--split", default="train", choices=["train", "dev", "test"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    fams = trees.load_families(require_tree=True)
    if args.families:
        wanted = {f.strip() for f in args.families.split(",")}
        fams = [f for f in fams if f["family"] in wanted]
    if not fams:
        print("no families with a tree under trainingTrees/ "
              "(see trainingTrees/README.md) — nothing to do")
        return 0

    print(f"families: {len(fams)} | replicates: {args.replicates} | "
          f"candidates: {len(CANDIDATES)}")
    n_written = 0
    for f in fams:
        fam = f["family"]
        # scale + subsample the family's tree once (the scaled tree is the
        # reference for every replicate of that family)
        try:
            import dendropy
            t = dendropy.Tree.get_from_string(f["newick"], schema="newick")
        except Exception as e:  # noqa: BLE001
            print(f"  {fam}: cannot parse tree ({e}) -> skipped")
            continue
        scaled = simulate.scale_tree(t, 1.0)
        scaled_newick = scaled.newick
        trees.write_scaled_tree(fam, scaled_newick)
        for rep in range(args.replicates):
            if args.dry_run:
                print(f"  {fam} rep{rep}: would simulate + score "
                      f"{len(CANDIDATES)} candidates")
                continue
            rec = build_records(fam, rep, scaled_newick,
                                threads=args.threads, epsilon=args.epsilon)
            if rec is None:
                print(f"  {fam} rep{rep}: simulation failed -> skipped")
                continue
            rec["split"] = args.split
            rag.add_observation(rec)
            n_written += 1
            labs = [r["label"] for r in rec["results"]]
            print(f"  {fam} rep{rep}: " + ", ".join(
                f"{r['action']}={r['label']}" for r in rec["results"]))
    print(f"\nrecords written: {n_written} -> {rag.store_path()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
