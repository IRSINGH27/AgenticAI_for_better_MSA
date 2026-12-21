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
sys.path.insert(0, str(HERE.parents[1]))

from agent_b.core import (config, features as feat_mod, simulate,  # noqa: E402
                          splits, tree_eval, trees)
from agent_b.runtime import rag

# the candidate catalogue: the 4 coarse strategies + the ESM trimmer's
# threshold GRID (gap threshold x importance quantile).  The ESM parameters
# are learned candidates rather than hand-set constants -- the hand-set rule
# removed 0 % of the columns in the pilot.
CANDIDATES = [
    "none", "trimal_gappyout", "trimal_automated1", "bmge_default",
] + [f"esm_trim_g{g}_q{q}" for g in (30, 50, 70) for q in (10, 25, 40)]


def run_agent_a(seqs_path, out_path, policy: str = "learned") -> str:
    """Let the frozen Agent A align the simulated sequences.

    `--policy learned` is deterministic (no LLM) and still uses Agent A's
    BAliBASE-learned policy — the BAliBASE knowledge stays on Agent A's side;
    Agent B only sees the resulting alignment.
    """
    import subprocess
    here = pathlib.Path(__file__).resolve().parent.parent.parent
    cmd = ["conda", "run", "-n", config.AI_ENV,
           str(here / "benchmark" / "pipeline_case.py"),
           "--fasta", str(seqs_path), "--out", str(out_path),
           "--policy", policy]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0 or not out_path.exists():
        return ""
    try:
        payload = json.loads(out_path.read_text())
    except (OSError, json.JSONDecodeError):
        return ""
    return payload.get("alignment") or ""


def build_records(family: str, replicate: int, scaled_newick: str,
                  threads: int = 8, epsilon: float = 0.002,
                  n_seeds: int = 3, length: int = 300,
                  indel_rate: float = 0.1, use_agent_a: bool = True) -> dict | None:
    """One record: every candidate's scores + the labels + the features."""
    fam = trees.ensure_skeleton(family)
    sim_path = fam / "generated_msa" / f"sim_{replicate}.afa"
    seqs_path = fam / "generated_seqs" / f"sim_{replicate}.fasta"
    # deterministic (fixed seed) -> reuse what a previous run produced
    if sim_path.exists() and seqs_path.exists():
        aln = sim_path.read_text()
    else:
        aln = simulate.simulate_alignment(scaled_newick, length=length,
                                          indel_rate=indel_rate,
                                          seed=config.SEED + replicate)
        if not aln:
            return None
        sim_path.write_text(aln)
        seqs_path.write_text(simulate.strip_gaps(aln))

    # the trimming input is AGENT A's alignment of the simulated sequences
    input_aln = aln
    agent_afa = fam / "generated_msa" / f"agentA_{replicate}.afa"
    if use_agent_a:
        if agent_afa.exists():                 # reuse the frozen Agent A run
            agent_aln = agent_afa.read_text()
        else:
            out_json = fam / "generated_msa" / f"agentA_{replicate}.json"
            agent_aln = run_agent_a(seqs_path, out_json)
            if agent_aln:
                agent_afa.write_text(agent_aln)
        if agent_aln:
            input_aln = agent_aln

    floor = tree_eval.noise_floor(input_aln, scaled_newick,
                                  seeds=tuple(range(1, n_seeds + 1)),
                                  threads=threads)
    scores = {}
    for cand in CANDIDATES:
        t0 = time.time()
        sc = tree_eval.score_action(input_aln, scaled_newick, cand,
                                    fasta_text=seqs_path.read_text(),
                                    threads=threads)
        sc["runtime_s"] = round(time.time() - t0, 2)
        scores[cand] = sc
    labels = tree_eval.label_candidates(scores, epsilon=epsilon, floor=floor)
    f = feat_mod.alignment_features(input_aln)
    # Top-level outcome for the RAG block: which action would have maximised
    # the TREE gain here, and how big that gain was.  `rag.rag_features` reads
    # exactly these two fields; without them the RAG block is degenerate
    # (gain always 0.0, trim rate always 1.0).
    best_action, best_gain = "none", 0.0
    base_rec = scores["none"].get("split_recovery")
    if base_rec is not None:
        for cand, sc in scores.items():
            if cand == "none":
                continue
            sr = sc.get("split_recovery")
            if sr is None:
                continue
            d_rec = sr - base_rec
            if d_rec > best_gain:
                best_gain, best_action = d_rec, cand
    if best_gain <= 0.0:
        best_action, best_gain = "none", 0.0
    rec = {
        "family": family,
        "replicate": replicate,
        "split": "train",              # split assignment is done by the trainer
        "features": {k: v for k, v in f.items() if isinstance(v, (int, float))},
        "action": best_action,
        "gain": round(best_gain, 6),
        "noise_floor": floor,
        "results": [{"action": c, **{k: v for k, v in scores[c].items()},
                     **labels[c]} for c in CANDIDATES],
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    return rec


def _one_family(job):
    """Worker: all replicates of one family (families are independent)."""
    (fam, scaled_newick, replicates, threads, epsilon, n_seeds, length,
     indel_rate, use_agent_a, split, difficulty) = job
    out = []
    for rep in range(replicates):
        rec = build_records(fam, rep, scaled_newick, threads=threads,
                           epsilon=epsilon, n_seeds=n_seeds, length=length,
                           indel_rate=indel_rate, use_agent_a=use_agent_a)
        if rec is None:
            continue
        rec["split"] = split
        rec["difficulty"] = difficulty
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families", default="", help="comma list (default: all)")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--length", type=int, default=300)
    ap.add_argument("--indel-rate", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--epsilon", type=float, default=0.002)
    ap.add_argument("--split", default="auto",
                    choices=["auto", "train", "dev", "test"],
                    help="auto = family-level split (deterministic)")
    ap.add_argument("--no-agent-a", action="store_true",
                    help="trim the simulated MSA directly (skips Agent A)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel workers over families (families are independent)")
    ap.add_argument("--splits", default="train,dev",
                    help="only label these splits; 'test' is generated after "
                         "the model is frozen")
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

    split_of = splits.assign([f["family"] for f in fams])
    difficulty = {}
    print(f"families: {len(fams)} | replicates: {args.replicates} | "
          f"candidates: {len(CANDIDATES)}")
    print("family splits: " + ", ".join(
        f"{k}:{v}" for k, v in sorted(split_of.items())))
    wanted_splits = {x.strip() for x in args.splits.split(",") if x.strip()}
    n_written = 0
    jobs = []
    for f in fams:
        fam = f["family"]
        if split_of[fam] not in wanted_splits:
            continue
        try:
            import dendropy
            t = dendropy.Tree.get_from_string(f["newick"], schema="newick")
        except Exception as e:  # noqa: BLE001
            print(f"  {fam}: cannot parse tree ({e}) -> skipped")
            continue
        # the tree's OWN rates (no calibration): the pilot keeps the source
        # divergence, and the difficulty is recorded for the report
        scaled_newick = trees.to_newick(t)
        trees.write_reference_tree(fam, scaled_newick)
        diff = simulate.tree_difficulty(t)
        difficulty[fam] = diff
        if args.dry_run:
            print(f"  {fam}: would simulate + score {len(CANDIDATES)} candidates "
                  f"x {args.replicates} replicates")
            continue
        jobs.append((fam, scaled_newick, args.replicates, args.threads,
                     args.epsilon, 3, args.length, args.indel_rate,
                     not args.no_agent_a, split_of[fam], diff))

    def _emit(records):
        nonlocal n_written
        for rec in records:
            rag.add_observation(rec)
            n_written += 1
            print(f"  {rec['family']} rep{rec['replicate']}: " + ", ".join(
                f"{r['action']}={r['label']}" for r in rec["results"]), flush=True)

    if args.workers > 1 and jobs:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for records in ex.map(_one_family, jobs):
                _emit(records)
    else:
        for job in jobs:
            _emit(_one_family(job))
    print(f"\nrecords written: {n_written} -> {rag.store_path()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
