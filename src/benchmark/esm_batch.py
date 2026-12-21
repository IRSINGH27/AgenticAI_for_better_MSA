#!/usr/bin/env python3
"""P2b: persistent ESM batch worker — same rows as sweep.py --stage esm, but
one process and one model load for the whole shard instead of one process
(and one ESM-2 load) per row.

Why: sweep.py spawns `sweep.py --_esm[_post]` per row, so every row paid
torch import + ESM-2 load (~20s) and the trim@esm2 step re-ran the whole ESM
alignment a second time. This worker keeps the model resident, caches the
residue embeddings per case, and reuses the esm2 alignment for its trim.

Rows are written to the same results/sweep.jsonl with the same schema
(sweep.row_for), so learn_policy.py / evaluate.py need no changes.

  python esm_batch.py --dataset bali3 --actions esm_post
  python esm_batch.py --dataset bali3 --actions esm2 --actions trim
  python esm_batch.py --dataset bali3 --actions esm_post --shard 0 --nshards 3
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

import sweep  # noqa: E402  (row_for, score, DATA/RESULTS paths)


def load_done(path: pathlib.Path) -> set:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r.get("dataset"), r.get("case"), r.get("action"),
                      r.get("strategy"), r.get("base")))
    return done


def cached_embeddings(text: str):
    """Per-case residue embeddings, computed once and reused by both bases."""
    from shared.protein_embeddings import compute_residue_embeddings
    key = hashlib.sha1(text.encode()).hexdigest()
    cached = getattr(cached_embeddings, "_cache", None)
    if cached is None:
        cached = {}
        cached_embeddings._cache = cached
    if key not in cached:
        cached.clear()                     # one case resident at a time
        cached[key] = compute_residue_embeddings(text)
    return cached[key]


def emit(fh, row: dict) -> None:
    fh.write(json.dumps(row) + "\n")
    fh.flush()


def run_case(dataset: str, case: str, actions: list, done: set, fh,
              timeout: float) -> None:
    in_path = sweep.DATA / dataset / "in" / case
    ref_path = sweep.DATA / dataset / "ref" / case
    if not in_path.exists():
        return
    fasta_text = in_path.read_text()
    ref_text = ref_path.read_text()

    # --- esm2: de-novo ESM alignment (also reused by the trim step)
    esm_aln = None
    if "esm2" in actions:
        key = (dataset, case, "esm2", "local", None)
        if key not in done:
            from agent_a.align.esm_aligner import run_esm_alignment
            t0 = time.time()
            try:
                aln = run_esm_alignment(fasta_text, {"strategy": "local"})
                err = None if aln and ">" in aln else "empty alignment"
            except Exception as e:  # noqa: BLE001
                aln, err = "", f"{type(e).__name__}: {e}"
            emit(fh, sweep.row_for(dataset, case, "esm2", "local", None, aln,
                                   ref_text, round(time.time() - t0, 2), err))
            if not err:
                esm_aln = aln

    # --- esm_post: ESM gap refinement on top of the cheap bases
    if "esm_post" in actions:
        from agent_a.align.esm_analysis import run_esm_analysis
        for b in sweep.ESM_POST_BASES:
            key = (dataset, case, "esm_post", "", b)
            if key in done:
                continue
            base_aln, _, err0 = sweep.align_text(b, fasta_text, timeout)
            if err0:
                continue
            t0 = time.time()
            try:
                res = run_esm_analysis(fasta_text=fasta_text, alignment=base_aln,
                                       refine_gaps_flag=True, alpha=2.0,
                                       report=False)
                aln = res.get("final_alignment") or ""
                err = None if aln else "esm_post returned no final_alignment"
            except Exception as e:  # noqa: BLE001
                aln, err = "", f"{type(e).__name__}: {e}"
            emit(fh, sweep.row_for(dataset, case, "esm_post", "", b, aln,
                                   ref_text, round(time.time() - t0, 2), err))

    # --- trim after esm2 (gentle) — reuses the alignment computed above
    if "trim" in actions:
        key = (dataset, case, "trim", "-gappyout", "esm2:local")
        if key not in done:
            if esm_aln is None:
                from agent_a.align.esm_aligner import run_esm_alignment
                try:
                    esm_aln = run_esm_alignment(fasta_text, {"strategy": "local"})
                except Exception:  # noqa: BLE001
                    esm_aln = None
            if esm_aln:
                aln, rt, err = sweep.trim_text(esm_aln, "-gappyout")
                emit(fh, sweep.row_for(dataset, case, "trim", "-gappyout",
                                       "esm2:local", aln, ref_text,
                                       rt or 0.0, err))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bali3")
    ap.add_argument("--actions", action="append",
                    choices=["esm2", "esm_post", "trim"],
                    help="repeatable; default esm_post only")
    ap.add_argument("--cases", type=int, default=120,
                    help="stratified subset size (same sampler as sweep.py)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--warm", action="store_true",
                    help="load the ESM-2 model before the first case")
    args = ap.parse_args()

    actions = args.actions or ["esm_post"]
    cases = sweep.select_cases(args.dataset, ["train", "dev"], args.cases)
    if args.nshards > 1:
        cases = cases[args.shard::args.nshards]

    done = load_done(sweep.SWEEP_LOG)
    if args.warm:
        from shared.protein_embeddings import _load_model
        t0 = time.time()
        _load_model()
        print(f"model warm ({time.time()-t0:.1f}s)", flush=True)

    sweep.RESULTS.mkdir(exist_ok=True)
    with open(sweep.SWEEP_LOG, "a") as fh:
        for i, case in enumerate(cases, 1):
            t0 = time.time()
            try:
                run_case(args.dataset, case, actions, done, fh, args.timeout)
            except Exception as e:  # noqa: BLE001
                print(f"  fail {case}: {type(e).__name__}: {e}", flush=True)
            print(f"[{i}/{len(cases)}] {case} ({time.time()-t0:.1f}s)", flush=True)
    print("BATCH_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
