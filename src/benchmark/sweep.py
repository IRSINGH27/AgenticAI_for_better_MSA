#!/usr/bin/env python3
"""P2: action sweep — score every tool/param/strategy against SP/TC, NO LLM.

For each case it runs cheap aligners, derives gentle trims from their outputs,
and (in the esm stage) ESM-2 alignment / ESM post-correction — scoring every
result with the ground-truth SP/TC scorer. This is the supervised training set
for learn_policy.py.

Actions
  cheap stage (all cases, seconds each):
    mafft:--auto | --localpair | --globalpair | --genafpair | --retree 1
    muscle:align
    trim            (base=-gappyout / -automated1 applied to the 3 best bases)
  esm stage (stratified subset, GPU):
    esm2:local
    esm_post        (ESM gap refine on top of mafft:--auto / muscle:align)
    esm2:local + trim

Rows -> results/sweep.jsonl:
  {dataset, case, class, base_case, action, strategy, base,
   sp, tc, gap_fraction, alignment_length, runtime_s, error}

Defaults to split train+dev only (test stays untouched until evaluate.py).

Usage:
  python sweep.py --stage cheap                 # 386 -> train/dev cases
  python sweep.py --stage esm --esm-cases 120   # stratified subset
  python sweep.py --stage cheap --limit 5       # smoke test
  resume: rerun, existing (case, action) rows are skipped
"""
import argparse
import json
import pathlib
import random
import sys
import tempfile

from dataset_roles import assert_learnable
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "scripts"
DATA = HERE / "data" / "bench1.0"
RESULTS = HERE / "results"
SWEEP_LOG = RESULTS / "sweep.jsonl"
SPLIT_OUT = RESULTS / "split.json"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from bench_runner import AI_PY, bench_env, run_subprocess  # noqa: E402
from labels import balibase_class, base_case  # noqa: E402

MAFFT_ACTIONS = [
    ("mafft:--auto", "--auto"),
    ("mafft:--localpair", "--localpair"),
    ("mafft:--globalpair", "--globalpair"),
    ("mafft:--genafpair", "--genafpair"),
    ("mafft:--retree 1", "--retree 1"),
    # affine gap-penalty variants: same algorithm, different penalties
    ("mafft:--auto|--op 2 --ep 0.123", "--auto"),
    ("mafft:--localpair|--op 2 --ep 0.123", "--localpair"),
    ("mafft:--globalpair|--op 2 --ep 0.123", "--globalpair"),
    ("mafft:--genafpair|--op 2 --ep 0.123", "--genafpair"),
]
MUSCLE_ACTIONS = [
    ("muscle:align", "align"),
    ("muscle:super5", "super5"),
]
TRIM_BASES = ["mafft:--auto", "mafft:--localpair", "muscle:align"]
TRIM_STRATEGIES = ["-gappyout", "-automated1"]  # gentle only — indels must survive
ESM_POST_BASES = ["mafft:--auto", "muscle:align"]


# ----------------------------------------------------------------- primitives

def split_action(kind: str):
    """Split an action name into (tool, strategy, extra_args).

    "mafft:--auto|--op 2 --ep 0.123" -> ("mafft", "--auto", "--op 2 --ep 0.123")
    "muscle:super5"                  -> ("muscle", "super5", "")
    The strategy string (including the "|extra" part) is also the row key,
    so every parameter variant is a distinct action in the sweep.
    """
    from agent_a.core.extra_args import split_selection
    return split_selection(kind)


def align_text(kind: str, fasta_text: str, timeout: float) -> tuple:
    """Return (alignment, runtime_s, error). kind = action name."""
    t0 = time.time()
    try:
        tool, strategy, extra = split_action(kind)
        if tool == "mafft":
            from agent_a.align.msa_runner import run_msa
            params = {"strategy": strategy}
            if extra:
                params["extra_args"] = extra
            aln = run_msa(fasta_text, params)
        elif tool == "muscle":
            from agent_a.align.muscle_runner import run_muscle
            aln = run_muscle(fasta_text, {"algorithm": strategy})
        else:
            raise ValueError(f"unknown align kind {kind}")
        if not aln or ">" not in aln:
            return "", round(time.time() - t0, 2), "empty alignment"
        return aln, round(time.time() - t0, 2), None
    except Exception as e:  # noqa: BLE001
        return "", round(time.time() - t0, 2), f"{type(e).__name__}: {e}"


def trim_text(aln: str, strategy: str) -> tuple:
    t0 = time.time()
    try:
        from agent_a.align.trimal_runner import run_trimal
        out = run_trimal(aln, {"strategy": strategy})
        if not out or ">" not in out:
            return "", round(time.time() - t0, 2), "empty trim output"
        return out, round(time.time() - t0, 2), None
    except Exception as e:  # noqa: BLE001
        return "", round(time.time() - t0, 2), f"{type(e).__name__}: {e}"


def _ai_runner(mode: str, fasta_path: str, aln_in: str | None, timeout: float) -> tuple:
    """Run esm2 / esm_post under the AI env via this file's internal mode."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        out_path = fh.name
    cmd = [AI_PY, str(pathlib.Path(__file__).resolve()), f"--{mode}",
           "--fasta", fasta_path, "--out", out_path]
    if aln_in is not None:
        aln_file = out_path + ".in.fa"
        pathlib.Path(aln_file).write_text(aln_in)
        cmd += ["--aln", aln_file]
    t0 = time.time()
    r = run_subprocess(cmd, timeout=timeout, env=bench_env())
    runtime = round(time.time() - t0, 2)
    try:
        payload = json.loads(pathlib.Path(out_path).read_text())
    except Exception:  # noqa: BLE001
        payload = {"alignment": "", "error": f"no output rc={r['returncode']}: "
                                              f"{r['stderr'][-300:]}"}
    for p in (out_path, out_path + ".in.fa"):
        pathlib.Path(p).unlink(missing_ok=True)
    return payload.get("alignment", ""), payload.get("error"), runtime


def internal_esm(mode: str, fasta_path: str, aln_path: str | None, out_path: str) -> int:
    """Internal per-case worker run under the AI env (torch/transformers)."""
    payload: dict = {}
    t0 = time.time()
    try:
        fasta_text = pathlib.Path(fasta_path).read_text()
        if mode == "_esm":
            from agent_a.align.esm_aligner import run_esm_alignment
            aln = run_esm_alignment(fasta_text, {"strategy": "local"})
            payload = {"alignment": aln}
        else:  # _esm_post
            from agent_a.align.esm_analysis import run_esm_analysis
            aln = pathlib.Path(aln_path).read_text() if aln_path else ""
            res = run_esm_analysis(fasta_text=fasta_text, alignment=aln,
                                   refine_gaps_flag=True, alpha=2.0,
                                   report=False)
            payload = {"alignment": res.get("final_alignment") or ""}
            if not payload["alignment"]:
                payload["error"] = "esm_post returned no final_alignment"
    except Exception as e:  # noqa: BLE001
        payload = {"alignment": "", "error": f"{type(e).__name__}: {e}"}
    payload["runtime_s"] = round(time.time() - t0, 2)
    pathlib.Path(out_path).write_text(json.dumps(payload))
    return 0 if not payload.get("error") else 1


# -------------------------------------------------------------------- scoring

def score(aln: str, ref_text: str) -> dict:
    import sp_tc
    from agent_a.core.extended_metrics import compute_extended_metrics
    out = sp_tc.score(aln, ref_text, mask_lowercase=True)
    em = compute_extended_metrics(aln)
    out["gap_fraction"] = em.get("gap_fraction")
    out["alignment_length"] = em.get("alignment_length")
    return out


# ------------------------------------------------------------------ main sweep

def load_done(path: pathlib.Path = SWEEP_LOG) -> set:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                done.add((r.get("dataset"), r.get("case"), r.get("action"),
                          r.get("strategy"), r.get("base")))
            except json.JSONDecodeError:
                continue
    return done


def select_cases(dataset: str, split_names: list, limit: int | None) -> list:
    if split_names == ["all"]:
        ids = (DATA / dataset / "info" / "ids.txt").read_text().splitlines()
        cases = [c.strip() for c in ids if c.strip()]
    else:
        if not SPLIT_OUT.exists():
            sys.exit("results/split.json missing — run split.py first")
        split = json.loads(SPLIT_OUT.read_text()).get(dataset)
        if not split:
            sys.exit(f"no split for {dataset} — run split.py --dataset {dataset}")
        cases = sorted({c for s in split_names for c in split["groups"][s]})
    return cases[:limit] if limit else cases


def stratified_sample(cases: list, k: int, seed: int = 42) -> list:
    """Even sample across balibase classes (for the ESM stage)."""
    by_class: dict = {}
    for c in cases:
        by_class.setdefault(balibase_class(c) or "none", []).append(c)
    rng = random.Random(seed)
    for v in by_class.values():
        rng.shuffle(v)
    out: list = []
    per = max(1, k // max(1, len(by_class)))
    for cls in sorted(by_class):
        out.extend(by_class[cls][:per])
    # top up / trim to k
    if len(out) < k:
        extra = [c for v in by_class.values() for c in v if c not in out]
        out.extend(extra[: k - len(out)])
    return sorted(out[:k])


def row_for(dataset: str, case: str, action: str, strategy: str, base: str | None,
            aln: str, ref_text: str, runtime: float, error: str | None) -> dict:
    row = {
        "dataset": dataset, "case": case, "class": balibase_class(case),
        "base_case": base_case(case), "action": action, "strategy": strategy,
        "base": base, "sp": None, "tc": None, "gap_fraction": None,
        "alignment_length": None, "runtime_s": runtime, "error": error,
    }
    if aln and not error:
        try:
            row.update(score(aln, ref_text))
        except Exception as e:  # noqa: BLE001
            row["error"] = f"score {type(e).__name__}: {e}"
    return row


def run_case(dataset: str, case: str, stages: list, timeout: float,
             done: set, out) -> tuple:
    in_path = DATA / dataset / "in" / case
    ref_path = DATA / dataset / "ref" / case
    if not in_path.exists() or not ref_path.exists():
        return 0, 1
    fasta_text = in_path.read_text()
    ref_text = ref_path.read_text()
    n_ok = n_err = 0

    def emit(row: dict):
        nonlocal n_ok, n_err
        out.write(json.dumps(row) + "\n")
        out.flush()
        if row.get("error") or row.get("sp") is None:
            n_err += 1
            print(f"  FAIL {case} {row['action']} {row['strategy']}: "
                  f"{str(row.get('error'))[:100]}")
        else:
            n_ok += 1
            print(f"  ok   {case}: {row['action']}{row['strategy']} "
                  f"base={row['base'] or '-'} SP={row['sp']:.3f} "
                  f"TC={row['tc']:.3f} gap={row['gap_fraction']:.3f} "
                  f"({row['runtime_s']}s)")

    def has(key) -> bool:
        return key in done

    bases: dict = {}  # action name -> alignment

    # ---- cheap aligners
    if "cheap" in stages:
        for name, _flag in MAFFT_ACTIONS + MUSCLE_ACTIONS:
            key = (dataset, case, name.split(":", 1)[0], name.split(":", 1)[1], None)
            if has(key):
                continue
            aln, rt, err = align_text(name, fasta_text, timeout)
            emit(row_for(dataset, case, name.split(":", 1)[0],
                         name.split(":", 1)[1], None, aln, ref_text, rt, err))
            if not err:
                bases[name] = aln

        # ---- gentle trims derived from cached base alignments
        for b in TRIM_BASES:
            base_aln = bases.get(b)
            if base_aln is None:  # cached run this session? no -> skip if not done
                if has((dataset, case, "trim", TRIM_STRATEGIES[0], b)):
                    continue
                aln0, _, err0 = align_text(b, fasta_text, timeout)
                if err0:
                    continue
                base_aln = aln0
            for strat in TRIM_STRATEGIES:
                key = (dataset, case, "trim", strat, b)
                if has(key):
                    continue
                t0 = time.time()
                aln, rt, err = trim_text(base_aln, strat)
                emit(row_for(dataset, case, "trim", strat, b, aln, ref_text,
                             rt if rt else round(time.time() - t0, 2), err))

    # ---- esm stage (GPU)
    if "esm" in stages:
        key = (dataset, case, "esm2", "local", None)
        if not has(key):
            aln, err, rt = _ai_runner("_esm", str(in_path), None, timeout)
            emit(row_for(dataset, case, "esm2", "local", None, aln, ref_text, rt, err))
        esm_aln = None

        for b in ESM_POST_BASES:
            key = (dataset, case, "esm_post", "", b)
            if has(key):
                continue
            base_aln = bases.get(b)
            if base_aln is None:
                base_aln, _, err0 = align_text(b, fasta_text, timeout)
                if err0:
                    continue
            aln, err, rt = _ai_runner("_esm_post", str(in_path), base_aln, timeout)
            emit(row_for(dataset, case, "esm_post", "", b, aln, ref_text, rt, err))

        # trim after esm2 (gentle)
        key = (dataset, case, "trim", "-gappyout", "esm2:local")
        if not has(key):
            esm_aln, err, _ = _ai_runner("_esm", str(in_path), None, timeout)
            if not err and esm_aln:
                aln, rt, terr = trim_text(esm_aln, "-gappyout")
                emit(row_for(dataset, case, "trim", "-gappyout", "esm2:local",
                             aln, ref_text, rt, terr))

    return n_ok, n_err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bali3")
    ap.add_argument("--stage", choices=["cheap", "esm", "all"], default="cheap")
    ap.add_argument("--split", default="train,dev",
                    help="train,dev | train | test | all (comma list)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--esm-cases", type=int, default=120,
                    help="stratified sample size for the esm stage")
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--force", action="store_true")
    # internal workers
    ap.add_argument("--_esm", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--_esm_post", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--fasta", help=argparse.SUPPRESS)
    ap.add_argument("--aln", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._esm or args._esm_post:
        return internal_esm("_esm" if args._esm else "_esm_post",
                            args.fasta, args.aln, args.out)

    assert_learnable(args.dataset)

    split_names = [s.strip() for s in args.split.split(",") if s.strip()]
    cases = select_cases(args.dataset, split_names, args.limit)
    stages = ["cheap", "esm"] if args.stage == "all" else [args.stage]
    if "esm" in stages and args.esm_cases:
        cases = stratified_sample(cases, args.esm_cases)

    done = set() if args.force else load_done()
    RESULTS.mkdir(exist_ok=True)
    n_ok = n_err = n_seen = 0
    t0 = time.time()
    print(f"sweep {args.dataset} stages={stages} cases={len(cases)} "
          f"split={split_names} (resume skips {len(done)} done actions)")

    with SWEEP_LOG.open("a") as out:
        for i, case in enumerate(cases, 1):
            n_o, n_e = run_case(args.dataset, case, stages, args.timeout, done, out)
            n_ok += n_o
            n_err += n_e
            if i % 25 == 0 or i == len(cases):
                print(f"--- {i}/{len(cases)} cases, {n_ok} ok, {n_err} err, "
                      f"{time.time() - t0:.0f}s elapsed")

    print(f"\nDone: {n_ok} ok, {n_err} err -> {SWEEP_LOG} "
          f"({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
