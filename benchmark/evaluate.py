#!/usr/bin/env python3
"""P6: evaluate the learned policy on the HELD-OUT test split.

Test cases were never swept (sweep.jsonl = train+dev only), so no SP/TC label
leaked into training — this script actually RUNS alignments:

  step 0  baseline mafft --auto  (probe = gap/identity/conservation only)
  steps   policy_action() loop up to --max-steps
          decisions see probe metrics only; SP/TC is computed after the fact
          for scoring and is NEVER fed back into a decision
  --oracle also run every cheap action -> per-case best SP (ceiling)

Mirrors the pipeline's decision semantics:
  change_tool -> run that tool/strategy      refine (mafft) -> cycle strategy
  trim        -> trimal on current alignment  accept/stop    -> done
  esm2        -> not runnable offline here; kept as last alignment + counted

Outputs: results/evaluate.jsonl (append/resume) + summary on stdout.

Usage:
  python evaluate.py --limit 3              # smoke
  python evaluate.py --workers 4            # full test split
  python evaluate.py --oracle --workers 4   # + oracle ceiling (slow)
"""
import argparse
import json
import pathlib
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "scripts"
RESULTS = HERE / "results"
OUT = RESULTS / "evaluate.jsonl"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))

from sweep import DATA, align_text, score, select_cases, trim_text  # noqa: E402
from feature_extract import PROBE_KEYS  # noqa: E402
from learned_policy import load_policy, policy_action  # noqa: E402

MAFFT_STRATEGIES = ["--auto", "--localpair", "--globalpair", "--genafpair",
                    "--retree 1"]
ALIGN_KINDS = ["mafft:--auto", "mafft:--localpair", "mafft:--globalpair",
               "mafft:--genafpair", "mafft:--retree 1", "muscle:align"]
TRIM_BASES = ["mafft:--auto", "mafft:--localpair", "muscle:align"]
TRIM_STRATS = ["-gappyout", "-automated1"]


# ------------------------------------------------------------------- helpers

def probe_of(aln: str) -> dict:
    from extended_metrics import compute_extended_metrics
    em = compute_extended_metrics(aln)
    return {k: em.get(k) for k in PROBE_KEYS}


def decision_to_kind(dec: dict, cur_kind: str) -> str | None:
    """Map a policy decision to the next action kind to execute.

    Returns None when nothing new can run (accept/stop/no-progress/esm2).
    """
    act = dec.get("action")
    if act in ("accept", "stop"):
        return None
    if act == "change_tool":
        tool = dec.get("tool")
        if tool == "esm2":
            return None                      # offline eval cannot run esm2
        if tool == "muscle":
            return "muscle:align"
        strat = dec.get("strategy") or f"--{dec.get('msa_mode', 'auto')}"
        return f"mafft:{strat}" if strat.startswith("--") else f"mafft:{strat}"
    if act == "refine":
        # pipeline cycles mafft strategies on refine; other tools re-run same
        if not cur_kind.startswith("mafft:"):
            return None
        cur = cur_kind.split(":", 1)[1]
        idx = MAFFT_STRATEGIES.index(cur) if cur in MAFFT_STRATEGIES else 0
        return f"mafft:{MAFFT_STRATEGIES[(idx + 1) % len(MAFFT_STRATEGIES)]}"
    if act == "trim":
        return "trim"                        # executed against current alignment
    return None


def run_kind(kind: str, fasta_text: str, timeout: float):
    """Execute one alignment kind. Returns (aln, runtime, error)."""
    if kind == "trim":
        return "", 0.0, "trim needs a base alignment"
    return align_text(kind, fasta_text, timeout)


# ----------------------------------------------------------------- one case

def eval_case(dataset: str, case: str, max_steps: int, timeout: float,
              oracle: bool) -> dict | None:
    in_path = DATA / dataset / "in" / case
    ref_path = DATA / dataset / "ref" / case
    if not in_path.exists() or not ref_path.exists():
        return None
    fasta_text = in_path.read_text()
    ref_text = ref_path.read_text()

    # step 0: baseline probe (no SP involved)
    aln, rt0, err = align_text("mafft:--auto", fasta_text, timeout)
    if err:
        return {"case": case, "class": None, "error": f"baseline: {err}"}
    base_score = score(aln, ref_text)
    probe = probe_of(aln)

    state = {"tool": "mafft", "iteration": 1, "esm_tried": False,
             "trim_tried": []}
    kind = "mafft:--auto"
    decisions = []
    esm_unscored = False
    total_rt = rt0

    for step in range(max_steps):
        dec = policy_action(fasta_text, probe, state)
        decisions.append({"step": step, "action": dec.get("action"),
                          "reason": dec.get("reason", "")[:160],
                          "tool": dec.get("tool"), "strategy": dec.get("strategy")})
        nxt = decision_to_kind(dec, kind)

        if dec.get("action") == "change_tool" and dec.get("tool") == "esm2":
            esm_unscored = True

        if nxt is None:
            break
        if nxt == "trim":
            strat = dec.get("extra_args") or "-gappyout"
            if strat in state["trim_tried"]:
                break
            new_aln, rt, err = trim_text(aln, strat)
            state["trim_tried"].append(strat)
            new_kind = f"trim:{strat}@{kind}"
        else:
            if nxt == kind:
                break                        # no progress possible
            new_aln, rt, err = align_text(nxt, fasta_text, timeout)
            new_kind = nxt
            if nxt.startswith("muscle"):
                state["tool"] = "muscle"
            elif nxt.startswith("mafft"):
                state["tool"] = "mafft"
        total_rt += rt or 0.0
        if err:
            decisions.append({"step": step, "action": "error",
                              "reason": err[:160], "tool": None,
                              "strategy": None})
            break
        aln, kind = new_aln, new_kind
        probe = probe_of(aln)

    final = score(aln, ref_text)

    row = {
        "dataset": dataset, "case": case, "class": None, "steps": len(decisions),
        "final_kind": kind, "sp": final.get("sp"), "tc": final.get("tc"),
        "gap_fraction": final.get("gap_fraction"),
        "baseline_sp": base_score.get("sp"), "baseline_tc": base_score.get("tc"),
        "runtime_s": round(total_rt, 2), "esm_unscored": esm_unscored,
        "decisions": decisions, "error": None,
    }
    try:
        from labels import balibase_class
        row["class"] = balibase_class(case)
    except Exception:  # noqa: BLE001
        pass

    if oracle:
        best_sp, best_kind, best_err = base_score.get("sp"), "mafft:--auto", None
        trimmed: dict = {}
        for k in ALIGN_KINDS:
            a, r, e = align_text(k, fasta_text, timeout)
            if e:
                best_err = best_err or f"{k}: {e}"
                continue
            s = score(a, ref_text)
            trimmed[k] = a
            if (s.get("sp") or 0) > (best_sp or 0):
                best_sp, best_kind = s.get("sp"), k
        for b in TRIM_BASES:
            if b not in trimmed:
                continue
            for st in TRIM_STRATS:
                a, r, e = trim_text(trimmed[b], st)
                if e:
                    continue
                s = score(a, ref_text)
                if (s.get("sp") or 0) > (best_sp or 0):
                    best_sp, best_kind = s.get("sp"), f"trim:{st}@{b}"
        row["oracle_sp"] = best_sp
        row["oracle_kind"] = best_kind
        row["oracle_error"] = best_err
    return row


# ------------------------------------------------------------------- summary

def load_done(path: pathlib.Path = OUT) -> set:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
                if r.get("case"):
                    done.add(r["case"])
            except json.JSONDecodeError:
                continue
    return done


def summarize(rows: list, oracle: bool) -> dict:
    ok = [r for r in rows if r.get("sp") is not None]
    n = len(ok)
    if not n:
        return {"n": 0}
    def mean(key):
        return round(sum(r[key] for r in ok if r.get(key) is not None)
                     / max(1, sum(1 for r in ok if r.get(key) is not None)), 4)
    wins = ties = losses = 0
    for r in ok:
        d = (r.get("sp") or 0) - (r.get("baseline_sp") or 0)
        if d > 1e-4:
            wins += 1
        elif d < -1e-4:
            losses += 1
        else:
            ties += 1
    per_class = defaultdict(lambda: {"n": 0, "sp": 0.0, "base": 0.0})
    for r in ok:
        c = r.get("class") or "none"
        per_class[c]["n"] += 1
        per_class[c]["sp"] += r.get("sp") or 0
        per_class[c]["base"] += r.get("baseline_sp") or 0
    for c, v in per_class.items():
        v["sp"] = round(v["sp"] / v["n"], 4)
        v["base"] = round(v["base"] / v["n"], 4)
        v["delta"] = round(v["sp"] - v["base"], 4)
    out = {
        "n": n,
        "mean_sp_policy": mean("sp"),
        "mean_sp_baseline": mean("baseline_sp"),
        "mean_tc_policy": mean("tc"),
        "mean_tc_baseline": mean("baseline_tc"),
        "mean_delta_sp": round(mean("sp") - mean("baseline_sp"), 4),
        "win_tie_loss": [wins, ties, losses],
        "mean_steps": round(sum(r.get("steps", 0) for r in ok) / n, 2),
        "mean_runtime_s": round(sum(r.get("runtime_s", 0) for r in ok) / n, 1),
        "esm_unscored": sum(1 for r in ok if r.get("esm_unscored")),
        "final_kinds": dict(Counter(r.get("final_kind") for r in ok).most_common()),
        "per_class": dict(sorted(per_class.items())),
    }
    if oracle:
        have = [r for r in ok if r.get("oracle_sp") is not None]
        if have:
            out["mean_sp_oracle"] = round(
                sum(r["oracle_sp"] for r in have) / len(have), 4)
            out["mean_regret"] = round(
                sum(r["oracle_sp"] - (r.get("sp") or 0) for r in have)
                / len(have), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bali3")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--oracle", action="store_true",
                    help="also run every cheap action (ceiling; slow)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if not load_policy():
        sys.exit("knowledge/bali_policy.json missing — run learn_policy.py first")

    cases = select_cases(args.dataset, args.split.split(","), args.limit)
    done = set() if args.force else load_done()
    todo = [c for c in cases if c not in done]
    print(f"dataset={args.dataset} split={args.split} "
          f"cases={len(cases)} todo={len(todo)} (done={len(cases) - len(todo)}) "
          f"max_steps={args.max_steps} oracle={args.oracle}")
    if not todo:
        todo = []
    if not cases:
        sys.exit("no cases selected")

    t0 = time.time()
    rows = []
    with OUT.open("a") as fh, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(eval_case, args.dataset, c, args.max_steps,
                          args.timeout, args.oracle): c for c in todo}
        for i, fut in enumerate(futs, 1):
            case = futs[fut]
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001
                row = {"case": case, "error": f"{type(e).__name__}: {e}"}
            if row is None:
                print(f"[{i}/{len(todo)}] {case}: missing files, skipped")
                continue
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if row.get("sp") is not None:
                extra = (f" oracle={row['oracle_sp']:.3f}"
                         if row.get("oracle_sp") is not None else "")
                print(f"[{i}/{len(todo)}] {row['case']} ({row.get('class')}) "
                      f"SP={row['sp']:.3f} base={row['baseline_sp']:.3f} "
                      f"steps={row['steps']} -> {row['final_kind']}{extra}")
            else:
                print(f"[{i}/{len(todo)}] {row['case']}: "
                      f"{row.get('error') or 'no sp'}")

    all_rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
    # only this split's cases; --force reruns append, last row per case wins
    split_set = set(cases)
    by_case = {}
    for r in all_rows:
        if r.get("case") in split_set:
            by_case[r["case"]] = r
    all_rows = list(by_case.values())
    summary = summarize(all_rows, args.oracle)
    summary["config"] = {"dataset": args.dataset, "split": args.split,
                         "max_steps": args.max_steps, "oracle": args.oracle,
                         "elapsed_s": round(time.time() - t0, 1),
                         "n_rows": len(all_rows)}
    (RESULTS / "evaluate.json").write_text(json.dumps(summary, indent=2))

    print("\n=== evaluate summary ===")
    print(f"n={summary.get('n')}  SP policy={summary.get('mean_sp_policy')} "
          f"baseline={summary.get('mean_sp_baseline')} "
          f"delta={summary.get('mean_delta_sp')}  "
          f"W/T/L={summary.get('win_tie_loss')}")
    print(f"TC policy={summary.get('mean_tc_policy')} "
          f"baseline={summary.get('mean_tc_baseline')}  "
          f"steps={summary.get('mean_steps')}  "
          f"runtime={summary.get('mean_runtime_s')}s/case")
    if "mean_sp_oracle" in summary:
        print(f"oracle SP={summary['mean_sp_oracle']}  "
              f"regret={summary['mean_regret']}")
    print("per class:")
    for c, v in (summary.get("per_class") or {}).items():
        print(f"  {c}: n={v['n']} SP={v['sp']} base={v['base']} "
              f"delta={v['delta']}")
    print(f"final kinds: {summary.get('final_kinds')}")
    print(f"wrote {OUT} + {RESULTS / 'evaluate.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
