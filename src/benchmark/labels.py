#!/usr/bin/env python3
"""P1: ground-truth labels from the published qscore/ directory + class ids.

For every dataset with qscore/ (all 6 in bench1.0), parses the reference
SP (Q) and TC scores of 13 published aligners for every case and writes
results/labels.jsonl — one row per case:

  {dataset, case, base_case, class, nseqs, pctid,
   methods: {name: {"sp": x, "tc": y}},
   oracle_best_method, oracle_sp, oracle_tc}

  class     : BAliBASE reference set from the case id (BB11001/BBS11001 -> ref11)
              ref11 equidistant | ref12 divergent subfamilies | ref20 large
              terminal extensions | ref30 terminal extensions | ref40 internal
              insertions | ref50 repeats
  base_case : id with the BAliBASE "S" marker stripped (BBS11001 -> BB11001) —
              BBS* re-scopes the SAME input sequences against a different
              reference alignment, so split.py groups by base_case to avoid
              train/test leakage.

Usage:
  python labels.py                # all datasets that have qscore/
  python labels.py --dataset bali3
"""
import argparse
import json
import pathlib
import sys
from collections import defaultdict

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data" / "bench1.0"
RESULTS = HERE / "results"
LABELS_LOG = RESULTS / "labels.jsonl"


def balibase_class(case: str):
    import re
    m = re.match(r"^BB(S?)(\d{2})\d+$", case)
    return f"ref{m.group(2)}" if m else None


def base_case(case: str) -> str:
    return "BB" + case[3:] if case.startswith("BBS") else case


def read_info(dataset: str, name: str) -> dict:
    """info/<name>.txt lines: 'case;value'."""
    path = DATA / dataset / "info" / name
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            case, sep, val = line.partition(";")
            if sep:
                out[case.strip()] = val.strip()
    return out


def parse_qscore(path: pathlib.Path) -> dict:
    """qscore file line: Test=.../BB11001;Ref=.../BB11001;Q=0.546;TC=0"""
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        fields = {}
        for part in line.split(";"):
            key, eq, val = part.partition("=")
            if eq:
                fields[key.strip()] = val.strip()
        case = fields.get("Test", "").rstrip("/").split("/")[-1]
        if not case:
            continue
        try:
            out[case] = {"sp": float(fields.get("Q", "nan")),
                         "tc": float(fields.get("TC", "nan"))}
        except ValueError:
            continue
    return out


def build_dataset(dataset: str) -> list:
    qs_dir = DATA / dataset / "qscore"
    if not qs_dir.is_dir():
        print(f"  {dataset}: no qscore/ — skipped")
        return []
    nseqs = {k: int(v) for k, v in
             read_info(dataset, "nseqs").items() if v.isdigit()}
    pctids = {k: float(v) for k, v in
              read_info(dataset, "pctids").items() if _is_float(v)}
    cases_file = DATA / dataset / "info" / "ids.txt"
    cases = ([l.strip() for l in cases_file.read_text().splitlines() if l.strip()]
             if cases_file.exists()
             else sorted({p.name for p in (DATA / dataset / "in").iterdir()}))

    methods = {}
    for p in sorted(qs_dir.iterdir()):
        if p.is_file():
            methods[p.name] = parse_qscore(p)

    # the test split must not carry ground truth anywhere in the repo:
    # drop the qscore oracle fields (and the per-method SP/TC) for those
    # cases so no learning code can pick them up
    test_cases = set()
    split_path = HERE / "results" / "split.json"
    if split_path.exists():
        try:
            test_cases = set(json.loads(split_path.read_text())
                             .get(dataset, {}).get("groups", {}).get("test", []))
        except Exception:  # noqa: BLE001
            test_cases = set()

    rows = []
    for case in cases:
        scores = {m: s[case] for m, s in methods.items() if case in s}
        if not scores:
            continue
        best = max(scores.items(), key=lambda kv: (kv[1]["sp"], kv[1]["tc"]))
        row = {
            "dataset": dataset,
            "case": case,
            "base_case": base_case(case),
            "class": balibase_class(case),
            "nseqs": nseqs.get(case),
            "pctid": pctids.get(case),
        }
        if case in test_cases:
            rows.append(row)                 # no SP/TC for held-out cases
            continue
        row.update({
            "methods": scores,
            "oracle_best_method": best[0],
            "oracle_sp": best[1]["sp"],
            "oracle_tc": best[1]["tc"],
        })
        rows.append(row)
    return rows


def _is_float(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def summarize(rows: list) -> None:
    by_ds = defaultdict(list)
    for r in rows:
        by_ds[r["dataset"]].append(r)
    for dataset, rs in sorted(by_ds.items()):
        print(f"\n{dataset}: {len(rs)} labelled cases")
        agg = defaultdict(list)
        for r in rs:
            for m, s in r["methods"].items():
                agg[m].append(s)
        ranked = sorted(agg.items(),
                        key=lambda kv: -sum(s["sp"] for s in kv[1]) / len(kv[1]))
        print(f"  {'method':18s} {'n':>4s} {'SP':>7s} {'TC':>7s}   (qscore oracle, mean)")
        for m, ss in ranked[:5]:
            print(f"  {m:18s} {len(ss):>4d} "
                  f"{sum(s['sp'] for s in ss)/len(ss):>7.3f} "
                  f"{sum(s['tc'] for s in ss)/len(ss):>7.3f}")
        classes = defaultdict(int)
        for r in rs:
            classes[r["class"] or "none"] += 1
        oracles = defaultdict(int)
        for r in rs:
            oracles[r["oracle_best_method"]] += 1
        print(f"  classes: {dict(sorted(classes.items()))}")
        print(f"  per-case oracle winner: {dict(sorted(oracles.items(), key=lambda kv: -kv[1]))}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", dest="datasets",
                    help="dataset(s); default: all with qscore/")
    args = ap.parse_args()
    datasets = args.datasets or sorted(
        p.name for p in DATA.iterdir() if (p / "qscore").is_dir())

    all_rows = []
    for ds in datasets:
        rows = build_dataset(ds)
        print(f"  {ds}: {len(rows)} cases labelled")
        all_rows.extend(rows)

    # merge: rewrite labels.jsonl keeping other datasets untouched
    existing = []
    if LABELS_LOG.exists() and not args.datasets:
        pass  # full rebuild
    elif LABELS_LOG.exists():
        for line in LABELS_LOG.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("dataset") not in datasets:
                existing.append(r)
    RESULTS.mkdir(exist_ok=True)
    with LABELS_LOG.open("w") as f:
        for r in existing + all_rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(all_rows)} rows -> {LABELS_LOG}")
    summarize(all_rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
