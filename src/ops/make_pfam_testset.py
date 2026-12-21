#!/usr/bin/env python3
"""Build a Pfam test set for the full pipeline run.

For each chosen family:
  1. `seqkit rmdup -s -P` removes the DUPLICATED SEQUENCES (by sequence,
     positive strand only) - a Pfam family can hold the same sequence many
     times over (different accessions / versions), and the duplicates would
     bias both the alignment and the tree.
  2. `seqkit sample2 -n N` samples the family down to N sequences
     (deterministic for a given seed).

The families are picked at random among those with at least --min-seqs
sequences, so the test set is representative of Pfam rather than of the
families that happen to be easy.

Everything lands under --out (default data/pfam_test100), which is
git-ignored; the manifest makes the selection reproducible.

Usage:
    python src/ops/make_pfam_testset.py --n 100 --sample 50 --seed 42
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import pathlib
import random
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent.parent
SEQKIT = pathlib.Path("/home/user/miniforge3/envs/seqTools/bin/seqkit")
FAMILIES = REPO / "data" / "pfam" / "families"


def count_sequences(path: pathlib.Path) -> int:
    n = 0
    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                n += 1
    return n


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, out_path=None):
    """Run a command; stdout goes to out_path (or is captured)."""
    if out_path is not None:
        with open(out_path, "w") as fh:
            return subprocess.run(cmd, check=True, stdout=fh,
                                  stderr=subprocess.PIPE, text=True)
    return subprocess.run(cmd, check=True, capture_output=True, text=True)


def prepare_family(job):
    """rmdup + sample one family -> (family, stats dict)."""
    family, src, out_dir, n_sample, seed = job
    dst_dir = out_dir / "cases"
    full_dir = out_dir / "full"
    dup_dir = out_dir / "duplicates"
    for d in (dst_dir, full_dir, dup_dir):
        d.mkdir(parents=True, exist_ok=True)
    case = dst_dir / f"{family}.fasta"
    full = full_dir / f"{family}.faa"
    dupinfo = dup_dir / f"{family}.dups.tsv"
    try:
        # 1. remove the duplicated sequences (keep the first record)
        run([str(SEQKIT), "rmdup", "-s", "-P", "-D", str(dupinfo), str(src)],
            out_path=full)
        # 2. sample down to n_sample (deterministic for a seed)
        run([str(SEQKIT), "sample2", "-n", str(n_sample), "--rand-seed", str(seed),
             str(full)], out_path=case)
    except subprocess.CalledProcessError as e:
        return family, {"status": "failed", "error": (e.stderr or "")[:200]}
    n_orig = count_sequences(src)
    n_full = count_sequences(full)
    n_case = count_sequences(case)
    n_dups = 0
    if dupinfo.exists():
        n_dups = sum(1 for _ in dupinfo.open())
    return family, {
        "status": "ok",
        "n_original": n_orig,
        "n_dedup": n_full,
        "n_duplicates_removed": n_dups,
        "n_sampled": n_case,
        "case": str(case.relative_to(REPO)),
        "full": str(full.relative_to(REPO)),
        "sha256": sha256(case),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--families-dir", default=str(FAMILIES))
    ap.add_argument("--out", default=str(REPO / "data" / "pfam_test100"))
    ap.add_argument("--n", type=int, default=100, help="how many families")
    ap.add_argument("--min-seqs", type=int, default=40,
                    help="only families with at least this many sequences")
    ap.add_argument("--sample", type=int, default=50,
                    help="sequences per test case")
    ap.add_argument("--seed", type=int, default=42, help="selection + sampling seed")
    args = ap.parse_args()

    if not SEQKIT.exists():
        print(f"seqkit not found at {SEQKIT}", file=sys.stderr)
        return 1
    fam_dir = pathlib.Path(args.families_dir)
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(fam_dir.glob("*.faa"))
    print(f"scanning {len(files)} families for >={args.min_seqs} sequences ...")
    counts = {}
    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        for p, n in zip(files, ex.map(count_sequences, files, chunksize=100)):
            counts[p.stem] = n
    eligible = sorted([f for f, n in counts.items() if n >= args.min_seqs])
    print(f"eligible families: {len(eligible)} "
          f"(>= {args.min_seqs} sequences)")

    rng = random.Random(args.seed)
    chosen = sorted(rng.sample(eligible, min(args.n, len(eligible))))
    print(f"selected {len(chosen)}: {chosen[:6]}{' ...' if len(chosen) > 6 else ''}")

    jobs = [(f, fam_dir / f"{f}.faa", out_dir, args.sample, args.seed)
            for f in chosen]
    rows = []
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for i, (family, stats) in enumerate(ex.map(prepare_family, jobs), 1):
            stats["family"] = family
            stats["n_sequences_in_pfam"] = counts.get(family)
            rows.append(stats)
            if i % 10 == 0:
                print(f"  {i}/{len(jobs)} families", flush=True)

    rows.sort(key=lambda r: r["family"])
    ok = [r for r in rows if r["status"] == "ok"]
    with open(out_dir / "manifest.tsv", "w") as fh:
        fh.write("family\tn_original\tn_dedup\tn_duplicates_removed\t"
                 "n_sampled\tsha256\n")
        for r in ok:
            fh.write(f"{r['family']}\t{r['n_original']}\t{r['n_dedup']}\t"
                     f"{r['n_duplicates_removed']}\t{r['n_sampled']}\t{r['sha256']}\n")
    (out_dir / "manifest.json").write_text(json.dumps({
        "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "source": str(fam_dir.relative_to(REPO)),
        "seed": args.seed,
        "n_requested": args.n,
        "min_seqs": args.min_seqs,
        "sample_to": args.sample,
        "n_eligible": len(eligible),
        "n_prepared": len(ok),
        "families": rows,
    }, indent=1))

    n_dups = sum(r.get("n_duplicates_removed", 0) for r in ok)
    n_short = sum(1 for r in ok if r["n_sampled"] < args.sample)
    print(f"\nprepared {len(ok)}/{len(rows)} families")
    print(f"  duplicates removed (sequence-level): {n_dups}")
    print(f"  families with fewer than {args.sample} sequences after dedup: {n_short}")
    print(f"  manifest -> {out_dir/'manifest.tsv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
