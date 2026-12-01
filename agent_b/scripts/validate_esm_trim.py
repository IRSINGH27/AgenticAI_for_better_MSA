#!/usr/bin/env python3
"""Validate the ESM trimmer on REAL data: BAliBASE core-block membership.

The brief: "AliSim sequences have no structural constraints, so judge this
trimmer on real data only: BAliBASE core-block membership".

Method: take a BAliBASE reference alignment (whose lowercase columns are the
core/conserved blocks), run the ESM trimmer on it, and measure how many core
columns it deleted versus non-core ones.  A trimmer that protects the core
blocks deletes ~0 core columns.
"""
import argparse
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from agent_b.scripts import esm_trimmer  # noqa: E402

DATA = HERE.parent.parent / "benchmark" / "data" / "bench1.0" / "bali3"


def core_flags(reference_text: str):
    """Per-column flags: is the column part of a core (lowercase) block?"""
    rows = [l.strip() for l in reference_text.splitlines()
            if not l.startswith(">")]
    if not rows:
        return []
    n = len(rows[0])
    return [any(r[i].islower() for r in rows) for i in range(n)]


def map_columns(alignment_text: str, reference_text: str):
    """Map alignment columns -> reference columns (None when unmappable).

    Uses the same residue anchoring as the SP/TC scorer: a predicted row's
    residues are matched to the reference row's residues (greedy subsequence),
    and the reference column of each residue gives the column mapping.
    """
    import sys
    bench = HERE.parent.parent / "benchmark"
    if str(bench) not in sys.path:
        sys.path.insert(0, str(bench))
    from sp_tc import _map_to_ref

    def rows_of(text):
        heads, rows = [], []
        cur = None
        for line in text.splitlines():
            if line.startswith(">"):
                cur = line[1:].strip()
                heads.append(cur)
                rows.append("")
            elif cur is not None:
                rows[-1] += line.strip()
        return heads, rows

    ah, ar = rows_of(alignment_text)
    rh, rr = rows_of(reference_text)
    if not ar or not rr:
        return []
    # reference residue index -> reference column
    ref_col = []
    for r in rr:
        idx = [i for i, ch in enumerate(r) if ch != "-"]
        ref_col.append(idx)
    # per alignment row: residue index -> reference residue index
    row_maps = []
    n_ref = min(len(ar), len(rr))
    for i in range(n_ref):
        try:
            m = _map_to_ref(ar[i], rr[i])
        except Exception:  # noqa: BLE001
            m = {}
        row_maps.append(m)
    out = []
    for c in range(len(ar[0])):
        votes = []
        for i in range(min(len(ar), len(row_maps))):
            ridx = sum(1 for ch in ar[i][:c] if ch != "-")
            ref_ridx = row_maps[i].get(ridx)
            if ref_ridx is None:
                continue
            # reference residue index -> column
            cols = [col for col, rid in enumerate(ref_col[i]) if rid == ref_ridx]
            if cols:
                votes.append(cols[0])
        out.append(max(set(votes), key=votes.count) if votes else None)
    return out


def case_names(limit: int, dataset: str = "bali3"):
    root = DATA.parent / dataset
    ids = root / "info" / "ids.txt"
    if ids.exists():
        names = [l.strip() for l in ids.read_text().splitlines() if l.strip()]
    else:
        names = sorted(p.name for p in (root / "in").iterdir())
    return names[:limit]


def align_with_mafft(fasta_text: str):
    """Agent A's default aligner (read-only use) -> alignment text."""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".fasta", delete=False) as fh:
        fh.write(fasta_text)
        path = fh.name
    r = subprocess.run(["conda", "run", "-n", "seqTools", "mafft", path],
                       capture_output=True, text=True, timeout=300)
    out = r.stdout or ""
    return out if ">" in out else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="bali3")
    ap.add_argument("--cases", type=int, default=8)
    ap.add_argument("--gap-threshold", type=float, default=None,
                    help="override the deletion rule's gap threshold "
                         "(default: esm_trimmer.GAP_THRESHOLD)")
    args = ap.parse_args()

    root = DATA.parent / args.dataset
    stats = []
    for name in case_names(args.cases, args.dataset):
        ref_path = root / "ref" / name
        fasta_path = root / "in" / name
        if not ref_path.exists() or not fasta_path.exists():
            continue
        ref = ref_path.read_text()
        fasta = fasta_path.read_text()
        flags = core_flags(ref)
        # the input for the trimmer is a REAL alignment (the references have
        # no gaps at all — they are already trimmed)
        alignment = align_with_mafft(fasta)
        if alignment is None:
            print(f"  {name:12s} mafft failed -> skipped")
            continue
        n_ref_cols = len(flags)
        mapping = map_columns(alignment, ref)
        if args.gap_threshold is None:
            trimmed = esm_trimmer.trim_columns(alignment, fasta)
        else:
            trimmed = esm_trimmer.trim_columns(
                alignment, fasta, gap_threshold=args.gap_threshold)
        removed = esm_trimmer.columns_removed(alignment, trimmed)
        # which alignment columns were dropped?
        from agent_b.scripts.features import parse_alignment
        _, r1 = parse_alignment(alignment)
        _, r2 = parse_alignment(trimmed)
        kept = set()
        j = 0
        for i in range(len(r1[0])):
            if j < len(r2[0]) and r1[0][i] == r2[0][j]:
                kept.add(i)
                j += 1
        dropped = [i for i in range(len(r1[0])) if i not in kept]
        core_dropped = 0
        for i in dropped:
            rc = mapping[i] if i < len(mapping) else None
            if rc is not None and rc < n_ref_cols and flags[rc]:
                core_dropped += 1
        stats.append((name, removed, len(r1[0]), core_dropped,
                      len(dropped) - core_dropped))
        print(f"  {name:12s} removed {removed:4d}/{len(r1[0])} cols "
              f"({100*removed/len(r1[0]):.1f}%) -> core {core_dropped}, "
              f"non-core {len(dropped)-core_dropped}")
        if core_dropped:
            print(f"      !! {core_dropped} CORE columns deleted")

    if stats:
        print("\nsummary (real data, BAliBASE core blocks):")
        print(f"  cases              : {len(stats)}")
        print(f"  mean % columns cut : "
              f"{statistics.mean(100*s[1]/s[2] for s in stats):.2f}%")
        print(f"  core columns cut   : {sum(s[3] for s in stats)}")
        print(f"  non-core cut       : {sum(s[4] for s in stats)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
