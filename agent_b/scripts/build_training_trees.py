#!/usr/bin/env python3
"""Assemble `trainingTrees/` from the downloaded Open_Orthobench data.

Source layout (under agent_b/data/orthobench/):
  Supporting_Data/Data_for_RefOGs/trees_tight/RefOG0XX.tre   reference tree
  Supporting_Data/Data_for_RefOGs/trees/RefOG0XX.tre           raw tree
  BENCHMARKS/RefOGs/RefOG0XX.txt                               family members
  Supporting_Data/Additional_Files/proteomes/<Species>.<code>.pep.all.fa

Output (one folder per family, per trainingTrees/README.md):
  trainingTrees/<RefOG>/original_tree/<RefOG>.nwk   the reference tree
  trainingTrees/<RefOG>/original_tree/raw.nwk        the raw tree, kept for reference
  trainingTrees/<RefOG>/original_seqs/<RefOG>.fasta  the family's sequences, named
                                                       Species_GeneID to match the tips
  trainingTrees/<RefOG>/{generated_tree,generated_msa,generated_seqs}/

No rescaling: the trees keep their own rates (option c).  A family is usable when
it has 10-200 tips and an expected identity of at least 0.10 (below that the
sequences are effectively unrelated and the tree cannot be recovered by anyone).
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys
from datetime import datetime

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from agent_b.scripts import config, simulate, trees  # noqa: E402

DATA_ROOT = config.AGENT_B_DIR / "data" / "orthobench"
TIGHT_DIR = DATA_ROOT / "Supporting_Data" / "Data_for_RefOGs" / "trees_tight"
RAW_DIR = DATA_ROOT / "Supporting_Data" / "Data_for_RefOGs" / "trees"
REFOG_DIR = DATA_ROOT / "BENCHMARKS" / "RefOGs"
PROTEOME_DIR = DATA_ROOT / "Supporting_Data" / "Additional_Files" / "proteomes"
# 17 species contribute their PRIMARY TRANSCRIPTS, the other 17 only their
# full proteome -> read both (primary transcript wins for its species)
PRIMARY_DIR = PROTEOME_DIR / "primary_transcripts"

MIN_TIPS = 10
MAX_TIPS = 200
MIN_EXPECTED_IDENTITY = 0.10
PILOT_FAMILIES = 20


def read_fasta(path):
    """-> list of (id, description, sequence)"""
    out, name, desc, seq = [], None, "", []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(">"):
            if name is not None:
                out.append((name, desc, "".join(seq)))
            head = line[1:].strip()
            parts = head.split(None, 1)
            name = parts[0] if parts else ""
            desc = parts[1] if len(parts) > 1 else ""
            seq = []
        elif name is not None:
            seq.append(line.strip())
    if name is not None:
        out.append((name, desc, "".join(seq)))
    return out


def _proteome_sources() -> list:
    """[(species, path)] — primary transcripts first, then the full proteomes."""
    out, seen = [], set()
    for path in sorted(PRIMARY_DIR.glob("*.fa")):
        sp = species_of_proteome(path)
        out.append((sp, path, "primary"))
        seen.add(sp)
    for path in sorted(PROTEOME_DIR.glob("*.fa")):
        sp = species_of_proteome(path)
        if sp not in seen:
            out.append((sp, path, "full"))
    return out


def load_records_by_species(proteomes) -> dict:
    """{species: {record_id: sequence}} — primary transcripts win."""
    out = {}
    for species, path, _kind in proteomes:
        bucket = out.setdefault(species, {})
        for gid, _desc, seq in read_fasta(path):
            bucket.setdefault(gid, seq)
    return out


def split_tip(tip: str, species_names):
    """'Branchiostoma_laceolatum_BL10879_cuf4' -> (species, 'BL10879_cuf4').

    The species part itself contains underscores, so the split is done by
    prefix matching against the known species names (longest match wins).
    """
    for species in species_names:            # longest first
        prefix = species + "_"
        if tip.startswith(prefix):
            return species, tip[len(prefix):]
    return None, tip


def species_of_proteome(path) -> str:
    """Species from the proteome filename: Drosophila_melanogaster.BDGP6.28.pep.all.fa"""
    stem = path.name.split(".")[0]
    return stem


def family_gene_ids(path) -> list:
    return [l.strip() for l in path.read_text().splitlines() if l.strip()]


def leaf_labels(newick: str) -> list:
    return sorted(set(re.findall(r"[(,]\s*([A-Za-z0-9_.\-]+)\s*[:)]", newick)))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", type=int, default=PILOT_FAMILIES,
                    help="how many families to spread across the tip range")
    ap.add_argument("--all", action="store_true",
                    help="assemble every usable family (not just the pilot)")
    args = ap.parse_args()

    if not TIGHT_DIR.exists():
        print(f"missing {TIGHT_DIR}\nrun logs_learn/fetch_orthobench.sh first")
        return 1

    proteomes = _proteome_sources()
    print(f"proteome sources: {len(proteomes)} species "
          f"({len(list(PRIMARY_DIR.glob('*.fa')))} primary + "
          f"{len(list(PROTEOME_DIR.glob('*.fa')))} full) | "
          f"tight trees: {len(list(TIGHT_DIR.glob('*.tre')))}")

    families = {}
    for tree_path in sorted(TIGHT_DIR.glob("*.tre")):
        fam = tree_path.stem
        refog = REFOG_DIR / f"{fam}.txt"
        if not refog.exists():
            continue
        newick = tree_path.read_text(errors="replace")
        tips = leaf_labels(newick)
        if not (MIN_TIPS <= len(tips) <= MAX_TIPS):
            families[fam] = {"status": "excluded", "reason": f"{len(tips)} tips",
                             "n_tips": len(tips)}
            continue
        try:
            import dendropy
            t = dendropy.Tree.get_from_string(newick, schema="newick")
            diff = simulate.tree_difficulty(t)
        except Exception as e:  # noqa: BLE001
            families[fam] = {"status": "excluded", "reason": f"parse: {e}",
                             "n_tips": len(tips)}
            continue
        if diff["expected_identity"] < MIN_EXPECTED_IDENTITY:
            families[fam] = {"status": "excluded",
                             "reason": f"expected identity "
                                       f"{diff['expected_identity']:.3f} < "
                                       f"{MIN_EXPECTED_IDENTITY}",
                             "n_tips": len(tips), **diff}
            continue
        families[fam] = {"status": "usable", "n_tips": len(tips), **diff,
                         "tree": str(tree_path), "newick": newick,
                         "gene_ids": family_gene_ids(refog)}

    usable = sorted([f for f, v in families.items() if v["status"] == "usable"],
                    key=lambda f: families[f]["n_tips"])
    # pilot: evenly spread over the tip-count range (deterministic)
    if usable and not args.all:
        n = min(args.pilot, len(usable))
        step = (len(usable) - 1) / (n - 1) if n > 1 else 0
        pilot = [usable[round(i * step)] for i in range(n)]
    else:
        pilot = usable
    print(f"usable families: {len(usable)} | pilot: {len(pilot)}")

    # assemble
    by_species = load_records_by_species(proteomes)
    species_names = sorted(by_species, key=len, reverse=True)   # longest first
    print(f"species with sequences: {len(species_names)} | "
          f"records: {sum(len(v) for v in by_species.values())}")
    assembled, report_rows = [], []
    for fam in pilot:
        info = families[fam]
        gene_ids = set(info["gene_ids"])
        tree_dir = trees.trees_root() / fam / "original_tree"
        seq_dir = trees.trees_root() / fam / "original_seqs"
        tree_dir.mkdir(parents=True, exist_ok=True)
        seq_dir.mkdir(parents=True, exist_ok=True)
        trees.ensure_skeleton(fam)

        tree_out = tree_dir / f"{fam}.nwk"
        tree_out.write_text(info["newick"])
        raw = RAW_DIR / f"{fam}.tre"
        if raw.exists():
            (tree_dir / "raw.nwk").write_text(raw.read_text(errors="replace"))

        # the family's sequences, matched by TREE TIP (the tips carry the
        # species-qualified ids the sequences are filed under): the species
        # part is split by prefix matching, never by cutting at "_"
        tips = leaf_labels(info["newick"])
        records, found_tips = [], []
        for tip in tips:
            species, gene_id = split_tip(tip, species_names)
            seq = None
            if species:
                seq = by_species.get(species, {}).get(gene_id)
                if seq is None:                       # try without a version
                    seq = by_species.get(species, {}).get(gene_id.split(".")[0])
            if seq is not None:
                records.append((tip, seq))
                found_tips.append(tip)
        wanted = set(info["gene_ids"])
        seq_out = seq_dir / f"{fam}.fasta"
        with open(seq_out, "w") as fh:
            for name, seq in records:
                fh.write(f">{name}\n{seq}\n")

        tips = set(tips)
        seq_names = {n for n, _ in records}
        missing = sorted(tips - seq_names)
        extra = sorted(seq_names - tips)
        report_rows.append({
            "family": fam, "n_tips": info["n_tips"],
            "expected_identity": info["expected_identity"],
            "mean_pairwise_distance": info["mean_pairwise_distance"],
            "n_sequences": len(records), "n_gene_ids": len(wanted),
            "tips_without_sequence": missing, "sequences_without_tip": extra,
            "gene_ids_without_sequence": sorted(wanted - set(
                info["gene_ids"]) - set(found_tips)),
            "sha256_tree": sha256(tree_out),
        })
        assembled.append(fam)

    # the folder — not this manifest — is what the labels use: label_dataset
    # walks trainingTrees/ via trees.load_families(require_tree=True), so a
    # family assembled before a filter existed stays in the dataset. Record
    # both numbers so "usable" (filter) and "dataset" (folder) never disagree.
    dataset = sorted(f["family"] for f in trees.load_families(require_tree=True))
    filtered_but_present = sorted(set(dataset) - set(usable))

    # manifest
    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": "Open_Orthobench (davidemms/Open_Orthobench), master",
        "data_root": str(DATA_ROOT),
        "filters": {"min_tips": MIN_TIPS, "max_tips": MAX_TIPS,
                    "min_expected_identity": MIN_EXPECTED_IDENTITY},
        "n_usable_families": len(usable),
        "pilot_families": pilot,
        "assembled": assembled,
        "n_dataset_families": len(dataset),
        "dataset_families": dataset,
        "filtered_but_present": filtered_but_present,
        "excluded": {f: v for f, v in families.items() if v["status"] != "usable"},
        "families": report_rows,
    }
    out = config.REPORTS_DIR / "build_training_trees.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1))

    lines = [
        "# Agent B — training-tree assembly",
        "",
        f"**Date:** {manifest['created']}  ",
        f"**Source:** {manifest['source']} (local copy in `agent_b/data/`)  ",
        f"**Usable families:** {len(usable)} | **assembled (pilot):** {len(assembled)}  ",
        f"**Dataset (folder scan, what the labels use):** {len(dataset)} families"
        + (f" — includes {', '.join(filtered_but_present)} (below the identity"
           f" filter, assembled earlier, kept so the labelled records stay"
           f" reproducible)" if filtered_but_present else ""),
        "",
        "Filters: " + ", ".join(f"{k}={v}" for k, v in manifest["filters"].items())
        + " — the trees keep their **own rates** (no rescaling).",
        "",
        "| family | tips | expected identity | sequences | tips w/o seq | seq w/o tip |",
        "|---|---|---|---|---|---|",
    ]
    for r in report_rows:
        lines.append(f"| {r['family']} | {r['n_tips']} | {r['expected_identity']:.3f} | "
                     f"{r['n_sequences']} | {len(r['tips_without_sequence'])} | "
                     f"{len(r['sequences_without_tip'])} |")
    lines += ["", "## Excluded families", ""]
    for fam, v in sorted(manifest["excluded"].items()):
        lines.append(f"- **{fam}**: {v['reason']}")
    out_md = config.REPORTS_DIR / "build_training_trees.md"
    out_md.write_text("\n".join(lines) + "\n")

    print("\n".join(lines[:12]))
    print(f"... wrote {out_md} and {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
