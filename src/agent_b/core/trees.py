"""Reading and validating the real trees in `trainingTrees/`.

Agent B learns from trees, never from BAliBASE.  Layout (see
trainingTrees/README.md):

    trainingTrees/<family>/original_tree/<family>.nwk     <- the user's tree
    trainingTrees/<family>/generated_tree/scaled.nwk      <- ours (scaled)

A family is a folder directly under trainingTrees/; a tree sitting directly at
`trainingTrees/<family>.nwk` is accepted as well.
"""
import hashlib
import pathlib

from agent_b.core import config

TREE_SUFFIXES = (".nwk", ".tree", ".newick")


def trees_root() -> pathlib.Path:
    return config.TREES_ROOT


def family_dirs() -> list:
    """Family folders under trainingTrees/ (sorted)."""
    root = trees_root()
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir()
                  if p.is_dir() and not p.name.startswith("."))


def find_tree(family_dir: pathlib.Path) -> pathlib.Path | None:
    """The family's source tree file (original_tree/ first, then the family dir)."""
    orig = family_dir / "original_tree"
    if orig.is_dir():
        for p in sorted(orig.iterdir()):
            if p.is_file() and p.suffix.lower() in TREE_SUFFIXES:
                return p
    for p in sorted(family_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in TREE_SUFFIXES:
            return p
    return None


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def edges_of(tree):
    """All edges of a tree (DendroPy 5: preorder_node_iter -> node.edge)."""
    for node in tree.preorder_node_iter():
        if node.edge is not None:
            yield node.edge


def to_newick(tree) -> str:
    """Newick string of a tree (DendroPy 5: as_string(schema='newick'))."""
    try:
        return tree.as_string(schema="newick")
    except Exception:  # noqa: BLE001
        return str(tree)


def load_families(require_tree: bool = True) -> list:
    """All families with their tree path, sha256 and parsed tree.

    Each entry: {family, tree_path, sha256, newick, n_tips, tip_labels,
                 branch_lengths: {...}}
    """
    out = []
    for fam in family_dirs():
        tree_path = find_tree(fam)
        if tree_path is None:
            if require_tree:
                continue
            out.append({"family": fam.name, "tree_path": None, "sha256": None,
                        "newick": None, "n_tips": 0, "tip_labels": [],
                        "branch_lengths": {}})
            continue
        newick = tree_path.read_text()
        info = {"family": fam.name, "tree_path": str(tree_path),
                "sha256": sha256(tree_path), "newick": newick,
                "n_tips": 0, "tip_labels": [], "branch_lengths": {}}
        try:
            import dendropy
            t = dendropy.Tree.get_from_string(newick, schema="newick")
            labels = [x.label for x in t.taxon_namespace]
            bl = [e.length for e in edges_of(t) if e.length is not None]
            info.update({"n_tips": len(labels), "tip_labels": labels,
                         "branch_lengths": {
                             "n": len(bl),
                             "min": round(min(bl), 6) if bl else None,
                             "max": round(max(bl), 6) if bl else None,
                             "mean": round(sum(bl) / len(bl), 6) if bl else None,
                             "total": round(sum(bl), 6) if bl else None}})
        except Exception as e:  # noqa: BLE001
            info["error"] = f"{type(e).__name__}: {e}"
        out.append(info)
    return out


def ensure_skeleton(family: str) -> pathlib.Path:
    """Create the per-family folder skeleton (idempotent)."""
    fam = trees_root() / family
    for sub in ("original_tree", "generated_tree", "generated_msa",
                "generated_seqs"):
        (fam / sub).mkdir(parents=True, exist_ok=True)
        keep = fam / sub / ".gitkeep"
        if not keep.exists():
            keep.touch()
    return fam


def reference_tree_path(family: str) -> pathlib.Path:
    """The tree actually used for the simulation (unscaled: the tree's own rates)."""
    return trees_root() / family / "generated_tree" / "reference.nwk"


def write_reference_tree(family: str, newick: str) -> pathlib.Path:
    ensure_skeleton(family)
    p = reference_tree_path(family)
    p.write_text(newick)
    return p
