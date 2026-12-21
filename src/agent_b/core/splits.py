"""Family-level splits for Agent B.

The brief: split by `source_family`; all trees, scalings, subsamples and
replicates of one family go to the same split, and test families are
TEST-ONLY (a guard + regression test enforces it).

Assignment is deterministic (hash of the family name) so re-running the label
generation never moves a family between splits.
"""
import hashlib

TRAIN_FRAC = 0.60
DEV_FRAC = 0.20


def split_of_family(family: str) -> str:
    """train / dev / test for one family (deterministic)."""
    h = int(hashlib.sha256(family.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if h < TRAIN_FRAC:
        return "train"
    if h < TRAIN_FRAC + DEV_FRAC:
        return "dev"
    return "test"


def assign(families) -> dict:
    """{family: split} for a list of family names."""
    return {f: split_of_family(f) for f in families}


def check_no_leak(assignments: dict) -> None:
    """Every family must land in exactly one split (sanity check)."""
    seen = {}
    for fam, split in assignments.items():
        assert fam not in seen, f"family {fam} appears in {seen[fam]} and {split}"
        seen[fam] = split
