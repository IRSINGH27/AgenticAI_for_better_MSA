"""Splits are by source_family; test families are TEST-ONLY.

Mirrors the conventions of Agent A: benchmark/dataset_roles.py holds the
TEST-ONLY datasets, and no family may appear in two splits.
"""
import json

from agent_b.core import config
from agent_b.runtime import rag


def test_test_only_datasets_are_registered():
    import pathlib
    import sys
    bench = pathlib.Path(config.PROJECT_ROOT) / "benchmark"
    sys.path.insert(0, str(bench))
    from benchmark.dataset_roles import TEST_ONLY_DATASETS
    assert "sabre" in TEST_ONLY_DATASETS, \
        "sabre must stay test-only (Agent B may not learn from it)"


def test_no_family_in_two_splits():
    by_split = rag.families_by_split()
    seen = {}
    for split, fams in by_split.items():
        for f in fams:
            assert f not in seen, \
                f"family {f} appears in {seen.get(f)} and {split}"
            seen[f] = split


def test_observation_records_carry_a_split():
    for o in rag.load_observations():
        assert o.get("split") in ("train", "dev", "test"), o
