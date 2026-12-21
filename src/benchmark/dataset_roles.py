"""Dataset roles: which databases may be *learned* from and which are test-only.

A dataset listed in TEST_ONLY_DATASETS is used to test the pipeline on data the
learner never saw.  It must never reach the supervision path: no split, no
sweep rows, no features/labels used for fitting, and nothing from it inside the
shipped policy.

  sabre  — Edgar's compilation of SABMark v1.65 ("consistent multiple
           alignments constructed from SABMARK v1.65"): 423 cases with
           published qscore baselines for many tools.  Used to check that the
           learned policy generalises beyond BAliBASE.

Guards:
  assert_learnable() raises SystemExit with a clear message; split.py,
  sweep.py and learn_policy.py call it before doing any work.
"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent

# datasets that may be used to TEST the pipeline, never to learn from
TEST_ONLY_DATASETS = {"sabre"}


def is_test_only(dataset: str) -> bool:
    return str(dataset).lower() in TEST_ONLY_DATASETS


def assert_learnable(dataset: str) -> None:
    """Refuse to build supervision data for a test-only dataset."""
    if is_test_only(dataset):
        sys.exit(
            f"dataset '{dataset}' is TEST-ONLY (test-only databases: "
            f"{sorted(TEST_ONLY_DATASETS)}) — it may be used to test the "
            f"pipeline but never to learn from. Remove it from "
            f"TEST_ONLY_DATASETS in {pathlib.Path(__file__).name} if that "
            f"changes."
        )
