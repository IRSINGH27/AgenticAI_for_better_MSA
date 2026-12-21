"""Make the layered packages importable for the test suites.

The code lives in src/<package>/<layer>/, so `src` has to be on sys.path for
`import agent_a...` / `import agent_b...` to resolve.  The entry points do this
themselves; this file covers pytest (and any interactive session).
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "src"
for path in (SRC, ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
