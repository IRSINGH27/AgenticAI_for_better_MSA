"""Read a workspace section — the agent's context loader.

The repository is organised by technical layer and each layer has one
markdown *workspace* (`workspaces/NN_layer/README.md`).  An agent that needs
context for a task reads exactly one section of one workspace instead of
exploring the code tree — that is what keeps the prompt small.

    from shared.workspace import load_section
    load_section("05_runtime", "What BAliBASE taught us")

The section is the text between two `##` headings.  A missing workspace or a
missing section returns an empty string rather than raising: the runtime must
never fail because a document moved.
"""
import pathlib
import re

WORKSPACES = pathlib.Path(__file__).resolve().parents[2] / "workspaces"
_CACHE = {}

_HEADING = re.compile(r"^##\s+(.*)$", re.M)


def workspace_path(workspace_id: str) -> pathlib.Path:
    """The file of one workspace ("" if it does not exist)."""
    return WORKSPACES / workspace_id / "README.md"


def load_workspace(workspace_id: str) -> str:
    """The whole workspace file (cached)."""
    path = workspace_path(workspace_id)
    key = str(path)
    if key in _CACHE:
        return _CACHE[key]
    text = ""
    if path.exists():
        text = path.read_text(errors="replace")
    _CACHE[key] = text
    return text


def _normalise(text: str) -> str:
    """A comparable form of a heading: lower case, no punctuation, no
    parenthetical qualifier ("The four policy modes (--policy)" ->
    "the four policy modes")."""
    text = re.sub(r"[(\[\{].*?[)\]\}]", " ", text)
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load_section(workspace_id: str, section: str = "") -> str:
    """One `##` section of a workspace.

    With no section name the whole file is returned.  The heading match
    ignores case, punctuation and a trailing parenthetical, and falls back to
    a prefix match ("the four policy" finds "the four policy modes").
    """
    text = load_workspace(workspace_id)
    if not text or not section:
        return text
    heads = list(_HEADING.finditer(text))
    want = _normalise(section)
    for i, m in enumerate(heads):
        if _normalise(m.group(1)) != want:
            continue
        start = m.end()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        return text[start:end].strip()
    # prefix match
    for i, m in enumerate(heads):
        if not _normalise(m.group(1)).startswith(want):
            continue
        start = m.end()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        return text[start:end].strip()
    return ""


def load_generated(workspace_id: str, block: str) -> str:
    """A generated block: the text between the BEGIN/END markers.

    The markers are `<!-- BEGIN GENERATED: <block> -->` and
    `<!-- END GENERATED: <block> -->`.
    """
    text = load_workspace(workspace_id)
    if not text:
        return ""
    begin = f"<!-- BEGIN GENERATED: {block} -->"
    end = f"<!-- END GENERATED: {block} -->"
    i = text.find(begin)
    j = text.find(end)
    if i < 0 or j < 0 or j < i:
        return ""
    return text[i + len(begin):j].strip()


def set_generated(workspace_id: str, block: str, body: str) -> bool:
    """Replace a generated block in place; returns True if it was written.

    The generator owns these blocks — anything hand-edited inside them is
    overwritten on the next run.
    """
    path = workspace_path(workspace_id)
    if not path.exists():
        return False
    text = path.read_text(errors="replace")
    begin = f"<!-- BEGIN GENERATED: {block} -->"
    end = f"<!-- END GENERATED: {block} -->"
    i = text.find(begin)
    j = text.find(end)
    if i < 0 or j < 0 or j < i:
        return False
    new = text[:i + len(begin)] + "\n" + body.strip() + "\n" + text[j:]
    path.write_text(new)
    _CACHE.pop(str(path), None)
    return True
