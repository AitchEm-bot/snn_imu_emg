"""Guards on the paper sources.

These exist because of two real incidents:

  * Our per-entry provenance notes were written into BibTeX `note` fields,
    which elsarticle-num TYPESETS. 7,895 characters of internal audit trail
    were being printed into the submitted bibliography (about 2.6 pages), and
    one of them contained a bare underscore, which broke the compile with
    "Missing $ inserted". The notes belong in `%` comments, which no style
    prints.

  * Shell heredocs in an agent session repeatedly ate a level of backslash
    escaping, once turning `\\ref{fig:transfer}` into a literal carriage
    return followed by `ef{fig:transfer}` -- which still compiles, and would
    have printed as "Figure ef{fig:transfer}" in the PDF.

Neither failure is caught by a LaTeX compile alone: the first only shows up as
pages of junk in the references, and the second produces no error at all.
"""
import re
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1] / "paper"
TEX = PAPER / "bspc_main.tex"
BIB = PAPER / "references.bib"

pytestmark = pytest.mark.skipif(
    not TEX.exists(), reason="paper sources not present in this checkout"
)


def _match_brace(s: str, i: int) -> int:
    """i indexes an opening '{'; return the index of its matching '}'."""
    depth = 0
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise AssertionError("unbalanced braces")


def _entries(bib: str):
    for m in re.finditer(r"@(\w+)\{([^,]+),", bib):
        open_i = bib.index("{", m.start())
        yield m.group(2), bib[m.start():_match_brace(bib, open_i) + 1]


def test_bib_has_no_typeset_note_fields():
    """Provenance belongs in % comments, not in a field the style prints."""
    bib = BIB.read_text(encoding="utf-8")
    offenders = [key for key, body in _entries(bib) if re.search(r"\n\s*note\s*=", body)]
    assert not offenders, (
        "these entries carry a `note` field, which elsarticle-num typesets into "
        "the bibliography; move the text to a `%% note [key]:` comment above the "
        "entry instead: " + ", ".join(offenders)
    )


def test_bib_provenance_is_retained_as_comments():
    """Dropping the notes entirely would lose the audit trail."""
    bib = BIB.read_text(encoding="utf-8")
    n_entries = len(list(_entries(bib)))
    n_notes = bib.count("%% note [")
    assert n_notes >= n_entries - 2, (
        "expected a provenance comment for nearly every entry, found %d for %d "
        "entries" % (n_notes, n_entries)
    )


def test_bib_entries_are_well_formed():
    bib = BIB.read_text(encoding="utf-8")
    for key, body in _entries(bib):
        assert not re.search(r",\s*\}$", body), "dangling comma in " + key
        for field in ("author", "title", "year"):
            assert re.search(r"\n\s*%s\s*=" % field, body), (
                "%s is missing a %s field" % (key, field)
            )


def test_every_citation_resolves():
    tex = TEX.read_text(encoding="utf-8")
    bib = BIB.read_text(encoding="utf-8")
    keys = {key for key, _ in _entries(bib)}
    cited = set()
    for group in re.findall(r"\\cite\{([^}]*)\}", tex):
        cited |= {k.strip() for k in group.split(",") if k.strip()}
    assert not (cited - keys), "cited but absent from the bib: %s" % sorted(cited - keys)


def test_tex_has_no_control_characters():
    """A lost backslash has shown up here as a stray CR mid-command."""
    with TEX.open(encoding="utf-8", newline="") as fh:   # read_text(newline=) needs 3.13
        tex = fh.read()
    stray = [hex(ord(c)) for c in tex if ord(c) < 32 and c not in "\n\r\t"]
    assert not stray, "control characters in the tex: %s" % stray[:10]


def test_tex_commands_kept_their_backslash():
    """Catch `ef{...}` / `ite{...}` left behind by a swallowed backslash."""
    tex = TEX.read_text(encoding="utf-8")
    bad = []
    for tail, full in (("ef{", "ref"), ("ite{", "cite"), ("mph{", "emph")):
        for m in re.finditer(re.escape(tail), tex):
            start = m.start() - (len(full) - len(tail) + 1)
            if start < 0 or not tex[start:m.start()].endswith("\\" + full[: len(full) - len(tail) + 1]):
                before = tex[max(0, m.start() - 12):m.start()]
                if not re.search(r"[A-Za-z\\]$", before):
                    bad.append(tex[max(0, m.start() - 20):m.start() + 12])
    assert not bad, "command missing its backslash: %s" % bad[:5]


def test_brace_balance():
    tex = TEX.read_text(encoding="utf-8")
    stripped = re.sub(r"\\[{}]", "", tex)
    assert stripped.count("{") == stripped.count("}"), "unbalanced braces in the tex"
