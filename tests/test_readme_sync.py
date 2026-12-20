"""Guard: README.md's verification log must match what results/ currently says.

The log is generated, not written. If an audit script's output changes and the README is not
regenerated, this fails -- which is the point: a stale table in the most-read file of the repo
is exactly the kind of drift the single-source-of-truth rule exists to prevent.

Run directly or under pytest.
"""
from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "preprint"))

START = "<!-- VERIFICATION_LOG:START -->"
END = "<!-- VERIFICATION_LOG:END -->"


def _readme() -> str:
    with open(os.path.join(ROOT, "README.md")) as fh:
        return fh.read()


def test_markers_present():
    md = _readme()
    assert md.count(START) == 1 and md.count(END) == 1, \
        "README.md must contain exactly one VERIFICATION_LOG marker pair"
    assert md.index(START) < md.index(END), "VERIFICATION_LOG markers are out of order"


def test_log_matches_results():
    import build_readme_log as rl
    md = _readme()
    current = md.split(START, 1)[1].split(END, 1)[0].strip()
    expected = rl.generated_block().strip()
    assert current == expected, (
        "README.md's verification log is out of sync with results/.\n"
        "Regenerate it with:  python3 preprint/build_readme_log.py")


def test_log_is_not_empty_and_has_valid_statuses():
    import build_readme_log as rl
    block = rl.generated_block()
    body = [l for l in block.splitlines() if l.startswith("| ") and not l.startswith("| Category")
            and not l.startswith("|---")]
    assert len(body) >= 10, f"only {len(body)} log rows generated; expected the full audit trail"
    allowed = {"RETRACTED", "DOWNGRADED", "REFRAMED", "FIXED", "BLOCKED", "EXCLUDED"}
    found = set(re.findall(r"`([A-Z]+)`\s*\|\s*$", block, re.M))
    assert found, "no status tags parsed out of the generated log"
    assert found <= allowed, f"disallowed status tag(s): {sorted(found - allowed)}"


def test_no_identifiers_in_readme():
    """The README is the most-copied file in the repo; it must carry no patient-level IDs."""
    md = _readme()
    pats = {
        "MSK patient/sample ID": r"\bP-\d{7}(-T\d{2}-IM\d)?\b",
        "MBC Project ID": r"\bMBCProject_[A-Za-z0-9]{8}\b",
        "METABRIC ID": r"\bMB-\d{4}\b",
        "TCGA barcode": r"\bTCGA-[0-9A-Z]{2}-[0-9A-Z]{4}\b",
    }
    hits = [f"{n} ({m.group(0)!r})" for n, p in pats.items() if (m := re.search(p, md))]
    assert not hits, f"patient-level identifiers in README.md: {hits}"


def test_genie_mentioned_once_as_governance_exclusion():
    """GENIE stays a single data-governance row; deleted scaffolding must not creep back."""
    md = _readme()
    # Count the lines that mention it, not raw occurrences: the single exclusion row names it
    # twice (claim and outcome), which is correct.
    lines = [l for l in md.splitlines() if re.search("GENIE", l, re.I)]
    assert len(lines) <= 1, (
        f"GENIE appears on {len(lines)} README lines; it belongs only in the exclusion row:\n"
        + "\n".join(lines))
    if lines:
        assert "EXCLUDED" in lines[0], "the GENIE mention must be the governance exclusion row"


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL  {name}\n      {e}")
    print(f"\n{'README checks passed' if not fails else f'{fails} check(s) FAILED'}")
    sys.exit(1 if fails else 0)
