"""Guard: no raw data and no patient-level identifiers may enter git or results/.

Run directly (python3 tests/test_repo_hygiene.py) or under pytest. Intended as a pre-commit
check: it inspects what git actually tracks, not just the working tree, so a file that was
committed before the rule existed is still caught.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Identifier shapes used by the cohorts in play. Each is anchored so that ordinary prose
# ("P-value", "IMPACT-505") cannot trip it.
ID_PATTERNS = {
    "MSK patient/sample ID": re.compile(r"\bP-\d{7}(-T\d{2}-IM\d)?\b"),
    "MBC Project ID": re.compile(r"\bMBCProject_[A-Za-z0-9]{8}\b"),
    "METABRIC ID": re.compile(r"\bMB-\d{4}\b"),
    "TCGA barcode": re.compile(r"\bTCGA-[0-9A-Z]{2}-[0-9A-Z]{4}\b"),
}
RAW_EXT = {".maf", ".seg", ".vcf", ".bam", ".fastq", ".parquet"}
RAW_NAME = re.compile(r"^data_(clinical|mutations|CNA|cna|sv|expression|methylation)", re.I)
TEXTLIKE = {".csv", ".json", ".md", ".txt", ".py", ".tsv", ".yml", ".yaml", ".ipynb"}
# Notebooks are scanned too: their stored OUTPUTS are where identifiers leak, and nothing else
# in this repository would catch that. The three 2022 course notebooks are frozen historical
# artefacts that predate every rule here and are never re-executed or edited; they print
# cBioPortal sample identifiers from the public breast_msk_2018 bundle, which is itself tracked
# (see ALLOWED_RAW_PREFIXES). They are listed by name rather than matched by a pattern so that
# any NEW notebook is scanned, and so that this exemption is impossible to grant accidentally.
LEGACY_NOTEBOOKS = (
    "Final Project BC.ipynb",
    "Final Project Continued Work.ipynb",
    "Final Project Continued Work with Claude.ipynb",
)
# The one legitimate exception: the v1 baseline cohort ships as raw portal TSVs and predates
# this rule. It is read-only input, never re-emitted, and is listed explicitly rather than
# matched by a broad pattern.
ALLOWED_RAW_PREFIXES = ("breast_msk_2018/",)


def tracked_files() -> list[str]:
    """Everything git would commit: already-tracked files AND untracked-but-not-ignored ones.

    Scanning only tracked files leaves a hole -- a raw cache sitting untracked outside results/
    passes every check right up until someone runs `git add -A`. --others --exclude-standard
    closes it by listing exactly what an add would pick up.
    """
    tracked = subprocess.run(["git", "-C", ROOT, "ls-files"], capture_output=True, text=True,
                             check=True).stdout.splitlines()
    untracked = subprocess.run(["git", "-C", ROOT, "ls-files", "--others", "--exclude-standard"],
                               capture_output=True, text=True, check=True).stdout.splitlines()
    return [f for f in tracked + untracked if f.strip()]


def test_no_raw_tables_tracked():
    bad = []
    for f in tracked_files():
        if f.startswith(ALLOWED_RAW_PREFIXES):
            continue
        base, ext = os.path.basename(f), os.path.splitext(f)[1].lower()
        if ext in RAW_EXT or (ext == ".tsv") or RAW_NAME.match(base):
            bad.append(f)
    assert not bad, f"raw data tables are tracked by git: {bad}"


def test_data_local_not_tracked():
    bad = [f for f in tracked_files() if f.startswith("data_local/")]
    assert not bad, f"data_local/ must never be committed: {bad[:10]}"
    gi = open(os.path.join(ROOT, ".gitignore")).read()
    assert "data_local/" in gi, ".gitignore must exclude data_local/"


def _scan(paths, label):
    hits = []
    for p in paths:
        if os.path.splitext(p)[1].lower() not in TEXTLIKE:
            continue
        full = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.exists(full) or os.path.getsize(full) > 20_000_000:
            continue
        rel = os.path.relpath(full, ROOT)
        if rel.startswith(ALLOWED_RAW_PREFIXES) or rel in LEGACY_NOTEBOOKS:
            continue
        try:
            text = open(full, errors="ignore").read()
        except OSError:
            continue
        for name, pat in ID_PATTERNS.items():
            m = pat.search(text)
            if m:
                hits.append(f"{os.path.relpath(full, ROOT)}: {name} like {m.group(0)!r}")
    assert not hits, f"patient-level identifiers found in {label}:\n  " + "\n  ".join(hits)


def test_no_patient_ids_in_results():
    if not os.path.isdir(RESULTS):
        return
    paths = [os.path.join(r, f) for r, _, fs in os.walk(RESULTS) for f in fs]
    _scan(paths, "results/")


def test_no_patient_ids_in_tracked_files():
    _scan(tracked_files(), "git-tracked files")


def test_results_hold_no_per_sample_rows():
    """A results CSV should be an aggregate: no column that looks like a sample key."""
    import csv
    bad = []
    for r, _, fs in os.walk(RESULTS if os.path.isdir(RESULTS) else "."):
        for f in fs:
            if not f.endswith(".csv"):
                continue
            full = os.path.join(r, f)
            with open(full, errors="ignore") as fh:
                header = next(csv.reader(fh), [])
            for col in header:
                if col.strip().lower() in {"sampleid", "sample_id", "patientid", "patient_id",
                                           "uniquesamplekey", "uniquepatientkey"}:
                    bad.append(f"{os.path.relpath(full, ROOT)} has column {col!r}")
    assert not bad, "results/ must contain aggregates only:\n  " + "\n  ".join(bad)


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
    print(f"\n{'all hygiene checks passed' if not fails else f'{fails} check(s) FAILED'}")
    sys.exit(1 if fails else 0)
