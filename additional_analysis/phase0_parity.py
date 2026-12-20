"""Phase 0 parity check: a REGRESSION LOCK on the v1 constants, not independent verification.

What this does and does not establish, stated plainly because the distinction matters for how
much weight the check can carry:

  - It DOES catch drift. If a later change to msk_core.load() or to the cohort filters alters
    any v1 number, this exits non-zero. That is its purpose, and it is why it runs first.
  - It does NOT verify v1. The expected values are quoted from the v1 manuscript, and the
    observed values come from the same loader that manuscript's numbers come from, so an error
    present in both would pass unnoticed. The real guard against that is the set of assert
    statements inside preprint/build_compbio.py, which check recomputed values against the raw
    TSVs rather than against the manuscript.

So: a passing run means "nothing has changed since v1", not "v1 was right".

Writes results/v1_baseline/constants.json so later phases can diff against it.

Run:  python3 additional_analysis/phase0_parity.py
Exit status 0 iff every constant matches.
"""
import json, os, sys
import numpy as np
from msk_core import load

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.normpath(os.path.join(HERE, "..", "results", "v1_baseline"))
os.makedirs(OUTDIR, exist_ok=True)

g = load()

# ---- recomputed values, named exactly as the manuscript uses them -------------------------
mo = {m[0]: m[1] for m in g["models"]}
got = {
    "n_samples":              g["N_S"],
    "n_patients":             g["N_P"],
    "n_sv_records":           len(g["fus"]),
    "n_sv_events":            int(g["fus"]["event_key"].nunique()) if "event_key" in g["fus"] else None,
    "n_nf1_lof":              len(g["L"]),
    "n_biallelic":            g["n_biallelic"],
    "n_truncating_variants":  g["n_trunc_var"] if "n_trunc_var" in g else None,
    "or_met_crude":           round(mo["Metastatic, crude"][0], 2),
    "or_met_adj_panel_burden": round(mo["Metastatic | panel, burden"][0], 2),
    "or_tp53_hrpos_adj":      round(mo["TP53 in HR+ | met, panel, burden, lobular"][0], 2),
    "esr1_observed_overlap":  int(g["t_esr"].loc[1, 1]),
    "esr1_expected_overlap":  round(float(g["E_esr"]), 2),
    "or_nf1_ppm1d_covered":   round(float(g["or_ppm"].statistic), 2),
    "n_ras_hotspot":          len(g["A1"]),
    "cmh_ppm1d_or":           round(float(g["st_ppm"].oddsratio_pooled), 2),
    "survival_n":             len(g["sv"]),
    "survival_hr_adj":        round(float(g["HR_adj"]), 2),
}

expected = {
    "n_samples": 1918,
    "n_patients": 1756,
    "n_sv_records": 543,
    "n_sv_events": 332,
    "n_nf1_lof": 59,
    "n_biallelic": 8,
    "or_met_crude": 1.87,
    "or_met_adj_panel_burden": 1.16,
    "or_tp53_hrpos_adj": 2.45,
    "esr1_observed_overlap": 0,
    "esr1_expected_overlap": 4.87,
    "or_nf1_ppm1d_covered": 0.78,
}

print(f"{'constant':34s} {'expected':>10s} {'recomputed':>12s}  status")
print("-" * 72)
fails = []
for k, exp in expected.items():
    val = got.get(k)
    ok = (val == exp)
    if not ok:
        fails.append((k, exp, val))
    print(f"{k:34s} {str(exp):>10s} {str(val):>12s}  {'OK' if ok else 'MISMATCH'}")

print("\nAdditional recomputed values not in the v1 spec list:")
for k in ("n_ras_hotspot", "cmh_ppm1d_or", "survival_n", "survival_hr_adj", "n_truncating_variants"):
    print(f"  {k:32s} {got.get(k)}")

payload = {"expected_v1": expected, "recomputed": got,
           "parity": not fails,
           "mismatches": [{"constant": k, "expected": e, "recomputed": v} for k, e, v in fails]}
with open(os.path.join(OUTDIR, "constants.json"), "w") as f:
    json.dump(payload, f, indent=2, default=str)
print(f"\nwrote {os.path.join(OUTDIR, 'constants.json')}")

if fails:
    print(f"\nPARITY FAILED on {len(fails)} constant(s)")
    sys.exit(1)
print("\nPARITY OK: all v1 constants reproduce exactly")
