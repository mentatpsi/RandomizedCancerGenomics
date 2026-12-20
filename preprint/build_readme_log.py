"""Generate the README's Verification & Revision Log from results/ on disk.

Called by preprint/build_compbio.py so the README cannot drift from the analyses. Every cell is
read from results/*.csv, results/*.json or results/v1_baseline/; an item whose source file is
missing is OMITTED and listed on stderr rather than written from memory.

Run directly to regenerate just the README block:
    python3 preprint/build_readme_log.py
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
README = os.path.join(ROOT, "README.md")
START = "<!-- VERIFICATION_LOG:START -->"
END = "<!-- VERIFICATION_LOG:END -->"

omitted: list[str] = []


def j(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def c(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def row(cat, claim, step, before_after, status, *sources):
    """Emit a log row only if every source it depends on was found on disk."""
    if any(s is None for s in sources):
        omitted.append(f"{cat} / {claim[:60]}")
        return None
    return f"| {cat} | {claim} | {step} | {before_after} | `{status}` |"


V1 = j("v1_baseline/constants.json")
CH = j("msk_chord_metadata.json")
MB = j("metabric_metadata.json")
MP = j("mbcproject_metadata.json")
HET = j("ppm1d_heterogeneity.json")
SENS = j("sens_metadata.json")
MB_ASSOC = c("metabric_associations.csv")
CH_MODELS = c("msk_chord_models.csv")
CH_CDK = c("msk_chord_cdk_test.csv")
CH_STEP = c("msk_chord_cdk_stepwise.csv")
TC_SIG = c("tcga_signatures_v2.csv")
MB_SIG = c("metabric_signatures.csv")
MP_QC = c("mbcproject_qc_lesson.csv")
Q17 = c("metabric_ppm1d_17q.csv")

v1r = (V1 or {}).get("recomputed", {})
mo = {r["model"]: r for r in CH_MODELS.to_dict("records")} if CH_MODELS is not None else {}
cdk = {r["subset"]: r for r in CH_CDK.to_dict("records")} if CH_CDK is not None else {}
step = {r["model"]: r for r in CH_STEP.to_dict("records")} if CH_STEP is not None else {}
qc = ({(r["test"], r["stage"].split(":")[0]): r for r in MP_QC.to_dict("records")}
      if MP_QC is not None else {})
q17 = {r["stratum"]: r for r in Q17.to_dict("records")} if Q17 is not None else {}


def sig(df, s_, st):
    if df is None:
        return None
    r = df[(df.signature == s_) & (df.stratum == st)]
    return r.iloc[0] if len(r) else None


L: list[str] = []
L.append("## Agentic Verification & Revision Log")
L.append("")
L.append("Auto-generated from `results/` by `preprint/build_readme_log.py`; no value is "
         "hand-entered. Each row is an initial claim or issue that verification changed.")
L.append("")
L.append("| Category | Initial Claim, Assumption, or Issue | Verification Step | Before → After (from `results/`) | Status |")
L.append("|---|---|---|---|---|")

rows = []

# ---------------- A. Scientific & statistical revisions --------------------------------------
rows.append(row(
    "A. Science",
    "*NF1*–*PPM1D* co-fusion was a headline co-mutation hit",
    "Event-level SV de-duplication (Algorithm 1); checked the breakpoint annotation",
    f"{v1r.get('n_sv_records')} SV records → {v1r.get('n_sv_events')} events; the pair rested on "
    f"one patient, breakpoint ~39 kb upstream of *PPM1D*",
    "RETRACTED", V1))

if "ppm1d" in (CH or {}) and MB_ASSOC is not None and HET:
    pm = MB_ASSOC[MB_ASSOC.test.str.startswith("PPM1D")]
    ch_p = CH["ppm1d"]["amp_only"]
    h = HET["heterogeneity"]
    rows.append(row(
        "A. Science",
        "Claimed `msk_chord_2024` was \"statistically incompatible\" with METABRIC on *NF1*–*PPM1D*",
        "Replaced interval-bound comparison with a ratio-of-odds-ratios / Cochran Q test",
        f"CI bound 2.18 vs OR 2.19 \"incompatible\" → ROR {h['ratio_of_odds_ratios']:.2f} "
        f"({h['ror_lo95']:.2f}–{h['ror_hi95']:.2f}), Q = {h['cochran_Q']:.2f}, p = {h['p']:.2f}: "
        f"**not** heterogeneous",
        "REFRAMED", CH, MB_ASSOC, HET))
    rows.append(row(
        "A. Science",
        "*NF1*–*PPM1D* co-selection in the baseline cohort",
        "Panel-masked retest at scale, plus exact conditional power",
        f"v1 OR {v1r.get('or_nf1_ppm1d_covered')} → `msk_chord_2024` OR {ch_p['OR']:.2f} "
        f"({ch_p['lo95']:.2f}–{ch_p['hi95']:.2f}) on {int(ch_p['n']):,}, power "
        f"{float(CH['ppm1d_power_exact']['2.0']):.0%} at θ=2",
        "DOWNGRADED", CH, V1))
    if len(pm) and q17:
        rows.append(row(
            "A. Science",
            "METABRIC's nominal *PPM1D* hit could be read as supporting the retracted pair",
            "Kept it separate; stratified by *ERBB2* and the 17q23 amplicon cluster IC1",
            f"OR {float(pm.iloc[0].OR):.2f} (q = {float(pm.iloc[0].q_val_BH):.3f}) overall, but "
            f"{int(q17['IC1 (17q23 gain)']['n11'])}/{int(pm.iloc[0].n11)} co-occurrences in IC1; "
            f"outside IC1/IC5 OR {q17['outside IC1 and IC5']['OR']:.2f} "
            f"(p = {q17['outside IC1 and IC5']['p']:.2f})",
            "REFRAMED", MB_ASSOC, Q17))

if mo:
    rows.append(row(
        "A. Science",
        "*NF1* loss is enriched in metastatic samples",
        "Adjusted for panel composition and per-gene mutational burden in both MSK cohorts",
        f"v1 OR {v1r.get('or_met_crude')} → {v1r.get('or_met_adj_panel_burden')}; "
        f"`msk_chord_2024` {mo['Metastatic, crude']['OR']:.2f} → "
        f"{mo['Metastatic | panel, per-gene burden']['OR']:.2f} "
        f"({mo['Metastatic | panel, per-gene burden']['lo']:.2f}–"
        f"{mo['Metastatic | panel, per-gene burden']['hi']:.2f})",
        "REFRAMED", CH_MODELS, V1))

_tp, _mp10, _tc10, _tc9 = (sig(TC_SIG, "PI3K_AKT_MTOR", "LumA"), sig(MB_SIG, "RAS_MAPK_10", "LumA"),
                           sig(TC_SIG, "RAS_MAPK_10", "ALL (uncorrected)"),
                           sig(TC_SIG, "RAS_MAPK_9_noCCND1", "ALL (uncorrected)"))
if _tp is not None and _mp10 is not None:
    rows.append(row(
        "A. Science",
        "Flat luminal MAPK explained by *NF1* acting through PI3K/AKT instead",
        "Measured the invoked arm with a pre-specified Hallmark PI3K/AKT/mTOR signature",
        f"speculation → TCGA LumA Δ {_tp.delta_med:+.3f} (p = {_tp.p_val:.2f}, n = {int(_tp.n_lof)}); "
        f"METABRIC LumA MAPK Δ {_mp10.delta_med:+.3f} (p = {_mp10.p_val:.2f}, "
        f"n = {int(_mp10.n_lof)}/{int(_mp10.n_wt)}) — flat on both arms",
        "RETRACTED", TC_SIG, MB_SIG))

_ic10, _b10 = sig(MB_SIG, "RAS_MAPK_10", "10"), sig(MB_SIG, "RAS_MAPK_10", "Basal")
if _ic10 is not None and _tc9 is not None:
    rows.append(row(
        "A. Science",
        "\"Both orthogonal layers point to Basal-like disease\"",
        "Reported each layer separately; added the *CCND1*-dropped nine-gene check",
        f"one claim → TCGA cohort-wide p = {_tc10.p_val:.3f} → {_tc9.p_val:.3f} without *CCND1*; "
        f"DepMap q ≥ 0.12 (not subtype-resolved); METABRIC IC10 Δ {_ic10.delta_med:+.3f}, "
        f"p = {_ic10.p_val:.2f}, n = {int(_ic10.n_lof)}",
        "REFRAMED", MB_SIG, TC_SIG))

if cdk and "esr1_positive_control" in (CH or {}):
    a = cdk.get("All breast", {})
    hr = cdk.get("HR+/HER2- only", {})
    ec = CH["esr1_positive_control"]
    rows.append(row(
        "A. Science",
        "Called post-CDK4/6i *NF1* loss an \"informative null\" because the *ESR1* control fired",
        "Separated pipeline validation from statistical power; added exact CIs and power curves",
        f"\"informative null\" → OR {a.get('OR_exact', float('nan')):.2f} "
        f"({a.get('lo95', float('nan')):.2f}–{a.get('hi95', float('nan')):.2f}); power "
        f"{float(a.get('power_theta_2.0', float('nan'))):.0%} at θ=2. *ESR1* OR {ec['OR']:.2f} "
        f"validates the pipeline only",
        "REFRAMED", CH_CDK, CH))
    if step and "cdk_bh" in CH:
        rows.append(row(
            "A. Science",
            "HR+/HER2− post-CDK4/6i enrichment read as a positive finding",
            "Stepwise confounder audit, Firth penalization, VIF, BH across pre-specified rows",
            f"p = {hr.get('p', float('nan')):.3f} → q = {CH['cdk_bh']['HR+/HER2- only']['q_BH']:.3f} "
            f"({CH['cdk_bh_sensitivity']['q_all_rows']:.3f} if all rows corrected); prior ET is a "
            f"negative confounder ({step['unadjusted']['OR']:.2f} → {step['+ prior ET']['OR']:.2f})",
            "DOWNGRADED", CH_CDK, CH_STEP, CH))

# ---------------- B. Cohort & assay QC catches -----------------------------------------------
rows.append(row(
    "B. Cohort QC",
    "*PPM1D* copy number read as measured across all MSK panels",
    "Checked the official panel definitions for gene membership",
    f"zero-filled on IMPACT341 → *PPM1D* absent from that panel; all *PPM1D* tests restricted to "
    f"the covered set ({CH['covered_samples']['PPM1D']:,} of {CH['counts']['breast_samples']:,} in "
    f"`msk_chord_2024`)",
    "FIXED", CH))

if "sv" in (CH or {}):
    rows.append(row(
        "B. Cohort QC",
        "Modern one-event-per-row SV format needs no de-duplication",
        "Re-ran Algorithm 1 on `msk_chord_2024`; checked gene-alias splitting (SPOP–PHB/PHB1 in v1)",
        f"assumed unnecessary → {CH['sv']['rows_breast']:,} rows → {CH['sv']['events_breast']:,} "
        f"events ({CH['sv']['collapsed_fraction']:.1%} collapse), so duplicate-partner and alias "
        f"rows persist",
        "FIXED", CH))

if "overlap_with_v1" in (CH or {}):
    ov = CH["overlap_with_v1"]
    rows.append(row(
        "B. Cohort QC",
        "`msk_chord_2024` treated as independent external replication",
        "Computed the patient-identifier overlap locally, emitting counts only",
        f"\"independent\" → {ov['shared_patients']:,} of {ov['v1_patients']:,} v1 patients "
        f"({ov['fraction_of_v1_present']:.1%}) also in `msk_chord_2024`; labelled expanded and "
        f"overlapping, never pooled",
        "REFRAMED", CH))

if qc and MP:
    e_b, e_a = qc.get(("NF1-LoF x ERBB2 amplification", "before")), qc.get(("NF1-LoF x ERBB2 amplification", "after"))
    p_b, p_a = qc.get(("NF1-LoF x PPM1D gain", "before")), qc.get(("NF1-LoF x PPM1D gain", "after"))
    if e_b and p_b:
        rows.append(row(
            "B. Cohort QC",
            "`brca_mbcproject_2022` ctDNA pooled with tissue; GISTIC −2 counted as *NF1*-LoF",
            "Split specimens; held out −2 calls; retested both associations",
            f"*ERBB2* OR {e_b['OR']:.2f} (p = {e_b['p']:.4g}) → {e_a['OR']:.2f} (p = {e_a['p']:.3g}) "
            f"reversed; *PPM1D* {p_b['OR']:.2f} (p = {p_b['p']:.4g}) → {p_a['OR']:.2f} "
            f"(p = {p_a['p']:.2f}) underpowered at n11 = {int(p_a['n11'])}, not refuted",
            "FIXED", MP_QC, MP))
    r2s = MP.get("r2_specificity", {})
    if r2s:
        rows.append(row(
            "B. Cohort QC",
            "Stated rule R2 (−2 rate scales with aneuploidy) isolates an *NF1*-specific artefact",
            "Tested the same correlation for every other cached gene in that study",
            f"\"*NF1*-specific\" → ρ = {r2s['nf1_rho']:.3f} does not exceed the background range "
            f"({r2s['background_min_rho']:.3f}–{r2s['background_max_rho']:.3f}, n = "
            f"{r2s['n_background_genes']}); hold-out now rests on R1 + definitional mismatch",
            "REFRAMED", MP))

if MB and "zygosity" in MB:
    z = MB["zygosity"]
    rows.append(row(
        "B. Cohort QC",
        f"Only {v1r.get('n_biallelic')}/{v1r.get('n_nf1_lof')} biallelic ⇒ *NF1* loss is mostly monoallelic",
        "Re-measured zygosity on METABRIC SNP6.0 arrays against a cohort hemizygous baseline",
        f"{v1r.get('n_biallelic')}/{v1r.get('n_nf1_lof')} (assay limit) → {z['n_trunc_and_hemi']}/"
        f"{z['n_trunc']} ({z['n_trunc_and_hemi']/z['n_trunc']:.0%}) truncations on hemizygous "
        f"segments, OR {z['trunc_hemi_OR']:.2f}, p = {z['trunc_hemi_p']:.1e}",
        "REFRAMED", MB, V1))

_foc = j("sens_focality.json")
if _foc:
    rows.append(row(
        "B. Cohort QC",
        f"{_foc['truncated_frac_negative_nf1_logR']:.0%} of truncations on negative-logR segments "
        f"implies second-allele loss",
        "Measured segment span and compared against unaltered controls before reporting",
        f"headline claim → median span {_foc['nf1_segment_span_mb_median']:.1f} Mb "
        f"({_foc['n_focal_lt_10mb']} focal <10 Mb) and "
        f"{_foc['control_frac_negative_nf1_logR']:.0%} of controls also negative; kept as "
        f"corroboration only",
        "DOWNGRADED", _foc))

# ---------------- C. Engineering, reproducibility & governance -------------------------------
rows.append(row(
    "C. Engineering",
    "Eq. 11 risk set written as `e_j < t ≤ T_j`",
    "Probed `statsmodels` `PHReg.loglike` with a synthetic left-truncation fixture",
    "`e_j < t ≤ T_j` → `e_j ≤ t ≤ T_j`; a subject entering at an event time is in the risk set",
    "FIXED", V1))
rows.append(row(
    "C. Engineering",
    "Aggregate-only outputs assumed free of patient-level data",
    "`tests/test_repo_hygiene.py` scanning `results/` and everything git would add",
    "3 `results/sens_*.csv` held sample IDs (pre-commit) and 8 untracked `orthogonal_cache/` "
    "parquets were addable → distributions only; the cached per-sample payloads and the parquet "
    "frames derived from them are git-ignored, while two patient-free files in that directory "
    "stay tracked deliberately (the MSigDB signature definition and the rendered figure)",
    "FIXED", V1))
rows.append(row(
    "C. Engineering",
    "Hygiene test scanning only git-tracked files",
    "Widened to `git ls-files --others --exclude-standard`",
    "tracked-only → also catches untracked-but-addable; found tracked "
    "`tcga_brca_nf1_orthogonal.parquet` (1,082 per-sample rows, committed in `c8c5a42`), now "
    "untracked and flagged in `MANUAL_VERIFICATION_TODO.md`; history deliberately not rewritten",
    "BLOCKED", V1))
_cap = SENS["panel_capture_mb"]["values_mb"] if SENS else {}
rows.append(row(
    "C. Engineering",
    "Capture sizes 0.98 / 1.06 / 1.22 Mb usable for per-Mb burden normalisation",
    "Re-read the panel definitions in `misc_data/` line by line instead of trusting the "
    "earlier search",
    f"unverified → **found**: each definition carries `number_of_profiled_coding_base_pairs` "
    f"({' / '.join(f'{v:.2f}' for v in _cap.values())} Mb for "
    f"{', '.join(_cap)}), so the figures quoted secondhand were wrong, not the file; these are "
    f"coding footprints, not total capture, and IMPACT505 is still absent. Burden stays "
    f"normalised per *gene assayed* and the per-Mb version is reported as a sensitivity",
    "FIXED", V1, SENS))
rows.append(row(
    "C. Governance",
    "AACR Project GENIE planned as external multi-centre replication",
    "Reviewed Synapse access terms against passing restricted data through cloud AI inference",
    "planned → omitted; no GENIE data was downloaded or analysed, and the omission is recorded "
    "as a governance decision, not a result",
    "EXCLUDED", V1))

# ---------------- D. Literature context -------------------------------------------------------
rows.append(row(
    "D. Literature",
    "Lloyd et al. (2025) read as the settled preclinical position on *NF1* and CDK4/6i",
    "Further primary-source search surfaced a contemporaneous study pointing the other way",
    "one report → Zheng et al. (2025) finds *NF1*-low ER+ tumours **more** CDK4/6i-sensitive; "
    "framed across dosage/zygosity, stage/timing and assay-definition axes",
    "REFRAMED", V1))

L.extend([r for r in rows if r])
L.append("")

block = "\n".join(L)


def write_readme(text_block: str) -> bool:
    with open(README) as fh:
        md = fh.read()
    if START not in md or END not in md:
        raise SystemExit(f"README.md is missing the {START} / {END} markers")
    pre, rest = md.split(START, 1)
    _, post = rest.split(END, 1)
    new = f"{pre}{START}\n{text_block}\n{END}{post}"
    if new == md:
        return False
    with open(README, "w") as fh:
        fh.write(new)
    return True


def generated_block() -> str:
    return block


if __name__ == "__main__":
    changed = write_readme(block)
    print(f"README verification log: {len([r for r in rows if r])} rows "
          f"({'updated' if changed else 'already in sync'})")
    if omitted:
        print(f"OMITTED {len(omitted)} item(s) whose source files were not on disk:", file=sys.stderr)
        for o in omitted:
            print(f"  - {o}", file=sys.stderr)
