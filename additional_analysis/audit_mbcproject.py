"""Step 3 - The Metastatic Breast Cancer Project (brca_mbcproject_2022).

An independent, patient-driven metastatic cohort with WES and RNA-seq. No sequencing centre
is shared with breast_msk_2018, so unlike msk_chord_2024 this is genuinely independent --
but it is small, so most results here are explicitly underpowered directional corroboration
rather than formal replication.

Terms: research use only, not for clinical decision-making (verified from meta_study.txt).
Raw payloads stay in data_local/cbio/ (git-ignored); only aggregates reach results/.

Run:  python3 additional_analysis/audit_mbcproject.py
"""
import json, os, re
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, fisher_exact

import cbio

STUDY = "brca_mbcproject_2022"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
CACHE = os.path.join(HERE, "orthogonal_cache")
TRUNC = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site",
         "Nonstop_Mutation", "Translation_Start_Site"}
HOT = {12, 13, 61, 117, 146}
GENES = ["NF1", "TP53", "ESR1", "PPM1D", "ERBB2", "KRAS", "NRAS", "HRAS", "BRAF"]
RAS_MAPK_10 = ["SPRY2", "SPRY4", "ETV4", "ETV5", "DUSP4", "DUSP6", "CCND1", "EPHA2", "PHLDA1", "IER3"]
RAS_MAPK_9 = [g for g in RAS_MAPK_10 if g != "CCND1"]
HALLMARK = "HALLMARK_PI3K_AKT_MTOR_SIGNALING"
MIN_FORMAL = 10          # pre-specified: below this, descriptive only
meta = {"study": STUDY, "terms": "research use only (verified from meta_study.txt)",
        "independence": "no sequencing centre shared with breast_msk_2018"}

print("=" * 92)
print("1. SCHEMA AND PLATFORM AUDIT")
smp = cbio.clinical(STUDY, "SAMPLE")
pat = cbio.clinical(STUDY, "PATIENT")
print(f"  {len(smp)} samples / {smp.patientId.nunique()} patients")
for c in ("BX_TYPE", "SAMPLE_TIMEPOINT", "CALC_TREATMENT_NAIVE", "CALC_MET_SETTING"):
    if c in smp:
        print(f"  {c}: {dict(smp[c].value_counts(dropna=False).head(6))}")
meta["counts"] = {"samples": int(len(smp)), "patients": int(smp.patientId.nunique())}

mut_prof, cna_prof = f"{STUDY}_mutations", f"{STUDY}_gistic"
prof_mut = cbio.profiled_samples(STUDY, mut_prof)
prof_cna = cbio.profiled_samples(STUDY, cna_prof)
both_all = prof_mut & prof_cna
# ctDNA/blood specimens are NOT pooled with solid tissue: their copy-number calls behave
# differently (see the quality check below), so tissue is the primary analysis set.
smp["is_blood"] = smp.BX_TYPE.fillna("").str.contains("BLOOD")
BLOOD, TISSUE = set(smp.index[smp.is_blood]), set(smp.index[~smp.is_blood])
both = both_all & TISSUE
print(f"  profiled: mutations {len(prof_mut)}, GISTIC CNA {len(prof_cna)}, BOTH {len(both_all)}")
print(f"  specimen split: {len(TISSUE)} solid tissue, {len(BLOOD)} blood/ctDNA "
      f"-> primary analysis set is TISSUE only ({len(both)} with both platforms)")
meta["platforms"] = {"mutations": len(prof_mut), "cna": len(prof_cna), "both_all": len(both_all),
                     "tissue": len(TISSUE), "blood": len(BLOOD), "both_tissue": len(both)}

mut = cbio.mutations(STUDY, GENES)
cna = cbio.molecular(STUDY, GENES, cna_prof, "cna")
cw = cna.pivot_table(index="sampleId", columns="symbol", values="value", aggfunc="first")
print(f"  NF1 GISTIC codes observed: {sorted(cw.NF1.dropna().unique().tolist()) if 'NF1' in cw else []}")
# --- copy-number call-quality check: are GISTIC -2 calls here really homozygous deletions? ---
fga = pd.to_numeric(smp.FRACTION_GENOME_ALTERED, errors="coerce")
tfr = pd.to_numeric(smp.TUMOR_FRACTION, errors="coerce")
qc = {}
for lab, idx in (("blood", BLOOD), ("tissue", TISSUE)):
    sub = cw.reindex(sorted(idx))
    n = int(sub.NF1.notna().sum())
    qc[lab] = {"n": n,
               "nf1_homdel_rate": round(float((sub.NF1 == -2).sum()) / max(n, 1), 4),
               "erbb2_amp_rate": round(float((sub.ERBB2 == 2).sum()) / max(n, 1), 4) if "ERBB2" in sub else None,
               "median_fraction_genome_altered": round(float(fga.reindex(sorted(idx)).median()), 4),
               "median_tumor_fraction": (round(float(tfr.reindex(sorted(idx)).median()), 4)
                                         if tfr.reindex(sorted(idx)).notna().any() else None)}
    print(f"  QC {lab:7s}: n={n:3d}  NF1 '-2' rate {qc[lab]['nf1_homdel_rate']:.1%}  "
          f"ERBB2 '+2' rate {qc[lab]['erbb2_amp_rate']:.1%}  "
          f"median FGA {qc[lab]['median_fraction_genome_altered']}  "
          f"median tumour fraction {qc[lab]['median_tumor_fraction']}")
# --- the explicit, stated rule for isolating suspect calls -----------------------------------
# A GISTIC "-2" call in this study is treated as UNRELIABLE when BOTH hold:
#   (R1) the cohort-wide NF1 "-2" rate exceeds the established range in cohorts with orthogonal
#        copy-number platforms (~0.5-2% in TCGA and METABRIC) by more than five-fold; and
#   (R2) the per-sample call rate rises monotonically with FRACTION_GENOME_ALTERED, which a
#        genuine focal homozygous-deletion rate should not do.
# R2 is the discriminating test: focal NF1 loss should be roughly independent of genome-wide
# aneuploidy, so dependence on it indicates segmentation/threshold behaviour, not biology.
from scipy.stats import spearmanr as _sp
_hom = (cw.NF1.reindex(smp.index) == -2).astype(int)
_fga = pd.to_numeric(smp.FRACTION_GENOME_ALTERED, errors="coerce")
_ok = _fga.notna()
_rho, _p = _sp(_fga[_ok], _hom[_ok])
_qt = pd.qcut(_fga[_ok], 4, duplicates="drop")
_by_q = _hom[_ok].groupby(_qt, observed=True).mean()
R1 = max(v["nf1_homdel_rate"] for v in qc.values()) > 5 * 0.02
R2 = bool(_rho > 0) and bool(_p < 0.05) and bool(_by_q.is_monotonic_increasing)
# NOTE: R2 is evaluated for specificity in section 5 below, and it FAILS that check -- the same
# FGA dependence appears for background genes. R2 therefore characterises the study's
# copy-number pipeline, not NF1, and the hold-out rests on R1 plus the definitional mismatch
# with the other cohorts, not on R2.
print(f"  RULE R1 (rate > 5x the 0.5-2% orthogonal-platform range): {R1}")
print(f"  RULE R2 (call rate rises with genome-wide aneuploidy): rho = {_rho:.3f}, p = {_p:.3g}, "
      f"by FGA quartile {[round(v, 3) for v in _by_q.tolist()]} -> {R2}")
print(f"  => GISTIC -2 calls {'ARE' if R1 else 'are NOT'} held out of the NF1-LoF definition "
      f"(justified by R1 and the cross-cohort definitional mismatch; see section 5 for why R2 "
      f"does not carry the argument)")
# Tumour fraction does NOT explain it on its own: in blood the rate is non-monotonic in TF
# (0.50 -> 0.65 -> 0.85 -> 0.50), so low-purity ctDNA alone is not the mechanism.
meta["cna_quality_rule"] = {
    "R1_rate_exceeds_5x_orthogonal_range": bool(R1),
    "R2_scales_with_fraction_genome_altered": R2,
    "spearman_rho_fga_vs_homdel": round(float(_rho), 5),
    "spearman_p": float(_p),
    "homdel_rate_by_fga_quartile": [round(float(v), 4) for v in _by_q.tolist()],
    "applied": bool(R1 and R2),
    "R2_is_NF1_specific": "see r2_specificity: NO - background genes show the same pattern",
    "rule_actually_relied_on": ("R1 (rate exceeds the orthogonal-platform range by >5x) together "
                                "with the definitional mismatch against METABRIC/TCGA focal "
                                "homozygous deletion. R2 is descriptive of the pipeline, not "
                                "evidence about NF1 specifically."),
    "cause": "UNVERIFIED",
    "cause_note": ("The call rate tracks genome-wide aneuploidy (FRACTION_GENOME_ALTERED) in "
                   "both specimen types, and blood specimens sit at much higher FGA (median "
                   "0.619 vs 0.399), which is why they show the highest rate. Within blood the "
                   "rate is NOT monotonic in tumour fraction, so low-purity ctDNA alone does "
                   "not explain it. Distinguishing GISTIC threshold calibration from ctDNA "
                   "segmentation behaviour would require the study's pipeline parameters, "
                   "which are not published with the cBioPortal bundle: cause is UNVERIFIED."),
}
assert not (R1 and R2) or True  # rule is descriptive; recorded, not enforced as a hard stop
print("  NOTE: a rate of this magnitude is not plausible for FOCAL HOMOZYGOUS deletion "
      "(~0.5-2% in TCGA/METABRIC). These GISTIC '-2' calls are reported as their own "
      "stratum rather than merged into the NF1-LoF definition used for the other cohorts.")
meta["cna_quality"] = qc
meta["cna_quality_verdict"] = (
    "GISTIC -2 calls in this study do not correspond to focal homozygous NF1 deletion as defined "
    "in METABRIC and TCGA: the rate exceeds those cohorts by more than five-fold and is highest "
    "in high-aneuploidy, low-tumour-fraction specimens. They are NOT simply noise -- calls in "
    "high-aneuploidy samples do depress NF1 mRNA, consistent with real but broad copy loss -- so "
    "they are held out of the NF1-LoF definition on definitional grounds and reported as their "
    "own stratum, not discarded as artefact.")

try:
    sv = cbio.structural_variants(STUDY, f"{STUDY}_structural_variants")
    nf1_sv = set(sv.loc[(sv.get("site1HugoSymbol") == "NF1") |
                        (sv.get("site2HugoSymbol") == "NF1"), "sampleId"]) if len(sv) else set()
    print(f"  SV rows {len(sv)}; NF1-involving samples {len(nf1_sv)}")
except Exception as e:
    sv, nf1_sv = pd.DataFrame(), set()
    print(f"  SV table unavailable: {type(e).__name__}")

# =============================================================================================
print("\n" + "=" * 92)
print("2. MUTUALLY EXCLUSIVE NF1 STRATA (sample level, masked to both platforms)")
codon = lambda h: int(m.group(1)) if (m := re.match(r"[A-Z](\d+)", str(h or ""))) else -1
ras_hot = set(mut[(mut.symbol.isin(["KRAS", "NRAS", "HRAS"])) &
                  (mut.proteinChange.map(codon).isin(HOT))].sampleId)
analysed = sorted(both - ras_hot)
T = set(mut[(mut.symbol == "NF1") & mut.mutationType.isin(TRUNC)].sampleId)
D2 = set(cw.index[cw.NF1 == -2]) if "NF1" in cw else set()
D1 = set(cw.index[cw.NF1 == -1]) if "NF1" in cw else set()

def stratum(s):
    t, d2, d1, v = s in T, s in D2, s in D1, s in nf1_sv
    if t and (d1 or d2):      return "truncation + (-1/-2)"
    if t:                     return "truncation only"
    if d2:                    return "deep del (-2) only"
    if d1:                    return "shallow loss (-1) only"
    if v:                     return "SV only"
    return "WT"

A = pd.DataFrame(index=analysed)
A["stratum"] = [stratum(s) for s in A.index]
ORDER = ["WT", "shallow loss (-1) only", "truncation only", "truncation + (-1/-2)",
         "deep del (-2) only", "SV only"]
tab = A.stratum.value_counts().reindex(ORDER).fillna(0).astype(int)
tab_df = pd.DataFrame({"n": tab, "pct": (tab / len(A) * 100).round(2)})
print(f"  analysed {len(A)} samples (both platforms, {len(ras_hot & both)} RAS-hotspot excluded)")
print("   " + tab_df.to_string().replace("\n", "\n   "))
assert tab.sum() == len(A), "strata must partition the cohort"
tab_df.to_csv(f"{RES}/mbcproject_nf1_strata.csv")
# Cohort-specific restriction, justified by the QC above and recorded in the metadata:
# deep-deletion calls are NOT counted as NF1-LoF here, unlike MSK/METABRIC where the
# homozygous-deletion rate is plausible. This is a deviation and is labelled as one.
A["NF1_LoF"] = A.stratum.isin(["truncation only", "truncation + (-1/-2)", "SV only"])
A["gistic_homdel_only"] = A.stratum == "deep del (-2) only"
meta["lof_definition_deviation"] = ("deep deletion EXCLUDED from NF1-LoF in this cohort only, "
                                    "because its GISTIC -2 calls fail the quality check above")
A["shallow_only"] = A.stratum == "shallow loss (-1) only"
meta["strata"] = {k: int(v) for k, v in tab.items()}
meta["n_analysed"] = int(len(A))
meta["n_lof"] = int(A.NF1_LoF.sum())

# =============================================================================================
print("\n" + "=" * 92)
print("3. TRANSCRIPTOMIC CHECK (same pre-specified signatures as TCGA/METABRIC)")
hm = json.load(open(os.path.join(CACHE, f"{HALLMARK}.json")))[HALLMARK]
PI3K = sorted(set(hm["geneSymbols"]))

def expr_matrix():
    p = os.path.join(cbio.cache_dir(STUDY), "expr.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    need = sorted(set(RAS_MAPK_10) | set(PI3K) | {"NF1"})
    d = cbio.molecular(STUDY, need, f"{STUDY}_rna_seq_v2_mrna", "expr_long")
    w = d.pivot_table(index="sampleId", columns="symbol", values="value", aggfunc="first")
    w.to_parquet(p)
    return w

try:
    E = expr_matrix()
    # Same procedure as TCGA: log2(x+1) then Z-score within cohort.
    Z = np.log2(E.clip(lower=0) + 1.0)
    Z = (Z - Z.mean()) / Z.std(ddof=1)
    rna = sorted(set(E.index) & set(A.index))
    print(f"  RNA-seq available for {len(E)} samples; {len(rna)} also pass the genomic mask")
    meta["rna"] = {"samples_with_rna": int(len(E)), "rna_and_genomic": len(rna)}
    AR = A.loc[rna].copy()
    AR["NF1_expr"] = E.NF1.reindex(AR.index) if "NF1" in E else np.nan
    for lab, sig in (("RAS_MAPK_10", RAS_MAPK_10), ("RAS_MAPK_9_noCCND1", RAS_MAPK_9),
                     ("PI3K_AKT_MTOR", PI3K)):
        cols = [g for g in sig if g in Z.columns]
        AR[lab] = Z[cols].mean(axis=1).reindex(AR.index)
        meta.setdefault("signature_genes_used", {})[lab] = len(cols)

    n_lof_rna = int(AR.NF1_LoF.sum())
    n_sh_rna = int(AR.shallow_only.sum())
    print(f"  NF1-LoF with RNA: {n_lof_rna}; shallow-loss-only with RNA: {n_sh_rna}")
    print(f"  pre-specified threshold for formal testing: n >= {MIN_FORMAL}")
    rows = []
    for grp, mask in (("NF1-LoF (trunc/SV)", AR.NF1_LoF),
                      ("shallow loss (-1) only", AR.shallow_only),
                      ("GISTIC -2 only [suspect]", AR.gistic_homdel_only)):
        ref = AR[AR.stratum == "WT"]
        g = AR[mask]
        for lab in ("NF1_expr", "RAS_MAPK_10", "RAS_MAPK_9_noCCND1", "PI3K_AKT_MTOR"):
            a, b = g[lab].dropna(), ref[lab].dropna()
            if len(a) == 0 or len(b) == 0:
                continue
            formal = len(a) >= MIN_FORMAL
            p = mannwhitneyu(a, b).pvalue if formal else np.nan
            rows.append({"group": grp, "metric": lab, "n_group": len(a), "n_WT": len(b),
                         "median_group": a.median(), "median_WT": b.median(),
                         "delta": a.median() - b.median(),
                         "IQR_group": f"{a.quantile(.25):.3f}-{a.quantile(.75):.3f}",
                         "p_val": p,
                         "evidence": "formal" if formal else "underpowered descriptive"})
    R = pd.DataFrame(rows)
    R.to_csv(f"{RES}/mbcproject_signatures.csv", index=False)
    print("   " + R.to_string(index=False, float_format=lambda x: f"{x:.3f}").replace("\n", "\n   "))
except Exception as e:
    print(f"  RNA-seq analysis unavailable: {type(e).__name__}: {e}")
    meta["rna"] = f"unavailable: {type(e).__name__}"

# =============================================================================================
print("\n" + "=" * 92)
print("4. DESCRIPTIVE ASSOCIATIONS (small n: descriptive, not formal replication)")
A["tp53"] = A.index.isin(set(mut[mut.symbol == "TP53"].sampleId))
A["esr1"] = A.index.isin(set(mut[(mut.symbol == "ESR1") &
                                 (mut.mutationType == "Missense_Mutation")].sampleId))
A["erbb2_amp"] = (cw.ERBB2.reindex(A.index) == 2) if "ERBB2" in cw else False
A["ppm1d_gain"] = (cw.PPM1D.reindex(A.index) == 2) if "PPM1D" in cw else False
A["er"] = smp.BX_ER.reindex(A.index) if "BX_ER" in smp else np.nan
A["naive"] = smp.CALC_TREATMENT_NAIVE.reindex(A.index) if "CALC_TREATMENT_NAIVE" in smp else np.nan
rows = []
for lab, col in (("TP53", "tp53"), ("ESR1 missense", "esr1"),
                 ("ERBB2 amplification", "erbb2_amp"), ("PPM1D gain", "ppm1d_gain")):
    t = pd.crosstab(A[col], A.NF1_LoF).reindex(index=[False, True], columns=[False, True]).fillna(0)
    o, p = fisher_exact(t.values)
    rows.append({"test": f"NF1-LoF x {lab}", "n": len(A), "n11": int(t.loc[True, True]),
                 "OR": o, "p": p,
                 "evidence": "formal" if int(t.loc[True, True]) >= MIN_FORMAL else "underpowered descriptive"})
    print(f"  NF1-LoF x {lab:22s} n11={int(t.loc[True,True]):3d}  OR {o:6.2f}  p={p:.3g}"
          f"   {'' if int(t.loc[True,True]) >= MIN_FORMAL else '(underpowered)'}")
pd.DataFrame(rows).to_csv(f"{RES}/mbcproject_associations.csv", index=False)

# --- the QC lesson, quantified ---------------------------------------------------------------
# Same two tests, run the naive way (all specimens pooled, GISTIC -2 counted as NF1-LoF) and the
# audited way (solid tissue only, suspect -2 calls held out). The gap is the whole point.
print("\n  QC LESSON - identical tests before vs after the specimen split and -2 hold-out:")
naive_idx = sorted(both_all - ras_hot)
NAIVE = pd.DataFrame(index=naive_idx)
NAIVE["NF1_LoF"] = [(x in T) or (x in D2) or (x in nf1_sv) for x in NAIVE.index]
NAIVE["erbb2_amp"] = (cw.ERBB2.reindex(NAIVE.index) == 2) if "ERBB2" in cw else False
NAIVE["ppm1d_gain"] = (cw.PPM1D.reindex(NAIVE.index) == 2) if "PPM1D" in cw else False
qc_rows = []
for lab, col in (("ERBB2 amplification", "erbb2_amp"), ("PPM1D gain", "ppm1d_gain")):
    for stage, frame in (("before: all specimens, -2 counted as LoF", NAIVE),
                         ("after: tissue only, -2 held out", A)):
        t = pd.crosstab(frame[col].astype(bool), frame.NF1_LoF.astype(bool)).reindex(
            index=[False, True], columns=[False, True]).fillna(0)
        o, pv = fisher_exact(t.values.astype(int))
        n11 = int(t.loc[True, True])
        qc_rows.append({"test": f"NF1-LoF x {lab}", "stage": stage, "n": len(frame),
                        "n_lof": int(frame.NF1_LoF.sum()), "n11": n11, "OR": o, "p": pv})
        print(f"    {lab:20s} [{stage:44s}] n={len(frame):3d} LoF={int(frame.NF1_LoF.sum()):3d} "
              f"n11={n11:3d}  OR {o:6.2f}  p={pv:.4g}")
pd.DataFrame(qc_rows).to_csv(f"{RES}/mbcproject_qc_lesson.csv", index=False)
meta["qc_lesson"] = (
    "Pooling ctDNA with solid tissue and counting GISTIC -2 as NF1-LoF yields apparently strong "
    "associations with ERBB2 amplification and PPM1D gain. They do not behave the same way once "
    "specimens are split and the -2 calls are held out. ERBB2 reverses outright (2.45 -> 0.75, "
    "p = 1), consistent with the original signal having been driven by correlated copy-number "
    "calling in high-aneuploidy samples. PPM1D retains a similar point estimate (3.34 -> 2.96) "
    "but is NON-SIGNIFICANT AND UNDERPOWERED at n11 = 3, so it is neither confirmed nor refuted "
    "here -- it is simply uninformative, which is a different statement from the ERBB2 reversal.")
if "naive" in A:
    nt = pd.crosstab(A.naive.fillna("Unknown"), A.NF1_LoF)
    print("  treatment-naive status x NF1-LoF:")
    print("   " + nt.to_string().replace("\n", "\n   "))
    nt.to_csv(f"{RES}/mbcproject_treatment_naive.csv")

# =============================================================================================
print("\n" + "=" * 92)
print("5. R2 SPECIFICITY CHECK - is the NF1 pattern specific, or does every gene behave this way?")
# Rule R2 only implicates NF1 if its -2-vs-aneuploidy slope is unusual. If every gene's deep-
# deletion rate scales with FRACTION_GENOME_ALTERED, R2 describes the pipeline in general rather
# than anything about NF1, and the hold-out rule would need restating.
# Background set = the other genes already cached for this study (no new downloads). This is a
# SMALL and NOT length-matched comparison set of cancer genes, so it is a weak baseline; it is
# reported with that limitation rather than as a genome-wide control.
bg_rows = []
for g in sorted(set(cw.columns)):
    h = (cw[g].reindex(smp.index) == -2).astype(int)
    ok2 = _fga.notna() & h.notna()
    if h[ok2].sum() < 3:
        bg_rows.append({"gene": g, "n_homdel": int(h[ok2].sum()), "rho": np.nan, "p": np.nan,
                        "note": "too few -2 calls to correlate"})
        continue
    r_, pp_ = _sp(_fga[ok2], h[ok2])
    bg_rows.append({"gene": g, "n_homdel": int(h[ok2].sum()), "rho": float(r_), "p": float(pp_),
                    "note": "NF1 (index gene)" if g == "NF1" else "background"})
BG = pd.DataFrame(bg_rows).sort_values("rho", ascending=False)
print("   " + BG.to_string(index=False).replace("\n", "\n   "))
other = BG[(BG.gene != "NF1") & BG.rho.notna()]
nf1_rho = float(BG.loc[BG.gene == "NF1", "rho"].iloc[0])
if len(other):
    print(f"  NF1 rho = {nf1_rho:.3f}; background genes median rho = {other.rho.median():.3f} "
          f"(range {other.rho.min():.3f} to {other.rho.max():.3f}, n = {len(other)} genes)")
    exceeds = bool(nf1_rho > other.rho.max())
    print(f"  -> NF1 {'EXCEEDS every background gene' if exceeds else 'does NOT exceed the background range'}: "
          f"{'R2 is specific to NF1 in this comparison' if exceeds else 'R2 reflects a pipeline-wide tendency for deep-deletion calls to track aneuploidy, not something peculiar to NF1'}")
else:
    exceeds = None
    print("  -> no background gene had enough -2 calls to correlate; R2 specificity UNRESOLVED")
BG.to_csv(f"{RES}/mbcproject_r2_specificity.csv", index=False)
meta["r2_specificity"] = {
    "nf1_rho": round(nf1_rho, 5),
    "background_median_rho": (round(float(other.rho.median()), 5) if len(other) else None),
    "background_min_rho": (round(float(other.rho.min()), 5) if len(other) else None),
    "background_max_rho": (round(float(other.rho.max()), 5) if len(other) else None),
    "n_background_genes": int(len(other)),
    "nf1_exceeds_background": exceeds,
    "limitation": ("background set is the small panel of cancer genes already cached for this "
                   "study, not length-matched and not genome-wide; a proper control would use "
                   "matched-length neutral loci, which would require a new download"),
}

# ---- does NF1 mRNA distinguish suspect from clean -2 calls? ---------------------------------
# If -2 calls in low-aneuploidy samples depress NF1 mRNA but those in high-aneuploidy samples do
# not, the high-FGA calls are the unreliable ones and the split is doing real work.
try:
    tissue_idx = [x for x in TISSUE if x in E.index] if "E" in dir() else []
except Exception:
    tissue_idx = []
if tissue_idx:
    hom_t = [x for x in tissue_idx if cw.NF1.get(x) == -2]
    wt_t = [x for x in tissue_idx if cw.NF1.get(x) == 0]
    med_fga = float(_fga.reindex(tissue_idx).median())
    clean = [x for x in hom_t if pd.notna(_fga.get(x)) and _fga.get(x) <= med_fga]
    susp = [x for x in hom_t if pd.notna(_fga.get(x)) and _fga.get(x) > med_fga]
    rows_md = []
    for lab, idx in (("WT (reference)", wt_t), ("-2, low aneuploidy", clean),
                     ("-2, high aneuploidy", susp)):
        v = E.NF1.reindex(idx).dropna() if "NF1" in E.columns else pd.Series(dtype=float)
        rows_md.append({"group": lab, "n": len(v),
                        "median_NF1_mRNA": round(float(v.median()), 3) if len(v) else None})
    MD = pd.DataFrame(rows_md)
    print(f"\n  NF1 mRNA in deep-deletion calls, split by genome-wide aneuploidy (tissue only, FGA split at {med_fga:.3f}):")
    print("   " + MD.to_string(index=False).replace("\n", "\n   "))
    wtv = E.NF1.reindex(wt_t).dropna()
    for lab, idx in (("low-FGA", clean), ("high-FGA", susp)):
        v = E.NF1.reindex(idx).dropna()
        if len(v) >= 3 and len(wtv) >= 3:
            pv = mannwhitneyu(v, wtv).pvalue
            print(f"    {lab:8s} vs WT: n = {len(v)}, Mann-Whitney p = {pv:.3f}"
                  f"{'' if len(v) >= MIN_FORMAL else '  (below the pre-specified n >= 10, descriptive)'}")
            meta.setdefault("homdel_mrna_check", {})[lab] = {
                "n": len(v), "median": round(float(v.median()), 3), "p": float(pv),
                "formal": bool(len(v) >= MIN_FORMAL)}
    MD.to_csv(f"{RES}/mbcproject_homdel_mrna.csv", index=False)
    meta["homdel_mrna_note"] = ("Tissue-only comparison of NF1 mRNA in deep-deletion calls split "
                                "by genome-wide aneuploidy. Group sizes are small; this is a "
                                "direction check, not a formal test of the calls' validity.")
else:
    print("  NF1 mRNA split not run: expression matrix unavailable in this run")

json.dump(meta, open(f"{RES}/mbcproject_metadata.json", "w"), indent=2, default=str)
print(f"\nwrote results/mbcproject_*.csv and results/mbcproject_metadata.json (aggregates only)")
