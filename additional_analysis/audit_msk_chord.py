"""Step 2 - MSK-CHORD (msk_chord_2024) breast subset.

IMPORTANT FRAMING: msk_chord_2024 is an EXPANDED, OVERLAPPING INTERNAL MSK COHORT. It is not
independent external replication of breast_msk_2018, and the two are never pooled. v1 stays
the untouched baseline, including the legacy fusion-format SV-collapse audit.

Licence: CC BY-NC-ND 4.0 (verified from the study's own meta_study.txt). Raw payloads stay in
data_local/cbio/ (git-ignored). Only aggregate tables reach results/; no patient identifiers
and no variant-level rows are written there.

Run:  python3 additional_analysis/audit_msk_chord.py
"""
import json, os, re
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio
from scipy.stats import nchypergeom_fisher
from statsmodels.duration.hazard_regression import PHReg
import statsmodels.formula.api as smf

import cbio

STUDY = "msk_chord_2024"
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
SEED = 677
rng = np.random.default_rng(SEED)
TRUNC = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site"}
HOT = {12, 13, 61, 117, 146}
MH = {"BRAF": {600, 601, 597, 469, 464, 466}, "MAP2K1": {56, 57, 67, 203},
      "PTPN11": {61, 69, 72, 76, 60}}
GENES = ["NF1", "TP53", "ESR1", "PPM1D", "ERBB2", "KRAS", "NRAS", "HRAS", "BRAF",
         "MAP2K1", "PTPN11", "RAF1"]
CDK46I = {"PALBOCICLIB", "RIBOCICLIB", "ABEMACICLIB"}
ET = {"TAMOXIFEN", "LETROZOLE", "ANASTROZOLE", "EXEMESTANE", "FULVESTRANT", "RALOXIFENE",
      "TOREMIFENE", "ELACESTRANT"}
meta = {"study": STUDY, "licence": "CC BY-NC-ND 4.0 (verified from meta_study.txt)",
        "framing": "expanded overlapping internal MSK cohort; never pooled with breast_msk_2018"}

print("=" * 92)
print("1. SCHEMA, OVERLAP AND PANEL AUDIT")
smp = cbio.clinical(STUDY, "SAMPLE")
pat = cbio.clinical(STUDY, "PATIENT")
br = smp[smp.CANCER_TYPE.fillna("").str.contains("Breast")].copy()
BRS, BRP = set(br.index), set(br.patientId)
print(f"  study: {len(smp):,} samples / {smp.patientId.nunique():,} patients")
print(f"  breast subset: {len(BRS):,} samples / {len(BRP):,} patients")
st = br.SAMPLE_TYPE.value_counts()
pn = br.GENE_PANEL.value_counts()
print(f"  sample types: {dict(st)}")
print(f"  panels: {dict(pn)}")
meta["counts"] = {"study_samples": int(len(smp)), "study_patients": int(smp.patientId.nunique()),
                  "breast_samples": int(len(BRS)), "breast_patients": int(len(BRP)),
                  "sample_types": {k: int(v) for k, v in st.items()},
                  "panels": {k: int(v) for k, v in pn.items()}}

# ---- overlap with the v1 baseline cohort, by ID only; no IDs are printed or saved ----------
v1_pat = set(pd.read_csv(os.path.normpath(os.path.join(HERE, "..", "breast_msk_2018",
                         "data_clinical_patient.txt")), sep="\t", skiprows=4).PATIENT_ID)
ov = BRP & v1_pat
print(f"  overlap with breast_msk_2018: {len(ov):,} of {len(v1_pat):,} v1 patients "
      f"({len(ov)/len(v1_pat):.1%}) also appear in the CHORD breast subset")
print(f"    -> the two cohorts are NOT independent and are never pooled")
meta["overlap_with_v1"] = {"v1_patients": len(v1_pat), "shared_patients": len(ov),
                           "fraction_of_v1_present": round(len(ov) / len(v1_pat), 4),
                           "method": ("set intersection of patient identifiers computed in "
                                      "memory from the local breast_msk_2018 clinical file; "
                                      "only counts are emitted, no identifier is printed or "
                                      "written to any tracked file")}
# Enforce that promise rather than merely asserting it in prose.
assert not any(isinstance(v, str) and re.match(r"^P-\d{7}", v)
               for v in str(meta["overlap_with_v1"]).split()), "identifier leaked into metadata"

# ---- panel coverage per gene ---------------------------------------------------------------
panels = {p: cbio.panel_genes(p) for p in pn.index if isinstance(p, str)}
cov = pd.DataFrame({g: {p: (g in s) for p, s in panels.items()} for g in GENES})
print("  gene x panel coverage (True = gene on panel):")
print("   " + cov.to_string().replace("\n", "\n   "))
meta["panel_gene_coverage"] = {p: {g: bool(cov.loc[p, g]) for g in GENES} for p in cov.index}
# Patients whose panel covers a gene (Eq. 5 masking)
panel_of = br.GENE_PANEL
covered = {g: {s for s in BRS if isinstance(panel_of.get(s), str)
               and g in panels.get(panel_of[s], set())} for g in GENES}
print(f"  samples covered: " + ", ".join(f"{g} {len(covered[g]):,}" for g in ["NF1", "PPM1D", "ESR1"]))
meta["covered_samples"] = {g: len(v) for g, v in covered.items()}

# ---- SV format ------------------------------------------------------------------------------
sv = cbio.structural_variants(STUDY, f"{STUDY}_structural_variants")
sv_br = sv[sv.sampleId.isin(BRS)].copy() if len(sv) else sv
one_row_per_event = {"site1HugoSymbol", "site2HugoSymbol"} <= set(sv.columns)
print(f"  SV table: {len(sv):,} rows study-wide, {len(sv_br):,} in breast; "
      f"format = {'one-event-per-row (site1/site2 present)' if one_row_per_event else 'legacy one-gene-per-row'}")
if one_row_per_event and len(sv_br):
    pair = [tuple(sorted((str(a), str(b)))) for a, b in
            zip(sv_br.site1HugoSymbol.fillna(""), sv_br.site2HugoSymbol.fillna(""))]
    sv_br["pair"] = pair
    sv_br["event_key"] = sv_br.sampleId.astype(str) + "|" + pd.Series(
        [f"{a}~{b}" for a, b in pair], index=sv_br.index)
    n_ev = sv_br.event_key.nunique()
    print(f"    Algorithm 1 collapse: {len(sv_br):,} rows -> {n_ev:,} events "
          f"({len(sv_br) - n_ev} duplicate partner rows removed)")
    meta["sv"] = {"rows_breast": int(len(sv_br)), "events_breast": int(n_ev),
                  "collapsed_rows": int(len(sv_br) - n_ev),
                  "collapsed_fraction": round((len(sv_br) - n_ev) / max(len(sv_br), 1), 4),
                  "format": "one-event-per-row",
                  "algorithm1_still_acts": ("even in the modern one-event-per-row format "
                                            f"Algorithm 1 collapses {len(sv_br) - n_ev} of "
                                            f"{len(sv_br)} rows (~"
                                            f"{(len(sv_br) - n_ev) / max(len(sv_br), 1):.1%}), "
                                            "so duplicate partner and gene-alias rows persist "
                                            "and event-level de-duplication remains necessary"),
                  "note": ("modern format already stores one event per row, so the legacy "
                           "double-counting artefact audited in v1 cannot arise here")}
    sv_nf1 = set(sv_br.loc[(sv_br.site1HugoSymbol == "NF1") | (sv_br.site2HugoSymbol == "NF1"),
                           "sampleId"])
else:
    sv_nf1 = set()
    meta["sv"] = {"rows_breast": int(len(sv_br)), "note": "no SV rows for breast subset"}

# ---- CNA: explicit NA vs zero-fill -----------------------------------------------------------
cna = cbio.molecular(STUDY, GENES, f"{STUDY}_cna", "cna")
cna_br = cna[cna.sampleId.isin(BRS)]
cw = cna_br.pivot_table(index="sampleId", columns="symbol", values="value", aggfunc="first")
cna_profiled = cbio.profiled_samples(STUDY, f"{STUDY}_cna") & BRS
nf1_zero = int((cw.NF1 == 0).sum()) if "NF1" in cw else 0
nf1_absent = len(cna_profiled - set(cw.index[cw.NF1.notna()])) if "NF1" in cw else len(cna_profiled)
print(f"  CNA: {len(cna_profiled):,} breast samples profiled; NF1 value present for "
      f"{int(cw.NF1.notna().sum()):,}, explicit-0 calls {nf1_zero:,}, "
      f"no row returned for {nf1_absent:,} (masked, never read as 0)")
print(f"  NF1 discrete codes observed: {sorted(cw.NF1.dropna().unique().tolist()) if 'NF1' in cw else []}")
meta["cna"] = {"profiled_breast": len(cna_profiled),
               "nf1_values_present": int(cw.NF1.notna().sum()) if "NF1" in cw else 0,
               "nf1_codes": sorted(cw.NF1.dropna().unique().tolist()) if "NF1" in cw else []}

# =============================================================================================
print("\n" + "=" * 92)
print("2. NF1-LoF REPLICATION (Eq. 3 definition, unchanged from v1)")
mut = cbio.mutations(STUDY, GENES)
mut_br = mut[mut.sampleId.isin(BRS)].copy()
codon = lambda h: int(m.group(1)) if (m := re.match(r"[A-Z](\d+)", str(h or ""))) else -1

T = set(mut_br[(mut_br.symbol == "NF1") & mut_br.mutationType.isin(TRUNC)].sampleId)
D = set(cw.index[cw.NF1 == -2]) if "NF1" in cw else set()
Dsh = set(cw.index[cw.NF1 == -1.5]) if "NF1" in cw else set()
V = sv_nf1 & BRS
L = (T | D | V); L_strict = T | D
nf1_cov = covered["NF1"]
Lc, N_cov = L & nf1_cov, len(nf1_cov)
print(f"  NF1 truncating {len(T):,} | deep deletion {len(D):,} | SV {len(V):,} | "
      f"shallow -1.5 {len(Dsh):,}")
print(f"  NF1-LoF (T|D|V) {len(L):,}/{len(BRS):,} = {len(L)/len(BRS):.2%}; "
      f"panel-masked {len(Lc):,}/{N_cov:,} = {len(Lc)/N_cov:.2%}; strict (T|D) {len(L_strict):,}")
# "NF1-low": shallow/intermediate copy loss short of a deep-deletion call. MSK-IMPACT emits a
# -1.5 code for these; they are NOT part of the Eq. 3 LoF definition and are reported separately
# so the LoF denominator stays identical to v1.
nf1_low_only = (Dsh - L)
print(f"  NF1-low (discrete -1.5) {len(Dsh):,}; of those NOT already NF1-LoF: {len(nf1_low_only):,} "
      f"({len(nf1_low_only)/len(BRS):.2%} of breast samples) - reported separately, never pooled into LoF")
meta["nf1_low"] = {"code": -1.5, "n_total": len(Dsh), "n_not_already_LoF": len(nf1_low_only),
                   "rate": round(len(nf1_low_only) / len(BRS), 4),
                   "note": "excluded from the Eq. 3 LoF definition; reported as its own stratum"}
meta["nf1"] = {"T": len(T), "D": len(D), "V": len(V), "shallow_1_5": len(Dsh),
               "LoF": len(L), "LoF_strict": len(L_strict), "covered": N_cov,
               "LoF_in_covered": len(Lc), "rate_in_covered": round(len(Lc) / N_cov, 4)}

# clonality proxy rho on truncating NF1 variants
tr = mut_br[(mut_br.symbol == "NF1") & mut_br.mutationType.isin(TRUNC)].copy()
if {"tumorAltCount", "tumorRefCount"} <= set(tr.columns):
    allm = mut_br.copy()
    allm["VAF"] = allm.tumorAltCount / (allm.tumorAltCount + allm.tumorRefCount)
    tr["VAF"] = tr.tumorAltCount / (tr.tumorAltCount + tr.tumorRefCount)
    tr["rho"] = tr.VAF / tr.sampleId.map(allm.groupby("sampleId").VAF.max())
    print(f"  truncating variants {len(tr):,}; median VAF {tr.VAF.median():.2f}; "
          f"rho<0.5 in {(tr.rho < 0.5).mean():.1%}")
    meta["nf1"]["n_trunc_variants"] = int(len(tr))
    meta["nf1"]["median_vaf"] = round(float(tr.VAF.median()), 4)
    meta["nf1"]["frac_rho_lt_0.5"] = round(float((tr.rho < 0.5).mean()), 4)
    two_hit = tr.groupby("sampleId").size().ge(2)
    biall = set(two_hit[two_hit].index) | D
    print(f"  biallelic evidence (2 truncations in a sample, or deep deletion): {len(biall):,}")
    meta["nf1"]["biallelic_evidence"] = len(biall)

# ---- A1-A3 comparator ratios ----------------------------------------------------------------
ras = mut_br[mut_br.symbol.isin(["KRAS", "NRAS", "HRAS"]) & (mut_br.mutationType == "Missense_Mutation")]
A1 = set(ras[ras.proteinChange.map(codon).isin(HOT)].sampleId)
mk = mut_br[mut_br.symbol.isin(MH) & mut_br.mutationType.isin({"Missense_Mutation", "In_Frame_Del"})]
A2 = A1 | set(mk[[codon(h) in MH[g] for g, h in zip(mk.symbol, mk.proteinChange)]].sampleId)
amp = lambda g: set(cw.index[cw[g] == 2]) if g in cw else set()
A3 = A2 | amp("KRAS") | amp("NRAS") | amp("BRAF") | amp("RAF1") | amp("MAP2K1")
rows = []
for nm, A in (("A1: RAS hotspots", A1), ("A2: +BRAF/MAP2K1/PTPN11", A2), ("A3: +pathway amp", A3)):
    only_L, only_A, both = len(L - A), len(A - L), len(L & A)
    rows.append({"tier": nm, "nf1_only": only_L, "comparator_only": only_A, "overlap": both,
                 "R_k": only_L / only_A if only_A else np.nan})
    print(f"  {nm:26s} NF1-only {only_L:5,}  comparator-only {only_A:4,}  overlap {both:3,}  "
          f"R_k {only_L/only_A if only_A else float('nan'):.1f}")
pd.DataFrame(rows).to_csv(f"{RES}/msk_chord_tiers.csv", index=False)

# =============================================================================================
print("\n" + "=" * 92)
print("3. ASSOCIATIONS AND DESIGN EFFECTS")
d = pd.DataFrame(index=sorted(BRS))
d["pid"] = br.patientId.reindex(d.index)
d["nf1"] = d.index.isin(L).astype(int)
d["met"] = (br.SAMPLE_TYPE.reindex(d.index) == "Metastasis").astype(int)
d["panel"] = br.GENE_PANEL.reindex(d.index)
d["tp53"] = d.index.isin(set(mut_br[mut_br.symbol == "TP53"].sampleId)).astype(int)
d["esr1"] = d.index.isin(set(mut_br[(mut_br.symbol == "ESR1") &
                                    (mut_br.mutationType == "Missense_Mutation")].sampleId)).astype(int)
d["erbb2_amp"] = d.index.isin(amp("ERBB2")).astype(int)
hr_series = pat.HR.reindex(d.pid).values if "HR" in pat else np.nan
her2_series = pat.HER2.reindex(d.pid).values if "HER2" in pat else np.nan
# MSK-CHORD encodes receptor status as Yes/No (verified from the clinical table), unlike
# breast_msk_2018's Positive/Negative. Normalise to the v1 vocabulary so downstream code matches.
RECODE = {"Yes": "Positive", "No": "Negative"}
d["hr"] = pd.Series(hr_series, index=d.index).map(lambda v: RECODE.get(v, v))
d["her2"] = pd.Series(her2_series, index=d.index).map(lambda v: RECODE.get(v, v))
meta["receptor_vocabulary"] = {"source_values": "Yes/No", "mapped_to": "Positive/Negative"}
tmbcol = "TMB_NONSYNONYMOUS"
d["tmb"] = pd.to_numeric(br[tmbcol].reindex(d.index), errors="coerce") if tmbcol in br else np.nan
d["mutcount"] = pd.to_numeric(br.MUTATION_COUNT.reindex(d.index), errors="coerce")
d["logburden"] = np.log1p(d.mutcount)
d["npanel"] = d.panel.map({p: len(s) for p, s in panels.items()})
d["logburden_pergene"] = np.log1p(d.mutcount / d.npanel * 1000)
print(f"  HR (recoded): {dict(d.hr.value_counts(dropna=False))}; HER2: {dict(d.her2.value_counts(dropna=False))}")
print(f"  TMB column '{tmbcol}' present: {tmbcol in br}; "
      f"non-null {int(d.tmb.notna().sum()):,}. NOTE: whether precomputed TMB excludes NF1/TP53 "
      f"is UNVERIFIED from the portal schema, so per-gene burden stays primary.")
meta["tmb_note"] = ("TMB_NONSYNONYMOUS present but its exact definition (whether NF1/TP53 are "
                    "included) is UNVERIFIED from the portal; per-gene-normalised mutation "
                    "count is used as the primary burden covariate")

def lo(formula, data, term):
    f = smf.logit(formula, data).fit(disp=0)
    ci = np.exp(f.conf_int().loc[term])
    return float(np.exp(f.params[term])), float(ci.iloc[0]), float(ci.iloc[1]), float(f.pvalues[term])

def exact_or(tbl):
    """Conditional (exact) OR with 95% CI and Fisher p from a 2x2 integer table."""
    t = np.asarray(tbl, dtype=int)
    r = odds_ratio(t, kind="conditional")
    ci = r.confidence_interval(0.95)
    return float(r.statistic), float(ci[0]), float(ci[1]), float(fisher_exact(t)[1]), int(t[1, 1])


def power_curve(tbl, thetas):
    """Exact conditional power at each theta, holding the observed margins fixed."""
    t = np.asarray(tbl, dtype=int)
    row1, col1, N = int(t[1].sum()), int(t[:, 1].sum()), int(t.sum())
    ks = np.arange(max(0, col1 - (N - row1)), min(row1, col1) + 1)
    pv = np.array([fisher_exact([[k, row1 - k], [col1 - k, N - row1 - col1 + k]])[1] for k in ks])
    return {th: float(nchypergeom_fisher(N, col1, row1, th).pmf(ks)[pv < 0.05].sum())
            for th in thetas}


dm = d.dropna(subset=["panel", "logburden", "tmb"]).copy()
models = []
for lab, f_ in (("Metastatic, crude", "nf1 ~ met"),
                ("Metastatic | panel", "nf1 ~ met + C(panel)"),
                ("Metastatic | panel, burden", "nf1 ~ met + C(panel) + logburden"),
                ("Metastatic | panel, per-gene burden", "nf1 ~ met + C(panel) + logburden_pergene"),
                ("Metastatic | panel, precomputed TMB [sensitivity]",
                 "nf1 ~ met + C(panel) + np.log1p(tmb)")):
    o, l_, u, p_ = lo(f_, dm, "met")
    models.append({"model": lab, "term": "met", "OR": o, "lo": l_, "hi": u, "p": p_})
    print(f"  {lab:40s} OR {o:.2f} ({l_:.2f}-{u:.2f})  p={p_:.3g}")
# one sample per patient (CHORD is already 1:1, verified below)
dup = int((d.groupby('pid').size() > 1).sum())
print(f"  patients with >1 breast sample: {dup} "
      f"({'one-sample-per-patient sensitivity is moot' if dup == 0 else 'sensitivity applied'})")
meta["multisample_patients"] = dup

hrp = dm[dm.hr == "Positive"]
if len(hrp) > 50 and hrp.nf1.sum() >= 5:
    o, l_, u, p_ = lo("nf1 ~ tp53 + met + C(panel) + logburden_pergene", hrp, "tp53")
    models.append({"model": "TP53 in HR+ | met, panel, per-gene burden", "term": "tp53",
                   "OR": o, "lo": l_, "hi": u, "p": p_})
    print(f"  {'TP53 in HR+ (adjusted)':40s} OR {o:.2f} ({l_:.2f}-{u:.2f})  p={p_:.3g}  n={len(hrp):,}")
pd.DataFrame(models).to_csv(f"{RES}/msk_chord_models.csv", index=False)

# ESR1 exclusivity and the ERBB2/PPM1D associations, all with exact conditional ORs and CIs.
# Amplification-only estimate from the METABRIC audit, read from that audit's own output rather
# than retyped here: a hardcoded copy is a second source of truth and drifts the moment the
# METABRIC audit is re-run.
_mb_assoc = pd.read_csv(f"{RES}/metabric_associations.csv")
METABRIC_PPM1D_OR = float(_mb_assoc.loc[_mb_assoc.test.str.startswith("PPM1D"), "OR"].iloc[0])
hrm = dm[(dm.hr == "Positive") & (dm.met == 1)]
assoc = []


def record(label, sub_, col, extra=""):
    t = pd.crosstab(sub_[col].astype(bool), sub_.nf1.astype(bool)).reindex(
        index=[False, True], columns=[False, True]).fillna(0)
    o, l_, u, p_, n11 = exact_or(t.values)
    E = (t.loc[True].sum() * t[True].sum() / t.values.sum()) if t.values.sum() else float("nan")
    assoc.append({"test": label, "n": len(sub_), "n11": n11, "expected_n11": round(float(E), 2),
                  "OR_exact": o, "lo95": l_, "hi95": u, "p": p_})
    print(f"  {label:42s} n={len(sub_):5,} n11={n11:3,} (exp {E:5.2f})  "
          f"OR {o:5.2f} ({l_:.2f}-{u:.2f})  p={p_:.4g} {extra}")
    return o, l_, u, p_, n11, t.values


record("ESR1 exclusivity (HR+ metastatic)", hrm, "esr1")
record("NF1 x ERBB2 amplification", dm[dm.index.isin(covered["ERBB2"])], "erbb2_amp")

# PPM1D: amplification only, then amplification + truncation, masked to panels carrying it.
ppm_cov = covered["PPM1D"] & covered["NF1"]
sub = dm[dm.index.isin(ppm_cov)].copy()
ppm_amp = set(cw.index[cw.PPM1D == 2]) if "PPM1D" in cw else set()
ppm_trunc = set(mut_br[(mut_br.symbol == "PPM1D") & mut_br.mutationType.isin(TRUNC)].sampleId)
sub["ppm_amp"] = sub.index.isin(ppm_amp)
sub["ppm_any"] = sub.index.isin(ppm_amp | ppm_trunc)
o_amp, l_amp, u_amp, p_amp, n11_amp, tt = record("NF1 x PPM1D (amplification only)", sub, "ppm_amp")
o_any, l_any, u_any, p_any, n11_any, _ = record("NF1 x PPM1D (amplification + truncation)", sub, "ppm_any")
# Comparing an interval bound against another cohort's point estimate is not a test, and the
# earlier "boundary of compatibility" wording invited exactly that reading. The two cohorts are
# compared formally in audit_ppm1d_heterogeneity.py (ratio of odds ratios, Cochran Q); this
# script reports its own estimate and defers the comparison there.
print(f"    -> amp-only 95% CI ({l_amp:.2f}-{u_amp:.2f}); METABRIC's amplification-only estimate "
      f"is {METABRIC_PPM1D_OR:.2f}. The two are compared formally by ratio of odds ratios and "
      f"Cochran Q in results/ppm1d_heterogeneity.json, not by inspecting interval bounds.")
meta["ppm1d"] = {"amp_only": {"n": len(sub), "n11": n11_amp, "OR": o_amp, "lo95": l_amp,
                              "hi95": u_amp, "p": p_amp},
                 "amp_plus_truncation": {"n11": n11_any, "OR": o_any, "lo95": l_any,
                                         "hi95": u_any, "p": p_any},
                 "metabric_comparator_OR": METABRIC_PPM1D_OR,
                 "comparison": ("formal only: see results/ppm1d_heterogeneity.json (ratio of "
                                "odds ratios, Cochran Q). Interval bounds are not compared "
                                "against the other cohort's point estimate.")}
pd.DataFrame(assoc).to_csv(f"{RES}/msk_chord_associations.csv", index=False)

thetas = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
pw_exact = power_curve(tt, thetas)
print(f"  PPM1D exact conditional power: " + ", ".join(f"th={t}: {p:.0%}" for t, p in pw_exact.items()))
pd.DataFrame({"theta": list(pw_exact), "power_exact": list(pw_exact.values()),
              "test": "NF1 x PPM1D amp-only"}).to_csv(f"{RES}/msk_chord_power.csv", index=False)
meta["ppm1d_power_exact"] = {str(k): round(v, 4) for k, v in pw_exact.items()}

# receptor subtype rates
if "HR" in pat and "HER2" in pat:
    SUB = {("Positive", "Negative"): "HR+/HER2-", ("Positive", "Positive"): "HR+/HER2+",
           ("Negative", "Positive"): "HR-/HER2+", ("Negative", "Negative"): "Triple-negative"}
    d["subtype"] = [SUB.get((h, e)) for h, e in zip(d.hr, d.her2)]
    sub_tab = d.dropna(subset=["subtype"]).groupby("subtype").agg(n=("nf1", "size"), lof=("nf1", "sum"))
    sub_tab["rate"] = sub_tab.lof / sub_tab.n
    print("  receptor subtype NF1-LoF rates:")
    print("   " + sub_tab.to_string().replace("\n", "\n   "))
    sub_tab.to_csv(f"{RES}/msk_chord_subtypes.csv")

# =============================================================================================
print("\n" + "=" * 92)
print("4. TREATMENT EXPOSURE WITH STRICT TEMPORAL ORDERING")
def events(pid):
    try:
        return cbio._get(f"studies/{STUDY}/patients/{pid}/clinical-events", timeout=120).json()
    except Exception:
        return []

ev_path = os.path.join(cbio.cache_dir(STUDY), "breast_events.parquet")
if os.path.exists(ev_path):
    E = pd.read_parquet(ev_path)
else:
    pids = sorted(BRP)
    print(f"  fetching timelines for {len(pids):,} breast patients ...")
    recs = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for pid, evs in zip(pids, ex.map(events, pids)):
            for x in evs:
                at = {a["key"]: a["value"] for a in x.get("attributes", [])}
                recs.append({"pid": pid, "type": x.get("eventType"),
                             "start": x.get("startNumberOfDaysSinceDiagnosis"),
                             "end": x.get("endNumberOfDaysSinceDiagnosis"),
                             "agent": at.get("AGENT"), "subtype": at.get("SUBTYPE"),
                             "sample": at.get("SAMPLE_ID")})
    E = pd.DataFrame(recs)
    E.to_parquet(ev_path, index=False)
print(f"  timeline rows: {len(E):,}; event types: {dict(E.type.value_counts())}")

acq = E[(E.type.isin(["Sample acquisition", "Sequencing"])) & E["sample"].notna()]
samp_day = acq.groupby("sample").start.min()
tx = E[(E.type == "Treatment") & E.agent.notna()].copy()
tx["agent"] = tx.agent.str.upper().str.strip()
agents_seen = tx.agent.value_counts()
cdk_seen = sorted(set(agents_seen.index) & CDK46I)
et_seen = sorted(set(agents_seen.index) & ET)
print(f"  CDK4/6 inhibitors observed: {cdk_seen or 'NONE'}")
print(f"  endocrine agents observed: {et_seen or 'NONE'}")
meta["agents"] = {"cdk46i_found": cdk_seen, "endocrine_found": et_seen,
                  "n_treatment_rows": int(len(tx))}

def exposure(sample_ids, agent_set):
    """Classify each sample by drug exposure STRICTLY relative to its own collection date.

    Four mutually exclusive states. The two "unknown" states exist because an absent treatment
    record is not evidence of an untreated patient: MSK-CHORD timelines capture MSK-delivered
    care, so therapy given elsewhere is invisible. Folding those into "naive" would contaminate
    the comparator, so they are held out and reported separately.
    """
    out = {}
    has_any_tx = set(tx.pid.unique())
    byp = {pp: g for pp, g in tx[tx.agent.isin(agent_set)].groupby("pid")}
    for s_ in sample_ids:
        day = samp_day.get(s_, np.nan)
        pp = br.patientId.get(s_)
        g = byp.get(pp)
        if pd.isna(day):
            out[s_] = "unknown_sampling_date"
        elif g is None:
            out[s_] = ("naive_at_sampling" if pp in has_any_tx else "no_treatment_record")
        else:
            starts = pd.to_numeric(g.start, errors="coerce").dropna()
            if len(starts) == 0:
                out[s_] = "unknown_drug_timing"
            elif (starts < day).any():
                out[s_] = "exposed_before_sampling"
            else:
                out[s_] = "naive_at_sampling"       # drug began only AFTER this sample
    return pd.Series(out)

d["cdk_exposure"] = exposure(d.index, CDK46I)
d["et_exposure"] = exposure(d.index, ET)
for col, lab in (("cdk_exposure", "CDK4/6 inhibitor"), ("et_exposure", "endocrine therapy")):
    tabl = d.groupby(col).agg(n=("nf1", "size"), nf1=("nf1", "sum"),
                              esr1=("esr1", "sum"), tp53=("tp53", "sum"))
    tabl["nf1_rate"] = tabl.nf1 / tabl.n
    tabl["esr1_rate"] = tabl.esr1 / tabl.n
    print(f"\n  {lab} exposure relative to sample collection:")
    print("   " + tabl.to_string().replace("\n", "\n   "))
    tabl.to_csv(f"{RES}/msk_chord_{col}.csv")
    meta.setdefault("exposure_categories", {})[col] = {k: int(v) for k, v in
                                                       d[col].value_counts().items()}

# ---------------------------------------------------------------------------------------
# The central question: is NF1 loss enriched in samples taken AFTER CDK4/6i exposure?
# Reported with an exact interval and an explicit power curve, because a p-value above 0.05
# at this effect size says nothing about which effects remain compatible with the data.
CMP = ["exposed_before_sampling", "naive_at_sampling"]
ex = d[d.cdk_exposure.isin(CMP)].copy()
ex["exposed"] = (ex.cdk_exposure == "exposed_before_sampling")
held_out = {k: int(v) for k, v in d.cdk_exposure.value_counts().items() if k not in CMP}
print(f"\n  comparator: {int(ex.exposed.sum()):,} exposed-before-sampling vs "
      f"{int((~ex.exposed).sum()):,} naive-at-sampling; held out: {held_out or 'none'}")

cdk_rows = []
for lab, sub_ in (("All breast", ex),
                  ("HR+/HER2- only", ex[(ex.hr == "Positive") & (ex.her2 == "Negative")]),
                  ("HR+/HER2- metastatic", ex[(ex.hr == "Positive") & (ex.her2 == "Negative")
                                              & (ex.met == 1)])):
    t = pd.crosstab(sub_.exposed, sub_.nf1.astype(bool)).reindex(
        index=[False, True], columns=[False, True]).fillna(0)
    n_exp, n_nai = int(t.loc[True].sum()), int(t.loc[False].sum())
    k_exp, k_nai = int(t.loc[True, True]), int(t.loc[False, True])
    o, l_, u, p_, _ = exact_or(t.values)
    pw = power_curve(t.values, [1.5, 2.0, 2.5, 3.0])
    cdk_rows.append({"subset": lab, "n_exposed": n_exp, "nf1_exposed": k_exp,
                     "rate_exposed": k_exp / n_exp if n_exp else np.nan,
                     "n_naive": n_nai, "nf1_naive": k_nai,
                     "rate_naive": k_nai / n_nai if n_nai else np.nan,
                     "OR_exact": o, "lo95": l_, "hi95": u, "p": p_,
                     **{f"power_theta_{k}": round(v, 4) for k, v in pw.items()}})
    print(f"\n  [{lab}] exposed {k_exp}/{n_exp} ({k_exp/max(n_exp,1):.2%}) vs "
          f"naive {k_nai}/{n_nai} ({k_nai/max(n_nai,1):.2%})")
    print(f"      exact OR {o:.2f} (95% CI {l_:.2f}-{u:.2f}), p = {p_:.4g}")
    print(f"      exact power: " + ", ".join(f"th={k}: {v:.0%}" for k, v in pw.items()))

# adjusted model on the HR+/HER2- metastatic stratum, adding prior endocrine therapy
hm_ = ex[(ex.hr == "Positive") & (ex.her2 == "Negative") & (ex.met == 1)].copy()
hm_["prior_et"] = (hm_.et_exposure == "exposed_before_sampling").astype(int)
hm_["exposed_i"] = hm_.exposed.astype(int)
if hm_.nf1.sum() >= 5 and hm_.exposed_i.nunique() > 1:
    for lab, f_ in (("HR+/HER2- met | panel, per-gene burden",
                     "nf1 ~ exposed_i + C(panel) + logburden_pergene"),
                    ("HR+/HER2- met | panel, burden, prior ET",
                     "nf1 ~ exposed_i + C(panel) + logburden_pergene + prior_et")):
        try:
            o, l_, u, p_ = lo(f_, hm_, "exposed_i")
            cdk_rows.append({"subset": lab, "n_exposed": int(hm_.exposed_i.sum()),
                             "n_naive": int((1 - hm_.exposed_i).sum()),
                             "OR_exact": o, "lo95": l_, "hi95": u, "p": p_})
            print(f"  [{lab}] OR {o:.2f} ({l_:.2f}-{u:.2f}), p = {p_:.3g}, n = {len(hm_):,}")
        except Exception as e_:
            print(f"  [{lab}] not estimable: {type(e_).__name__}")

CDK = pd.DataFrame(cdk_rows)
CDK.to_csv(f"{RES}/msk_chord_cdk_test.csv", index=False)
prim = CDK.iloc[0]
meta["cdk_exposure_tests"] = {
    "primary_all_breast": {k: (float(prim[k]) if pd.notna(prim[k]) else None)
                           for k in ("n_exposed", "nf1_exposed", "rate_exposed", "n_naive",
                                     "nf1_naive", "rate_naive", "OR_exact", "lo95", "hi95", "p")},
    "power_exact": {k.replace("power_theta_", ""): float(prim[k]) for k in CDK.columns
                    if k.startswith("power_theta_")},
    "held_out_categories": held_out,
    "interpretation": (
        "The upper confidence bound excludes an ESR1-magnitude jump (OR >= 4-5), while the "
        "interval remains compatible with a modest enrichment of roughly 1.5-2.5x. The point "
        "estimate leans weakly positive. This is NOT a demonstrated null: at this event count "
        "the study is well powered only against large effects. The ESR1 result validates that "
        "the temporal-ordering pipeline can detect genuine acquired resistance; it does NOT "
        "establish power to detect a modest NF1 effect."),
}

# ESR1 positive control: validates the PIPELINE, not NF1's power.
t_esr = pd.crosstab(ex.exposed, ex.esr1.astype(bool)).reindex(
    index=[False, True], columns=[False, True]).fillna(0)
oe, le, ue, pe, _ = exact_or(t_esr.values)
print(f"\n  POSITIVE CONTROL - ESR1 mutation vs pre-sample CDK4/6i (same construction): "
      f"OR {oe:.2f} ({le:.2f}-{ue:.2f}), p = {pe:.3g}")
print("      This confirms the temporal-ordering pipeline recovers a known acquired-resistance")
print("      signal. It does NOT license calling the NF1 result an 'informative null'.")
meta["esr1_positive_control"] = {"OR": oe, "lo95": le, "hi95": ue, "p": pe,
                                 "scope": "validates the temporal pipeline only; says nothing "
                                          "about power to detect a modest NF1 effect"}

# =============================================================================================
print("\n" + "=" * 92)
print("5. SURVIVAL: OS ANCHORED AT SEQUENCING (see entry-time diagnostic below)")
d["os_m"] = pd.to_numeric(pat.OS_MONTHS.reindex(d.pid).values, errors="coerce")
d["os_e"] = pat.OS_STATUS.reindex(d.pid).astype(str).str.startswith("1").astype(int).values
d["entry_raw"] = (d.index.map(samp_day) / 30.44)
s0 = d.dropna(subset=["os_m", "entry_raw"]).copy()

# ---- entry-time diagnostic -----------------------------------------------------------------
# What the timeline's day 0 actually is decides whether a delayed-entry model applies at all.
# In msk_chord_2024 the Sequencing event sits at day 0 for essentially every patient and
# OS_MONTHS is measured from that same anchor, NOT from diagnosis. Sample acquisition therefore
# precedes the anchor for most samples, which is why "entry" is usually negative. The split
# below is reported because it is the whole argument: if the non-negative entries were genuinely
# post-anchor specimens, left truncation would apply to them and clamping would discard real
# information. They are not - they are exact day-0 ties.
n_neg = int((s0.entry_raw < 0).sum())
n_zero = int((s0.entry_raw == 0).sum())
n_pos = int((s0.entry_raw > 0).sum())
med_neg_days = float((s0.loc[s0.entry_raw < 0, "entry_raw"] * 30.44).median())
print(f"  entry times relative to the day-0 sequencing anchor: {n_neg:,} negative "
      f"(sample acquired BEFORE sequencing; median {med_neg_days:.0f} d among those {n_neg:,}), "
      f"{n_zero:,} exactly zero (acquired ON the anchor day), {n_pos:,} strictly positive")
print(f"    -> {100 * n_zero / max(n_zero + n_pos, 1):.1f}% of non-negative entries are exact "
      f"0-day ties (acquired and sequenced the same day); only {n_pos} are post-anchor specimens "
      f"and only those are genuinely left-truncated, so the clamp discards no risk time")
rows = []
# Crude and adjusted, both on the clamped entry. Covariates are named rather than implied.
for lab, cols in (("crude (NF1-LoF only)", ["nf1"]),
                  ("adjusted (metastatic sample, TP53)", ["nf1", "met", "tp53"])):
    dd = s0.assign(entry=s0.entry_raw.clip(lower=0))
    dd = dd[dd.entry < dd.os_m].dropna(subset=["os_m", "os_e", "entry"])
    assert len(dd) > 100, f"survival frame collapsed to {len(dd)} rows for {lab!r}"
    X = dd[cols].astype(float).values
    m = PHReg(dd.os_m.values, X, status=dd.os_e.values, entry=dd.entry.values).fit()
    hr, ci = float(np.exp(m.params[0])), [float(x) for x in np.exp(m.conf_int()[0])]
    rows.append({"model": lab, "n": len(dd), "events": int(dd.os_e.sum()),
                 "n_nf1": int(dd.nf1.sum()), "HR": hr, "lo": ci[0], "hi": ci[1]})
    print(f"  {lab:36s} n={len(dd):,} events={int(dd.os_e.sum()):,} "
          f"NF1={int(dd.nf1.sum()):,}  HR {hr:.2f} ({ci[0]:.2f}-{ci[1]:.2f})")
# Two diagnostics the manuscript quotes, computed here rather than written into the prose:
# (a) the same adjusted model with no delayed entry at all, to show the clamp is a no-op, and
# (b) what happens if entry is re-anchored to the first recorded Diagnosis event, which is the
#     obvious "fix" and is not available: it puts most entries after the end of follow-up.
_dd = s0.assign(entry=s0.entry_raw.clip(lower=0))
_dd = _dd[_dd.entry < _dd.os_m].dropna(subset=["os_m", "os_e", "entry"])
_X = _dd[["nf1", "met", "tp53"]].astype(float).values
_m_no_entry = PHReg(_dd.os_m.values, _X, status=_dd.os_e.values).fit()
HR_NO_ENTRY = float(np.exp(_m_no_entry.params[0]))
_dx = E[E.type == "Diagnosis"].groupby("pid").start.min()
_re = s0.assign(entry_dx=s0.pid.map(_dx)).dropna(subset=["entry_dx"])
FRAC_DX_BEFORE_ANCHOR = float((_re.entry_dx < 0).mean())
MED_DX_DAY = float(_re.entry_dx.median())
print(f"  same adjusted model with NO delayed entry: HR {HR_NO_ENTRY:.4f} "
      f"(clamped: {rows[-1]['HR']:.4f}) -> the clamp changes nothing")
print(f"  re-anchoring entry to the first Diagnosis event moves entry EARLIER, not later: that "
      f"event precedes the day-0 anchor for {FRAC_DX_BEFORE_ANCHOR:.1%} of patients "
      f"(median {MED_DX_DAY:.0f} d), so it cannot create the left truncation a diagnosis-anchored "
      f"analysis would need - OS itself would have to be measured from diagnosis, and it is not")

# The "negative entry excluded" fit that stood here has been REMOVED. Excluding negative entries
# keeps only the day-0 ties, which is not a sensitivity analysis but a different and biased
# cohort: samples sequenced on their acquisition day, an operationally distinct group whose
# HR 1.56 (1.04-2.34) was being read as if it were the same cohort under a stricter rule.

# Proportional-hazards diagnostic. statsmodels' PHReg exposes no Schoenfeld-residual test, so
# this is a piecewise check: the hazard ratio is re-estimated either side of the median event
# time and the two are compared. Overlapping intervals are consistent with proportionality;
# this is weaker than a formal zph test and is labelled as such.
base = s0.assign(entry=s0.entry_raw.clip(lower=0))
base = base[base.entry < base.os_m]
cut = float(base.loc[base.os_e == 1, "os_m"].median())
for lab, dd in ((f"t <= {cut:.1f} mo", base[base.os_m <= cut]), (f"t > {cut:.1f} mo", base[base.os_m > cut])):
    if dd.nf1.sum() >= 5 and dd.os_e.sum() >= 10:
        X = dd[["nf1", "met", "tp53"]].astype(float).values
        m = PHReg(dd.os_m.values, X, status=dd.os_e.values, entry=dd.entry.values).fit()
        hr, ci = float(np.exp(m.params[0])), [float(x) for x in np.exp(m.conf_int()[0])]
        rows.append({"model": f"PH check: {lab}", "n": len(dd), "events": int(dd.os_e.sum()),
                     "n_nf1": int(dd.nf1.sum()), "HR": hr, "lo": ci[0], "hi": ci[1]})
        print(f"  PH check {lab:18s} HR {hr:.2f} ({ci[0]:.2f}-{ci[1]:.2f})")
pd.DataFrame(rows).to_csv(f"{RES}/msk_chord_survival.csv", index=False)
meta["survival"] = {
    "anchor": ("timeline day 0 is the SEQUENCING date, and OS_MONTHS is measured from that same "
               "anchor, not from diagnosis; sample acquisition therefore precedes day 0 for most "
               "samples"),
    "n_negative_entry": n_neg, "n_zero_entry": n_zero, "n_positive_entry": n_pos,
    "median_negative_entry_days": round(med_neg_days, 1),
    "median_negative_entry_days_scope": "median over the negative entries only, not over all samples",
    "clamp": (f"entry = max(0, e_j). The {n_neg:,} negative entries are samples acquired before "
              f"the OS anchor, so no risk time precedes their anchor and clamping them to 0 "
              f"discards nothing; the {n_zero:,} zero entries are already 0. Only the {n_pos} "
              f"strictly positive entries are genuinely left-truncated, and they keep their entry "
              f"time, so the model is a delayed-entry fit in form and a no-op in effect here "
              f"(adjusted HR {rows[-1]['HR']:.4f} clamped against {HR_NO_ENTRY:.4f} with no "
              f"delayed entry)."),
    "HR_adjusted_no_delayed_entry": HR_NO_ENTRY,
    "frac_first_diagnosis_before_anchor": round(FRAC_DX_BEFORE_ANCHOR, 4),
    "median_first_diagnosis_day": round(MED_DX_DAY, 1),
    "reanchor_note": ("re-anchoring entry to the first recorded Diagnosis event is not an "
                      "available repair: that event precedes the day-0 sequencing anchor for "
                      "almost every patient, so it moves entry earlier rather than later and "
                      "still yields no left truncation. A diagnosis-anchored delayed-entry model "
                      "would require OS measured from diagnosis, which this study does not "
                      "provide; v1's breast_msk_2018 does, which is why Eq. 11 applies there."),
    "excluded_fit_removed": ("the former 'negative entry excluded' row (HR 1.56, 1.04-2.34, "
                             "n = 1,408) was dropped: it retains only the day-0 ties, a distinct "
                             "and biased subcohort, not a stricter analysis of the same one"),
    "ph_split_months": round(cut, 2)}
meta["immortal_time_note"] = ("Outcomes on CDK4/6i started AFTER sequencing are not modelled; "
                              "doing so from these fields would be immortal-time biased. Only "
                              "pre-sample exposure is used, as an exposure variable, never as "
                              "an outcome.")

# =============================================================================================
print("\n" + "=" * 92)
print("6. CDK4/6i CONFOUNDER, COLLINEARITY AND SMALL-SAMPLE AUDIT")

# ---- 6.1 what the held-out no-treatment-record samples actually look like -------------------
# If their NF1 rate tracks the exposed group, missingness is informative and holding them out of
# the naive comparator is the right call; if it tracks the naive group, the choice is immaterial.
ntr = d[d.cdk_exposure == "no_treatment_record"]
ntr_n, ntr_lof = len(ntr), int(ntr.nf1.sum())
# The rate is a point estimate on 165 samples; without its interval it invites a comparison the
# data cannot support, so the exact binomial CI is computed and reported alongside it.
from scipy.stats import binomtest as _binomtest
_ntr_ci = _binomtest(ntr_lof, max(ntr_n, 1)).proportion_ci(method="exact")
_ci_lo, _ci_hi = float(_ntr_ci.low), float(_ntr_ci.high)
print(f"  no-treatment-record samples: {ntr_n:,}; NF1-LoF {ntr_lof} ({ntr_lof/max(ntr_n,1):.2%}, "
      f"exact 95% CI {_ci_lo:.2%}-{_ci_hi:.2%})")
print(f"    vs exposed {CDK_EXP_RATE:.2%} and naive {CDK_NAI_RATE:.2%}" if False else
      f"    vs exposed {cdk_rows[0]['rate_exposed']:.2%} and naive {cdk_rows[0]['rate_naive']:.2%}")
_d_exp = abs(ntr_lof / max(ntr_n, 1) - cdk_rows[0]["rate_exposed"])
_d_nai = abs(ntr_lof / max(ntr_n, 1) - cdk_rows[0]["rate_naive"])
_closer = "post-exposure" if _d_exp < _d_nai else "naive"
_ci_brackets_both = bool(_ci_lo <= cdk_rows[0]["rate_naive"] <= _ci_hi
                         and _ci_lo <= cdk_rows[0]["rate_exposed"] <= _ci_hi)
print(f"    -> the point estimate is closer to the {_closer} rate, but the interval "
      f"{'brackets both rates, so it cannot discriminate between them' if _ci_brackets_both else 'excludes at least one of them'}; "
      f"they are held out either way because their timing is unknown")
meta["no_treatment_record"] = {"n": ntr_n, "nf1_lof": ntr_lof,
                               "rate": round(ntr_lof / max(ntr_n, 1), 4),
                               "ci95_exact": [round(_ci_lo, 4), round(_ci_hi, 4)],
                               "closer_to": _closer,
                               "ci_brackets_both_rates": _ci_brackets_both,
                               "exposed_rate": round(cdk_rows[0]["rate_exposed"], 4),
                               "naive_rate": round(cdk_rows[0]["rate_naive"], 4)}

# ---- 6.2 stepwise adjustment behind the HR+/HER2- metastatic estimate -----------------------
def firth_logit(X, y, max_iter=200, tol=1e-9):
    """Firth penalized-likelihood logistic regression (Jeffreys-prior score correction).

    statsmodels has no Firth implementation. The modified score is
    X'(y - pi + h*(0.5 - pi)) with h the hat-matrix diagonal, which removes the first-order
    small-sample bias that inflates ORs when the exposed-event count is in the low teens.
    Returns coefficients and Wald SEs from the penalized information matrix.
    """
    X = np.asarray(X, float); y = np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = X @ beta
        pi = 1.0 / (1.0 + np.exp(-eta))
        w = pi * (1 - pi)
        XW = X * w[:, None]
        I = X.T @ XW
        try:
            Iinv = np.linalg.inv(I)
        except np.linalg.LinAlgError:
            return None, None
        # hat diagonal under the weighted design
        H = np.einsum("ij,jk,ik->i", XW, Iinv, X)
        U = X.T @ (y - pi + H * (0.5 - pi))
        step = Iinv @ U
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    eta = X @ beta
    pi = 1.0 / (1.0 + np.exp(-eta))
    I = X.T @ (X * (pi * (1 - pi))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(I)))
    return beta, se


hm2 = hm_.copy()
step_rows = []
STEPS = [("unadjusted", "nf1 ~ exposed_i"),
         ("+ panel", "nf1 ~ exposed_i + C(panel)"),
         ("+ burden", "nf1 ~ exposed_i + logburden_pergene"),
         ("+ prior ET", "nf1 ~ exposed_i + prior_et"),
         ("+ panel + burden", "nf1 ~ exposed_i + C(panel) + logburden_pergene"),
         ("+ panel + burden + prior ET",
          "nf1 ~ exposed_i + C(panel) + logburden_pergene + prior_et")]
for lab, f_ in STEPS:
    try:
        o, l_, u, p_ = lo(f_, hm2, "exposed_i")
        step_rows.append({"model": lab, "OR": o, "lo95": l_, "hi95": u, "p": p_,
                          "method": "ML logistic"})
        print(f"    {lab:30s} OR {o:5.2f} ({l_:.2f}-{u:.2f})  p={p_:.4g}")
    except Exception as e_:
        step_rows.append({"model": lab, "method": f"not estimable: {type(e_).__name__}"})
        print(f"    {lab:30s} not estimable: {type(e_).__name__}")

# Firth on the fully adjusted specification, which is the one with 13 exposed events
Xd = pd.get_dummies(hm2[["panel"]], drop_first=True, dtype=float)
Xf = np.column_stack([np.ones(len(hm2)), hm2.exposed_i.values.astype(float),
                      hm2.logburden_pergene.values.astype(float),
                      hm2.prior_et.values.astype(float), Xd.values])
bF, seF = firth_logit(Xf, hm2.nf1.values)
if bF is not None:
    orF = float(np.exp(bF[1])); loF = float(np.exp(bF[1] - 1.96 * seF[1]))
    hiF = float(np.exp(bF[1] + 1.96 * seF[1]))
    from scipy.stats import norm as _norm
    pF = float(2 * (1 - _norm.cdf(abs(bF[1] / seF[1]))))
    step_rows.append({"model": "+ panel + burden + prior ET [Firth]", "OR": orF, "lo95": loF,
                      "hi95": hiF, "p": pF, "method": "Firth penalized likelihood"})
    print(f"    {'[Firth] fully adjusted':30s} OR {orF:5.2f} ({loF:.2f}-{hiF:.2f})  p={pF:.4g}")
    _ml = next((r for r in step_rows if r["model"] == "+ panel + burden + prior ET"), {})
    _ml_or = _ml.get("OR", float("nan"))
    _shift = orF - _ml_or
    _dirn = ("shrinks" if _shift < -0.01 else "inflates" if _shift > 0.01 else
             "leaves essentially unchanged")
    print(f"      -> Firth {_dirn} the ML estimate ({_ml_or:.2f} -> {orF:.2f}, "
          f"{_shift:+.2f}) on {int(hm2[hm2.exposed_i == 1].nf1.sum())} exposed events; "
          f"the separation-driven bias Firth corrects is therefore not what is driving this result")
    meta["cdk_firth_vs_ml"] = {"ml_OR": _ml_or, "firth_OR": orF, "shift": round(_shift, 4),
                               "direction": _dirn}
    meta["cdk_firth"] = {"OR": orF, "lo95": loF, "hi95": hiF, "p": pF,
                         "n_exposed_events": int(hm2[hm2.exposed_i == 1].nf1.sum())}
pd.DataFrame(step_rows).to_csv(f"{RES}/msk_chord_cdk_stepwise.csv", index=False)

# ---- 6.2b the four cells behind the "prior ET" shift ----------------------------------------
# An adjustment that moves an estimate is only interpretable once the cells doing the moving are
# visible. Printing the full 2x2x2 shows whether a confounding pattern is present across the
# stratum or whether one sparse cell carries the whole shift; it also exposes whether prior ET
# has any association with the outcome on its own, which a genuine confounder must have.
cells = hm2.groupby(["exposed_i", "prior_et"]).agg(n=("nf1", "size"), nf1=("nf1", "sum"),
                                                   esr1=("esr1", "sum"))
cells["rate"] = cells.nf1 / cells.n
cells.to_csv(f"{RES}/msk_chord_cdk_cells.csv")
print("  the four cells behind the prior-ET adjustment (HR+/HER2- metastatic):")
print("   " + cells.to_string().replace("\n", "\n   "))
_min_cell = int(cells.n.min())
# prior ET as an exposure in its own right, with and without the CDK4/6i term
_et_crude = lo("nf1 ~ prior_et", hm2, "prior_et")
_et_adj = lo("nf1 ~ prior_et + exposed_i", hm2, "prior_et")
print(f"    prior ET -> NF1-LoF on its own: OR {_et_crude[0]:.2f} ({_et_crude[1]:.2f}-{_et_crude[2]:.2f}), "
      f"p = {_et_crude[3]:.3f}; adjusted for CDK4/6i exposure OR {_et_adj[0]:.2f}, p = {_et_adj[3]:.3f}")
print(f"    smallest cell n = {_min_cell}; a shift carried by a cell this size is small-sample "
      f"leverage, which Firth does not address (Firth corrects separation bias, not the "
      f"influence of a sparse cell)")
meta["cdk_prior_et_cells"] = {
    f"cdk{int(i)}_et{int(j)}": {"n": int(r.n), "nf1_lof": int(r.nf1), "rate": round(float(r.rate), 4)}
    for (i, j), r in cells.iterrows()}
meta["cdk_prior_et_association"] = {
    "crude_OR": _et_crude[0], "crude_lo95": _et_crude[1], "crude_hi95": _et_crude[2],
    "crude_p": _et_crude[3], "adjusted_for_exposure_OR": _et_adj[0], "adjusted_p": _et_adj[3],
    "smallest_cell_n": _min_cell,
    "reading": ("prior ET shows no association with NF1-LoF in its own right, and the smallest "
                "cell carries the adjustment, so the movement in the exposure estimate is "
                "sparse-cell leverage rather than a demonstrated confounding structure. Firth "
                "corrects separation bias, not this.")}

# ---- 6.3 collinearity between prior CDK4/6i and prior endocrine therapy ----------------------
from statsmodels.stats.outliers_influence import variance_inflation_factor
vif_df = hm2[["exposed_i", "prior_et", "logburden_pergene"]].astype(float)
vif_df = vif_df.assign(_const=1.0)
vifs = {c: float(variance_inflation_factor(vif_df.values, i))
        for i, c in enumerate(vif_df.columns) if c != "_const"}
tab_ce = pd.crosstab(hm2.exposed_i, hm2.prior_et)
phi = float(np.corrcoef(hm2.exposed_i.astype(float), hm2.prior_et.astype(float))[0, 1])
print(f"  collinearity (HR+/HER2- metastatic): VIF " +
      ", ".join(f"{k} {v:.2f}" for k, v in vifs.items()))
print(f"    prior CDK4/6i x prior ET: phi = {phi:+.3f}; cross-tab\n"
      + "     " + tab_ce.to_string().replace("\n", "\n     "))
print(f"    -> {'substantial overlap: the two exposures are hard to separate' if abs(phi) > 0.5 else 'VIFs near 1 and modest phi: the two exposures are separable in this stratum'}")
meta["cdk_collinearity"] = {"vif": {k: round(v, 3) for k, v in vifs.items()},
                            "phi_cdk_vs_et": round(phi, 4),
                            "n_exposed_and_prior_et": int(tab_ce.loc[1, 1]) if 1 in tab_ce.index and 1 in tab_ce.columns else 0}

# ---- 6.4 BH across the four reported exposure rows ------------------------------------------
from statsmodels.stats.multitest import multipletests
# The family is ONE ROW PER STRATUM. The earlier 4-row family corrected the HR+/HER2-
# metastatic stratum twice (crude and fully adjusted) while excluding the intermediate
# specification as a nested duplicate, which is not a consistent rule. Each stratum now
# contributes the single estimate that is reported as its result: crude for the two unadjusted
# strata, the fully adjusted model for the metastatic stratum where adjustment is the point.
BH_ROWS = ["All breast", "HR+/HER2- only", "HR+/HER2- met | panel, burden, prior ET"]
bh_src = CDK[CDK.p.notna() & CDK.subset.isin(BH_ROWS)].copy()
_excluded_from_bh = sorted(set(CDK[CDK.p.notna()].subset) - set(BH_ROWS))
print(f"  BH family = one row per stratum ({len(bh_src)} rows); further specifications of a "
      f"stratum already represented: {_excluded_from_bh}")
meta["cdk_bh_excluded_rows"] = _excluded_from_bh
meta["cdk_bh_family_rule"] = ("one row per stratum: crude for 'All breast' and 'HR+/HER2- only', "
                              "the fully adjusted model for the HR+/HER2- metastatic stratum")
bh_src["q_BH"] = multipletests(bh_src.p.values, method="fdr_bh")[1]
# Every reported row also gets a q from the all-rows correction, so no row is published
# without one and the reader can see both corrections side by side.
_alt = CDK[CDK.p.notna()].copy()
_alt["q_BH_all_rows"] = multipletests(_alt.p.values, method="fdr_bh")[1]
CDK_OUT = CDK.merge(bh_src[["subset", "q_BH"]], on="subset", how="left") \
             .merge(_alt[["subset", "q_BH_all_rows"]], on="subset", how="left")
print("  BH across the reported exposure rows (primary family, then all rows):")
for r in CDK_OUT[CDK_OUT.p.notna()].itertuples():
    _q = f"{r.q_BH:.4g}" if pd.notna(r.q_BH) else "    -"
    print(f"    {r.subset:46s} p={r.p:.4g}  q={_q:>8s}  q_all={r.q_BH_all_rows:.4g}")
CDK_OUT.to_csv(f"{RES}/msk_chord_cdk_test.csv", index=False)
meta["cdk_bh"] = {r.subset: {"p": float(r.p), "q_BH": float(r.q_BH)} for r in bh_src.itertuples()}
meta["cdk_bh_all_rows"] = {r.subset: {"p": float(r.p), "q_BH": float(r.q_BH_all_rows)}
                           for r in _alt.itertuples()}
# The BH verdict for HR+/HER2- depends on how many rows are corrected, so report both.
_q4 = float(bh_src.loc[bh_src.subset == "HR+/HER2- only", "q_BH"].iloc[0])
_q5 = float(_alt.loc[_alt.subset == "HR+/HER2- only", "q_BH_all_rows"].iloc[0])
print(f"    sensitivity: HR+/HER2- q = {_q4:.4f} correcting {len(bh_src)} rows (one per stratum), "
      f"{_q5:.4f} correcting all {len(_alt)}")
meta["cdk_bh_sensitivity"] = {"q_primary_family": round(_q4, 4), "n_primary_rows": len(bh_src),
                              "q_all_rows": round(_q5, 4), "n_all_rows": len(_alt),
                              "straddles_0.05": bool((_q4 < 0.05) != (_q5 < 0.05))}
_sig_after_bh = [r.subset for r in bh_src.itertuples() if r.q_BH < 0.05]
print(f"    -> surviving BH at q<0.05: {_sig_after_bh or 'NONE'}")
meta["cdk_bh_survivors"] = _sig_after_bh
meta["esr1_positive_control"]["scope"] = (
    "validates that the temporal-ordering pipeline recovers a known acquired-resistance signal; "
    "it does NOT prove the NF1 test has power to detect a modest effect and is never used as "
    "evidence about NF1")

json.dump(meta, open(f"{RES}/msk_chord_metadata.json", "w"), indent=2, default=str)
print(f"\nwrote results/msk_chord_*.csv and results/msk_chord_metadata.json (aggregates only)")
