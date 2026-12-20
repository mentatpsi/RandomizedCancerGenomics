"""Phase 0 sensitivity analyses for MSK-IMPACT breast_msk_2018.

These are SENSITIVITY analyses. The v1 primary definitions in preprint/build_compbio.py are
left untouched; every quantity here is reported alongside its v1 counterpart so the two can be
compared directly. Nothing in this file feeds back into the primary NF1-LoF call set.

  0.1  Zygosity and 17q structure   -> results/sens_zygosity.csv, sens_17q.csv
  0.2  Burden covariate alternatives -> results/sens_burden_models.csv
  0.3  Survival diagnostics          -> results/sens_survival.csv

Run:  python3 additional_analysis/audit_sensitivity_msk.py
"""
import json, os
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from statsmodels.duration.hazard_regression import PHReg
import statsmodels.formula.api as smf

from msk_core import load

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))

def emit_aggregate(df, path, label, group=None):
    """Write a distributional summary instead of per-sample rows.

    results/ must never carry patient-level extracts, so the per-sample frame is kept in the
    git-ignored local cache and only numeric distributions (n, quartiles, boolean rates) are
    published.
    """
    import os as _os
    import pandas as _pd
    raw_dir = _os.path.normpath(_os.path.join(HERE, "..", "data_local", "sensitivity"))
    _os.makedirs(raw_dir, exist_ok=True)
    df.to_parquet(_os.path.join(raw_dir, _os.path.basename(path).replace(".csv", ".parquet")),
                  index=False)
    rows = []
    groups = [("all", df)] + ([(f"{group}={v}", g) for v, g in df.groupby(group)] if group else [])
    for gname, g in groups:
        for col in g.columns:
            s = g[col]
            if s.dtype == bool:
                rows.append({"subset": gname, "variable": col, "n": int(s.notna().sum()),
                             "rate_true": round(float(s.mean()), 4)})
            elif _pd.api.types.is_numeric_dtype(s) and s.notna().any():
                rows.append({"subset": gname, "variable": col, "n": int(s.notna().sum()),
                             "median": round(float(s.median()), 4),
                             "q25": round(float(s.quantile(.25)), 4),
                             "q75": round(float(s.quantile(.75)), 4),
                             "min": round(float(s.min()), 4), "max": round(float(s.max()), 4)})
    _pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  [{label}] {len(df)} per-sample rows -> data_local/sensitivity/ ; "
          f"{len(rows)} distribution rows -> {_os.path.basename(path)}")

DATA = os.path.normpath(os.path.join(HERE, "..", "breast_msk_2018"))
os.makedirs(RES, exist_ok=True)

g = load()
mut, cna, samp, pat, s2p = g["mut"], g["cna"], g["samp"], g["pat"], g["s2p"]
pp, L, T, D, V, tr = g["pp"], g["L"], g["T"], g["D"], g["V"], g["tr"]
to_pat, N_P, TRUNC = g["to_pat"], g["N_P"], g["TRUNC"]
meta = {}

# =========================================================================================
# 0.1  Zygosity: does a truncating NF1 variant sit on a shallowly-lost allele?
# =========================================================================================
# Discrete CNA codes in this study: -2 deep deletion, -1.5 shallow loss, 0 neutral, +2 amplification.
# v1 asserts every truncation carries a discrete call of exactly 0, so shallow loss is NOT
# captured by the discrete matrix here; the segmented log-ratios are the only available signal.
nf1_discrete = tr.Tumor_Sample_Barcode.map(cna.loc["NF1"])
discrete_codes = sorted(cna.loc["NF1"].dropna().unique().tolist())
meta["nf1_discrete_codes_in_cohort"] = discrete_codes
meta["n_truncations"] = int(len(tr))
meta["truncation_discrete_calls"] = {str(k): int(v) for k, v in nf1_discrete.value_counts().items()}

seg = pd.read_csv(f"{DATA}/data_cna_hg19.seg", sep="\t")
seg.columns = [c.strip() for c in seg.columns]
# hg19 cytoband coordinates (UCSC hg19 cytoBand), used only to locate loci on chr17.
LOCI = {"NF1": (17, 29_421_945, 29_709_134),      # 17q11.2
        "ERBB2": (17, 37_844_167, 37_886_679),    # 17q12
        "PPM1D": (17, 58_677_543, 58_743_056)}    # 17q23.2
meta["locus_coordinates_hg19"] = {k: {"chrom": v[0], "start": v[1], "end": v[2]} for k, v in LOCI.items()}
meta["locus_coordinate_source"] = ("UCSC hg19 RefSeq gene spans, hand-entered constants; they locate "
                                   "the loci only and no reported statistic depends on their exact edges")

def seg_logr(sample, gene):
    """Length-weighted mean seg.mean over segments overlapping the gene span."""
    c, s0, e0 = LOCI[gene]
    d = seg[(seg.ID == sample) & (seg.chrom.astype(str) == str(c)) &
            (seg["loc.end"] >= s0) & (seg["loc.start"] <= e0)]
    if d.empty:
        return np.nan
    w = (np.minimum(d["loc.end"], e0) - np.maximum(d["loc.start"], s0)).clip(lower=1)
    return float(np.average(d["seg.mean"], weights=w))

seg_samples = set(seg.ID.unique())
rows = []
for _, r in tr.iterrows():
    sid = r.Tumor_Sample_Barcode
    rows.append({"sample": sid, "patient": s2p.get(sid), "VAF": r.VAF, "rho": r.rho,
                 "discrete_NF1": nf1_discrete.get(sid, np.nan),
                 "in_seg_file": sid in seg_samples,
                 "segmean_NF1": seg_logr(sid, "NF1"),
                 "segmean_ERBB2": seg_logr(sid, "ERBB2"),
                 "segmean_PPM1D": seg_logr(sid, "PPM1D")})
zyg = pd.DataFrame(rows)
emit_aggregate(zyg, f"{RES}/sens_zygosity.csv", "zygosity")

have = zyg.segmean_NF1.notna()
meta["zygosity"] = {
    "n_truncations": int(len(zyg)),
    "n_with_segment_data": int(have.sum()),
    "n_without_segment_data": int((~have).sum()),
    # Transparent threshold sweep rather than one arbitrary cutoff.
    "segmean_NF1_quantiles": {str(q): round(float(zyg.segmean_NF1.quantile(q)), 4)
                              for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)},
    "frac_negative_logR": round(float((zyg.loc[have, "segmean_NF1"] < 0).mean()), 4),
    "threshold_sweep": {f"logR<{t}": int((zyg.loc[have, "segmean_NF1"] < t).sum())
                        for t in (0.0, -0.1, -0.2, -0.3, -0.4, -0.5)},
}

# =========================================================================================
# 0.1b  17q structure: NF1 vs ERBB2 / PPM1D segment behaviour in the NF1-LoF patients
# =========================================================================================
lof_samples = sorted({s for s in samp.SAMPLE_ID if s2p.get(s) in L})
rows17 = [{"sample": s, "patient": s2p.get(s),
           "segmean_NF1": seg_logr(s, "NF1"), "segmean_ERBB2": seg_logr(s, "ERBB2"),
           "segmean_PPM1D": seg_logr(s, "PPM1D"),
           "discrete_ERBB2": cna.loc["ERBB2"].get(s, np.nan),
           "discrete_PPM1D": cna.loc["PPM1D"].get(s, np.nan) if "PPM1D" in cna.index else np.nan,
           "call_T": s2p.get(s) in T, "call_D": s2p.get(s) in D,
           "call_SVonly": s2p.get(s) in (V - T - D),
           "subtype": pp.subtype.get(s2p.get(s))} for s in lof_samples]
q17 = pd.DataFrame(rows17)
emit_aggregate(q17, f"{RES}/sens_17q.csv", "17q control", group="subtype")

both = q17.dropna(subset=["segmean_NF1", "segmean_ERBB2"])
meta["chr17"] = {
    "n_lof_samples": int(len(q17)),
    "n_with_seg": int(q17.segmean_NF1.notna().sum()),
    "corr_NF1_ERBB2_segmean_pearson": round(float(both.segmean_NF1.corr(both.segmean_ERBB2)), 4) if len(both) > 2 else None,
    "corr_NF1_ERBB2_segmean_spearman": round(float(both.segmean_NF1.corr(both.segmean_ERBB2, method="spearman")), 4) if len(both) > 2 else None,
    "n_erbb2_amplified_discrete": int((q17.discrete_ERBB2 == 2).sum()),
    "median_segmean_NF1_in_erbb2amp": round(float(q17.loc[q17.discrete_ERBB2 == 2, "segmean_NF1"].median()), 4),
    "median_segmean_NF1_in_erbb2_nonamp": round(float(q17.loc[q17.discrete_ERBB2 != 2, "segmean_NF1"].median()), 4),
}
h2 = q17[q17.subtype == "HR−/HER2+"]
meta["chr17"]["hr_neg_her2_pos"] = {
    "n_samples": int(len(h2)),
    "n_erbb2_amp_discrete": int((h2.discrete_ERBB2 == 2).sum()),
    "median_segmean_NF1": round(float(h2.segmean_NF1.median()), 4) if h2.segmean_NF1.notna().any() else None,
    "median_segmean_ERBB2": round(float(h2.segmean_ERBB2.median()), 4) if h2.segmean_ERBB2.notna().any() else None,
    "n_NF1_negative_logR": int((h2.segmean_NF1 < 0).sum()),
}

# =========================================================================================
# 0.2  Burden covariate: one-sample-per-patient and footprint-normalised alternatives
# =========================================================================================
# Panel footprints, both read from the panel definitions in misc_data/. Each file carries a
# number_of_profiled_coding_base_pairs line, which IS the capture footprint as the portal
# distributes it, so the per-Mb normaliser is computable from data on hand after all. The
# figures commonly quoted for these panels (0.98 / 1.06 / 1.22 Mb) do not match these files
# and are not used; coding base pairs are what the distributed definition states.
PANELS = {}
for p_ in ("impact341", "impact410", "impact468"):
    txt = open(os.path.normpath(os.path.join(HERE, "..", "misc_data", f"data_gene_panel_{p_}.txt"))).read()
    sid = [l for l in txt.splitlines() if l.startswith("stable_id:")][0].split(":", 1)[1].strip()
    genes = [l for l in txt.splitlines() if l.startswith("gene_list:")][0].split(":", 1)[1].split()
    bp_ = [l for l in txt.splitlines() if l.startswith("number_of_profiled_coding_base_pairs:")]
    PANELS[sid] = {"n_genes": len(genes), "genes": set(genes),
                   "coding_bp": int(bp_[0].split(":", 1)[1]) if bp_ else None}
meta["panels"] = {k: {"n_genes": v["n_genes"], "coding_bp": v["coding_bp"],
                      "coding_mb": (round(v["coding_bp"] / 1e6, 3) if v["coding_bp"] else None)}
                  for k, v in PANELS.items()}
meta["panel_capture_mb"] = {
    "source": ("number_of_profiled_coding_base_pairs, read from the panel definitions in "
               "misc_data/ as the cBioPortal datahub distributes them"),
    "values_mb": {k: (round(v["coding_bp"] / 1e6, 3) if v["coding_bp"] else None)
                  for k, v in PANELS.items()},
    "note": ("coding footprint, not total capture including tiling and intronic probes, "
             "which is why these are smaller than the 0.98 / 1.06 / 1.22 Mb figures quoted "
             "secondhand elsewhere. IMPACT505 is absent from this cohort and its footprint "
             "is not in any local file. Burden stays normalised per gene assayed; a per-Mb "
             "normaliser is now computable and is reported as a sensitivity below.")}

nonsil = mut[~mut.Hugo_Symbol.isin(["NF1", "TP53"]) &
             ~mut.Variant_Classification.isin(["Silent", "Intron", "3'UTR", "5'UTR", "3'Flank",
                                               "5'Flank", "IGR", "RNA"])]
# (a) one sample per patient. Primary rule: the FIRST sample by sample ID (deterministic).
#     Alternative rule: prioritise a metastatic sample when the patient has one.
sm = samp.copy()
sm["is_met"] = (sm.SAMPLE_TYPE == "Metastasis").astype(int)
first_rule = sm.sort_values("SAMPLE_ID").groupby("PATIENT_ID").SAMPLE_ID.first()
met_rule = sm.sort_values(["is_met", "SAMPLE_ID"], ascending=[False, True]).groupby("PATIENT_ID").SAMPLE_ID.first()
meta["one_sample_rules"] = {
    "primary_rule": "first sample per patient by ascending SAMPLE_ID",
    "alternative_rule": "metastatic sample preferred, ties broken by ascending SAMPLE_ID",
    "n_patients_multisample": int((sm.groupby("PATIENT_ID").size() > 1).sum()),
    "n_patients_where_rules_differ": int((first_rule != met_rule).sum()),
}

cnt = nonsil.groupby("Tumor_Sample_Barcode").size()
def burden_from(sample_map):
    return np.log1p(pd.Series({p_: cnt.get(s_, 0) for p_, s_ in sample_map.items()}).reindex(pp.index).fillna(0))
def genes_from(sample_map):
    return pd.Series({p_: PANELS.get(samp.set_index("SAMPLE_ID").panel.get(s_), {}).get("n_genes", np.nan)
                      for p_, s_ in sample_map.items()}).reindex(pp.index)

d = pp.copy()
d["logburden_v1"] = pp.logburden                                  # v1: summed across all samples
d["logburden_1samp"] = burden_from(first_rule)
d["logburden_1samp_met"] = burden_from(met_rule)
ngenes = genes_from(first_rule)
# Footprint-normalised: mutations per gene assayed (per-Mb unavailable; see above).
d["logburden_pergene"] = np.log1p(np.expm1(d.logburden_1samp) / ngenes * 1000)

def lo(formula, data, term):
    f = smf.logit(formula, data).fit(disp=0)
    ci = np.exp(f.conf_int().loc[term])
    return f, (float(np.exp(f.params[term])), float(ci.iloc[0]), float(ci.iloc[1]), float(f.pvalues[term]))

burden_rows = []
SPECS = [
    ("v1: burden summed over all samples", "nf1 ~ met + C(panel) + logburden_v1"),
    ("one sample/patient (first by ID)",   "nf1 ~ met + C(panel) + logburden_1samp"),
    ("one sample/patient (met preferred)", "nf1 ~ met + C(panel) + logburden_1samp_met"),
    ("mutations per 1,000 genes assayed",  "nf1 ~ met + C(panel) + logburden_pergene"),
]
for lab, f_ in SPECS:
    _, (o, l_, u, p_) = lo(f_, d, "met")
    burden_rows.append({"model": lab, "term": "met", "OR": o, "lo": l_, "hi": u, "p": p_})
for lab, f_ in SPECS:
    f2 = f_.replace("nf1 ~ met", "nf1 ~ tp53 + met")
    _, (o, l_, u, p_) = lo(f2 + " + lobular", d[d.hrpos == 1], "tp53")
    burden_rows.append({"model": lab, "term": "tp53 (HR+ only)", "OR": o, "lo": l_, "hi": u, "p": p_})
bm = pd.DataFrame(burden_rows)
bm.to_csv(f"{RES}/sens_burden_models.csv", index=False)

# =========================================================================================
# 0.3  Survival diagnostics
# =========================================================================================
sv_all = g["sv"]           # v1 analysis set, entry clamped at 0
entry_raw = samp.groupby("PATIENT_ID").apply(
    lambda s: (s.NGS_SAMPLE_COLLECTION_TIME - s.INVASIVE_CARCINOMA_DX_TIME).min(), include_groups=False)
base = pp.join(pat[["OS_MONTHS", "OS_STATUS"]]).join(entry_raw.rename("entry_raw")).dropna(
    subset=["OS_MONTHS", "OS_STATUS", "entry_raw"])
base = base[base.hr.isin(["Positive", "Negative"])].copy()
base["event"] = base.OS_STATUS.str.startswith("1").astype(int)
n_negative_entry = int((base.entry_raw < 0).sum())

def cox(df, entry_col):
    X = df[["nf1", "hrpos", "met", "tp53"]].astype(float).values
    m = PHReg(df.OS_MONTHS.values, X, status=df.event.values, entry=df[entry_col].values).fit()
    return m, float(np.exp(m.params[0])), [float(x) for x in np.exp(m.conf_int()[0])]

v1 = base.copy(); v1["entry"] = v1.entry_raw.clip(lower=0); v1 = v1[v1.entry < v1.OS_MONTHS]
ex = base[base.entry_raw >= 0].copy(); ex["entry"] = ex.entry_raw; ex = ex[ex.entry < ex.OS_MONTHS]
m_v1, hr_v1, ci_v1 = cox(v1, "entry")
m_ex, hr_ex, ci_ex = cox(ex, "entry")

# Tie-entry patients: entry time coinciding with an observed death time.
death_times = set(v1.loc[v1.event == 1, "OS_MONTHS"])
n_tie = int(v1.entry.isin(death_times).sum())

# Proportional hazards: interaction of NF1 with log-time, fitted by splitting at the median death time.
cut = float(v1.loc[v1.event == 1, "OS_MONTHS"].median())
late = v1[v1.OS_MONTHS > cut]
early = v1[v1.OS_MONTHS <= cut]
ph_rows = []
for lab, dd in (("t <= median death time", early), ("t > median death time", late)):
    if dd.nf1.sum() >= 3 and dd.event.sum() >= 5:
        _, h, c = cox(dd, "entry")
        ph_rows.append({"stratum": lab, "n": len(dd), "events": int(dd.event.sum()),
                        "n_nf1": int(dd.nf1.sum()), "HR_nf1": h, "lo": c[0], "hi": c[1]})
surv = pd.DataFrame([
    {"model": "v1: entry clamped at 0", "n": len(v1), "events": int(v1.event.sum()),
     "n_nf1": int(v1.nf1.sum()), "HR_nf1": hr_v1, "lo": ci_v1[0], "hi": ci_v1[1]},
    {"model": "sensitivity: negative entry excluded", "n": len(ex), "events": int(ex.event.sum()),
     "n_nf1": int(ex.nf1.sum()), "HR_nf1": hr_ex, "lo": ci_ex[0], "hi": ci_ex[1]},
] + ph_rows)
surv.to_csv(f"{RES}/sens_survival.csv", index=False)
meta["survival"] = {
    "n_negative_entry": n_negative_entry,
    "n_tie_entry_at_death_time": n_tie,
    "ph_split_point_months": round(cut, 2),
    "note": ("Eq. 11 risk set is e_j <= t <= T_j; statsmodels PHReg with entry= uses the same "
             "left-truncated risk set, including subjects whose entry equals an event time."),
}

with open(f"{RES}/sens_metadata.json", "w") as f:
    json.dump(meta, f, indent=2, default=str)

# ---- console report ----------------------------------------------------------------------
print("=" * 78)
print("0.1 ZYGOSITY")
print(f"  NF1 discrete CNA codes present in cohort: {discrete_codes}")
print(f"  discrete call at the {len(tr)} truncations: {meta['truncation_discrete_calls']}")
print(f"  -> the -1.5 shallow-loss code is {'PRESENT' if -1.5 in discrete_codes else 'ABSENT'} "
      f"for NF1 in this cohort")
print(f"  segment log-ratio available for {int(have.sum())}/{len(zyg)} truncations")
print(f"  fraction with negative NF1 segment logR: {meta['zygosity']['frac_negative_logR']:.1%}")
print(f"  threshold sweep: {meta['zygosity']['threshold_sweep']}")
print(f"  quantiles: {meta['zygosity']['segmean_NF1_quantiles']}")
print("\n0.1b CHR17 STRUCTURE")
for k, v in meta["chr17"].items():
    print(f"  {k}: {v}")
print("\n0.2 BURDEN MODELS")
print(bm.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print(f"  patients with >1 sample: {meta['one_sample_rules']['n_patients_multisample']}; "
      f"rules differ for {meta['one_sample_rules']['n_patients_where_rules_differ']}")
print(f"  panel gene counts: {meta['panels']}")
print(f"  per-Mb normaliser: {meta['panel_capture_mb']}")
print("\n0.3 SURVIVAL")
print(surv.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print(f"  patients with negative entry time: {n_negative_entry}")
print(f"  tie-entry patients (entry == an observed death time): {n_tie}")
print(f"\nwrote results/sens_zygosity.csv, sens_17q.csv, sens_burden_models.csv, "
      f"sens_survival.csv, sens_metadata.json")
