"""Phase 1 — METABRIC (brca_metabric) replication.

An independent breast cohort: primary tumours, a 173-gene targeted panel, SNP6.0 CNA,
Illumina expression, RRBS promoter methylation, and long follow-up with OS and RFS.

Analyses follow PRESPECIFICATION_v2.md, written before any p-value here was computed.
Everything is cached under orthogonal_cache/metabric_*; outputs go to results/metabric_*.

Run:  python3 additional_analysis/audit_metabric.py
"""
import hashlib, json, os
import numpy as np
import pandas as pd
import requests
from scipy.stats import mannwhitneyu, fisher_exact
from statsmodels.stats.multitest import multipletests
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.contingency_tables import StratifiedTable

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
CACHE = os.path.join(HERE, "orthogonal_cache")
os.makedirs(CACHE, exist_ok=True)
B = "https://www.cbioportal.org/api"
STUDY = "brca_metabric"
PANEL_ID = "METABRIC_173"
LOF_TYPES = {"Frame_Shift_Del", "Frame_Shift_Ins", "Nonsense_Mutation", "Splice_Site",
             "Splice_Region", "Nonstop_Mutation", "Translation_Start_Site"}
RAS_MAPK_10 = ["SPRY2", "SPRY4", "ETV4", "ETV5", "DUSP4", "DUSP6", "CCND1", "EPHA2", "PHLDA1", "IER3"]
RAS_MAPK_9 = [g for g in RAS_MAPK_10 if g != "CCND1"]
HALLMARK = "HALLMARK_PI3K_AKT_MTOR_SIGNALING"
RAS_HOTSPOT_CODONS = {12, 13, 61, 117, 146}
meta = {}


def cached(name, fn):
    p = os.path.join(CACHE, f"metabric_{name}.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    df = fn()
    df.to_parquet(p, index=False)
    return df


def post(path, payload, params=None, timeout=300):
    r = requests.post(f"{B}/{path}", json=payload, params=params or {}, timeout=timeout)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- 1. cohort & platforms
print("=" * 90)
print("1. SCHEMA AND PLATFORM-OVERLAP AUDIT")
samples = cached("samples", lambda: pd.DataFrame(
    requests.get(f"{B}/studies/{STUDY}/samples", timeout=120).json()))
clin = cached("clinical", lambda: pd.DataFrame(
    requests.get(f"{B}/studies/{STUDY}/clinical-data",
                 params={"clinicalDataType": "PATIENT", "projection": "DETAILED"}, timeout=180).json()))
clin_s = cached("clinical_sample", lambda: pd.DataFrame(
    requests.get(f"{B}/studies/{STUDY}/clinical-data",
                 params={"clinicalDataType": "SAMPLE", "projection": "DETAILED"}, timeout=180).json()))

pat = clin.pivot_table(index="patientId", columns="clinicalAttributeId", values="value", aggfunc="first")
smp = clin_s.pivot_table(index="sampleId", columns="clinicalAttributeId", values="value", aggfunc="first")
s2p = samples.set_index("sampleId")["patientId"]
print(f"  samples {len(samples)}, patients {samples.patientId.nunique()}")

panel = requests.get(f"{B}/gene-panels/{PANEL_ID}", timeout=60).json()
PANEL_GENES = {g["hugoGeneSymbol"] for g in panel["genes"]}
def profiled(profile):
    d = pd.DataFrame(post("gene-panel-data/fetch",
                          {"sampleListId": f"{STUDY}_all", "molecularProfileIds": [profile]}))
    return set(d.loc[d["profiled"] == True, "sampleId"]) if len(d) and "profiled" in d else set()

seq_samples = profiled(f"{STUDY}_mutations")
cna_samples_profiled = profiled(f"{STUDY}_cna")
both = seq_samples & cna_samples_profiled
# Cross-check against cBioPortal's own precomputed sample lists.
def listed(name):
    return set(requests.get(f"{B}/sample-lists/{STUDY}_{name}/sample-ids", timeout=120).json())
chk_seq, chk_cna, chk_both = listed("sequenced"), listed("cna"), listed("cnaseq")
print(f"  cross-check vs portal sample lists: sequenced {len(chk_seq)} (match={seq_samples==chk_seq}), "
      f"cna {len(chk_cna)} (match={cna_samples_profiled==chk_cna}), "
      f"cnaseq {len(chk_both)} (match={both==chk_both})")
print(f"  panel {PANEL_ID}: {len(PANEL_GENES)} genes")
print(f"  sequenced (mutation profile): {len(seq_samples)}")
print(f"  CNA-profiled:                 {len(cna_samples_profiled)}")
print(f"  BOTH platforms:               {len(both)}   <- all combined tests masked to this set")

GENES_OF_INTEREST = ["NF1", "TP53", "ESR1", "PPM1D", "ERBB2", "KRAS", "NRAS", "HRAS",
                     "BRAF", "MAP2K1", "PTPN11", "RAF1"]
on_panel = {g: (g in PANEL_GENES) for g in GENES_OF_INTEREST}
print("  gene availability on the sequencing panel (CNA array covers all genes):")
for g, v in on_panel.items():
    print(f"     {g:8s} {'panel+CNA' if v else 'CNA ONLY -- no mutation calls'}")
meta["platforms"] = {"n_samples": int(len(samples)), "n_patients": int(samples.patientId.nunique()),
                     "panel": PANEL_ID, "n_panel_genes": len(PANEL_GENES),
                     "n_sequenced": len(seq_samples), "n_cna": len(cna_samples_profiled),
                     "n_both": len(both), "gene_on_panel": on_panel}

# ---------------------------------------------------------------- 2. molecular data
def fetch_mut():
    ids = post("genes/fetch", sorted(set(GENES_OF_INTEREST) & PANEL_GENES),
               params={"geneIdType": "HUGO_GENE_SYMBOL"})
    m = {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in ids}
    d = pd.DataFrame(post(f"molecular-profiles/{STUDY}_mutations/mutations/fetch",
                          {"sampleListId": f"{STUDY}_all", "entrezGeneIds": sorted(m)},
                          params={"projection": "DETAILED"}))
    d["symbol"] = d.entrezGeneId.map(m)
    return d

def fetch_cna():
    ids = post("genes/fetch", sorted(set(GENES_OF_INTEREST) | {"CCND1"}),
               params={"geneIdType": "HUGO_GENE_SYMBOL"})
    m = {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in ids}
    d = pd.DataFrame(post(f"molecular-profiles/{STUDY}_cna/molecular-data/fetch",
                          {"sampleListId": f"{STUDY}_all", "entrezGeneIds": sorted(m)}))
    d["symbol"] = d.entrezGeneId.map(m)
    return d

mut = cached("mutations", fetch_mut)
cna = cached("cna", fetch_cna)
cna_w = cna.pivot_table(index="sampleId", columns="symbol", values="value", aggfunc="first")
print(f"\n  mutation rows {len(mut)}; CNA matrix {cna_w.shape}")
print(f"  discrete CNA codes present for NF1: {sorted(cna_w.NF1.dropna().unique().tolist())}")

# ---------------------------------------------------------------- 3. NF1 calls & zygosity
print("\n" + "=" * 90)
print("2. ZYGOSITY AND THE PANEL-INVISIBLE NF1 POOL")
nf1_trunc = set(mut[(mut.symbol == "NF1") & mut.mutationType.isin(LOF_TYPES)].sampleId)
nf1_homdel = set(cna_w.index[cna_w.NF1 == -2])
nf1_hemi = set(cna_w.index[cna_w.NF1 == -1])
# RAS hotspot exclusion, matching v1/TCGA
def codon(p):
    import re
    m = re.match(r"[A-Z](\d+)", str(p or ""))
    return int(m.group(1)) if m else -1
ras_hot = set(mut[(mut.symbol.isin(["KRAS", "NRAS", "HRAS"])) &
                  (mut.proteinChange.map(codon).isin(RAS_HOTSPOT_CODONS))].sampleId)

analysed = sorted(both - ras_hot)
A = pd.DataFrame(index=analysed)
A["trunc"] = A.index.isin(nf1_trunc)
A["homdel"] = A.index.isin(nf1_homdel)
A["hemi"] = A.index.isin(nf1_hemi)
A["NF1_LoF"] = A.trunc | A.homdel
A["trunc_plus_hemi"] = A.trunc & A.hemi
n = len(A)
print(f"  analysed (both platforms, RAS-hotspot excluded): {n}  (excluded {len(ras_hot & both)} RAS-hotspot)")
print(f"  NF1 truncating mutation : {int(A.trunc.sum())} ({A.trunc.mean():.2%})")
print(f"  NF1 homozygous deletion : {int(A.homdel.sum())} ({A.homdel.mean():.2%})")
print(f"  NF1-LoF (trunc or homdel): {int(A.NF1_LoF.sum())} ({A.NF1_LoF.mean():.2%})")
print(f"  NF1 hemizygous loss (-1): {int(A.hemi.sum())} ({A.hemi.mean():.2%})  <- panel-invisible pool")
print(f"  truncation AND hemizygous loss: {int(A.trunc_plus_hemi.sum())} "
      f"of {int(A.trunc.sum())} truncations ({A.trunc_plus_hemi.sum()/max(A.trunc.sum(),1):.1%})")
ct = pd.crosstab(A.trunc, A.hemi)
odds, p_zy = fisher_exact(ct.reindex(index=[False, True], columns=[False, True]).fillna(0).values)
print(f"  truncation x hemizygous-loss association: OR {odds:.2f}, Fisher p = {p_zy:.3g}")
meta["zygosity"] = {"n_analysed": n, "n_trunc": int(A.trunc.sum()), "n_homdel": int(A.homdel.sum()),
                    "n_lof": int(A.NF1_LoF.sum()), "n_hemi": int(A.hemi.sum()),
                    "n_trunc_and_hemi": int(A.trunc_plus_hemi.sum()),
                    "trunc_hemi_OR": float(odds), "trunc_hemi_p": float(p_zy),
                    "frac_cohort_hemi": float(A.hemi.mean())}

# ---------------------------------------------------------------- 4. expression + methylation
def fetch_expr(genes, profile, tag):
    p = os.path.join(CACHE, f"metabric_expr_{tag}.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    ids = post("genes/fetch", sorted(genes), params={"geneIdType": "HUGO_GENE_SYMBOL"})
    m = {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in ids}
    d = pd.DataFrame(post(f"molecular-profiles/{profile}/molecular-data/fetch",
                          {"sampleListId": f"{STUDY}_all", "entrezGeneIds": sorted(m)}))
    d["symbol"] = d.entrezGeneId.map(m)
    w = d.pivot_table(index="sampleId", columns="symbol", values="value", aggfunc="first")
    w.to_parquet(p)
    return w

hm = json.load(open(os.path.join(CACHE, f"{HALLMARK}.json")))[HALLMARK]
PI3K = sorted(set(hm["geneSymbols"]))
expr = fetch_expr(set(RAS_MAPK_10) | set(PI3K) | {"NF1"}, f"{STUDY}_mrna", "sig")
# METABRIC mRNA is already log-scale microarray intensity; Z-score within cohort (as v1 did for TCGA).
Z = (expr - expr.mean()) / expr.std(ddof=1)
print(f"\n  expression matrix {expr.shape}; signature genes present: "
      f"MAPK {len([g for g in RAS_MAPK_10 if g in Z])}/10, PI3K {len([g for g in PI3K if g in Z])}/{len(PI3K)}")

meth = fetch_expr({"NF1"}, f"{STUDY}_methylation_promoters_rrbs", "meth_nf1")
print(f"  RRBS promoter methylation for NF1: {meth.NF1.notna().sum() if 'NF1' in meth else 0} samples with data")

# ---------------------------------------------------------------- 5. sanity + signatures
print("\n" + "=" * 90)
print("3. TRANSCRIPTOMIC VALIDATION")
A["NF1_expr"] = expr.NF1.reindex(A.index)
A["stratum"] = np.where(A.homdel, "homdel", np.where(A.trunc, "truncating",
                 np.where(A.hemi, "shallow loss (-1) only", "WT")))
san = A.dropna(subset=["NF1_expr"]).groupby("stratum").NF1_expr.agg(["size", "median"])
print("  NF1 mRNA by genomic stratum (sanity check):")
print(san.to_string())
wt_e = A.loc[A.stratum == "WT", "NF1_expr"].dropna()
san_rows = []
for s_ in ("truncating", "homdel", "shallow loss (-1) only"):
    e = A.loc[A.stratum == s_, "NF1_expr"].dropna()
    if len(e) >= 3:
        pv = mannwhitneyu(e, wt_e).pvalue
        san_rows.append({"stratum": s_, "n": len(e), "median": e.median(),
                         "median_WT": wt_e.median(), "delta": e.median() - wt_e.median(), "p": pv})
        print(f"    {s_:24s} n={len(e):4d}  delta vs WT {e.median()-wt_e.median():+.3f}  p={pv:.3g}")
pd.DataFrame(san_rows).to_csv(f"{RES}/metabric_nf1_expression.csv", index=False)

for lab, sig in (("RAS_MAPK_10", RAS_MAPK_10), ("RAS_MAPK_9_noCCND1", RAS_MAPK_9), ("PI3K_AKT_MTOR", PI3K)):
    cols = [g for g in sig if g in Z.columns]
    A[lab] = Z[cols].mean(axis=1).reindex(A.index)

A["ER"] = pat.ER_STATUS.reindex(s2p.reindex(A.index)).values if "ER_STATUS" in pat else \
          smp.ER_STATUS.reindex(A.index).values
A["HER2"] = smp.HER2_STATUS.reindex(A.index).values
A["PAM50"] = pat.CLAUDIN_SUBTYPE.reindex(s2p.reindex(A.index)).values
A["THREEGENE"] = pat.THREEGENE.reindex(s2p.reindex(A.index)).values
A["INTCLUST"] = pat.INTCLUST.reindex(s2p.reindex(A.index)).values

MIN_PER_GROUP = 3
rows = []
for lab in ("RAS_MAPK_10", "RAS_MAPK_9_noCCND1", "PI3K_AKT_MTOR"):
    d0 = A.dropna(subset=[lab])
    a, b = d0.loc[d0.NF1_LoF, lab], d0.loc[~d0.NF1_LoF, lab]
    rows.append({"signature": lab, "family": "ALL", "stratum": "ALL (uncorrected)",
                 "n_lof": len(a), "n_wt": len(b), "med_lof": a.median(), "med_wt": b.median(),
                 "delta_med": a.median() - b.median(), "p_val": mannwhitneyu(a, b).pvalue})
    for fam, col in (("ER", "ER"), ("HER2", "HER2"), ("PAM50", "PAM50"),
                     ("THREEGENE", "THREEGENE"), ("INTCLUST", "INTCLUST")):
        for s_, t in d0.groupby(col):
            a2, b2 = t.loc[t.NF1_LoF, lab], t.loc[~t.NF1_LoF, lab]
            if len(a2) >= MIN_PER_GROUP and len(b2) >= MIN_PER_GROUP:
                rows.append({"signature": lab, "family": fam, "stratum": str(s_),
                             "n_lof": len(a2), "n_wt": len(b2), "med_lof": a2.median(),
                             "med_wt": b2.median(), "delta_med": a2.median() - b2.median(),
                             "p_val": mannwhitneyu(a2, b2).pvalue})
sig = pd.DataFrame(rows)
sig["q_val_BH"] = np.nan
for lab in sig.signature.unique():
    m = (sig.signature == lab) & (sig.family != "ALL")
    if m.sum():
        sig.loc[m, "q_val_BH"] = multipletests(sig.loc[m, "p_val"], method="fdr_bh")[1]
sig.to_csv(f"{RES}/metabric_signatures.csv", index=False)
print("\n  signature results (strata with >=3 per group; BH within signature across strata):")
print(sig[sig.family.isin(["ALL", "INTCLUST"]) | (sig.q_val_BH < 0.25)]
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ---------------------------------------------------------------- 6. methylation
print("\n" + "=" * 90)
print("4. NF1 PROMOTER METHYLATION IN GENOMICALLY NF1-WT TUMOURS")
A["NF1_meth"] = meth.NF1.reindex(A.index) if "NF1" in meth.columns else np.nan
have_m = A.NF1_meth.notna()
print(f"  samples with both methylation and expression: "
      f"{int((have_m & A.NF1_expr.notna()).sum())} of {len(A)} ({(have_m & A.NF1_expr.notna()).mean():.1%})")
wt_only = A[(A.stratum == "WT") & have_m & A.NF1_expr.notna()]
meth_stats = {}
if len(wt_only) > 30:
    r_s = float(wt_only.NF1_meth.corr(wt_only.NF1_expr, method="spearman"))
    r_p = float(wt_only.NF1_meth.corr(wt_only.NF1_expr))
    print(f"  genomically NF1-WT tumours, n = {len(wt_only)}")
    print(f"    Spearman(methylation, mRNA) = {r_s:+.3f}; Pearson = {r_p:+.3f}")
    hi = wt_only.NF1_meth >= wt_only.NF1_meth.quantile(0.9)
    print(f"    top-decile methylation (n={int(hi.sum())}) NF1 mRNA median "
          f"{wt_only.loc[hi,'NF1_expr'].median():.3f} vs rest {wt_only.loc[~hi,'NF1_expr'].median():.3f}; "
          f"p = {mannwhitneyu(wt_only.loc[hi,'NF1_expr'], wt_only.loc[~hi,'NF1_expr']).pvalue:.3g}")
    meth_stats = {"n": len(wt_only), "spearman": r_s, "pearson": r_p,
                  "top_decile_p": float(mannwhitneyu(wt_only.loc[hi, "NF1_expr"],
                                                     wt_only.loc[~hi, "NF1_expr"]).pvalue)}
else:
    print("  INSUFFICIENT methylation coverage for this test")
meta["methylation"] = meth_stats or "insufficient coverage"

# ---------------------------------------------------------------- 7. associations
print("\n" + "=" * 90)
print("5. ASSOCIATIONS")
A["TP53"] = A.index.isin(set(mut[(mut.symbol == "TP53") &
                                 (mut.mutationType.isin(LOF_TYPES) |
                                  (mut.mutationType == "Missense_Mutation"))].sampleId))
A["ERBB2_amp"] = cna_w.ERBB2.reindex(A.index) == 2
A["PPM1D_gain"] = cna_w.PPM1D.reindex(A.index) == 2 if "PPM1D" in cna_w else False
assoc = []
for lab, col, sub in (("TP53 co-occurrence (all)", "TP53", A),
                      ("TP53 co-occurrence (ER+)", "TP53", A[A.ER == "Positive"]),
                      ("ERBB2 amplification", "ERBB2_amp", A),
                      ("PPM1D gain (SNP6.0 amp)", "PPM1D_gain", A)):
    t = pd.crosstab(sub[col], sub.NF1_LoF).reindex(index=[False, True], columns=[False, True]).fillna(0)
    o, p_ = fisher_exact(t.values)
    assoc.append({"test": lab, "n": len(sub), "n11": int(t.loc[True, True]),
                  "OR": o, "p": p_})
    print(f"  {lab:28s} n={len(sub):5d} co-occur={int(t.loc[True,True]):3d}  OR {o:5.2f}  p = {p_:.4g}")
print(f"  ESR1 exclusivity: NOT TESTABLE - ESR1 is not on the {PANEL_ID} panel")
print(f"  NF1-PPM1D mutation test: NOT TESTABLE - PPM1D is not on the panel (CNA gain tested instead)")
ad = pd.DataFrame(assoc)
ad["q_val_BH"] = multipletests(ad.p, method="fdr_bh")[1]
print("  BH across this association family of "
      f"{len(ad)}: " + "; ".join(f"{r.test.split('(')[0].strip()} q={r.q_val_BH:.3f}" for r in ad.itertuples()))
ad.to_csv(f"{RES}/metabric_associations.csv", index=False)

# --- Is the NF1-PPM1D gain association just shared 17q amplification? ------------------------
# PPM1D (17q23) and ERBB2 (17q12) sit on the same arm, so a broad 17q gain can produce an
# apparent NF1-PPM1D link with no specific relationship. Stratify by ERBB2 amplification and
# by the 17q-driven integrative clusters IC1 (17q23 gain) and IC5 (ERBB2-amplified).
print("\n  NF1 x PPM1D gain - 17q confounding check:")
strat_rows = []
strata = [("ERBB2-amplified", A[A.ERBB2_amp == True]),
          ("ERBB2-non-amplified", A[A.ERBB2_amp == False])]
if "INTCLUST" in A.columns:
    ic = A.INTCLUST.astype(str)
    strata += [("IC1 (17q23 gain)", A[ic == "1"]), ("IC5 (ERBB2-amp cluster)", A[ic == "5"]),
               ("outside IC1 and IC5", A[~ic.isin(["1", "5"])])]
for lab, sub in strata:
    t = pd.crosstab(sub.PPM1D_gain, sub.NF1_LoF).reindex(
        index=[False, True], columns=[False, True]).fillna(0)
    n11 = int(t.loc[True, True])
    o, p_ = fisher_exact(t.values.astype(int)) if t.values.sum() else (np.nan, np.nan)
    strat_rows.append({"stratum": lab, "n": len(sub), "n11": n11, "OR": o, "p": p_})
    print(f"    {lab:26s} n={len(sub):5d} n11={n11:3d}  OR {o if np.isfinite(o) else float('nan'):6.2f}  p={p_:.4g}")
# Mantel-Haenszel across the ERBB2 strata: does the association survive conditioning?
try:
    tables = [pd.crosstab(sub.PPM1D_gain, sub.NF1_LoF).reindex(
        index=[False, True], columns=[False, True]).fillna(0).values.astype(float)
        for _, sub in strata[:2]]
    st = StratifiedTable([t.T for t in tables])
    print(f"    Mantel-Haenszel conditioned on ERBB2 amplification: OR {st.oddsratio_pooled:.2f}, "
          f"p = {st.test_null_odds().pvalue:.4g}")
    meta["ppm1d_17q_check_mh"] = {"OR_pooled": float(st.oddsratio_pooled),
                                  "p": float(st.test_null_odds().pvalue)}
except Exception as e:
    print(f"    Mantel-Haenszel not estimable: {type(e).__name__}: {e}")
pd.DataFrame(strat_rows).to_csv(f"{RES}/metabric_ppm1d_17q.csv", index=False)
meta["ppm1d_17q_check"] = strat_rows
meta["ppm1d_17q_note"] = ("PPM1D (17q23) and ERBB2 (17q12) are on the same arm; this check asks "
                          "whether the NF1-PPM1D gain association is specific or a by-product of "
                          "broad 17q gain.")

# ---------------------------------------------------------------- 8. survival
print("\n" + "=" * 90)
print("6. SURVIVAL (primary cohort: no delayed entry)")
pid = s2p.reindex(A.index)
surv_rows = []
for tcol, scol, lab in (("OS_MONTHS", "OS_STATUS", "OS"), ("RFS_MONTHS", "RFS_STATUS", "RFS")):
    d0 = A.copy()
    d0["t"] = pd.to_numeric(pat[tcol].reindex(pid).values, errors="coerce")
    d0["ev"] = pat[scol].reindex(pid).astype(str).str.startswith(("1", "DECEASED", "Recurred")).astype(int)
    d0["er_pos"] = (d0.ER == "Positive").astype(float)
    d0["her2_pos"] = (d0.HER2 == "Positive").astype(float)
    d0["age"] = pd.to_numeric(pat.AGE_AT_DIAGNOSIS.reindex(pid).values, errors="coerce")
    d0["grade"] = pd.to_numeric(smp.GRADE.reindex(d0.index).values, errors="coerce")
    d0 = d0.dropna(subset=["t", "age", "grade"])
    d0 = d0[d0.t > 0]
    X = d0[["NF1_LoF", "er_pos", "her2_pos", "age", "grade", "TP53"]].astype(float).values
    m = PHReg(d0.t.values, X, status=d0.ev.values).fit()
    hr, ci = float(np.exp(m.params[0])), [float(x) for x in np.exp(m.conf_int()[0])]
    # crude
    m0 = PHReg(d0.t.values, d0[["NF1_LoF"]].astype(float).values, status=d0.ev.values).fit()
    surv_rows += [
        {"endpoint": lab, "model": "crude", "n": len(d0), "events": int(d0.ev.sum()),
         "n_nf1": int(d0.NF1_LoF.sum()), "HR": float(np.exp(m0.params[0])),
         "lo": float(np.exp(m0.conf_int()[0])[0]), "hi": float(np.exp(m0.conf_int()[0])[1])},
        {"endpoint": lab, "model": "adjusted (ER,HER2,age,grade,TP53)", "n": len(d0),
         "events": int(d0.ev.sum()), "n_nf1": int(d0.NF1_LoF.sum()), "HR": hr, "lo": ci[0], "hi": ci[1]}]
    print(f"  {lab}: n={len(d0)}, events={int(d0.ev.sum())}, NF1-LoF={int(d0.NF1_LoF.sum())}  "
          f"crude HR {np.exp(m0.params[0]):.2f}  adjusted HR {hr:.2f} ({ci[0]:.2f}-{ci[1]:.2f})")
pd.DataFrame(surv_rows).to_csv(f"{RES}/metabric_survival.csv", index=False)

meta["signature_note"] = ("METABRIC mRNA is microarray intensity, Z-scored within cohort; "
                          "TCGA used log2(RSEM+1) Z-scored within cohort. Scores are not "
                          "numerically comparable across cohorts, only directionally.")
json.dump(meta, open(f"{RES}/metabric_metadata.json", "w"), indent=2, default=str)
print(f"\nwrote results/metabric_*.csv and results/metabric_metadata.json")
