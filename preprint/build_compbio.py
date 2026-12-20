"""Computational-biology manuscript: methods, mathematics and reproducibility.

Run from the repo root:  python3 preprint/build_compbio.py
Every number in the text is computed here from breast_msk_2018/ and cross-checked against
'NF1 Indirect RAS Activation and Daraxonrasib.ipynb' with assertions.
"""
import os, re, sys, platform, warnings
import numpy as np
import pandas as pd
import orthogonal  # orthogonal TCGA/DepMap validation (results/orthogonal_*.csv)

try:                                    # page-count guard only; never required to build
    from pypdfium2 import PdfDocument as _PdfDoc

    def page_count(path):
        return len(_PdfDoc(path))
except Exception:
    page_count = None
import scipy, statsmodels, matplotlib, sklearn
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import fisher_exact
from scipy.stats.contingency import odds_ratio
import statsmodels.formula.api as smf
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.contingency_tables import StratifiedTable

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image, Table,
                                TableStyle, KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "breast_msk_2018")
FIG = os.path.join(HERE, "figures_compbio"); os.makedirs(FIG, exist_ok=True)
OUT = os.path.join(HERE, "NF1_RAS_Computational_Methods_Preprint.pdf")
SEED = 677
rng = np.random.default_rng(SEED)

# =============================================================================================
# 1. Data
# =============================================================================================
mut  = pd.read_csv(f"{DATA}/data_mutations.txt", sep="\t", comment="#", low_memory=False)
fus  = pd.read_csv(f"{DATA}/data_fusions.txt", sep="\t")
cna  = pd.read_csv(f"{DATA}/data_cna.txt", sep="\t", index_col=0)
samp = pd.read_csv(f"{DATA}/data_clinical_sample.txt", sep="\t", skiprows=4)
pat  = pd.read_csv(f"{DATA}/data_clinical_patient.txt", sep="\t", skiprows=4).set_index("PATIENT_ID")
panel = pd.read_csv(f"{DATA}/data_gene_panel_matrix.txt", sep="\t").set_index("SAMPLE_ID")["mutations"]
samp["panel"] = samp.SAMPLE_ID.map(panel)
s2p = samp.set_index("SAMPLE_ID")["PATIENT_ID"]
to_pat = lambda s: set(s2p.reindex(list(s)).dropna())
N_S, N_P = len(samp), samp.PATIENT_ID.nunique()
panel_n = samp.panel.value_counts()
TRUNC = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site"}
def cna_samples(g, v):
    r = cna.loc[g]; return set(r[r.isin(v)].index)

# ---- 1a. Structural-variant event model
# Event key = sample | breakpoint annotation (fusion label only when the annotation is missing).
# The fusion label is NOT part of the key, because gene-symbol aliases (e.g. SPOP-PHB vs SPOP-PHB1)
# would otherwise split one rearrangement into two events.
fus["event_key"] = fus.Tumor_Sample_Barcode + "|" + fus.Comments.fillna(fus.Fusion).astype(str)
ev = fus.groupby("event_key").Hugo_Symbol.apply(lambda g: sorted(set(g)))
n_records, n_events = len(fus), len(ev)
n_multi = int((ev.map(len) >= 2).sum())
n_naive_key = fus.assign(k=fus.Tumor_Sample_Barcode + "|" + fus.Fusion + "|" + fus.Comments.astype(str)).k.nunique()
pairs_all, pairs_in_record, pairs_only_single = set(), set(), set()
for s_, d in fus.groupby("Tumor_Sample_Barcode"):
    u = sorted(set(d.Hugo_Symbol)); evs = [set(x) for _, x in d.groupby("event_key").Hugo_Symbol]
    for i in range(len(u)):
        for j in range(i + 1, len(u)):
            g_, h_ = u[i], u[j]; pairs_all.add((s_, g_, h_))
            if any(g_ in e and h_ in e for e in evs):
                pairs_in_record.add((s_, g_, h_))
            if not any(g_ in e1 and h_ in e2 for a, e1 in enumerate(evs) for b, e2 in enumerate(evs) if a != b):
                pairs_only_single.add((s_, g_, h_))
frac_single = len(pairs_only_single) / len(pairs_all)
assert (n_records, n_events, n_multi, len(pairs_all), len(pairs_in_record), len(pairs_only_single)) == (543, 332, 211, 420, 211, 197)
assert n_naive_key == 333  # the alias split (SPOP-PHB / SPOP-PHB1) adds one spurious event under a label-based key

# The eight Tier-1 pairs exactly as listed in 'Final Project Continued Work with Claude.ipynb', cell 138
tier1 = [("PTEN", "RB1"), ("BRCA2", "RB1"), ("STK11", "RB1"), ("EP300", "RB1"),
         ("NF1", "PPM1D"), ("RAD51C", "PPM1D"), ("BRIP1", "IGF1R"), ("BCAS3", "BRIP1")]
def support_samples(a, b):
    return sorted(set(fus[fus.Hugo_Symbol == a].Tumor_Sample_Barcode) & set(fus[fus.Hugo_Symbol == b].Tumor_Sample_Barcode))
def single_record(a, b):
    d = fus[fus.Hugo_Symbol.isin([a, b])]
    both = set(d[d.Hugo_Symbol == a].Tumor_Sample_Barcode) & set(d[d.Hugo_Symbol == b].Tumor_Sample_Barcode)
    same = sum(bool(set(d[(d.Tumor_Sample_Barcode == s) & (d.Hugo_Symbol == a)].event_key) &
                    set(d[(d.Tumor_Sample_Barcode == s) & (d.Hugo_Symbol == b)].event_key)) for s in both)
    return len(both), same
tier1_res = [(a, b) + single_record(a, b) for a, b in tier1]
tier1_artifact = [f"{a}–{b}" for a, b, n, s in tier1_res if n > 0 and s == n]
assert sorted(tier1_artifact) == sorted(["NF1–PPM1D", "RAD51C–PPM1D", "BCAS3–BRIP1"]), tier1_artifact
tier1_other = [(a, b) for a, b, n, s_ in tier1_res if not (n > 0 and s_ == n)]
other_samples = sorted({x for a, b in tier1_other for x in support_samples(a, b)})
n_other_from_top2 = max(sum(set(support_samples(a, b)) <= set(combo) for a, b in tier1_other)
                        for combo in [(x, y) for x in other_samples for y in other_samples if x < y])
tier2_art = [f"{a}–{b}" for a, b in [("NF1", "TIMP2"), ("ZFP64", "RAD51C")]
             if single_record(a, b)[0] > 0 and single_record(a, b)[0] == single_record(a, b)[1]]
assert len(tier1_other) == 5 and n_other_from_top2 == 4 and len(tier2_art) == 2
# The three 'Tier-2' pairs that also meet the Tier-1 support criterion (Section 2.1), classified the same way.
tier2_extra = [("BRCA2", "STK11"), ("ERBB2", "KMT2C"), ("EP300", "PTEN")]
tier2_extra_res = [(a, b) + single_record(a, b) for a, b in tier2_extra]
# ERBB2-KMT2C pairs only at patient level: the two fusions are in different samples of one patient,
# so no sample carries both and the pair never enters the per-sample counts at all.
pair_pats = lambda a, b: (set(fus[fus.Hugo_Symbol == a].Tumor_Sample_Barcode.map(s2p)) &
                          set(fus[fus.Hugo_Symbol == b].Tumor_Sample_Barcode.map(s2p)))
assert [(n, s_) for a, b, n, s_ in tier2_extra_res] == [(1, 0), (0, 0), (1, 0)]
assert len(pair_pats("ERBB2", "KMT2C")) == 1       # one patient, two samples, never the same sample

# ---- 1a'. Reconstruction of the exploratory screen (Section 2.1): patient x fusion-gene matrix, 674-patient subset
from sklearn.model_selection import train_test_split
from itertools import combinations
cases = list(pd.read_csv(f"{DATA}/case_lists/cases_sequenced.txt", skiprows=5, sep="\t"))
cases[0] = cases[0].split()[-1]
xf = fus[fus.Tumor_Sample_Barcode.isin(cases)].assign(P=lambda d: d.Tumor_Sample_Barcode.str.split("-").str[:2].str.join("-"))
xp = pat.reset_index()[["PATIENT_ID", "OS_STATUS"]]
xnet = pd.crosstab(xf.P, xf.Hugo_Symbol).gt(0).reindex(xp.PATIENT_ID, fill_value=False)
xnet["Survived"] = (xp.set_index("PATIENT_ID").OS_STATUS == "0:LIVING").astype(int).values
alive_g = set(xf[xf.P.isin(xp[xp.OS_STATUS == "0:LIVING"].PATIENT_ID)].Hugo_Symbol)
dead_g = set(xf[xf.P.isin(xp[xp.OS_STATUS == "1:DECEASED"].PATIENT_ID)].Hugo_Symbol)
x_feat = alive_g & dead_g                                      # classifier features: fused in >=1 living and >=1 deceased
_, x_test = train_test_split(xnet, test_size=0.5, random_state=42, shuffle=True)
x_live, x_dead = xnet[xnet.Survived == 1], xnet[xnet.Survived == 0]
x_nlive = int(len(x_live) * (x_test.Survived == 0).mean())     # living count set by deceased fraction of a random half
xsub = pd.concat([x_live.iloc[:x_nlive], x_dead]).drop(columns="Survived")
n_genes_matrix = xnet.shape[1] - 1                             # every gene appearing in the SV table
x_var = [g for g in xsub.columns if xsub[g].any()]              # genes with variation: the pairs actually tested
x_npairs = len(x_var) * (len(x_var) - 1) // 2
def x_table(a, b):
    return pd.crosstab(xsub[a], xsub[b]).reindex(index=[False, True], columns=[False, True], fill_value=0).values
def cramers_v(t):
    """|phi| = Cramer's V for a 2x2 table, as the exploratory screen computed it (chi-square, no correction)."""
    (n11, n12), (n21, n22) = t
    den = (n11 + n12) * (n21 + n22) * (n11 + n21) * (n12 + n22)
    return abs(n11 * n22 - n12 * n21) / np.sqrt(den) if den else 0.0
# The 'Tier-2' pairs named in the exploratory notebook's secondary table, in its own V groupings
tier2_named = [("BRCA2", "AXL"), ("AKAP8", "NOTCH3"), ("NOTCH2", "NOTCH1"), ("PDE1C", "IDH2"), ("ETV6", "FGFR1"),
               ("ACTN4", "MYC"), ("MYC", "AKT2"), ("NF1", "TIMP2"), ("ZFP64", "RAD51C"), ("BRCA2", "STK11"),
               ("ERBB2", "KMT2C"), ("EP300", "PTEN")]
x_tier1 = {(a, b): x_table(a, b) for a, b in tier1}
x_tier2 = {(a, b): x_table(a, b) for a, b in tier2_named}
V1 = sorted({round(cramers_v(t), 2) for t in x_tier1.values()})
V2 = sorted({round(cramers_v(t), 2) for t in x_tier2.values()})
# "Support" in the baseline's prose: how many patients carry each partner gene (the table margins),
# not how many carry both (n11, which is 1 throughout). Both readings are checked here.
min_carriers = lambda t: min(t[1].sum(), t[:, 1].sum())
sup1 = {k: min_carriers(t) for k, t in x_tier1.items()}
sup2 = {k: min_carriers(t) for k, t in x_tier2.items()}
n_t2_also_supported = sum(v >= 2 for v in sup2.values())
assert min(sup1.values()) >= 2                                 # all 8 meet the stated >=2-patient criterion
assert min(V2) > max(V1) and n_t2_also_supported == 3          # the lists part cleanly by V, not by support
XM = xsub[x_var].values
def x_pair_table(i, j):
    u, v = XM[:, i], XM[:, j]
    return np.array([[int((~u & ~v).sum()), int((u & ~v).sum())], [int((~u & v).sum()), int((u & v).sum())]])
x_v_alias = sum(cramers_v(x_pair_table(i, j)) > 0.999 for i, j in combinations(range(len(x_var)), 2))
assert (len(xsub), len(x_dead), x_nlive, len(x_feat), len(x_var), x_npairs) == (674, 382, 292, 48, 146, 10585)
assert all(t[1, 1] == 1 for t in x_tier1.values())             # every 'Tier-1' pair had a single co-carrier
assert V1 == [0.35, 0.41] and V2 == [0.5, 0.58, 0.71] and x_v_alias == 83
p_pten_rb1 = fisher_exact(x_tier1[("PTEN", "RB1")])[1]
p_tier1_max = max(fisher_exact(t)[1] for t in x_tier1.values())
assert round(p_pten_rb1, 3) == 0.012 and p_pten_rb1 == p_tier1_max
orig = x_tier1[("NF1", "PPM1D")]
assert orig.tolist() == [[670, 1], [2, 1]]
a_, b_, c_, d_ = orig.ravel()
phi = (a_ * d_ - b_ * c_) / np.sqrt((a_ + b_) * (c_ + d_) * (a_ + c_) * (b_ + d_))
p_orig = fisher_exact(orig)[1]
assert round(phi, 3) == 0.406 and round(p_orig, 4) == 0.0089

# ---- 1b. Panel coverage
cov = samp.assign(v=samp.SAMPLE_ID.map(cna.loc["PPM1D"])).groupby("panel").v.apply(lambda x: (x != 0).mean())
assert cov["IMPACT341"] == 0
MISC = os.path.join(HERE, "..", "misc_data")
def panel_genes(name):
    txt = open(f"{MISC}/data_gene_panel_{name.lower()}.txt").read()
    return set(txt.split("gene_list:")[1].split())
PANEL = {p_: panel_genes(p_) for p_ in ["IMPACT341", "IMPACT410", "IMPACT468"]}
assert "PPM1D" not in PANEL["IMPACT341"] and "PPM1D" in PANEL["IMPACT410"] and "PPM1D" in PANEL["IMPACT468"]
# Empirical screen: gene identically zero in CNA on IMPACT341 but non-zero on another panel
c341 = cna[[x for x in samp.loc[samp.panel == "IMPACT341", "SAMPLE_ID"] if x in cna.columns]]
coth = cna[[x for x in samp.loc[samp.panel != "IMPACT341", "SAMPLE_ID"] if x in cna.columns]]
flag = set(cna.index[(c341.fillna(0) == 0).all(axis=1) & (coth.fillna(0) != 0).any(axis=1)])
screen_n, screen_fp = len(flag), len(flag & PANEL["IMPACT341"])
print("empirical screen flagged", screen_n, "false positives", screen_fp)

# ---- 1c. NF1 LoF calls
T = to_pat(mut[(mut.Hugo_Symbol == "NF1") & mut.Variant_Classification.isin(TRUNC)].Tumor_Sample_Barcode)
D = to_pat(cna_samples("NF1", [-2]))
V = to_pat(fus.loc[fus.Hugo_Symbol == "NF1", "Tumor_Sample_Barcode"])
L = T | D | V; L_strict = T | D
assert (len(L), len(L_strict), len(T), len(D), len(V - T - D)) == (59, 51, 48, 3, 8)
tr = mut[(mut.Hugo_Symbol == "NF1") & mut.Variant_Classification.isin(TRUNC)].copy()
mut["VAF"] = mut.t_alt_count / (mut.t_alt_count + mut.t_ref_count)
tr["VAF"] = tr.t_alt_count / (tr.t_alt_count + tr.t_ref_count)
tr["rho"] = tr.VAF / tr.Tumor_Sample_Barcode.map(mut.groupby("Tumor_Sample_Barcode").VAF.max())
n_trunc = len(tr); vaf_med = tr.VAF.median(); frac_sub = (tr.rho < 0.5).mean()
two_hit = tr.groupby("Tumor_Sample_Barcode").size().ge(2)
n_two = s2p.reindex(two_hit[two_hit].index).nunique()
# Biallelic evidence (Section 3.2) = two truncations in one sample OR a deep deletion. The two sets are disjoint.
two_pat = set(s2p.reindex(two_hit[two_hit].index).dropna())
n_biallelic = len(two_pat | D)
assert not (two_pat & D) and n_biallelic == n_two + len(D) == 8
assert (n_trunc, round(vaf_med, 2), n_two) == (57, 0.27, 5)
assert (tr.Tumor_Sample_Barcode.map(cna.loc["NF1"]) == 0).all()  # no NF1 copy-number call at any truncation
n_rho1 = int((tr.rho >= 0.999).sum())

# ---- 1d. Comparator tiers
HOT = {12, 13, 61, 117, 146}
codon = lambda h: int(re.match(r"p\.[A-Z](\d+)", str(h)).group(1)) if re.match(r"p\.[A-Z](\d+)", str(h)) else -1
ras = mut[mut.Hugo_Symbol.isin(["KRAS", "NRAS", "HRAS"]) & (mut.Variant_Classification == "Missense_Mutation")]
A1 = to_pat(ras[ras.HGVSp_Short.map(codon).isin(HOT)].Tumor_Sample_Barcode)
MH = {"BRAF": {600, 601, 597, 469, 464, 466}, "MAP2K1": {56, 57, 67, 203}, "PTPN11": {61, 69, 72, 76, 60}}
mk = mut[mut.Hugo_Symbol.isin(MH) & mut.Variant_Classification.isin({"Missense_Mutation", "In_Frame_Del"})]
A2 = A1 | to_pat(mk[[codon(h) in MH[g] for g, h in zip(mk.Hugo_Symbol, mk.HGVSp_Short)]].Tumor_Sample_Barcode)
A3 = A2 | set().union(*(to_pat(cna_samples(g, [2])) for g in ["KRAS", "NRAS", "BRAF", "RAF1", "MAP2K1"]))
tiers = [("A1: RAS hotspots", A1), ("A2: A1 + BRAF/MAP2K1/PTPN11 hotspots", A2), ("A3: A2 + pathway amplification", A3)]
tier_rows = [(n, len(L - A), len(A - L), len(L & A), len(L - A) / len(A - L)) for n, A in tiers]
assert [r[1:4] for r in tier_rows] == [(59, 15, 0), (55, 21, 4), (53, 47, 6)]
erbb2_L = len(L & to_pat(cna_samples("ERBB2", [2])))

# ---- 1e. Patient table and covariates
pp = pd.DataFrame(index=sorted(samp.PATIENT_ID.unique()))
g = samp.groupby("PATIENT_ID")
pp["hr"] = pat.reindex(pp.index)["OVERALL_HR_STATUS_PATIENT"]
pp["met"] = g.SAMPLE_TYPE.apply(lambda s: (s == "Metastasis").any()).astype(int)
pp["panel"] = g.panel.first()
pp["lobular"] = g.CANCER_TYPE_DETAILED.first().str.contains("Lobular", na=False).astype(int)
pp["nf1"] = pp.index.isin(L).astype(int)
pp["tp53"] = pp.index.isin(to_pat(mut[mut.Hugo_Symbol == "TP53"].Tumor_Sample_Barcode)).astype(int)
pp["esr1"] = pp.index.isin(to_pat(mut[(mut.Hugo_Symbol == "ESR1") & (mut.Variant_Classification == "Missense_Mutation")].Tumor_Sample_Barcode)).astype(int)
pp["hrpos"] = (pp.hr == "Positive").astype(int)
ns = mut[~mut.Hugo_Symbol.isin(["NF1", "TP53"]) & ~mut.Variant_Classification.isin(
    ["Silent", "Intron", "3'UTR", "5'UTR", "3'Flank", "5'Flank", "IGR", "RNA"])]
pp["logburden"] = np.log1p(ns.assign(P=ns.Tumor_Sample_Barcode.map(s2p)).groupby("P").size().reindex(pp.index).fillna(0))
met_panel = samp.groupby("panel").SAMPLE_TYPE.apply(lambda s: (s == "Metastasis").mean())
# Cohort composition by HR status, and the NF1-LoF rate within each: the cohort was assembled to study
# endocrine resistance, so HR+ dominates even though NF1-LoF is proportionally more common in HR-negative.
hr_n = pp.hr.value_counts()
hr_rate = pp.groupby("hr").nf1.mean()
hr_frac_pos = hr_n["Positive"] / hr_n[["Positive", "Negative"]].sum()
assert hr_rate["Negative"] > hr_rate["Positive"] and hr_frac_pos > 0.85
# Receptor subtype, unpooled: the HR-negative excess is not evenly spread across its two subtypes.
pp["her2"] = pat.reindex(pp.index)["OVERALL_HER2_STATUS_PATIENT"]
SUB = {("Positive", "Negative"): "HR+/HER2−", ("Positive", "Positive"): "HR+/HER2+",
       ("Negative", "Positive"): "HR−/HER2+", ("Negative", "Negative"): "Triple-negative"}
pp["subtype"] = [SUB.get((h, e)) for h, e in zip(pp.hr, pp.her2)]
sub_tab = pp.groupby("subtype").agg(n=("nf1", "size"), lof=("nf1", "sum"))
sub_tab["rate"] = sub_tab.lof / sub_tab.n
SUB_ORDER = ["HR+/HER2−", "HR+/HER2+", "HR−/HER2+", "Triple-negative"]
sub_tab = sub_tab.loc[SUB_ORDER]
assert sub_tab.n.sum() == N_P and list(sub_tab.lof) == [38, 7, 6, 8] and list(sub_tab.n) == [1365, 165, 58, 168]
assert sub_tab.rate.idxmax() == "HR−/HER2+"       # the highest rate is HER2+, not triple-negative
# How those 6 HR−/HER2+ calls were made, and whether they coincide with ERBB2 amplification
erbb2_amp = to_pat(cna_samples("ERBB2", [2]))
h2_lof = set(pp[(pp.subtype == "HR−/HER2+") & (pp.nf1 == 1)].index)
h2_trunc, h2_sv, h2_amp = len(h2_lof & T), len(h2_lof & (V - T - D)), len(h2_lof & erbb2_amp)
assert (h2_trunc, h2_sv, h2_amp) == (6, 0, 5)     # all six are truncating calls, none SV-derived
# Trial-eligible population sizing: the subgroup an NF1-selected HR+ study would actually have to enrol from.
elig = pp[(pp.subtype == "HR+/HER2−") & (pp.nf1 == 1) & (pp.met == 1)]
n_elig, f_elig = len(elig), len(elig) / N_P
assert n_elig == 25                               # 1.4% of the cohort
# NF1-LoF rate by subtype x sampling, for Figure 6. Cells below MIN_CELL are too small to plot honestly.
MIN_CELL = 20
sub_met = pp[pp.subtype.notna()].groupby(["subtype", "met"]).agg(n=("nf1", "size"), lof=("nf1", "sum"))
sub_met["rate"] = sub_met.lof / sub_met.n
assert sub_met.n.sum() == N_P and int(sub_met.lof.sum()) == len(L)

def lo(formula, data, term):
    f = smf.logit(formula, data).fit(disp=0); ci = np.exp(f.conf_int().loc[term])
    return np.exp(f.params[term]), ci.iloc[0], ci.iloc[1], f.pvalues[term]
hr_ = pp[pp.hrpos == 1]
models = [
    ("Metastatic, crude", lo("nf1 ~ met", pp, "met")),
    ("Metastatic | panel", lo("nf1 ~ met + C(panel)", pp, "met")),
    ("Metastatic | panel, burden", lo("nf1 ~ met + C(panel) + logburden", pp, "met")),
    ("Metastatic | panel, burden, HR, lobular", lo("nf1 ~ met + C(panel) + logburden + hrpos + lobular", pp, "met")),
    ("TP53 in HR+, crude", lo("nf1 ~ tp53", hr_, "tp53")),
    ("TP53 in HR+ | met, panel, burden, lobular", lo("nf1 ~ tp53 + met + C(panel) + logburden + lobular", hr_, "tp53")),
]
assert round(models[0][1][0], 2) == 1.87 and round(models[5][1][0], 2) == 2.45, models

hrm = pp[(pp.hrpos == 1) & (pp.met == 1)]
t_esr = pd.crosstab(hrm.esr1, hrm.nf1).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
p_esr = fisher_exact(t_esr.values)[1]
n_hrm, n_esr, n_nf1m = len(hrm), int(hrm.esr1.sum()), int(hrm.nf1.sum())
E_esr = n_esr * n_nf1m / n_hrm
st_tp = StratifiedTable([pd.crosstab(s.esr1, s.nf1).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values
                         for _, s in hrm.groupby("tp53")])
p_esr_tp53 = st_tp.test_null_odds().pvalue
assert (int(t_esr.loc[1, 1]), n_nf1m, n_esr) == (0, 30, 128)

# ---- 1f. PPM1D with panel masking + power
cov_pats = set(samp.loc[samp.panel.isin(["IMPACT410", "IMPACT468"]), "PATIENT_ID"])
sub = pp.loc[pp.index.isin(cov_pats)].copy()
sub["ppm"] = sub.index.isin(to_pat(cna_samples("PPM1D", [2])) |
                            to_pat(mut[(mut.Hugo_Symbol == "PPM1D") & mut.Variant_Classification.isin(TRUNC)].Tumor_Sample_Barcode)).astype(int)
t_ppm = pd.crosstab(sub.ppm, sub.nf1).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values
or_ppm = odds_ratio(t_ppm); ci_ppm = or_ppm.confidence_interval(0.95)
p_ppm = fisher_exact(t_ppm)[1]
st_ppm = StratifiedTable([pd.crosstab(s.ppm, s.nf1).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values
                          for h, s in sub.groupby("hr") if h in ("Positive", "Negative")])
st_ppm_p = st_ppm.test_null_odds().pvalue
N_sub, nB, nA = len(sub), int(sub.ppm.sum()), int(sub.nf1.sum())
assert (N_sub, int(t_ppm[1, 1])) == (1384, 2)
# Every covered patient has a known HR status, so dropping the unknown stratum cannot change the estimate;
# the CMH odds ratio is 0.85 (not the 0.89 carried in an earlier draft of the companion manuscript).
assert sub.hr.isin(["Positive", "Negative"]).all()
assert round(st_ppm.oddsratio_pooled, 2) == 0.85 and round(st_ppm_p, 2) == 0.83

def power(theta, reps=2000):
    pB, p0 = nB / N_sub, nA / N_sub
    b0 = np.log(p0 / (1 - p0)); hits = 0
    for _ in range(reps):
        B = rng.random(N_sub) < pB
        pr = 1 / (1 + np.exp(-(b0 + np.log(theta) * B)))
        A = rng.random(N_sub) < pr
        tab = np.array([[np.sum(~A & ~B), np.sum(A & ~B)], [np.sum(~A & B), np.sum(A & B)]])
        hits += fisher_exact(tab)[1] < 0.05
    return hits / reps
from scipy.stats import nchypergeom_fisher
def power_exact(theta):
    """Exact conditional power at the observed margins (n11 ~ Fisher noncentral hypergeometric)."""
    lo_, hi_ = max(0, nA + nB - N_sub), min(nA, nB)
    region = [k for k in range(lo_, hi_ + 1)
              if fisher_exact([[N_sub - nA - nB + k, nA - k], [nB - k, k]])[1] < 0.05]
    dist = nchypergeom_fisher(N_sub, nB, nA, theta)
    return sum(dist.pmf(k) for k in region), region
thetas = [1, 1.5, 2, 3, 4, 5, 6]
pw = [power(t) for t in thetas]
pw_exact = [power_exact(t)[0] for t in thetas]
reject_region = power_exact(1)[1]
print("power sim", [round(x, 3) for x in pw], "exact", [round(x, 3) for x in pw_exact], "region", reject_region)

# ---- 1g. Survival with delayed entry
entry = samp.groupby("PATIENT_ID").apply(lambda s: (s.NGS_SAMPLE_COLLECTION_TIME - s.INVASIVE_CARCINOMA_DX_TIME).min(),
                                         include_groups=False)
sv = pp.join(pat[["OS_MONTHS", "OS_STATUS"]]).join(entry.rename("entry")).dropna(subset=["OS_MONTHS", "OS_STATUS", "entry"])
sv = sv[sv.hr.isin(["Positive", "Negative"])]
sv["event"] = sv.OS_STATUS.str.startswith("1").astype(int)
n_clip = int((sv.entry < 0).sum()); sv["entry"] = sv.entry.clip(lower=0)
n_excl = int((sv.entry >= sv.OS_MONTHS).sum()); sv = sv[sv.entry < sv.OS_MONTHS]
X = sv[["nf1", "hrpos", "met", "tp53"]].astype(float).values
cx = PHReg(sv.OS_MONTHS.values, X, status=sv.event.values, entry=sv.entry.values).fit()
cx_u = PHReg(sv.OS_MONTHS.values, X[:, :1], status=sv.event.values, entry=sv.entry.values).fit()
HR_adj, HR_ci = np.exp(cx.params[0]), np.exp(cx.conf_int()[0])
HR_u, HR_uci = np.exp(cx_u.params[0]), np.exp(cx_u.conf_int()[0])
cx_naive = PHReg(sv.OS_MONTHS.values, X, status=sv.event.values).fit()
HR_naive = np.exp(cx_naive.params[0])
n_tie = int(sv.entry.isin(set(sv.loc[sv.event == 1, 'OS_MONTHS'])).sum())
HR_u_naive = np.exp(PHReg(sv.OS_MONTHS.values, X[:, :1], status=sv.event.values).fit().params[0])
n_death_lof = int(sv.loc[sv.nf1 == 1, "event"].sum())
n_lof_sv = int(sv.nf1.sum())
assert len(sv) == 1747 and round(HR_adj, 2) == 1.05 and (n_lof_sv, n_death_lof) == (59, 17)

# ---- 1h. Orthogonal validation tables (written by additional_analysis/audit_orthogonal_tcga_depmap.ipynb)
o_nf1, o_sig, o_pam, o_dep = orthogonal.load()
OM = orthogonal.metadata()
OT, OD = OM["tcga"], OM["depmap"]
o_lines = OD["nf1_deficient_lines"]
o_tnbc = [l for l in o_lines if "TNBC" in l["ModelSubtypeFeatures"]]
o_pam_t = o_pam.loc[OT["pam50_tested"]]
o_basal = o_pam.loc["Basal"]
o_lum_p = min(o_pam.loc["LumA", "p_val"], o_pam.loc["LumB", "p_val"])
o_dep_q = o_dep["q_val_BH"].min()
assert OT["n_total"] - OT["n_ras_hotspot_excluded"] == OT["n_analysed"] == 1074
assert OT["n_nf1_deficient"] + OT["n_nf1_wt"] == OT["n_analysed"]
assert (OT["n_nf1_lof_mut"] + OT["n_nf1_homdel"] - OT["n_nf1_lof_mut_and_homdel"]) == OT["n_nf1_deficient"]
assert (int(o_nf1.n_lof), int(o_nf1.n_wt)) == (OT["n_nf1_deficient"], OT["n_nf1_wt"])
assert (int(o_sig.n_lof), int(o_sig.n_wt)) == (OT["n_nf1_deficient"], OT["n_nf1_wt"])
assert len(OT["signature_genes"]) == 10 and len(OT["pam50_tested"]) == 4
assert o_pam.loc[OT["pam50_untested"], "p_val"].isna().all()   # strata with <3 per group are not tested
assert OD["n_analysed"] == OD["n_nf1_deficient"] + OD["n_nf1_wt"] == 48
assert len(o_lines) == OD["n_nf1_deficient"] == 4 and len(o_tnbc) == 3
assert len(OD["genes"]) == len(o_dep) == 7 and set(OD["genes"]) == set(o_dep.index)
assert (o_dep.n_lof == OD["n_nf1_deficient"]).all() and (o_dep.n_wt == OD["n_nf1_wt"]).all()
assert o_nf1.delta_med < 0 and o_nf1.p_val < 1e-10 and o_basal.q_val_BH < 0.05 and o_lum_p > 0.5
assert o_dep_q > 0.05 and o_dep.loc["HRAS", "p_val"] < 0.05 and o_dep.loc["NRAS", "p_val"] < 0.05
assert o_dep.loc["KRAS", "p_val"] > 0.5
sgn = orthogonal.signed
pf = orthogonal.pfmt
num = lambda x, fmt=".2f": f"{x:{fmt}}".replace("-", "−")   # typographic minus, as in sgn()
lines_txt = ", ".join(f"<i>{l['CellLineName']}</i>" for l in o_lines)

# =============================================================================================
# ---- 1i. v2 external-cohort results, loaded from the audit scripts' aggregate outputs -------
# Single-source-of-truth rule: this file must not restate any number by hand. Every v2 figure
# quoted in the Discussion is read here from the JSON/CSV the audit scripts emit, so a change in
# any audit propagates into the manuscript (or fails the assertions below).
import json as _json

_RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _j(name):
    with open(os.path.join(_RES, name)) as fh:
        return _json.load(fh)


def _c(name):
    return pd.read_csv(os.path.join(_RES, name))


MB = _j("metabric_metadata.json")                 # METABRIC: orthogonal CNA platform
CH = _j("msk_chord_metadata.json")                # MSK-CHORD: expanded, OVERLAPPING MSK cohort
MP = _j("mbcproject_metadata.json")               # MBC Project: independent, small, metastatic
MB_ASSOC, CH_ASSOC = _c("metabric_associations.csv"), _c("msk_chord_associations.csv")
MB_SIG, TC_SIG = _c("metabric_signatures.csv"), _c("tcga_signatures_v2.csv")
CH_CDK, CH_MODELS = _c("msk_chord_cdk_test.csv"), _c("msk_chord_models.csv")
MB_17Q, MP_QC = _c("metabric_ppm1d_17q.csv"), _c("mbcproject_qc_lesson.csv")

# METABRIC zygosity: the result that settles what MSK-IMPACT could only corroborate.
_z = MB["zygosity"]
Z_TRUNC, Z_HEMI_TRUNC = _z["n_trunc"], _z["n_trunc_and_hemi"]
Z_FRAC = Z_HEMI_TRUNC / Z_TRUNC
Z_OR, Z_P, Z_BASE = _z["trunc_hemi_OR"], _z["trunc_hemi_p"], _z["frac_cohort_hemi"]
assert Z_HEMI_TRUNC == 32 and Z_TRUNC == 42, (Z_HEMI_TRUNC, Z_TRUNC)

# MSK-CHORD headline counts and the CDK4/6i exposure test.
CH_N, CH_LOF = CH["counts"]["breast_samples"], CH["nf1"]["LoF"]
CH_OVERLAP = CH["overlap_with_v1"]
_cdk = {r["subset"]: r for r in CH_CDK.to_dict("records")}
CDK_ALL, CDK_HR = _cdk["All breast"], _cdk["HR+/HER2- only"]
CDK_HRMET = _cdk["HR+/HER2- metastatic"]
CDK_ADJ = _cdk.get("HR+/HER2- met | panel, burden, prior ET", {})
ESR1_CTL = CH["esr1_positive_control"]
CDK_BH_SURVIVORS = CH.get("cdk_bh_survivors", [])
CDK_Q_HR = float(CH["cdk_bh"]["HR+/HER2- only"]["q_BH"])
CDK_BH_SENS = CH.get("cdk_bh_sensitivity", {})
# how many exposure rows exist in total, vs the four the protocol corrects across
CDK_N_ROWS_ALL = int(_c("msk_chord_cdk_test.csv").p.notna().sum())
CDK_N_ROWS_BH = int(_c("msk_chord_cdk_test.csv").q_BH.notna().sum())
CDK_STEPS = {r["model"]: r for r in _c("msk_chord_cdk_stepwise.csv").to_dict("records")}
CDK_Q_ADJ = float(CH["cdk_bh"]["HR+/HER2- met | panel, burden, prior ET"]["q_BH"])
CDK_Q_ADJ_ALL = float(CH["cdk_bh_all_rows"]["HR+/HER2- met | panel, burden, prior ET"]["q_BH"])
CDK_CELLS = CH["cdk_prior_et_cells"]            # the 2x2x2 behind the prior-ET adjustment
CDK_ET_ASSOC = CH["cdk_prior_et_association"]
# Metastatic composition of the HR+/HER2- comparison, the imbalance the adjusted model addresses
CDK_MET_EXP = CDK_HRMET["n_exposed"] / CDK_HR["n_exposed"]
CDK_MET_NAI = CDK_HRMET["n_naive"] / CDK_HR["n_naive"]
# ---- cross-cohort survival (M3). Read from results/, with crude and adjusted kept distinct
# and every covariate named, because "adjusted" alone is not a specification.
CH_SURV = {r["model"]: r for r in _c("msk_chord_survival.csv").to_dict("records")}
MB_SURV = {(r["endpoint"], "crude" if r["model"] == "crude" else "adjusted"): r
           for r in _c("metabric_survival.csv").to_dict("records")}
MB_SURV_COVARS = [r["model"] for r in _c("metabric_survival.csv").to_dict("records")
                  if r["model"] != "crude"][0]
CH_ANCHOR = CH["survival"]
CDK_FIRTH = CH.get("cdk_firth", {})
# MSK-CHORD subtype rates, read rather than asserted: the v1 ordering is not reproduced exactly,
# so the comparison is stated in terms of what does hold (the extremes) and what does not.
CH_SUB = _c("msk_chord_subtypes.csv").set_index("subtype").sort_values("rate", ascending=False)
CH_SUB_TOP, CH_SUB_BOT = CH_SUB.index[0], CH_SUB.index[-1]
CH_SUB_TOP_RATE, CH_SUB_BOT_RATE = float(CH_SUB.rate.iloc[0]), float(CH_SUB.rate.iloc[-1])
CH_SUB_MID_GAP = float(CH_SUB.rate.iloc[1] - CH_SUB.rate.iloc[2]) * 100
# v1 and MSK-CHORD agree on which subtype is highest and which lowest; the middle pair does not
# carry over, so a claim of identical ordering would be wrong.
assert CH_SUB_TOP.replace("-", "−") == sub_tab.rate.idxmax().replace("-", "−")
CDK_VIF = CH.get("cdk_collinearity", {})
CDK_NTR = CH.get("no_treatment_record", {})
PPM_HET = _j("ppm1d_heterogeneity.json")
MP_R2 = MP.get("r2_specificity", {})
PPM_CH = CH["ppm1d"]["amp_only"]
PPM_POWER = CH["ppm1d_power_exact"]

# PPM1D in METABRIC, and the 17q confounding check.
_pm = MB_ASSOC[MB_ASSOC.test.str.startswith("PPM1D")].iloc[0]
PPM_MB = {"OR": float(_pm.OR), "p": float(_pm.p), "q": float(_pm.q_val_BH), "n11": int(_pm.n11)}
_17 = {r["stratum"]: r for r in MB_17Q.to_dict("records")}
PPM_MH = MB.get("ppm1d_17q_check_mh", {})

# Luminal MAPK: the figures that replace the dropped PI3K/AKT speculation.
def _sig(df, signature, stratum):
    r = df[(df.signature == signature) & (df.stratum == stratum)]
    return r.iloc[0] if len(r) else None


TC_ALL10, TC_ALL9 = _sig(TC_SIG, "RAS_MAPK_10", "ALL (uncorrected)"), _sig(TC_SIG, "RAS_MAPK_9_noCCND1", "ALL (uncorrected)")
TC_LUMA10 = _sig(TC_SIG, "RAS_MAPK_10", "LumA")
TC_LUMA_PI3K = _sig(TC_SIG, "PI3K_AKT_MTOR", "LumA")
# Every stratum in which the single pre-specified PI3K/AKT signature was tested and returned a
# nominal result is reported, not only the stratum that supports withdrawing the explanation.
# PRESPECIFICATION_v2.md fixes one signature and commits to reporting whatever it gives.
TC_ALL_PI3K = _sig(TC_SIG, "PI3K_AKT_MTOR", "ALL (uncorrected)")
MB_ALL_PI3K = _sig(MB_SIG, "PI3K_AKT_MTOR", "ALL (uncorrected)")
def _fam(df, signature, family, stratum):
    """Pick a stratum by family as well as name: 'Positive' exists in both ER and HER2."""
    r = df[(df.signature == signature) & (df.family == family) & (df.stratum == stratum)]
    return r.iloc[0] if len(r) else None


MB_ERPOS_PI3K = _fam(MB_SIG, "PI3K_AKT_MTOR", "ER", "Positive")
MB_HER2NEG_PI3K = _fam(MB_SIG, "PI3K_AKT_MTOR", "HER2", "Negative")
MB_LUMA_PI3K = _sig(MB_SIG, "PI3K_AKT_MTOR", "LumA")
# Smallest BH q among the nominal PI3K rows, so the correction can be stated as one bound.
PI3K_QMIN = float(min(MB_ERPOS_PI3K.q_val_BH, MB_HER2NEG_PI3K.q_val_BH, TC_LUMA_PI3K.q_val_BH))
assert TC_ALL_PI3K is not None and MB_ALL_PI3K is not None
MB_LUMA10, MB_LUMA9 = _sig(MB_SIG, "RAS_MAPK_10", "LumA"), _sig(MB_SIG, "RAS_MAPK_9_noCCND1", "LumA")
MB_IC10 = _sig(MB_SIG, "RAS_MAPK_10", "10")
assert TC_ALL10 is not None and MB_LUMA10 is not None and MB_IC10 is not None

# MBC Project QC lesson: same tests, before and after the specimen split.
_qc = {(r["test"], r["stage"].split(":")[0]): r for r in MP_QC.to_dict("records")}
_FOC = _j("sens_focality.json")
FOC_SPAN = _FOC["nf1_segment_span_mb_median"]
FOC_FRAC = _FOC["truncated_frac_negative_nf1_logR"]
FOC_CTRL = _FOC["control_frac_negative_nf1_logR"]
FOC_N_FOCAL, FOC_P = _FOC["n_focal_lt_10mb"], _FOC["mannwhitney_p_trunc_vs_control"]
# Two denominators circulate for the same quantity: samples carrying a truncation (focality
# audit) and truncating variants (zygosity audit). They differ because five samples carry two.
# Both are stated rather than silently rounded to the same figure.
FOC_N = int(_FOC["n_truncation_samples"])
SENS_FRAC_VAR = float(_j("sens_metadata.json")["zygosity"]["frac_negative_logR"])
assert FOC_CTRL > 0.5, "control baseline is the whole point of this comparison"
MP_SIG = _c("mbcproject_signatures.csv")
_mp_lof_rows = MP_SIG[MP_SIG.group.str.contains("trunc", case=False)]
MP_RNA_LOF = int(_mp_lof_rows.n_group.iloc[0]) if len(_mp_lof_rows) else 0
MP_MIN_FORMAL = 10          # pre-specified threshold, mirrored from audit_mbcproject.py
assert MP_RNA_LOF < MP_MIN_FORMAL, "MBC Project is no longer underpowered; update the prose"
MP_STRATA = MP["strata"]

# 2. Figures and equation images
# =============================================================================================
C1, C1L, C2, INK, INK2 = "#2a78d6", "#a9c8f0", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": "#e6e4de", "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300,
                     "mathtext.fontset": "cm"})

EQ = {}
def eq(name, tex, size=13):
    f = plt.figure(figsize=(0.01, 0.01)); f.text(0, 0, tex, fontsize=size)
    path = f"{FIG}/eq_{name}.png"; f.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04); plt.close(f)
    EQ[name] = path

eq("collapse", r"$Y_{pg}=\max_{s\,\in\,\pi^{-1}(p)} X_{sg},\qquad \pi:\mathcal{S}\rightarrow\mathcal{P}$")
eq("pairs", r"$n^{\mathrm{naive}}_{gh}=\sum_{s}X_{sg}X_{sh},\qquad n^{\mathrm{event}}_{gh}=\sum_{s}\mathbf{1}\left[\exists\,e\neq e^{\prime}\in\mathcal{E}_s:\ g\in G_e,\ h\in G_{e^{\prime}}\right]$")
eq("lof", r"$L_p=\mathbf{1}\left[\exists\,s\in\pi^{-1}(p):\ T_s\vee D_s\vee V_s\right],\qquad L^{\mathrm{strict}}_p=\mathbf{1}\left[\exists\,s\in\pi^{-1}(p):\ T_s\vee D_s\right]$")
eq("vaf", r"$\mathrm{VAF}_{v}=\dfrac{a_v}{d_v},\qquad \rho_v=\dfrac{\mathrm{VAF}_v}{\max_{u\,\in\,\mathcal{V}(s(v))}\mathrm{VAF}_u}$")
eq("mask", r"$\mathcal{P}_g=\left\{p:\ \exists\,s\in\pi^{-1}(p),\ C_{\mathrm{panel}(s),\,g}=1\right\}$")
eq("ratio", r"$R_k=\dfrac{|\,\mathcal{L}\setminus\mathcal{A}_k\,|}{|\,\mathcal{A}_k\setminus\mathcal{L}\,|},\qquad \mathcal{A}_1\subseteq\mathcal{A}_2\subseteq\mathcal{A}_3$")
eq("hyper", r"$\Pr(n_{11}=k)=\dfrac{\binom{n_{1\cdot}}{k}\binom{n_{2\cdot}}{n_{\cdot1}-k}}{\binom{N}{n_{\cdot1}}},\qquad \mathbb{E}[n_{11}]=\dfrac{n_{1\cdot}\,n_{\cdot1}}{N}$")
eq("phi", r"$\phi=\dfrac{n_{11}n_{22}-n_{12}n_{21}}{\sqrt{n_{1\cdot}\,n_{2\cdot}\,n_{\cdot1}\,n_{\cdot2}}},\qquad V=|\phi|\ \mathrm{for\ a}\ 2\times2\ \mathrm{table}$")
eq("mh", r"$\hat{\psi}_{\mathrm{MH}}=\dfrac{\sum_k n_{11k}\,n_{22k}/N_k}{\sum_k n_{12k}\,n_{21k}/N_k}$")
eq("logit", r"$\mathrm{logit}\,\Pr(L_p=1)=\beta_0+\beta_1 M_p+\sum_{j}\gamma_j\,\mathbf{1}[\mathrm{panel}_p=j]+\kappa\,\log(1+m_p)+\eta^{\top}z_p$")
# Risk-set bound is inclusive at entry: a subject entering exactly at an event time IS at risk.
# Verified empirically against statsmodels PHReg.loglike with a synthetic left-truncation
# fixture, which matches e_j <= t <= T_j and not e_j < t.
eq("cox", r"$h_p(t)=h_0(t)\exp(x_p^{\top}\beta),\qquad R(t)=\{\,j:\ e_j\leq t\leq T_j\,\}$")
eq("pl", r"$\mathcal{L}(\beta)=\prod_{p:\,\delta_p=1}\dfrac{\exp(x_p^{\top}\beta)}{\sum_{j\in R(T_p)}\exp(x_j^{\top}\beta)}$")
eq("power", r"$B_p\sim\mathrm{Bern}(q_B),\quad \mathrm{logit}\,\Pr(L_p=1\mid B_p)=\alpha_0+\log\theta\cdot B_p,\quad \widehat{\mathrm{power}}(\theta)=\frac{1}{K}\sum_{i=1}^{K}\mathbf{1}[p_i<0.05]$")
eq("powerexact", r"$\mathrm{power}_{\mathrm{cond}}(\theta)=\sum_{k\,\in\,\mathcal{C}}\Pr_{\theta}(n_{11}=k\mid n_{1\cdot},n_{\cdot1},N),\qquad \Pr_{\theta}(n_{11}=k)\propto\binom{n_{1\cdot}}{k}\binom{n_{2\cdot}}{n_{\cdot1}-k}\theta^{k}$")

# Fig 1 — pipeline schematic
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(7.0, 3.3)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5)
def bx(x, y, t, fc="#f4f3ef", ec=INK2, w=2.0, h=0.9, tc=INK):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, t, ha="center", va="center", fontsize=7.6, color=tc)
def ar(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2, shrinkA=3, shrinkB=3))
bx(1.1, 4.1, "Mutations\n(MAF)"); bx(1.1, 2.9, "Structural\nvariants"); bx(1.1, 1.7, "Discrete CNA\n+ segments"); bx(1.1, 0.5, "Clinical +\npanel matrix")
bx(3.6, 2.9, "Event-level\nSV collapse", "#e3eefb", C1); bx(3.6, 1.7, "Panel-coverage\nmask", "#e3eefb", C1)
bx(3.6, 4.1, "Variant class\n+ VAF / ρ", "#e3eefb", C1)
bx(6.1, 2.9, "Patient-level\nmatrix $Y$, $L$, $A_k$", "#e3eefb", C1, w=2.1)
bx(8.6, 4.1, "Exact tests,\nCMH, logistic", "#fde9df", C2); bx(8.6, 2.9, "Delayed-entry\nCox model", "#fde9df", C2)
bx(8.6, 1.7, "Power by\nsimulation", "#fde9df", C2); bx(8.6, 0.5, "Independent\ntriangulation", "#fde9df", C2)
for y in (4.1,): ar(2.1, y, 2.6, y)
ar(2.1, 2.9, 2.6, 2.9); ar(2.1, 1.7, 2.6, 1.7); ar(2.1, 0.5, 2.6, 1.6)
for y in (4.1, 2.9, 1.7): ar(4.6, y, 5.05, 2.9)
for y in (4.1, 2.9, 1.7, 0.5): ar(7.15, 2.9, 7.6, y)
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_pipeline.png"); plt.close(fig)

# Fig 2 — SV structural coupling
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.1, 1]})
ax = axs[0]
vals = [len(pairs_only_single), len(pairs_all) - len(pairs_only_single)]
ax.barh([0], [vals[0]], color=C2, height=0.45, edgecolor="white", lw=1.5)
ax.barh([0], [vals[1]], left=[vals[0]], color=C1L, height=0.45, edgecolor="white", lw=1.5)
ax.text(vals[0] / 2, 0, f"single record only\n{vals[0]}", ha="center", va="center", fontsize=8, color="white")
ax.text(vals[0] + vals[1] / 2, 0, f"distinct-record support\n{vals[1]}", ha="center", va="center", fontsize=8, color=INK)
ax.set_yticks([]); ax.set_xlabel("Within-sample co-fusion gene pairs"); ax.grid(axis="y", visible=False)
ax.set_title("A", loc="left", fontweight="bold")
ax = axs[1]
lab = [f"{a}–{b}" for a, b, n, s in tier1_res]
col = [C2 if (n > 0 and s == n) else C1L for a, b, n, s in tier1_res]
ax.barh(range(len(lab)), [1] * len(lab), color=col, height=0.6, edgecolor="white")
ax.set_yticks(range(len(lab)), lab, fontsize=7.5); ax.invert_yaxis(); ax.set_xticks([]); ax.grid(False)
ax.spines["bottom"].set_visible(False)
for i, (a, b, n, s) in enumerate(tier1_res):
    ax.text(0.5, i, "same record" if (n > 0 and s == n) else "distinct records", ha="center", va="center",
            fontsize=7.5, color="white" if (n > 0 and s == n) else INK)
ax.set_title("B", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_svcoupling.png"); plt.close(fig)

# Fig 3 — VAF / rho distribution
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
axs[0].hist(tr.VAF, bins=np.linspace(0, 1, 21), color=C1, edgecolor="white")
axs[0].axvline(0.5, color=INK2, lw=1, ls="--"); axs[0].set_xlabel("VAF of NF1 truncations"); axs[0].set_ylabel("Variants")
axs[0].set_title("A", loc="left", fontweight="bold")
axs[1].hist(tr.rho.clip(upper=1), bins=np.linspace(0, 1, 21), color=C1, edgecolor="white")
axs[1].axvline(0.5, color=INK2, lw=1, ls="--"); axs[1].set_xlabel(r"$\rho$ = VAF / max VAF in sample")
axs[1].set_title("B", loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_vaf.png"); plt.close(fig)

# Fig 4 — comparator tiers
fig, ax = plt.subplots(figsize=(7.0, 2.6))
y = np.arange(3); h = 0.36
b1 = ax.barh(y - h/2, [r[1] for r in tier_rows], h, color=C1, edgecolor="white", label=r"$|\mathcal{L}\setminus\mathcal{A}_k|$  NF1-LoF only")
b2 = ax.barh(y + h/2, [r[2] for r in tier_rows], h, color=C2, edgecolor="white", label=r"$|\mathcal{A}_k\setminus\mathcal{L}|$  comparator only")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height()/2, str(int(b.get_width())), va="center", fontsize=8)
for i, r in enumerate(tier_rows):
    ax.text(67, i, f"$R_{i+1}$ = {r[4]:.1f}\noverlap {r[3]}", va="center", fontsize=8, color=INK2)
ax.set_yticks(y, [r[0] for r in tier_rows], fontsize=7.8); ax.invert_yaxis(); ax.set_xlim(0, 76)
ax.set_xlabel("Patients"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=7.8, loc="lower center", bbox_to_anchor=(0.4, -0.5), ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_tiers.png"); plt.close(fig)

# Fig 5 — forest plot of logistic models
fig, ax = plt.subplots(figsize=(7.0, 2.7))
labs = [m[0] for m in models][::-1]; est = [m[1] for m in models][::-1]
for i, (o, l, u, p) in enumerate(est):
    c = C2 if "TP53" in labs[i] else C1
    ax.plot([l, u], [i, i], color=c, lw=2); ax.plot(o, i, "o", color=c, ms=6, mec="white", mew=1)
    ax.text(10.5, i, f"{o:.2f} ({l:.2f}–{u:.2f})", va="center", fontsize=7.8, color=INK2)
ax.axvline(1, color=INK2, lw=1, ls="--"); ax.set_xscale("log"); ax.set_xlim(0.5, 9)
ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"]); ax.set_yticks(range(len(labs)), labs, fontsize=7.8)
ax.set_xlabel("Odds ratio for NF1-LoF (95% CI, log scale)"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(f"{FIG}/fig5_forest.png"); plt.close(fig)

# Fig 6 — power curve
fig, ax = plt.subplots(figsize=(5.6, 2.6))
ax.plot(thetas, pw, "-o", color=C1, lw=2, ms=5, mec="white", label="Simulated (Bernoulli margins)")
ax.plot(thetas, pw_exact, "--s", color=INK2, lw=1.3, ms=4, mec="white", label="Exact conditional (fixed margins)")
ax.legend(frameon=False, fontsize=7.8, loc="center right")
ax.axhline(0.8, color=INK2, lw=1, ls="--"); ax.text(6.25, 0.76, "80% power", fontsize=8, color=INK2, ha="right", va="top"); ax.set_xlim(0.6, 6.3)
ax.axvline(or_ppm.statistic, color=C2, lw=1, ls=":")
ax.text(or_ppm.statistic + 0.04, 0.08, f"observed OR {or_ppm.statistic:.2f}", rotation=90, fontsize=7.8, color=C2, va="bottom")
ax.set_xlabel(r"True odds ratio $\theta$"); ax.set_ylabel("Power (Fisher, α = 0.05)"); ax.set_ylim(0, 1.02)
fig.tight_layout(); fig.savefig(f"{FIG}/fig6_power.png"); plt.close(fig)

# Fig 7 file — rendered as Figure 6 in the text (it precedes the power curve, which is Figure 7)
fig, ax = plt.subplots(figsize=(6.2, 2.6))
x = np.arange(len(SUB_ORDER)); w = 0.36
for off, met, col, lab in [(-w/2, 0, C1L, "Primary only"), (w/2, 1, C1, "Any metastatic sample")]:
    rows = [sub_met.loc[(s, met)] for s in SUB_ORDER]
    bars = ax.bar(x + off, [100 * r.rate for r in rows], w, color=col, edgecolor="white", label=lab)
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.35,
                f"{int(r.lof)}/{int(r.n)}", ha="center", fontsize=7, color=INK2)
ax.set_xticks(x, SUB_ORDER, fontsize=8); ax.set_ylim(0, 17)
ax.set_ylabel("NF1-LoF (% of patients)"); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, fontsize=7.8, loc="upper left")
fig.tight_layout(); fig.savefig(f"{FIG}/fig7_subtype.png"); plt.close(fig)

# =============================================================================================
# 3. Document
# =============================================================================================
FD = "/System/Library/Fonts/Supplemental/"
for n, f in [("TNR", "Times New Roman.ttf"), ("TNR-B", "Times New Roman Bold.ttf"), ("TNR-I", "Times New Roman Italic.ttf"),
             ("TNR-BI", "Times New Roman Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(n, FD + f))
addMapping("TNR", 0, 0, "TNR"); addMapping("TNR", 1, 0, "TNR-B"); addMapping("TNR", 0, 1, "TNR-I"); addMapping("TNR", 1, 1, "TNR-BI")
base = ParagraphStyle("b", fontName="TNR", fontSize=10.5, leading=14, alignment=TA_JUSTIFY, spaceAfter=6)
S = {"title": ParagraphStyle("t", parent=base, fontName="TNR-B", fontSize=15.5, leading=19.5, alignment=TA_CENTER, spaceAfter=10),
     "auth": ParagraphStyle("a", parent=base, fontSize=11, alignment=TA_CENTER, spaceAfter=2),
     "aff": ParagraphStyle("af", parent=base, fontName="TNR-I", fontSize=9.5, alignment=TA_CENTER, spaceAfter=12),
     "h1": ParagraphStyle("h1", parent=base, fontName="TNR-B", fontSize=12, leading=15, spaceBefore=10, spaceAfter=5, alignment=TA_LEFT),
     "h2": ParagraphStyle("h2", parent=base, fontName="TNR-BI", fontSize=10.5, spaceBefore=6, spaceAfter=3, alignment=TA_LEFT),
     "abs": ParagraphStyle("abs", parent=base, fontSize=10, leading=13, leftIndent=24, rightIndent=24),
     "body": base,
     "cap": ParagraphStyle("c", parent=base, fontSize=9, leading=11.5, spaceAfter=10),
     # Reference spacing trimmed (3 -> 1pt) so the 37-entry list ends on page 20: the v2 text
     # additions pushed two references onto a 21st page holding nothing else, and losing a
     # reference or a result to avoid that would be the wrong trade.
     "ref": ParagraphStyle("r", parent=base, fontSize=9, leading=11.5, leftIndent=14, firstLineIndent=-14, alignment=TA_LEFT, spaceAfter=1),
     "cell": ParagraphStyle("cl", parent=base, fontSize=8.5, leading=10.5, alignment=TA_LEFT, spaceAfter=0),
     "cellb": ParagraphStyle("cb", parent=base, fontName="TNR-B", fontSize=8.5, leading=10.5, alignment=TA_LEFT, spaceAfter=0),
     "left": ParagraphStyle("left", parent=base, alignment=TA_LEFT),
     "code": ParagraphStyle("code", fontName="Courier", fontSize=8, leading=10.2, alignment=TA_LEFT)}
P = lambda t, s="body": Paragraph(t, S[s])
story = []

def equation(name, num, scale=0.5):
    iw, ih = ImageReader(EQ[name]).getSize()
    w = iw / 300 * inch * scale * 1.6; hgt = ih / 300 * inch * scale * 1.6
    if w > 5.6 * inch: hgt *= 5.6 * inch / w; w = 5.6 * inch
    t = Table([[Image(EQ[name], width=w, height=hgt), Paragraph(f"({num})", S["body"])]], colWidths=[6.0 * inch, 0.5 * inch])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (0, 0), "CENTER"),
                           ("ALIGN", (1, 0), (1, 0), "RIGHT"), ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    story.append(t)

def figure(path, caption, width=6.4):
    iw, ih = ImageReader(path).getSize()
    story.append(KeepTogether([Image(path, width=width * inch, height=width * inch * ih / iw), Spacer(1, 4), P(caption, "cap")]))

def table(rows, widths, caption):
    data = [[Paragraph(c, S["cellb" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    story.append(KeepTogether([P(caption, "cap"), t, Spacer(1, 10)]))

def algorithm(title, lines):
    body = [[Paragraph(f"<b>{title}</b>", S["cell"])]] + [[Paragraph(l.replace(" ", "&nbsp;"), S["code"])] for l in lines]
    t = Table(body, colWidths=[6.5 * inch])
    t.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#52514e")),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f4f3ef")),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.4, colors.HexColor("#52514e")),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                           ("LEFTPADDING", (0, 0), (-1, -1), 6)]))
    story.append(KeepTogether([t, Spacer(1, 10)]))

f2 = lambda x: f"{x:.2f}"
mo = {m[0]: m[1] for m in models}

# ---------------- Title & abstract
story += [P("Event-level deduplication and panel-aware analysis of indirect RAS-pathway activation in targeted tumour "
            "sequencing: a reproducible case study of NF1 loss in MSK-IMPACT breast cancer", "title"),
          P("Shay Maor", "auth"), P("Independent Researcher", "aff"),
          P("Abstract", "h1"),
          P(f"<b>Motivation.</b> Gene co-occurrence analysis of targeted tumour-sequencing data is widely used to nominate "
            f"cooperating alterations and drug hypotheses, but several properties of panel data can produce spurious signals: "
            f"structural-variant (SV) records that list both partner genes of one rearrangement, genes absent from some panels "
            f"but zero-filled in the matrix, and confounding by panel, era and mutation burden. "
            f"<b>Methods.</b> We assemble established corrections into a reproducible patient-level pipeline that (i) collapses SV records to events, (ii) calls loss-of-function "
            f"(LoF) from mutations, copy number and SVs with a relative-VAF descriptor, (iii) masks tests to patients whose panels cover "
            f"each gene, (iv) estimates associations with exact, stratified and covariate-adjusted models, (v) fits survival "
            f"models with delayed entry, and (vi) estimates power exactly and by simulation. We apply it to the MSK-IMPACT breast cohort "
            f"({N_S:,} samples, {N_P:,} patients), then to METABRIC, MSK-CHORD (whose dated therapy records allow a "
            f"CDK4/6-inhibitor exposure comparison) and the Metastatic Breast Cancer Project, analysed separately and "
            f"never pooled, to test whether NF1 loss, an indirect activator of wild-type RAS, defines a population for "
            f"RAS(ON) inhibition. "
            f"<b>Results.</b> The baseline for comparison is an earlier exploratory screen of the same cohort (Section 2.1), which ranked "
            f"co-fusion gene pairs by Cramér's V in a {len(xsub)}-patient subset and curated eight headline 'Tier-1' pairs. "
            f"{len(pairs_only_single)} of {len(pairs_all)} within-sample co-fusion gene pairs ({frac_single:.0%}) "
            f"were supported only by a single SV record, including {len(tier1_artifact)} of those {len(tier1)} "
            f"pairs (NF1–PPM1D, RAD51C–PPM1D, BCAS3–BRIP1); all {len(tier1)} rested on a single patient. <i>PPM1D</i> copy number was zero-filled on IMPACT341 (0 of {panel_n['IMPACT341']} samples non-zero). "
            f"NF1-LoF affected {len(L)} patients ({len(L)/N_P:.1%}); the ratio of NF1-LoF to RAS-pathway comparator patients fell "
            f"from {tier_rows[0][4]:.1f} to {tier_rows[2][4]:.1f} as the comparator widened. A metastatic enrichment (crude OR "
            f"{f2(mo['Metastatic, crude'][0])}) attenuated after panel and burden adjustment (OR "
            f"{f2(mo['Metastatic | panel, burden'][0])}, 95% CI {f2(mo['Metastatic | panel, burden'][1])}–"
            f"{f2(mo['Metastatic | panel, burden'][2])}), whereas TP53 co-occurrence within HR+ tumours persisted (adjusted OR "
            f"{f2(mo['TP53 in HR+ | met, panel, burden, lobular'][0])}). "
            f"<b>Conclusions.</b> Applying established event-level and panel-aware practice reclassified {len(tier1_artifact)} of "
            f"{len(tier1)} headline co-occurrence signals as single rearrangements in this legacy-format cohort. The surviving biological hypothesis, that NF1-deficient breast cancers might respond to RAS(ON) "
            f"inhibition, is partly addressed by existing preclinical work: RAS(ON) inhibition combined with CDK4/6 "
            f"blockade reverses NF1-loss-driven resistance in engineered HR+ models [32]. What remains untested is the "
            f"population this cohort actually contains: only {n_biallelic} of {len(L)} NF1-LoF patients carry direct panel evidence of biallelic loss, a limit of the assay — METABRIC's array puts "
            f"{Z_FRAC:.0%} of its {Z_TRUNC} truncations alongside hemizygous loss of the second allele. Of the two layers "
            f"implicating Basal-like and HER2+ disease only one is significant: the TCGA shift is Basal-like-confined "
            f"(q = {o_basal.q_val_BH:.3f}), while the DepMap contrasts rest on {OD['n_nf1_deficient']} subtype-unresolved "
            f"lines and fail correction (q \u2265 {o_dep_q:.2f}). "
            f"Code and outputs are fully reproducible.", "abs")]

# ---------------- 1. Introduction
story += [P("1. Introduction", "h1"),
P("Targeted sequencing panels such as MSK-IMPACT [1] generate large, harmonised cohorts that are widely mined through portals "
  "such as cBioPortal [2, 3]. A common secondary analysis is to search for genes that are altered together more (or less) often "
  "than expected, interpreting co-occurrence as cooperation and mutual exclusivity as pathway redundancy, although "
  "tumour-specific alteration rates can produce both patterns by chance [4, 25]. Panel data have "
  "properties that can mislead such analyses. Structural-variant tables list each rearrangement under every gene it touches, so "
  "the partners of a single event are perfectly coupled. Panels differ in content across versions, and genes absent from a panel "
  "may be encoded as unaltered rather than missing. Panel version correlates with sequencing era and sample type, and mutation "
  "burden inflates the chance that any two genes are hit."),
P("This study arose from an earlier, preliminary screening pass over the same breast_msk_2018 cohort, carried out in May 2026 "
  "and described in full in Section 2.1. That exploratory pass ranked gene pairs by their co-occurrence in the fusion table "
  "and reported an NF1–PPM1D co-fusion among its headline findings. It was there, reasoning from the biology of NF1 rather "
  "than from any drug-response data, that daraxonrasib was first raised as a candidate: a RAS(ON) inhibitor that engages both "
  "mutant and wild-type RAS-GTP [5, 6] and "
  "was approved in 2026 for previously treated metastatic pancreatic cancer [7, 8]. That suggestion is what prompted the "
  "present analysis. NF1 encodes the RAS GTPase-activating "
  "protein; its loss activates wild-type RAS without a RAS mutation [9]. None of the individual corrections used here is new: "
  "current cBioPortal formats store one structural variant per row [26], panel-aware alteration frequencies are standard "
  "in portal and consortium analyses, confounding of co-occurrence by burden and subtype is well described [4, 25], and "
  "delayed-entry adjustment is recommended for clinical-genomic cohorts [24]. Our contribution is a quantified, fully "
  "reproducible case study: we apply these corrections together to a widely used cohort distributed in the legacy "
  "one-gene-per-row fusion format, measure how much of an exploratory signal they remove, and re-test the "
  "biological hypothesis that motivated it in five cohorts outside it: TCGA BRCA and DepMap, plus METABRIC, MSK-CHORD "
  "and the Metastatic Breast Cancer Project.")]

figure(f"{FIG}/fig1_pipeline.png",
       "<b>Figure 1.</b> Analysis pipeline. Raw cBioPortal tables (left) are processed by three corrective steps (blue): "
       "variant classification with a clonality proxy, event-level SV collapse, and panel-coverage masking. They are then "
       "collapsed to a patient-level matrix and analysed with the statistical modules at right (orange).", width=6.4)

# ---------------- 2. Data & notation
story += [P("2. Data and notation", "h1"),
P(f"We used the public breast_msk_2018 study [10] from cBioPortal: {N_S:,} tumour samples from {N_P:,} patients sequenced on "
  f"IMPACT341 (n = {panel_n['IMPACT341']}), IMPACT410 (n = {panel_n['IMPACT410']}) or IMPACT468 (n = {panel_n['IMPACT468']}). "
  f"Inputs were the mutation annotation file, the SV table ({n_records} records), the discrete copy-number matrix (values "
  f"−2, −1.5, 0, +2), hg19 segmented copy number, sample- and patient-level clinical tables, and the gene-panel matrix."),
P("Let <i>S</i> be the set of samples, <i>P</i> the set of patients and π the sample-to-patient map. For a gene g and sample s, let "
  "X<sub>sg</sub> be 1 if an alteration of a given class is present and 0 otherwise. Patient-level indicators are obtained by the maximum over "
  "a patient's samples:")]
equation("collapse", 1)
P_ = None
story += [P("Covariates were defined per patient: HR status from the patient-level clinical review; M<sub>p</sub> = 1 if any "
            "sample is a metastasis; panel<sub>p</sub> as the panel of the patient's first listed sample; and m<sub>p</sub>, the "
            "count of non-silent mutations outside NF1 and TP53 summed over the patient's samples, so that the burden covariate "
            "is not mechanically correlated with the outcome.")]

story += [P("2.1 The baseline exploratory screen", "h2"),
P(f"The comparison throughout is against an earlier, naive screening workflow run on this same cohort in May 2026, whose "
  f"outputs this manuscript re-examines. It is summarised here so that the results in Section 4.1 can be read without "
  f"reference to it. That workflow used only the fusion table, building a patient × gene presence matrix over the "
  f"{N_P:,} sequenced patients and all {n_genes_matrix} genes named anywhere in the SV table, in which a patient scores 1 "
  f"for a gene if any of their samples carries a fusion record listing it. Patients were labelled by vital status. Of "
  f"those genes, the {len(x_feat)} fused in at least one living and one deceased patient were used as features for a "
  f"random-forest classifier; the co-occurrence screen described next was not restricted to that feature set but ran "
  f"across the whole matrix, which is why the two gene counts differ. Analyses were run not on the full cohort but on a "
  f"{len(xsub)}-patient subset, formed by taking all {len(x_dead)} deceased patients together with the first "
  f"{x_nlive} living patients in clinical-file order. The living count was not chosen as a round number or a target "
  f"ratio: the code multiplies the {len(x_live):,} living patients by the deceased fraction of one seeded random half of "
  f"the cohort and truncates, giving {x_nlive}. The subset is therefore neither random nor "
  f"class-balanced, and the living patients in it are those appearing earliest in the file."),
P(f"Within that subset {len(x_var)} of those genes still vary, and every pair of them ({x_npairs:,} pairs) was tested for "
  f"co-occurrence by Pearson's chi-square test without continuity correction, with Cramér's V (Eq. 8) as the effect size "
  f"and Benjamini–Hochberg control of the false-discovery rate. Because fusions are rare, expected cell counts were far "
  f"below the usual minimum of five, so the leading pairs were re-tested with Fisher's exact test and ranked by V. Pairs "
  f"with V = 1.0, of which there were {x_v_alias} and which arise when two gene symbols label the same records, were "
  f"discarded as aliasing artefacts."),
P(f"From what remained, {len(tier1)} pairs were presented as headline findings under the label 'Tier-1' "
  f"({', '.join(f'{a}–{b}' for a, b in tier1)}), with a secondary 'Tier-2' list below them. Both labels were applied in "
  f"prose rather than by a programmatic threshold, and we use them here only as names for those two lists. The stated "
  f"criterion for Tier-1 was support from two or more patients. Every pair in both lists has n<sub>11</sub> = 1, a single "
  f"patient carrying both fusions, so the criterion refers not to that cell but to the table margins, the number of "
  f"patients carrying each partner gene: all {len(tier1)} Tier-1 pairs have at least two carriers of each gene, and most "
  f"Tier-2 pairs have a gene carried by one patient only. Because n<sub>11</sub> is fixed at 1 throughout, Cramér's V is "
  f"then a decreasing function of those margins, and the two lists part cleanly by V, Tier-1 spanning "
  f"V = {V1[0]:.2f}–{V1[1]:.2f} against {V2[0]:.2f}–{V2[-1]:.2f} for Tier-2. The separation is therefore a real one, "
  f"though it measures how rare each partner gene is rather than how strongly the two co-occur, and it is not applied "
  f"consistently: {n_t2_also_supported} Tier-2 pairs ("
  f"{', '.join(f'{a}–{b}' for (a, b), v in sup2.items() if v >= 2)}) also have two or more carriers of each gene and so "
  f"meet the Tier-1 criterion as stated. The Fisher p &lt; 0.01 attached to the lower list does not separate them either, "
  f"since the weakest Tier-1 pair, PTEN–RB1, has p = {p_pten_rb1:.3f}. The same workflow also applied the words 'Tier 1' "
  f"and 'Tier 2' to an unrelated permutation test of classifier gene-selection frequency; no pair passed it, and it is "
  f"not considered further. What matters for Section 4.1 is that neither list's criterion concerns whether the two "
  f"fusions arose from one rearrangement, which is the question asked here. The subset, the pair tables, the margins and "
  f"the V values quoted above are reconstructed from the raw files by the build script of this manuscript.")]

# ---------------- 3. Methods
story += [P("3. Methods", "h1"), P("3.1 Event-level representation of structural variants", "h2"),
P("Each SV record r carries a sample s(r), a gene symbol and an annotation describing the breakpoints. Records of the same "
  "sample with an identical breakpoint annotation (or, where the annotation is missing, the same fusion label) describe one "
  "physical event e with partner set G<sub>e</sub>. The fusion label is not used as a key when an annotation is present, because "
  f"gene-symbol aliases split otherwise identical records: one event here is labelled both SPOP–PHB and SPOP–PHB1, so a "
  f"label-based key yields {n_naive_key} events instead of {n_events}. A naive co-occurrence count treats every gene listed in a "
  "sample as an independent hit; an event-aware count requires the two genes to be supported by distinct events "
  "<i>E</i><sub>s</sub> of the same sample:")]
equation("pairs", 2)
story += [P("Pairs for which n<super>naive</super> > 0 but n<super>event</super> = 0 arise from a single rearrangement. They may "
            "reflect selection of that rearrangement, but provide no evidence that two independent alterations were co-selected. "
            "Counting per sample also prevents one rearrangement, sequenced in two samples of the same patient, from being "
            "mistaken for two independent events.")]
algorithm("Algorithm 1. Event-level SV collapse", [
    "input : SV table with columns (sample, gene, fusion, annotation)",
    "for each record r:  key(r) <- sample(r) | (annotation(r) if present else fusion(r))",
    "for each key k:     G_k <- { gene(r) : key(r) = k }          # partner set of one event",
    "for each sample s:  E_s <- { k : sample(k) = s }",
    "pair (g,h) is event-supported in s  iff  exists k != k' in E_s with g in G_k, h in G_k'",
    "report n_naive, n_event and the list of coupled pairs (n_naive > 0, n_event = 0)"])

story += [P("3.2 Multi-modal loss-of-function calling", "h2"),
P("For NF1 we define three sample-level evidence indicators: T<sub>s</sub>, a truncating mutation (nonsense, frameshift or "
  "canonical splice site); D<sub>s</sub>, a deep deletion (discrete copy number −2); and V<sub>s</sub>, any NF1 SV record. "
  "Missense and in-frame variants, which are mostly of uncertain significance, and shallow losses (−1.5) are excluded. "
  "The primary and strict calls are:")]
equation("lof", 3)
story += [P("Because NF1 is a tumour suppressor, a single heterozygous truncation need not inactivate the protein. For each "
            "truncation v with a<sub>v</sub> alternate reads out of d<sub>v</sub> total reads we compute the variant allele fraction "
            "and its value relative to the highest-VAF variant in the set <i>V</i>(s(v)) of variants in the same sample, a "
            "purity-free descriptor:")]
equation("vaf", 4)
story += [P("Variants with ρ < 0.5 are flagged as possibly subclonal, or as sharing a sample with a maximum-VAF variant that "
            "is copy-number amplified or under loss of heterozygosity. ρ cannot distinguish heterozygous from homozygous clonal "
            "variants: that requires allele-specific copy number, as in purity- and ploidy-corrected cancer-cell-fraction "
            "estimates [27]. Two truncations in one sample, or a deep deletion, are taken as evidence of biallelic loss.")]

story += [P("3.3 Panel-aware masking", "h2"),
P("Let C<sub>jg</sub> = 1 if panel j assays gene g. Tests involving g are restricted to the covered patient set:")]
equation("mask", 5)
story += [P("C was taken from the cBioPortal datahub gene-panel definitions for IMPACT341, IMPACT410 and IMPACT468. An "
            "empirical check (a gene whose discrete copy number is identically zero on one panel but non-zero on others) is "
            f"only a screen: in this cohort it flagged {screen_n} genes for IMPACT341, of which {screen_fp} are in fact on the "
            "panel and simply had no copy-number calls.")]

story += [P("3.4 RAS-pathway comparator sets", "h2"),
P("Let <i>L</i> = {p : L<sub>p</sub> = 1}. We define nested comparator sets: <i>A</i><sub>1</sub>, canonical KRAS/NRAS/HRAS missense "
  "hotspots (codons 12, 13, 61, 117, 146); <i>A</i><sub>2</sub>, <i>A</i><sub>1</sub> plus BRAF (464, 466, 469, 597, 600, 601), MAP2K1 "
  "(56, 57, 67, 203) and PTPN11 (60, 61, 69, 72, 76) hotspots; and <i>A</i><sub>3</sub>, <i>A</i><sub>2</sub> plus amplification (+2) of "
  "KRAS, NRAS, BRAF, RAF1 or MAP2K1. The size of the 'indirect-only' population relative to each comparator is summarised by:")]
equation("ratio", 6)

story += [P("3.5 Exact and stratified association tests", "h2"),
P("For a 2 × 2 table with cell counts n<sub>ij</sub> (index 1 = altered, 2 = unaltered for each gene), margins "
  "n<sub>i·</sub>, n<sub>·j</sub> and total N, Fisher's exact test [11] conditions on the margins, under which the "
  "double-altered cell n<sub>11</sub> is hypergeometric:")]
equation("hyper", 7)
story += [P("Two-sided p-values sum the probabilities of all tables no more likely than the observed one. Odds ratios are "
            "reported as conditional maximum-likelihood estimates with exact conditional 95% intervals. The baseline screen of "
            "Section 2.1 ranked pairs by Cramér's V [12], which for a 2 × 2 table equals the absolute phi coefficient:")]
equation("phi", 8)
story += [P("Stratified associations, for example across HR status, use the Mantel–Haenszel pooled odds ratio [13] over "
            "strata k, tested with the Cochran–Mantel–Haenszel statistic without continuity correction [22]:")]
equation("mh", 9)

story += [P("3.6 Confounder-adjusted logistic regression", "h2"),
P("To separate biological enrichment from design effects we fit logistic models for L<sub>p</sub> with panel fixed effects, a "
  "log burden term with coefficient κ, and further covariates z<sub>p</sub> (HR status, lobular histology, or TP53 status as "
  "appropriate):")]
equation("logit", 10)
story += [P("Because hypermutated tumours accrue NF1 truncations as passengers, burden may partly mediate rather than confound "
            "the metastatic association, so adjustment for it could be conservative. The TP53 model has about 45 events for six "
            "parameters, which is adequate but not generous.")]

story += [P("3.7 Survival with delayed entry", "h2"),
P("Overall survival T<sub>p</sub> is measured from diagnosis, but patients enter the cohort only at sequencing, time "
  "e<sub>p</sub> after diagnosis. Ignoring this left truncation creates immortal-time bias. We fit Cox proportional-hazards "
  "models [14] in which patient p contributes to the risk set only after entry [15, 23, 24]:")]
equation("cox", 11)
equation("pl", 12)
story += [P(f"with δ<sub>p</sub> the death indicator and x<sub>p</sub> = (NF1-LoF, HR+, metastatic sample, TP53). Ties use "
            f"the Breslow approximation. statsmodels includes a subject whose entry time equals an event time in that risk set "
            f"(e<sub>j</sub> ≤ t); {n_tie} patients entered at an observed death time. Negative entry times "
            f"(sequencing before the recorded diagnosis date; n = {n_clip}) were set to 0, and {n_excl} patients whose entry "
            f"was not before the end of follow-up were excluded. Proportional hazards is checked by "
            f"re-estimating the hazard ratio either side of the median event time and comparing the two "
            f"intervals; statsmodels exposes no Schoenfeld-residual test, so this is a weaker check than a "
            f"formal zph test, and the v2 cohorts' survival models carry the same limitation.")]

story += [P("3.8 Power by simulation", "h2"),
P("For the NF1 × PPM1D test we computed power in two ways. The simulation draws cohorts of the observed size with "
  "Bernoulli margins at the observed rates (q<sub>B</sub> = observed PPM1D-gain rate) under a logistic alternative with "
  "true odds ratio θ, applies the two-sided Fisher test at α = 0.05, and averages over K = 2,000 replicates per θ "
  f"(seed {SEED}). The intercept α<sub>0</sub> is set from the marginal NF1-LoF rate, which differs negligibly from the "
  "rate among PPM1D-unaltered patients because PPM1D gain is rare:")]
equation("power", 13)
story += [P("The exact alternative conditions on the observed margins. Under θ, n<sub>11</sub> follows Fisher's noncentral "
            "hypergeometric distribution, and power is its mass on the rejection region <i>C</i> of the two-sided test at θ = 1:")]
equation("powerexact", 14)
story += [P(f"Here <i>C</i> = {{n<sub>11</sub> ≥ {min(reject_region)}}}: with these margins no table can reach significance in "
            f"the exclusivity direction, so the two-sided test is effectively one-sided towards co-occurrence.")]

story += [P("3.9 Orthogonal validation in TCGA BRCA and DepMap 24Q4", "h2"),
P(f"Two datasets outside MSK-IMPACT were used to test the biological hypothesis rather than the corrections. The first is "
  f"the TCGA breast cohort ({OT['study_id']}), obtained through the cBioPortal API: somatic mutations, discrete GISTIC "
  f"copy-number calls, batch-normalised RSEM expression and PAM50 subtype, for {OT['n_total']:,} samples with expression "
  f"data. Samples with a canonical activating KRAS, NRAS or HRAS mutation "
  f"({', '.join(OT['ras_hotspots'])}; n = {OT['n_ras_hotspot_excluded']}) were removed first, so that direct RAS drivers "
  f"could not populate the NF1 group, leaving {OT['n_analysed']:,} RAS-wild-type samples. A tumour was called "
  f"NF1-deficient if it carried an NF1 mutation of a truncating class (frameshift, nonsense, splice site or region, "
  f"nonstop, translation start site) or a GISTIC homozygous deletion (−2) of NF1: {OT['n_nf1_lof_mut']} by mutation and "
  f"{OT['n_nf1_homdel']} by deletion, overlapping in {OT['n_nf1_lof_mut_and_homdel']}, giving "
  f"{OT['n_nf1_deficient']} NF1-deficient against {OT['n_nf1_wt']:,} NF1-wild-type tumours. This is a looser definition "
  f"than L<sub>p</sub> (Eq. 3), which has no SV arm here and admits splice-region and nonstop variants."),
P(f"Two per-sample metrics were compared between those groups. The first, a sanity check that the genomic calls track "
  f"transcript abundance, is NF1 mRNA on the log<sub>2</sub>(RSEM + 1) scale. The second is a RAS/MAPK transcriptional "
  f"output score: the {len(OT['signature_genes'])} genes {', '.join(OT['signature_genes'])}, each log<sub>2</sub>(RSEM + 1) "
  f"transformed and then standardised to a Z-score across the whole cohort before group selection, with the score for a "
  f"sample the mean of its {len(OT['signature_genes'])} Z-scores. Groups were compared by a two-sided Mann–Whitney U test "
  f"[28] at α = 0.05. The two overall comparisons are single, uncorrected tests, the first of them a sanity check rather "
  f"than a hypothesis test. The signature was then tested again within each PAM50 subtype, to show that any shift does not "
  f"follow merely from subtype composition, and across those strata the Benjamini–Hochberg procedure [29] controls the "
  f"false-discovery rate; strata with fewer than three samples in either group "
  f"({', '.join(OT['pam50_untested'])}) are not tested, leaving {len(OT['pam50_tested'])} "
  f"({', '.join(OT['pam50_tested'])})."),
P(f"The second dataset is the {OD['release']} release, from which the CRISPR screens give the dependency metric used "
  f"here, {OD['metric']}: the probability, derived from Chronos gene-effect scores [30], that knocking a gene out impairs "
  f"growth, so that a higher value means a stronger dependency. Of the breast-lineage cell lines with CRISPR data, those "
  f"with a canonical RAS hotspot mutation were again removed (n = {OD['n_ras_hotspot_excluded']} of "
  f"{OD['n_breast_with_crispr']}), leaving {OD['n_analysed']}. A line was called NF1-deficient if it carried a "
  f"truncating or splice NF1 variant or a relative NF1 copy number below {OD['nf1_cn_threshold']}: "
  f"{OD['n_nf1_deficient']} lines ({lines_txt}), of which {len(o_tnbc)} are triple-negative and one "
  f"({[l['CellLineName'] for l in o_lines if l not in o_tnbc][0]}) HER2-positive, against {OD['n_nf1_wt']} "
  f"NF1-wild-type lines. Dependency was compared between the two groups for each of the {len(OD['genes'])} nodes "
  f"{', '.join(OD['genes'])}, again by two-sided Mann–Whitney U test, with Benjamini–Hochberg correction across those "
  f"{len(OD['genes'])} genes. Both layers were analysed in a separate notebook, which caches its downloads and writes the "
  f"result tables that this manuscript reads; no number in Section 4.8 or Table 2 is entered by hand."),
P("3.10 Independent verification", "h2"),
P("After the primary analysis, a separate AI review agent (see Use of AI tools) re-derived every number from raw files, re-ran key tests under "
  "alternative specifications (one sample per patient, panel and burden adjustment, broader comparators, zygosity), checked "
  "external claims against primary sources, and searched for supporting and contradicting precedent. Claims were retained only "
  "when they held from more than one direction. A second review of this manuscript checked each equation against the code "
  "and library documentation. All corrections are incorporated. Every number is recomputed from raw data by the build "
  "script, and key values are asserted against constants recorded from the analysis notebook.")]

story += [P("3.11 Software and reproducibility", "h2"),
P(f"Python {platform.python_version()}, pandas {pd.__version__}, NumPy {np.__version__}, SciPy {scipy.__version__} [16], "
  f"statsmodels {statsmodels.__version__} [17], scikit-learn {sklearn.__version__} [31] (used only to reproduce the "
  f"split of Section 2.1) and matplotlib {matplotlib.__version__}. All stochastic steps use seed {SEED}. "
  "The analysis notebook and the scripts that generate this manuscript are in the public repository listed under Data and code "
  "availability.")]

# ---------------- 4. Results
story += [P("4. Results", "h1"), P("4.1 Structural coupling accounts for nearly half of co-fusion pairs", "h2"),
P(f"The SV table contained {n_records} records describing {n_events} events, of which {n_multi} listed two or more genes. "
  f"Across samples, {len(pairs_in_record)} of {len(pairs_all)} within-sample co-fusion gene pairs occurred inside a single "
  f"record, and {len(pairs_only_single)} ({frac_single:.1%}) had no support from any distinct record (Figure 2A). Of the "
  f"{len(tier1)} headline 'Tier-1' pairs of the baseline screen (Section 2.1), {len(tier1_artifact)} "
  f"({', '.join(tier1_artifact)}) were single events in every supporting sample (Figure 2B), as were two 'Tier-2' "
  f"pairs ({', '.join(tier2_art)}). The three 'Tier-2' pairs that meet the Tier-1 support criterion (Section 2.1) behave "
  f"differently: BRCA2–STK11 and EP300–PTEN each rest on one patient but on distinct records, while ERBB2–KMT2C never "
  f"occurs in any single sample at all, its two fusions lying in two different samples of one patient and pairing only "
  f"after the patient-level collapse of Eq. 1. "
  f"Every one of them rested on a single patient, and {n_other_from_top2} of the {len(tier1_other)} pairs supported by "
  f"distinct records came from just two highly rearranged samples. Distinct records therefore do not imply independent "
  f"events, and a minimum-support filter (for example, at least two patients) would have removed all {len(tier1)}."),
P(f"The NF1–PPM1D signal illustrates the mechanism. In the {len(xsub)}-patient subset of the baseline screen the 2 × 2 table "
  f"was [[n<sub>11</sub>, n<sub>12</sub>], [n<sub>21</sub>, n<sub>22</sub>]] = [[{d_}, {c_}], [{b_}, {a_}]], giving "
  f"φ = {phi:.3f} and Fisher p = {p_orig:.4f}: a 'significant' association resting on n<sub>11</sub> = 1, a single record "
  f"listed under both genes. Segmented copy number for that sample showed no loss across the annotated ~29 Mb interval and a "
  f"focal gain at the NF1 breakpoint in an ERBB2-amplified tumour, consistent with one junction of a complex 17q "
  f"rearrangement rather than a deletion. The distal breakpoint lies ~39 kb upstream of PPM1D, so PPM1D itself is not "
  f"disrupted: the 'PPM1D' label is a nearest-gene annotation.")]
figure(f"{FIG}/fig2_svcoupling.png",
       f"<b>Figure 2.</b> Structural coupling in the SV table. (A) Within-sample co-fusion gene pairs supported only by a single "
       f"record (orange) or by at least one pair of distinct records (blue). (B) The {len(tier1)} headline 'Tier-1' pairs of "
       f"the baseline screen (Section 2.1); pairs in orange are single events in every supporting sample.")

story += [P("4.2 Silent coverage gaps", "h2"),
P(f"PPM1D copy number was non-zero in 0 of {panel_n['IMPACT341']} IMPACT341 samples, against {cov['IMPACT410']:.1%} and "
  f"{cov['IMPACT468']:.1%} on IMPACT410 and IMPACT468. The official panel definitions confirm that PPM1D is absent from "
  f"IMPACT341, so the matrix is zero-filled there. Both NF1–PPM1D and RAD51C–PPM1D index samples were IMPACT341, so their PPM1D copy number was never measured. "
  f"Including uncovered samples dilutes any association towards the null, so all PPM1D tests below use the covered set "
  f"(n = {N_sub:,}).")]

story += [P("4.3 NF1 loss-of-function calls and clonality", "h2"),
P(f"NF1-LoF was called in {len(L)} patients ({len(L)/N_P:.1%}): {len(T)} with truncating mutations, {len(D)} with deep "
  f"deletion and {len(V - T - D)} by SVs alone (strict call: {len(L_strict)}). All {n_trunc} truncations lay in samples "
  f"without an NF1 copy-number call. The median VAF was {vaf_med:.2f}, {frac_sub:.0%} had ρ < 0.5 (Figure 3), and only "
  f"{n_two} patients carried two truncations in a sample. In {n_rho1} cases the NF1 truncation was itself the highest-VAF "
  f"variant. Taking the two criteria of Section 3.2 together, which are disjoint here because no truncation shares a "
  f"sample with a deep deletion, biallelic inactivation is directly supported in {n_biallelic} of {len(L)} patients "
  f"({n_two} by two truncations and {len(D)} by deep deletion). The remaining {len(L) - n_biallelic} rest on a single "
  f"truncation or on an SV call alone, a limitation of panel data without allele-specific copy number."),
P(f"<b>That {n_biallelic}/{len(L)} is an assay limit, not a biological finding.</b> Read naively it suggests most NF1 "
  f"loss is monoallelic. METABRIC shows otherwise. There, SNP6.0 arrays resolve copy number genome-wide instead of "
  f"across a targeted panel, and {Z_HEMI_TRUNC} of {Z_TRUNC} NF1 truncations ({Z_FRAC:.0%}) co-occur with hemizygous "
  f"loss of the other allele (OR {Z_OR:.2f}, Fisher p = {Z_P:.1e}) — measured against a baseline in which "
  f"{Z_BASE:.1%} of the whole cohort is hemizygous at NF1, so the enrichment is relative to that pool and not to zero. "
  f"Most clinical NF1 truncation is therefore accompanied by loss of the second allele; MSK-IMPACT simply cannot see it, "
  f"because a panel reports no copy-number call across most of the NF1 locus. The {n_biallelic}/{len(L)} figure "
  f"measures the sensitivity of the caller and the assay, not the zygosity of the disease."),
P(f"Our own MSK segment-level data point the same way but cannot establish it, and we keep them as corroboration only. "
  f"Truncations fall on negative-logR segments in {FOC_FRAC:.0%} of the {FOC_N:d} samples carrying one "
  f"(the same fraction over the {n_trunc} truncating variants rather than their samples is "
  f"{SENS_FRAC_VAR:.0%}), but the median segment spans "
  f"{FOC_SPAN:.1f} Mb — these are arm-scale segments, not focal deletions — and {FOC_CTRL:.0%} of unaltered control "
  f"samples are also negative at NF1. The excess survives both internal and control baselines, yet a purity-free "
  f"descriptor on broad segments cannot distinguish a second-allele loss from background aneuploidy. Only the "
  f"orthogonal platform settles it. Neither cohort phases the two events, so <i>trans</i> configuration is inferred "
  f"from co-occurrence rather than demonstrated, and subclonality (Figure 3) remains an alternative for the lowest-ρ "
  f"calls.")]
figure(f"{FIG}/fig3_vaf.png",
       "<b>Figure 3.</b> Allele fractions of NF1 truncating variants. (A) Absolute VAF. (B) VAF relative to the highest-VAF "
       "variant in the same sample (ρ, Eq. 4); values below 0.5 (dashed) suggest possible subclonality.")

story += [P("4.4 Indirect vs direct pathway activation", "h2"),
P(f"No NF1-LoF patient carried a canonical RAS hotspot ({len(A1)} patients). The ratio R<sub>k</sub> (Eq. 6) was "
  f"{tier_rows[0][4]:.1f}, {tier_rows[1][4]:.1f} and {tier_rows[2][4]:.1f} for <i>A</i><sub>1</sub>–<i>A</i><sub>3</sub>, with "
  f"{tier_rows[1][3]} and {tier_rows[2][3]} overlapping patients in the wider sets (Figure 4). {erbb2_L} of {len(L)} NF1-LoF "
  f"patients were ERBB2-amplified. The 'eligibility gap' is therefore large against RAS-mutation criteria but not against "
  f"pathway activation in general.")]
figure(f"{FIG}/fig4_tiers.png",
       "<b>Figure 4.</b> NF1-LoF patients compared with three nested RAS-pathway comparator sets. The ratio R<sub>k</sub> "
       "and overlap are shown at right.")

story += [P("4.5 Design effects vs biological associations", "h2"),
P(f"Panel was strongly associated with sample type: {met_panel['IMPACT468']:.0%} of IMPACT468 samples were metastases, against "
  f"{met_panel['IMPACT341']:.0%} (IMPACT341) and {met_panel['IMPACT410']:.0%} (IMPACT410). The crude association between "
  f"metastatic sampling and NF1-LoF (OR {f2(mo['Metastatic, crude'][0])}, p = {mo['Metastatic, crude'][3]:.3f}) attenuated "
  f"to {f2(mo['Metastatic | panel'][0])} with panel adjustment and {f2(mo['Metastatic | panel, burden'][0])} "
  f"(95% CI {f2(mo['Metastatic | panel, burden'][1])}–{f2(mo['Metastatic | panel, burden'][2])}, "
  f"p = {mo['Metastatic | panel, burden'][3]:.2f}) with burden added, and was no longer distinguishable from no association "
  f"(Figure 5). The adjusted interval still contains the crude estimate, so the data are compatible with a modest true "
  f"enrichment. By contrast, TP53 co-occurrence within HR+ "
  f"tumours was stable (crude {f2(mo['TP53 in HR+, crude'][0])}; adjusted "
  f"{f2(mo['TP53 in HR+ | met, panel, burden, lobular'][0])}, 95% CI "
  f"{f2(mo['TP53 in HR+ | met, panel, burden, lobular'][1])}–{f2(mo['TP53 in HR+ | met, panel, burden, lobular'][2])})."),
P(f"Because the cohort was assembled to study endocrine resistance it is {hr_frac_pos:.0%} HR+ "
  f"({hr_n['Positive']:,} against {hr_n['Negative']} HR-negative patients), which concentrates its power in HR+ disease. "
  f"NF1-LoF rates run the other way, and unevenly so across the four receptor subtypes: "
  + "; ".join(f"{s} {int(r.lof)}/{int(r.n)} ({r.rate:.1%})" for s, r in sub_tab.iterrows()) + ". "
  f"The highest rate is in HR−/HER2+ tumours rather than triple-negative ones, so the HR-negative excess is not simply "
  f"a triple-negative signal: {h2_amp} of those {int(sub_tab.loc['HR−/HER2+', 'lof'])} patients are also "
  f"ERBB2-amplified. All {h2_trunc} were called from truncating mutations and none from an SV record, so the complex "
  f"17q rearrangements that produced the NF1–PPM1D artefact (Section 4.1) do not account for them; whether NF1 "
  f"truncation and ERBB2 amplification are genuinely associated is not something {int(sub_tab.loc['HR−/HER2+', 'n'])} "
  f"patients can settle."),
P(f"Among {n_hrm} HR+ patients with a metastatic sample, {n_esr} had an ESR1 missense mutation and {n_nf1m} had NF1-LoF; "
  f"the overlap was 0 against an expectation of {E_esr:.2f} under independence (Eq. 7; Fisher p = {p_esr:.4f}; CMH test "
  f"stratified by TP53, p = {p_esr_tp53:.3f}). This reproduces, with a different NF1 definition, the exclusivity described for "
  f"this same cohort [10], so it is a re-derivation rather than independent replication.")]
figure(f"{FIG}/fig5_forest.png",
       "<b>Figure 5.</b> Logistic-regression odds ratios for NF1-LoF. The metastatic association (blue) attenuates towards the "
       "null after adjustment for panel and mutation burden; the TP53 association within HR+ tumours (orange) is robust.")

story += [P(f"Figure 6 shows both effects together. The subtype ordering is not an artefact of sampling: the metastatic bar exceeds "
  f"the primary-only bar in every subtype, and the HR−/HER2+ peak is the one subtype where that gap is wide "
  f"({sub_met.loc[('HR−/HER2+', 1), 'rate']:.1%} against {sub_met.loc[('HR−/HER2+', 0), 'rate']:.1%}), on "
  f"{int(sub_met.loc[('HR−/HER2+', 1), 'n'])} and {int(sub_met.loc[('HR−/HER2+', 0), 'n'])} patients respectively. "
  f"These are unadjusted rates, so the panel and burden effects quantified above are still present in them.")]
figure(f"{FIG}/fig7_subtype.png",
       f"<b>Figure 6.</b> NF1-LoF by receptor subtype and whether any sequenced sample was a metastasis, unadjusted. Labels "
       f"give altered/total patients. Every subtype is small once split by sampling; the HR−/HER2+ groups especially so "
       f"(n = {int(sub_met.loc[('HR−/HER2+', 0), 'n'])} and {int(sub_met.loc[('HR−/HER2+', 1), 'n'])}), and no difference "
       f"here is adjusted for the design effects of Figure 5.", width=6.2)

story += [P("4.6 NF1 × PPM1D after correction, and test power", "h2"),
P(f"In the covered set, NF1-LoF and PPM1D gain (amplification or truncation) co-occurred in {int(t_ppm[1, 1])} patients "
  f"(conditional OR {or_ppm.statistic:.2f}, exact 95% CI {ci_ppm[0]:.2f}–{ci_ppm[1]:.2f}, Fisher p = {p_ppm:.2f}; CMH by HR "
  f"status OR {st_ppm.oddsratio_pooled:.2f}, p = {st_ppm_p:.2f}). Power was {pw[2]:.0%} by simulation (Eq. 13) and {pw_exact[2]:.0%} exactly "
  f"(Eq. 14) for θ = 2, and {pw[3]:.0%} and {pw_exact[3]:.0%} for θ = 3, reaching 80% only near "
  f"θ ≈ {next((t for t, p in zip(thetas, pw_exact) if p >= 0.8), '>6')} (Figure 7). "
  f"The data therefore provide no evidence for the proposed co-selection but cannot exclude a moderate effect."),
P(f"<b>Three cohorts, reported in full.</b> Two further cohorts bear on this and they disagree, so we give both "
  f"rather than the one that fits. METABRIC is independent of MSK; the expanded MSK cohort is not independent of the "
  f"baseline one and is reported as a larger, overlapping re-measurement rather than as replication. In METABRIC, where SNP6.0 resolves copy number genome-wide, NF1-LoF and PPM1D "
  f"gain co-occur in {PPM_MB['n11']} samples at OR {PPM_MB['OR']:.2f} (Fisher p = {PPM_MB['p']:.3f}, "
  f"BH q = {PPM_MB['q']:.3f}) — nominally positive. In the expanded MSK cohort, with "
  f"{int(PPM_CH['n']):,} samples on a PPM1D-bearing panel, the amplification-only estimate is "
  f"OR {PPM_CH['OR']:.2f} (exact 95% CI {PPM_CH['lo95']:.2f}–{PPM_CH['hi95']:.2f}, p = {PPM_CH['p']:.2f}), with exact "
  f"conditional power of {float(PPM_POWER['2.0']):.0%} at θ = 2 and {float(PPM_POWER['3.0']):.0%} at θ = 3. Rather "
  f"than compare interval bounds informally, we tested the two directly: the ratio of odds ratios is "
  f"{PPM_HET['heterogeneity']['ratio_of_odds_ratios']:.2f} "
  f"(95% CI {PPM_HET['heterogeneity']['ror_lo95']:.2f}–{PPM_HET['heterogeneity']['ror_hi95']:.2f}), Cochran "
  f"Q = {PPM_HET['heterogeneity']['cochran_Q']:.2f} on 1 df, p = {PPM_HET['heterogeneity']['p']:.2f}, "
  f"I² = {PPM_HET['heterogeneity']['I2']:.0%}. The cohorts are therefore <i>not</i> statistically heterogeneous: the "
  f"larger one does not contradict the smaller, it fails to reproduce it at a precision that would have detected the "
  f"effect. One caveat limits even that reading — METABRIC scores PPM1D gain from genome-wide arrays and the MSK "
  f"cohort from targeted-panel discrete calls, so treating them as estimates of a single quantity is an assumption."),
P(f"<b>Is it 17q?</b> PPM1D (17q23) and ERBB2 (17q12) lie on the same arm, so broad 17q gain could manufacture the "
  f"association. Conditioning on ERBB2 amplification does not remove it (Mantel–Haenszel OR "
  f"{PPM_MH.get('OR_pooled', float('nan')):.2f}, p = {PPM_MH.get('p', float('nan')):.3f}), and it is present in "
  f"ERBB2-non-amplified samples (OR {_17['ERBB2-non-amplified']['OR']:.2f}, "
  f"p = {_17['ERBB2-non-amplified']['p']:.3f}). But it concentrates in the 17q23-gain integrative cluster: "
  f"{int(_17['IC1 (17q23 gain)']['n11'])} of the {PPM_MB['n11']} co-occurrences fall in IC1, the 17q23 amplicon "
  f"cluster in which PPM1D itself lies (n = {int(_17['IC1 (17q23 gain)']['n'])}), and outside IC1 and IC5 "
  f"(the ERBB2-amplified cluster) the association is "
  f"OR {_17['outside IC1 and IC5']['OR']:.2f} (p = {_17['outside IC1 and IC5']['p']:.2f}) on "
  f"{int(_17['outside IC1 and IC5']['n11'])} co-occurrences. A cluster-restricted signal on a shared chromosome arm is "
  f"what broad co-amplification looks like."),
P("<b>What this does not do.</b> None of this rehabilitates the original NF1–PPM1D finding. That hit was a single "
  "structural-variant record whose distal breakpoint lies upstream of PPM1D, on a panel where PPM1D copy number was "
  "never measured (Section 4.1); it was an annotation artefact, and a nominal copy-number association in a different "
  "cohort on a different platform is not the same claim. We report the METABRIC result because suppressing an "
  "inconvenient positive would be the same error as having published the original one, not because it revives it.")]
figure(f"{FIG}/fig6_power.png",
       f"<b>Figure 7.</b> Power of the two-sided Fisher test for NF1-LoF × PPM1D gain at the observed cohort size: simulated "
       f"with Bernoulli margins (K = 2,000 replicates per θ; seed {SEED}) and exact at fixed margins. The dotted line marks the "
       f"observed odds ratio.", width=5.2)

story += [P("4.7 Survival", "h2"),
P(f"In {len(sv):,} patients ({int(sv.event.sum())} deaths, of which {n_death_lof} were among the {n_lof_sv} NF1-LoF "
  f"patients), NF1-LoF was not independently associated with overall survival "
  f"(adjusted HR {HR_adj:.2f}, 95% CI {HR_ci[0]:.2f}–{HR_ci[1]:.2f}); with {n_death_lof} events in the exposed group "
  f"the estimate is imprecise, as the interval shows. The unadjusted delayed-entry estimate was "
  f"{HR_u:.2f} ({HR_uci[0]:.2f}–{HR_uci[1]:.2f}), against {HR_u_naive:.2f} without delayed entry; adjusted, the "
  f"corresponding values were {HR_adj:.2f} and {HR_naive:.2f}. These differences are small relative to the confidence "
  f"intervals, so in this cohort the delayed-entry correction did not materially change the NF1 estimate, although it "
  f"remains necessary in principle because entry is substantially delayed for many patients [24]."),
P(f"<b>The v2 cohorts, and what their time axes are.</b> Reporting only the v1 estimate would have been selective: "
  f"two further cohorts carry survival data and both point the same way, somewhat more strongly. In "
  f"METABRIC, NF1-LoF carries a crude overall-survival hazard ratio of "
  f"{MB_SURV[('OS','crude')]['HR']:.2f} (95% CI {MB_SURV[('OS','crude')]['lo']:.2f}–{MB_SURV[('OS','crude')]['hi']:.2f}; "
  f"{int(MB_SURV[('OS','crude')]['events']):,} deaths in {int(MB_SURV[('OS','crude')]['n']):,} patients, "
  f"{int(MB_SURV[('OS','crude')]['n_nf1'])} of them NF1-LoF), attenuating to "
  f"{MB_SURV[('OS','adjusted')]['HR']:.2f} ({MB_SURV[('OS','adjusted')]['lo']:.2f}–"
  f"{MB_SURV[('OS','adjusted')]['hi']:.2f}) when adjusted for ER status, HER2 status, age at diagnosis, grade and "
  f"<i>TP53</i> mutation. Relapse-free survival behaves the same way: crude "
  f"{MB_SURV[('RFS','crude')]['HR']:.2f} ({MB_SURV[('RFS','crude')]['lo']:.2f}–{MB_SURV[('RFS','crude')]['hi']:.2f}), "
  f"adjusted for the same five covariates {MB_SURV[('RFS','adjusted')]['HR']:.2f} "
  f"({MB_SURV[('RFS','adjusted')]['lo']:.2f}–{MB_SURV[('RFS','adjusted')]['hi']:.2f}). In <i>msk_chord_2024</i> the "
  f"crude estimate is {CH_SURV['crude (NF1-LoF only)']['HR']:.2f} "
  f"({CH_SURV['crude (NF1-LoF only)']['lo']:.2f}–{CH_SURV['crude (NF1-LoF only)']['hi']:.2f}) on "
  f"{int(CH_SURV['crude (NF1-LoF only)']['events']):,} deaths in "
  f"{int(CH_SURV['crude (NF1-LoF only)']['n']):,} samples, falling to "
  f"{CH_SURV['adjusted (metastatic sample, TP53)']['HR']:.2f} "
  f"({CH_SURV['adjusted (metastatic sample, TP53)']['lo']:.2f}–"
  f"{CH_SURV['adjusted (metastatic sample, TP53)']['hi']:.2f}) once a metastatic sample and <i>TP53</i> mutation are "
  f"adjusted for — the same crude-to-adjusted collapse seen throughout this cohort, for the same reason. Every "
  f"interval crosses or nearly crosses 1 after adjustment, so the reading across three cohorts is a modest excess "
  f"hazard that none establishes, not a null."),
P(f"<b>The MSK-CHORD time axis does not support a delayed-entry model, and we say so rather than fit one.</b> In this "
  f"study\u2019s timelines day 0 is the <i>sequencing</i> date, and <tt>OS_MONTHS</tt> is measured from that same anchor "
  f"rather than from diagnosis. Sample acquisition therefore sits before day 0 for most samples: of "
  f"{CH_ANCHOR['n_negative_entry'] + CH_ANCHOR['n_zero_entry'] + CH_ANCHOR['n_positive_entry']:,} samples, "
  f"{CH_ANCHOR['n_negative_entry']:,} have a negative entry time, a median of "
  f"{abs(CH_ANCHOR['median_negative_entry_days']):.0f} days before sequencing among those "
  f"{CH_ANCHOR['n_negative_entry']:,} alone; "
  f"{CH_ANCHOR['n_zero_entry']:,} are exact day-0 ties — acquired and sequenced on the same day — and only "
  f"{CH_ANCHOR['n_positive_entry']} are post-anchor specimens. Both halves of the clamp e<sub>j</sub> = max(0, "
  f"e<sub>j</sub>) therefore do a defined thing: the negative entries precede the anchor survival is measured from, so "
  f"no risk time precedes their entry and clamping discards nothing, while the few genuinely post-anchor entries keep "
  f"their entry time and remain left truncated as usual. The fit is a delayed-entry model in form and a no-op in "
  f"effect — adjusted HR {CH_SURV['adjusted (metastatic sample, TP53)']['HR']:.4f} clamped against "
  f"{CH_ANCHOR['HR_adjusted_no_delayed_entry']:.4f} with no delayed entry at all. Re-anchoring to the first recorded "
  f"diagnosis event is no repair either: that event precedes day 0 for "
  f"{CH_ANCHOR['frac_first_diagnosis_before_anchor']:.1%} of patients (median "
  f"{abs(CH_ANCHOR['median_first_diagnosis_day']):.0f} days), so it moves entry earlier, not later, and still "
  f"produces no left truncation. A diagnosis-anchored model would need survival measured from diagnosis, which this "
  f"study does not supply; <i>breast_msk_2018</i> does, which is why Eq. 11 applies there and not here. We previously "
  f"reported a \u2018negative entry excluded\u2019 row (HR 1.56, 1.04–2.34, n = 1,408); it is withdrawn, because "
  f"excluding negative entries does not impose a stricter rule on the same cohort but selects a different one — the "
  f"samples sequenced on their day of acquisition — and its stronger estimate is a property of that selection."),
]

table([["Claim", "Naive analysis", "After correction", "Correction applied"],
       ["NF1–PPM1D co-occurrence", f"φ = {phi:.2f}, p = {p_orig:.3f}", "Single SV record; covered-set OR "
        f"{or_ppm.statistic:.2f} (p = {p_ppm:.2f})", "Event collapse; panel mask"],
       ["NF1-LoF vs RAS activation", f"{tier_rows[0][4]:.1f} : 1", f"{tier_rows[2][4]:.1f} : 1", "Broader comparator sets"],
       ["Metastatic enrichment", f"OR {f2(mo['Metastatic, crude'][0])}", f"OR {f2(mo['Metastatic | panel, burden'][0])} ({f2(mo['Metastatic | panel, burden'][1])}–{f2(mo['Metastatic | panel, burden'][2])})",
        "Panel + burden adjustment"],
       ["TP53 in HR+", f"OR {f2(mo['TP53 in HR+, crude'][0])}", f"OR {f2(mo['TP53 in HR+ | met, panel, burden, lobular'][0])}",
        "Full adjustment (robust)"],
       ["ESR1 exclusivity", f"0 vs {E_esr:.1f} expected", f"TP53-stratified p = {p_esr_tp53:.3f}", "Stratification (robust)"],
       ["NF1 'loss'", f"{len(L)} patients", f"{n_biallelic} with biallelic evidence; {frac_sub:.0%} of truncations ρ < 0.5", "Clonality proxy"]],
      [1.45, 1.35, 2.2, 1.5],
      "<b>Table 1.</b> Effect of each corrective step on the headline v1 claims.")

story += [P("4.8 Orthogonal validation in TCGA BRCA and DepMap", "h2"),
P(f"In the {OT['n_analysed']:,} RAS-wild-type TCGA BRCA tumours, the {OT['n_nf1_deficient']} called NF1-deficient had "
  f"lower NF1 mRNA than the {OT['n_nf1_wt']:,} NF1-wild-type tumours (median difference {sgn(o_nf1.delta_med)} "
  f"log<sub>2</sub> RSEM, p = {pf(o_nf1.p_val)}), confirming that the genomic calls track transcript abundance. The "
  f"{len(OT['signature_genes'])}-gene RAS/MAPK signature was higher in the same group, but only borderline so "
  f"({sgn(o_sig.delta_med)} Z, p = {pf(o_sig.p_val)}; Table 2). Stratifying by PAM50 shows why: the shift is confined to "
  f"Basal-like tumours (n = {int(o_basal.n_lof)} vs {int(o_basal.n_wt)}; {sgn(o_basal.delta_med)} Z, "
  f"p = {pf(o_basal.p_val)}, BH q = {o_basal.q_val_BH:.3f}), the only one of the {len(OT['pam50_tested'])} testable "
  f"strata to reach q &lt; 0.05, while the luminal strata show nothing (p ≥ {o_lum_p:.2f}) and dilute the pooled estimate."),
P(f"In the {OD['release']} CRISPR screens, the {OD['n_nf1_deficient']} NF1-deficient RAS-wild-type breast lines were more "
  f"dependent than the {OD['n_nf1_wt']} NF1-wild-type lines on <i>HRAS</i> ({sgn(o_dep.loc['HRAS', 'delta_med'], '.3f')} "
  f"dependency probability, p = {pf(o_dep.loc['HRAS', 'p_val'])}) and <i>NRAS</i> "
  f"({sgn(o_dep.loc['NRAS', 'delta_med'], '.3f')}, p = {pf(o_dep.loc['NRAS', 'p_val'])}), with <i>MAP2K2</i> and "
  f"<i>RAF1</i> trending the same way, but not on <i>KRAS</i> "
  f"({sgn(o_dep.loc['KRAS', 'delta_med'], '.3f')}, p = {pf(o_dep.loc['KRAS', 'p_val'])}; Table 2). No gene survives "
  f"correction across the {len(OD['genes'])} tested (BH q ≥ {o_dep_q:.2f}), and with {OD['n_nf1_deficient']} lines each "
  f"group median rests on very few observations. Both layers are therefore directional support only; neither is "
  f"independently conclusive, and dependency on a gene is not sensitivity to a drug.")]

table([["Layer and comparison", "NF1-deficient", "NF1-wild-type", "Difference", "p", "BH q"]]
      + [[f"<b>TCGA BRCA</b> (n = {OT['n_analysed']:,}), median metric value", "", "", "", "", ""],
         [f"NF1 mRNA, log<sub>2</sub>(RSEM + 1) [sanity check]", f"{num(o_nf1.med_lof)} (n = {int(o_nf1.n_lof)})",
          f"{num(o_nf1.med_wt)} (n = {int(o_nf1.n_wt):,})", sgn(o_nf1.delta_med), pf(o_nf1.p_val), "—"],
         [f"RAS/MAPK signature Z-score, all subtypes", num(o_sig.med_lof, ".3f"), num(o_sig.med_wt, ".3f"),
          sgn(o_sig.delta_med), pf(o_sig.p_val), "—"]]
      + [[f"RAS/MAPK signature Z-score, {s}", f"{num(r.med_lof, '.3f')} (n = {int(r.n_lof)})",
          f"{num(r.med_wt, '.3f')} (n = {int(r.n_wt)})", sgn(r.delta_med), pf(r.p_val), f"{r.q_val_BH:.3f}"]
         for s, r in o_pam_t.iterrows()]
      + [[f"<b>DepMap {OD['release'].split()[1]}</b> (n = {OD['n_analysed']} lines), median dependency probability",
          "", "", "", "", ""]]
      + [[f"<i>{g}</i>", f"{num(r.med_lof, '.3f')} (n = {int(r.n_lof)})", f"{num(r.med_wt, '.3f')} (n = {int(r.n_wt)})",
          sgn(r.delta_med, ".3f"), pf(r.p_val), f"{r.q_val_BH:.2f}"]
         for g, r in o_dep.loc[OD["genes"]].iterrows()],
      [2.15, 1.1, 1.1, 0.85, 0.75, 0.55],
      f"<b>Table 2.</b> Orthogonal validation outside MSK-IMPACT (Section 3.9). Differences are NF1-deficient minus "
      f"NF1-wild-type medians; p-values are two-sided Mann–Whitney U. Benjamini–Hochberg q-values are computed across the "
      f"{len(OT['pam50_tested'])} testable PAM50 strata and across the {len(OD['genes'])} DepMap genes; the two overall "
      f"TCGA comparisons are single uncorrected tests. The {OD['n_nf1_deficient']} NF1-deficient lines are {lines_txt}.")


# ---------------- 5. Discussion
story += [P("5. Discussion", "h1"),
P("Three general lessons apply to co-occurrence analyses of any panel cohort. First, SV tables must be collapsed to events "
  f"before gene pairs are counted; in this cohort {frac_single:.0%} of co-fusion pairs, and {len(tier1_artifact)} of "
  f"{len(tier1)} headline 'Tier-1' pairs, were partners of one rearrangement. Event collapse is necessary but not sufficient: pairs "
  "resting on one patient should also be filtered. Second, panel content must be checked gene by gene, because zero-filled genes masquerade as "
  "wild-type and bias associations towards the null. Third, panel version, sample type and mutation burden are entangled, so "
  "enrichment of an alteration in metastases should be tested with these terms in the model before it is read as therapy "
  "selection. None of these steps is new, and current cBioPortal formats already store one event per row [26]; the "
  "lesson is that cohorts still distributed in the legacy fusion format need them applied explicitly. Each is cheap, "
  "and together they changed the original conclusions."),
P("The biological hypothesis survives in narrower form. Daraxonrasib might work in breast cancers that have lost NF1: it "
  "targets the same switch NF1 normally controls, and it inhibits that switch whether or not it is mutated. NF1-LoF is the most "
  "common alteration at the RAS node itself in this cohort, is invisible to RAS-mutation eligibility rules, and co-occurs with "
  "TP53 and avoids ESR1 in HR+ disease, the pattern of endocrine-resistant tumours. The external evidence is mixed. "
  "The related compound RMC-7977 was active in NF1-associated tumour models [18], and NF1-null tumours depend on the "
  "upstream RAS nucleotide cycling that a RAS(ON) agent acts on [36]. Against that, NF1 truncations were among "
  "the alterations acquired at progression on daraxonrasib in pancreatic cancer [19], so NF1 loss can be a route of escape "
  "rather than of sensitivity; NF1-selected trametinib had an objective response rate of 4.3% in NCI-MATCH arm S1 [20], so "
  "selecting on NF1 alone has already performed poorly for downstream MAPK inhibition; and although the FDA label is not "
  "restricted by genotype [8], more than 90% of RASolute 302 patients carried RAS G12 mutations, leaving the RAS-wild-type "
  "subgroup too small to show clear benefit [7] and the ESMO guideline update recommending the drug for G12-mutant disease "
  "only [33]. The evidence in RAS-wild-type tumours is weak because it is sparse, not because a large trial was negative. "
  "Because neurofibromin also co-represses oestrogen receptor-α independently of RAS [21, 34], any test in HR+ disease should "
  "combine RAS(ON) inhibition with endocrine therapy."),
P(f"Part of that test has since been run, which narrows what this cohort can still contribute. Lloyd et al. [32] "
  f"knocked NF1 out of the HR+ lines MCF7 and T47D with CRISPR/Cas9 and studied a patient-derived organoid from an "
  f"HR+/HER2− tumour progressing on a CDK4/6 inhibitor, carrying an NF1 S1420* truncating mutation. NF1 loss reduced "
  f"sensitivity to CDK4/6 inhibition and induced both MAPK and PI3K signalling, the latter exacerbated by the CDK4/6 "
  f"inhibitor itself; blockade of RAS or AKT, but not of MEK or ERK, reversed that resistance in both the lines and the "
  f"organoid. So the proposition that RAS(ON) inhibition is worth testing in NF1-deficient HR+ breast cancer is no "
  f"longer untested: it has preclinical support, in combination with CDK4/6 blockade rather than as monotherapy. What "
  f"remains untested is most of what this cohort contains: <i>unphased two-hit loss</i>, a truncating mutation plus "
  f"hemizygous loss of the other allele, which is neither a CRISPR knockout (both alleles gone) nor hemizygous loss "
  f"alone (one copy intact). Lloyd et al. used engineered knockouts and a defined "
  f"truncating mutation, whereas only {n_biallelic} of our {len(L)} NF1-LoF patients have direct evidence of biallelic "
  f"loss and a further {len(V - T - D)} rest on an SV call alone, whose functional consequence is undetermined; their cohort excluded "
  f"triple-negative and HER2+ disease, which is where the orthogonal layers and the subtype rates of Section 4.5 point; "
  f"and no prospective clinical trial has tested the combination in any of these groups."),
P(f"<b>Two preclinical reports, pointing opposite ways.</b> Zheng et al. [37] report the converse of Lloyd et al.: in "
  f"ER+ models, NF1-<i>low</i> tumours were <i>more</i> sensitive to CDK4/6 inhibition, where Lloyd's knockouts were "
  f"resistant. The two are not straightforwardly reconcilable, and we do not attempt to adjudicate them. They differ "
  f"along three axes that are confounded with one another, so no single comparison separates the causes. First, "
  f"<b>dosage and zygosity</b>: engineered knockouts remove both alleles, whereas 'NF1-low' denotes reduced expression "
  f"with the gene intact, and the clinical reality this cohort measures is neither. In METABRIC, where an orthogonal "
  f"SNP6.0 platform resolves copy number, {Z_HEMI_TRUNC} of {Z_TRUNC} truncations ({Z_FRAC:.0%}) sit on a hemizygous "
  f"segment, so most clinical NF1 loss is one-allele-plus-a-mutation, not a knockout. Second, <b>disease stage and "
  f"treatment timing</b>: Lloyd's organoid came from a tumour already progressing on a CDK4/6 inhibitor, while "
  f"sensitivity experiments start drug-naive, and resistance acquired under drug pressure need not be the same state as "
  f"baseline NF1 deficiency. Third, <b>assay definition</b>: expression-defined 'NF1-low' and mutation-defined NF1-LoF "
  f"select overlapping but distinct tumours, and our own data show the strata behave differently. Any of the three could "
  f"explain the discrepancy, and this cohort cannot isolate them."),
P(f"Our treatment-annotated data speak to the second axis. In the expanded MSK cohort, where therapy dates can be "
  f"ordered against sample collection, NF1-LoF was present in "
  f"{int(CDK_ALL['nf1_exposed'])}/{int(CDK_ALL['n_exposed'])} ({CDK_ALL['rate_exposed']:.2%}) samples taken after "
  f"CDK4/6-inhibitor exposure against {int(CDK_ALL['nf1_naive'])}/{int(CDK_ALL['n_naive'])} "
  f"({CDK_ALL['rate_naive']:.2%}) taken while still inhibitor-naive (OR {CDK_ALL['OR_exact']:.2f}, "
  f"95% CI {CDK_ALL['lo95']:.2f}–{CDK_ALL['hi95']:.2f}, p = {CDK_ALL['p']:.2f}). Restricted to HR+/HER2− disease, the "
  f"population in which these drugs are used, the contrast is "
  f"{int(CDK_HR['nf1_exposed'])}/{int(CDK_HR['n_exposed'])} ({CDK_HR['rate_exposed']:.2%}) against "
  f"{int(CDK_HR['nf1_naive'])}/{int(CDK_HR['n_naive'])} ({CDK_HR['rate_naive']:.2%}), OR {CDK_HR['OR_exact']:.2f} "
  f"(95% CI {CDK_HR['lo95']:.2f}–{CDK_HR['hi95']:.2f}, p = {CDK_HR['p']:.3f}); within HR+/HER2− metastatic samples "
  f"adjusted for panel, per-gene burden and prior endocrine therapy it is OR {CDK_ADJ.get('OR_exact', float('nan')):.2f} "
  f"(95% CI {CDK_ADJ.get('lo95', float('nan')):.2f}–{CDK_ADJ.get('hi95', float('nan')):.2f}, "
  f"p = {CDK_ADJ.get('p', float('nan')):.3f}). The direction is consistent with Lloyd et al., and the cohort is "
  f"treatment-annotated rather than inferred, which is the gap Section 4.9 of the v1 analysis identified."),
P(f"<b>What that test can and cannot conclude.</b> These are nominal p-values across three nested strata and are not "
  f"corrected for having examined more than one; the HR+/HER2− restriction was pre-specified as the clinically relevant "
  f"population, but the stratum-specific result should be read as the weakest of the three claims, not the headline. "
  f"More importantly, the overall interval excludes a large jump of the kind seen for a true acquired-resistance marker "
  f"— ESR1 mutation, tested by the identical construction on the same samples, gives OR {ESR1_CTL['OR']:.2f} "
  f"(95% CI {ESR1_CTL['lo95']:.2f}–{ESR1_CTL['hi95']:.2f}) — while remaining compatible with a modest enrichment of "
  f"roughly 1.5–2.5×. Exact conditional power for the overall test is "
  + ", ".join(f"{int(float(k)*100)/100:g}× {float(CDK_ALL[f'power_theta_{k}']):.0%}"
              for k in ("1.5", "2.0", "2.5", "3.0")) +
  f". The ESR1 result establishes that the temporal-ordering pipeline recovers genuine acquired resistance when it is "
  f"present; it does <i>not</i> establish power to detect a modest NF1 effect, and we do not read the NF1 result as a "
  f"demonstrated null. The data lean weakly positive and exclude only the large effect."),
P(f"<b>Confounding, collinearity and multiplicity.</b> Three checks qualify the stratified result. First, the "
  f"adjustment that moves the estimate is prior endocrine therapy, not panel or burden: adding it alone takes the "
  f"HR+/HER2− metastatic estimate from {CDK_STEPS['unadjusted']['OR']:.2f} to "
  f"{CDK_STEPS['+ prior ET']['OR']:.2f}, whereas panel and burden together leave it at "
  f"{CDK_STEPS['+ panel + burden']['OR']:.2f}. That movement is not, however, evidence of a confounding structure, "
  f"and the four cells behind it say why: among inhibitor-naive samples the NF1-LoF rate barely differs by prior "
  f"endocrine therapy ({CDK_CELLS['cdk0_et0']['nf1_lof']}/{CDK_CELLS['cdk0_et0']['n']} = "
  f"{CDK_CELLS['cdk0_et0']['rate']:.1%} without, {CDK_CELLS['cdk0_et1']['nf1_lof']}/{CDK_CELLS['cdk0_et1']['n']} = "
  f"{CDK_CELLS['cdk0_et1']['rate']:.1%} with), while among exposed samples the whole contrast rests on "
  f"{CDK_CELLS['cdk1_et0']['nf1_lof']} events in the {CDK_CELLS['cdk1_et0']['n']} samples exposed to a CDK4/6 "
  f"inhibitor without prior endocrine therapy ({CDK_CELLS['cdk1_et0']['rate']:.0%}) against "
  f"{CDK_CELLS['cdk1_et1']['nf1_lof']}/{CDK_CELLS['cdk1_et1']['n']} ({CDK_CELLS['cdk1_et1']['rate']:.1%}) in those "
  f"with it. Prior endocrine therapy has no association with NF1-LoF in its own right "
  f"(OR {CDK_ET_ASSOC['crude_OR']:.2f}, p = {CDK_ET_ASSOC['crude_p']:.2f}; "
  f"OR {CDK_ET_ASSOC['adjusted_for_exposure_OR']:.2f}, p = {CDK_ET_ASSOC['adjusted_p']:.2f} with the exposure term), "
  f"so the adjusted estimate is moved by a cell of {CDK_ET_ASSOC['smallest_cell_n']} samples rather than by a "
  f"confounder acting across the stratum, and should be read with that in mind. The two exposures are at least "
  f"separable here (variance inflation {CDK_VIF['vif']['exposed_i']:.2f} for prior CDK4/6i and "
  f"{CDK_VIF['vif']['prior_et']:.2f} for prior endocrine therapy, φ = {CDK_VIF['phi_cdk_vs_et']:+.2f}). Second, with "
  f"only {CDK_FIRTH['n_exposed_events']} NF1 events among exposed samples, small-sample bias is a live concern; a "
  f"Firth penalized-likelihood fit gives OR {CDK_FIRTH['OR']:.2f} "
  f"(95% CI {CDK_FIRTH['lo95']:.2f}–{CDK_FIRTH['hi95']:.2f}), essentially unchanged from maximum likelihood, so "
  f"separation is not what produces this estimate — though Firth corrects separation bias and not the leverage of a "
  f"sparse cell, so it does not answer the point above. Third, and most importantly, the result does not clearly "
  f"survive multiplicity. Correcting one row per stratum ({CDK_N_ROWS_BH} rows: all breast, HR+/HER2−, and the "
  f"adjusted HR+/HER2− metastatic model) gives q = {CDK_Q_HR:.3f} for HR+/HER2− and "
  f"q = {CDK_Q_ADJ:.3f} for the adjusted metastatic estimate quoted above; correcting all "
  f"{CDK_N_ROWS_ALL} reported rows gives q = {CDK_BH_SENS.get('q_all_rows', float('nan')):.3f} and "
  f"q = {CDK_Q_ADJ_ALL:.3f} respectively. The stratum-specific q attaches to the HR+/HER2− row, whose exposed "
  f"samples are {CDK_MET_EXP:.0%} metastatic against {CDK_MET_NAI:.0%} of the naive ones — the imbalance the "
  f"adjusted model exists to address — and no correction leaves the adjusted estimate below 0.05. We therefore treat "
  f"the stratified finding as a signal worth testing, not as an established association."),
P(f"One further check bears on whether the comparator is clean. The {CDK_NTR['n']} samples with no treatment record "
  f"at all were held out rather than counted as inhibitor-naive. Their NF1-LoF rate is {CDK_NTR['rate']:.2%} "
  f"({CDK_NTR['nf1_lof']} of {CDK_NTR['n']}), nearer the post-exposure rate ({CDK_NTR['exposed_rate']:.2%}) than the "
  f"naive one ({CDK_NTR['naive_rate']:.2%}) as a point estimate, but its exact 95% interval "
  f"({CDK_NTR['ci95_exact'][0]:.2%}–{CDK_NTR['ci95_exact'][1]:.2%}) contains both, so {CDK_NTR['n']} samples cannot "
  f"establish that the missingness is informative. They are held out because their timing is unknown, which is the "
  f"conservative choice whichever rate they truly resemble."),
P(f"<b>A null we previously over-explained.</b> In the baseline analysis we suggested that the flat MAPK signature in "
  f"luminal tumours might reflect NF1 loss acting through PI3K/AKT, the arm our signature does not read. We withdraw "
  f"that explanation, and we report the whole of what the single pre-specified Hallmark PI3K/AKT/mTOR signature gave, "
  f"not only the stratum that supports withdrawing it. In the stratum where the explanation was invoked, TCGA LumA, "
  f"the signature is flat: Δ = {TC_LUMA_PI3K.delta_med:+.3f} Z (p = {TC_LUMA_PI3K.p_val:.2f}, "
  f"BH q = {TC_LUMA_PI3K.q_val_BH:.2f}, n = {int(TC_LUMA_PI3K.n_lof)} against {int(TC_LUMA_PI3K.n_wt)}), as it is in "
  f"METABRIC LumA (Δ = {MB_LUMA_PI3K.delta_med:+.3f}, p = {MB_LUMA_PI3K.p_val:.2f}, "
  f"BH q = {MB_LUMA_PI3K.q_val_BH:.2f}, n = {int(MB_LUMA_PI3K.n_lof)} against {int(MB_LUMA_PI3K.n_wt)}). Four other "
  f"comparisons were nominally positive and are reported here for completeness: TCGA overall "
  f"Δ = {TC_ALL_PI3K.delta_med:+.3f} (p = {TC_ALL_PI3K.p_val:.3f}, uncorrected), METABRIC overall "
  f"Δ = {MB_ALL_PI3K.delta_med:+.3f} (p = {MB_ALL_PI3K.p_val:.3f}, uncorrected), METABRIC ER+ "
  f"Δ = {MB_ERPOS_PI3K.delta_med:+.3f} (p = {MB_ERPOS_PI3K.p_val:.3f}, BH q = {MB_ERPOS_PI3K.q_val_BH:.2f}, "
  f"n = {int(MB_ERPOS_PI3K.n_lof)} against {int(MB_ERPOS_PI3K.n_wt)}) and METABRIC HER2− "
  f"Δ = {MB_HER2NEG_PI3K.delta_med:+.3f} (p = {MB_HER2NEG_PI3K.p_val:.4f}, "
  f"BH q = {MB_HER2NEG_PI3K.q_val_BH:.2f}, n = {int(MB_HER2NEG_PI3K.n_lof)} against "
  f"{int(MB_HER2NEG_PI3K.n_wt)}). The reading we take is therefore narrower than a flat null and narrower than a "
  f"finding: the PI3K/AKT signature is nominal in the overall, ER+ and HER2− subsets, absent in LumA where the "
  f"explanation placed it, and null after Benjamini–Hochberg correction in every stratified family "
  f"(q ≥ {PI3K_QMIN:.2f}). The two overall comparisons are uncorrected single tests and the ER+ and HER2− subsets "
  f"largely contain the same tumours, so these are not four independent signals. None of them rescues the original "
  f"explanation, which was a hypothesis chosen to fit a null in a stratum where the arm it invoked is flat; but "
  f"suppressing them would be the error this manuscript exists to document. The MAPK signature itself is flat in "
  f"LumA in both cohorts — TCGA "
  f"Δ = {TC_LUMA10.delta_med:+.3f} (p = {TC_LUMA10.p_val:.2f}, n = {int(TC_LUMA10.n_lof)}) and METABRIC "
  f"Δ = {MB_LUMA10.delta_med:+.3f} (p = {MB_LUMA10.p_val:.2f}, n = {int(MB_LUMA10.n_lof)} against "
  f"{int(MB_LUMA10.n_wt)}) — and dropping CCND1, whose expression responds to CDK4/6 biology directly, does not "
  f"change it (METABRIC nine-gene Δ = {MB_LUMA9.delta_med:+.3f}, p = {MB_LUMA9.p_val:.2f}). The cohort-wide MAPK "
  f"signal in TCGA does strengthen when CCND1 is dropped (p = {TC_ALL10.p_val:.3f} to "
  f"p = {TC_ALL9.p_val:.3f}), so the ten-gene score is if anything conservative. The honest reading of the luminal "
  f"null is the dull one: {int(TC_LUMA10.n_lof)} and {int(MB_LUMA10.n_lof)} NF1 events in the LumA strata are too few "
  f"to exclude a modest shift, and no pathway-switching story is needed to account for a result that thin."),
P(f"<b>Feasibility.</b> Whatever the biology, a trial has to enrol. The subgroup this cohort most supports — HR+/HER2−, "
  f"NF1-LoF, with a metastatic sample — is {n_elig} patients, {f_elig:.1%} of {N_P:,}. That is the scale of the problem "
  f"rather than an estimate of accrual, since these are sequenced patients at one centre over years, but the direction is "
  f"corroborated: ComboMATCH EAY191-N2, which randomised NF1-altered HR+ metastatic breast cancer to fulvestrant with or "
  f"without binimetinib, was terminated for slow accrual [35]. An NF1-selected breast trial has therefore already failed to "
  f"fill once. This argues for the preclinical step before the clinical one — testing RAS(ON) inhibition with endocrine "
  f"therapy and CDK4/6 blockade in NF1-deficient models, comparing biallelic with heterozygous loss, since METABRIC "
  f"indicates most clinical NF1 truncation carries hemizygous loss of the second allele ({Z_FRAC:.0%} of {Z_TRUNC}) rather than "
  f"the complete loss that engineered knockouts model — and, if a trial follows, for a "
  f"basket design across receptor subtypes or one nested in an existing platform rather than a standalone NF1-selected study."),
P("<b>Orthogonal support.</b> The two datasets outside MSK-IMPACT (Section 4.8, Table 2) qualify that hypothesis in two "
  "ways. The pattern of dependency across paralogs is the more encouraging of them: raised reliance on HRAS and NRAS "
  "while KRAS is untouched is what loss of a GAP acting on all three should produce, and it argues for a multi-selective "
  "RAS(ON) inhibitor over a KRAS-selective agent, which would leave the other two paralogs carrying flux. The subtype is "
  f"the harder finding, and we now state it layer by layer rather than as a single verdict. The transcriptomic shift in "
  f"TCGA is confined to Basal-like tumours (Table 2); the DepMap dependency pattern is not subtype-resolved at all, its "
  f"paralog contrasts carry FDR q-values no smaller than 0.12 on low absolute medians, and its one HER2+ line (HCC202) "
  f"cuts across any Basal-like reading; METABRIC's IC10, the cluster closest to a Basal-like grouping, shows nothing "
  f"(Δ = " + f"{MB_IC10.delta_med:+.3f}" + f", p = {MB_IC10.p_val:.2f}, n = {int(MB_IC10.n_lof)} NF1 events); and the "
  f"metastatic MBC Project cohort retains only {MP_RNA_LOF} NF1-LoF samples with RNA, below the pre-specified "
  f"n \u2265 {MP_MIN_FORMAL} threshold for formal testing, which is "
  f"underpowered directional corroboration and no more. So one layer points to Basal-like disease and the others are "
  f"silent or unresolved; the earlier claim that both layers agreed on Basal-like and triple-negative disease "
  f"overstated a single result. The MSK-IMPACT associations "
  f"above, TP53 co-occurrence and ESR1 exclusivity, were drawn within HR+ tumours. That disagreement is weaker than it "
  f"looks, and largely an artefact of where we looked: the cohort was assembled to study endocrine resistance and is "
  f"{hr_frac_pos:.0%} HR+ ({hr_n['Positive']:,} against {hr_n['Negative']} HR-negative patients), so it supports "
  f"subgroup analysis in HR+ disease and little elsewhere, and the HR+ emphasis reflects that composition rather than a "
  f"competing claim about where NF1 loss concentrates. The rates run the other way, though not in a manner that simply "
  f"endorses the orthogonal layers either (Section 4.5): the highest NF1-LoF rate is in HR−/HER2+ tumours "
  f"({sub_tab.loc['HR−/HER2+', 'rate']:.1%}), not in triple-negative ones "
  f"({sub_tab.loc['Triple-negative', 'rate']:.1%}), and the triple-negative rate exceeds the HR+/HER2− rate "
  f"({sub_tab.loc['HR+/HER2−', 'rate']:.1%}) by little. Pooling the two HR-negative subtypes would overstate the "
  f"agreement. What the orthogonal layers add is the step the panel data cannot reach, "
  f"that in Basal-like tumours the loss visibly raises pathway output. Whether HR+ tumours hold that output down through "
  f"other routes or simply hold too few NF1 events in the luminal strata to show a shift remains open; the PI3K/AKT "
  f"explanation we once offered for this is withdrawn, having been measured and found absent in LumA and null after "
  f"correction. Neither layer is "
  f"large enough to settle the question alone.", "body"),
P("<b>Limitations.</b> Panel sequencing cannot detect non-genetic NF1 inactivation, and in the panel cohorts zygosity "
  "is inferred from a purity-free descriptor; METABRIC's array platform resolves it directly (Section 4.3), which is why "
  "the zygosity conclusion rests on that cohort rather than this one. SV event keys rely on identical breakpoint annotations; one alias-labelled event (SPOP–PHB/PHB1) "
  "was found and handled, but differently annotated records of one event would escape collapse. The burden covariate is a count on panels of different size, partly absorbed by the panel fixed "
  "effects. In the v1 cohort no treatment history is available, so endocrine resistance is inferred there; the expanded "
  "MSK cohort supplies dated therapy records and is used for the post-CDK4/6-inhibitor comparison with the preclinical "
  "evidence [32], but its timelines capture MSK-delivered care only, so therapy given elsewhere is invisible and the "
  "samples with no treatment record are held out rather than counted as inhibitor-naive. Exposure is defined relative to "
  "sample collection; outcomes on therapy started after sequencing are not modelled, because doing so from these fields "
  "would be immortal-time biased. Receptor subtype is taken from the "
  "patient-level clinical review, and the HER2+ subgroups are small. The comparison literature derives from "
  "the same cohort. No drug-response data were analysed.")]

story += [P("Data and code availability", "h1"),
P(f"All input data are public. The baseline cohort is cBioPortal <i>breast_msk_2018</i>. The v2 analysis adds three "
  f"further public cohorts: METABRIC (<i>brca_metabric</i>), the expanded MSK cohort MSK-CHORD "
  f"(<i>msk_chord_2024</i>, released under CC BY-NC-ND 4.0 per the study's own meta_study.txt, with commercial use "
  f"directed to the issuing institution), and The Metastatic Breast Cancer Project "
  f"(<i>brca_mbcproject_2022</i>, provisional and for research use only). For the three v2 cohorts, raw downloads are "
  f"kept in a local git-ignored cache; only aggregate tables are published, and no patient-level row or identifier "
  f"from them is committed to the repository, deposited, or printed in these documents. The v1 cohort is the "
  f"exception and deliberately so: the public <i>breast_msk_2018</i> portal bundle, which carries one row per sample "
  f"with its cBioPortal sample identifier, is retained unchanged so that every v1 number can be "
  f"recomputed from the same files the original analysis read. Three archived 2022 course notebooks — "
  f"<i>Final Project BC.ipynb</i>, <i>Final Project Continued Work.ipynb</i> and an earlier naive screening workflow "
  f"on the same cohort — are the other exception: their stored outputs print identifiers from that same public bundle "
  f"and are kept byte-for-byte as the record of what the coursework did, so the repository's identifier scan exempts "
  f"those three by name and covers every other notebook. Both exceptions concern the same public, de-identified "
  f"cohort; neither involves a v2 cohort. "
  f"<i>msk_chord_2024</i> overlaps <i>breast_msk_2018</i> "
  f"substantially ({CH_OVERLAP['shared_patients']:,} of {CH_OVERLAP['v1_patients']:,} v1 patients, "
  f"{CH_OVERLAP['fraction_of_v1_present']:.1%}); the two are reported separately and are never pooled, and the overlap "
  f"itself was computed locally from identifier sets without writing any identifier to a tracked file. The analysis notebook (<i>NF1 Indirect RAS Activation and "
  "Daraxonrasib.ipynb</i>), its independent reviews, the official panel gene lists (<i>misc_data/</i>), and the script "
  "that regenerates every number, figure and equation in this "
  "manuscript (<i>preprint/build_compbio.py</i>) are at https://github.com/mentatpsi/RandomizedCancerGenomics. "
  "That script also emits a two-page plain-language summary for clinical readers "
  "(<i>NF1_RAS_Clinical_Summary.pdf</i>) from the same computed values, so the two documents cannot diverge. "
  + orthogonal.availability_text(), "left"),
P("Use of AI tools", "h1"),
P("Analysis code, figures and manuscript text were drafted with Claude (Anthropic), an AI assistant, under the author's "
  "direction. A separate AI review agent independently re-derived the results, tested robustness and checked sources. The author "
  "verified key results and takes full responsibility for the content."),
P("Competing interests and funding", "h1"),
P("None declared. This manuscript presents methods and a research hypothesis; it is not medical advice."),
P("Acknowledgements", "h1"),
P("This work began as a data-science project in the Boston University CS 677 course, whose exploratory screen (Section 2.1) "
  "raised the hypothesis reanalysed here. The author thanks the patients and investigators who contributed to the "
  "MSK-IMPACT cohort, and cBioPortal, the TCGA Research Network and the Broad Institute DepMap project for making the data "
  "public.")]

refs = [
 "Cheng DT, et al. Memorial Sloan Kettering-Integrated Mutation Profiling of Actionable Cancer Targets (MSK-IMPACT). <i>J Mol Diagn</i>. 2015;17:251–264.",
 "Cerami E, et al. The cBio cancer genomics portal. <i>Cancer Discov</i>. 2012;2:401–404.",
 "Gao J, et al. Integrative analysis of complex cancer genomics and clinical profiles using the cBioPortal. <i>Sci Signal</i>. 2013;6:pl1.",
 "Canisius S, Martens JWM, Wessels LFA. A novel independence test for somatic alterations in cancer shows that biology drives mutual exclusivity but chance explains most co-occurrence. <i>Genome Biol</i>. 2016;17:261.",
 "Holderfield M, et al. Concurrent inhibition of oncogenic and wild-type RAS-GTP for cancer therapy. <i>Nature</i>. 2024;629:919–926.",
 "Jiang J, et al. Translational and therapeutic evaluation of RAS-GTP inhibition by RMC-6236 in RAS-driven cancers. <i>Cancer Discov</i>. 2024;14:994–1017. Correction in: <i>Cancer Discov</i>. 2025. doi:10.1158/2159-8290.CD-25-1519.",
 "O'Reilly EM, Wainberg ZA, Hendifar AE, et al.; RASolute 302 Trial Investigators. Daraxonrasib or chemotherapy in previously treated metastatic pancreatic cancer. <i>N Engl J Med</i>. 2026;395(4):325–337. doi:10.1056/NEJMoa2605555.",
 "US Food and Drug Administration. FDA approves daraxonrasib for metastatic pancreatic adenocarcinoma. 26 August 2026.",
 "Ratner N, Miller SJ. A RASopathy gene commonly mutated in cancer: the neurofibromatosis type 1 tumour suppressor. <i>Nat Rev Cancer</i>. 2015;15:290–301.",
 "Razavi P, et al. The genomic landscape of endocrine-resistant advanced breast cancers. <i>Cancer Cell</i>. 2018;34:427–438.",
 "Fisher RA. <i>Statistical Methods for Research Workers</i>. 5th ed. Edinburgh: Oliver and Boyd; 1934.",
 "Cramér H. <i>Mathematical Methods of Statistics</i>. Princeton University Press; 1946.",
 "Mantel N, Haenszel W. Statistical aspects of the analysis of data from retrospective studies of disease. <i>J Natl Cancer Inst</i>. 1959;22:719–748.",
 "Cox DR. Regression models and life-tables. <i>J R Stat Soc B</i>. 1972;34:187–220.",
 "Andersen PK, Gill RD. Cox's regression model for counting processes: a large sample study. <i>Ann Stat</i>. 1982;10:1100–1120.",
 "Virtanen P, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. <i>Nat Methods</i>. 2020;17:261–272.",
 "Seabold S, Perktold J. statsmodels: econometric and statistical modeling with Python. <i>Proc 9th Python in Science Conf</i>. 2010:92–96. doi:10.25080/Majora-92bf1922-011.",
 "Bai RY, Xu M, Lu Y, Liu J, Staedtke V. Pan-RAS inhibitor RMC-7977 is efficacious in treating NF1-related tumors. <i>Neuro-Oncol Adv</i>. 2025;7:vdaf065. doi:10.1093/noajnl/vdaf065.",
 "Aronchik I, et al. Acquired resistance to the RAS(ON) multi-selective inhibitor daraxonrasib guides rational combination therapy strategies in pancreatic cancer. <i>Nat Med</i>. 2026.",
 "Wisinski KB, et al. Trametinib in NF1- and GNA11/GNAQ-mutated tumors: NCI-MATCH (EAY131) subprotocols S1 and S2. <i>JCO Precis Oncol</i>. 2023;7:e2200421. doi:10.1200/PO.22.00421.",
 "Zheng ZY, et al. Neurofibromin is an estrogen receptor-α transcriptional co-repressor in breast cancer. <i>Cancer Cell</i>. 2020;37:387–402.",
 "Cochran WG. Some methods for strengthening the common χ<super>2</super> tests. <i>Biometrics</i>. 1954;10:417–451.",
 "Andersen PK, Borgan Ø, Gill RD, Keiding N. <i>Statistical Models Based on Counting Processes</i>. New York: Springer; 1993.",
 "Brown S, Lavery JA, Shen R, et al. Implications of selection bias due to delayed study entry in clinical genomic studies. <i>JAMA Oncol</i>. 2022;8:287–291.",
 "van de Haar J, Canisius S, Yu MK, Voest EE, Wessels LFA, Ideker T. Identifying epistasis in cancer genomes: a delicate affair. <i>Cell</i>. 2019;177:1375–1383.",
 "cBioPortal documentation. File formats: structural variant data (one event per row) and the deprecated fusion format. https://docs.cbioportal.org/file-formats/",
 "Shen R, Seshan VE. FACETS: allele-specific copy number and clonal heterogeneity analysis tool for high-throughput DNA sequencing. <i>Nucleic Acids Res</i>. 2016;44:e131.",
 "Mann HB, Whitney DR. On a test of whether one of two random variables is stochastically larger than the other. <i>Ann Math Stat</i>. 1947;18:50–60.",
 "Benjamini Y, Hochberg Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. <i>J R Stat Soc B</i>. 1995;57:289–300.",
 "Dempster JM, Boyle I, Vazquez F, et al. Chronos: a cell population dynamics model of CRISPR experiments that improves inference of gene fitness effects. <i>Genome Biol</i>. 2021;22:343.",
 "Pedregosa F, et al. Scikit-learn: machine learning in Python. <i>J Mach Learn Res</i>. 2011;12:2825–2830.",
 "Lloyd MR, Chica-Parrado R, Weipert CM, et al. A bedside-to-bench translational analysis of NF1 alterations and CDK4/6 inhibitor resistance in hormone receptor-positive metastatic breast cancer. <i>eBioMedicine</i>. 2025;118:105828. doi:10.1016/j.ebiom.2025.105828.",
 "Conroy T, Ducreux M; ESMO Guidelines Committee. ESMO Clinical Practice Guideline Express Update on daraxonrasib in the treatment of metastatic pancreatic cancer. <i>Ann Oncol</i>. 2026;37(11):1463–1466. doi:10.1016/j.annonc.2026.08.003.",
 "Pearson A, et al. Inactivating NF1 mutations are enriched in advanced breast cancer and contribute to endocrine therapy resistance. <i>Clin Cancer Res</i>. 2020;26:608–622.",
 "ComboMATCH EAY191-N2: fulvestrant with or without binimetinib in NF1-altered HR+ metastatic breast cancer. ClinicalTrials.gov NCT05554354 (terminated for slow accrual, 2025).",
 "Nichols RJ, et al. RAS nucleotide cycling underlies the SHP2 phosphatase dependence of mutant BRAF-, NF1- and RAS-driven cancers. <i>Nat Cell Biol</i>. 2018;20:1064–1073.",
 "Zheng ZY, Chen A, Jaehnig EJ, et al. NF1-depleted ER+ breast cancers are differentially sensitive to CDK4/6 inhibitors. <i>Sci Transl Med</i>. 2025;17(813):eadq5492. doi:10.1126/scitranslmed.adq5492.",
]
story.append(P("References", "h1"))
for i, r in enumerate(refs, 1):
    story.append(P(f"{i}. {r}", "ref"))

def footer(c, doc):
    c.saveState(); c.setFont("TNR-I", 8); c.setFillColor(colors.HexColor("#52514e"))
    c.drawString(inch, 0.55 * inch, "Preprint, not peer reviewed. Not medical advice.")
    c.drawRightString(letter[0] - inch, 0.55 * inch, str(doc.page)); c.restoreState()
doc = BaseDocTemplate(OUT, pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.9 * inch, bottomMargin=0.9 * inch,
                      title="Event-level deduplication and panel-aware analysis of indirect RAS-pathway activation",
                      author="Shay Maor")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")],
                                   onPage=footer)])
doc.build(story)
print("wrote", OUT)
print("power:", dict(zip(thetas, pw)))


# =============================================================================================
# 4. Clinician-facing summary (same computed variables as the manuscript above, so the two
#    documents cannot disagree: every number here is the object the assertions already guard)
# =============================================================================================
OUT2 = os.path.join(HERE, "NF1_RAS_Clinical_Summary.pdf")
CS = {k: v for k, v in S.items()}
# Two pages is a design constraint for this document, not an accident: it is the version a
# clinical reader is handed. The v2 review added the BH sensitivity and the corrected
# subtype-ordering comparison, which cost about five lines, so the leading and paragraph
# spacing are tightened slightly rather than dropping either. The build asserts the page
# count below, so a future addition fails loudly instead of silently spilling.
CS["sumbody"] = ParagraphStyle("sb", parent=base, fontSize=11, leading=14.2, alignment=TA_LEFT, spaceAfter=7)
CS["lead"] = ParagraphStyle("ld", parent=CS["sumbody"], fontSize=11.5, leading=15.2, spaceAfter=9)
CS["warn"] = ParagraphStyle("wn", parent=base, fontName="TNR-BI", fontSize=10, leading=13, alignment=TA_LEFT,
                            leftIndent=10, rightIndent=10, spaceBefore=4, spaceAfter=10)
Q = lambda t, s="sumbody": Paragraph(t, CS[s])

pct = lambda x: f"{x:.1%}"
s2 = []
s2 += [Paragraph("NF1 loss in breast cancer and RAS(ON) inhibition", CS["title"]),
       Paragraph("Shay Maor, Independent Researcher", CS["auth"]),
       Paragraph("A plain-language summary of a computational preprint, for clinical readers", CS["aff"]),
       Q(f"<b>This is a hypothesis-generating reanalysis of public sequencing data. It reports no patient outcomes on "
         f"any drug and is not medical advice. Nothing here supports treating a patient with daraxonrasib or any other "
         f"RAS(ON) inhibitor outside a trial.</b>", "warn"),
       Q(f"<b>The question.</b> Daraxonrasib inhibits RAS in its active GTP-bound state, whether or not RAS is mutated. "
         f"NF1 encodes the protein that switches RAS off, so NF1-deficient tumours may have active wild-type RAS — yet "
         f"they would be screened out of any trial that requires a RAS mutation. We asked how large and how well defined "
         f"that group is in breast cancer.", "lead"),
       Q(f"<b>What the data show.</b> In {N_P:,} patients sequenced on MSK-IMPACT, {len(L)} ({pct(len(L)/N_P)}) had an "
         f"NF1 loss-of-function alteration, against {len(A1)} ({pct(len(A1)/N_P)}) with a canonical RAS hotspot "
         f"mutation. No patient had both. NF1 loss is therefore the more common event at the RAS node in this cohort, "
         f"and it is invisible to RAS-mutation eligibility criteria."),
       Q(f"Within hormone-receptor-positive disease, NF1 loss travelled with <i>TP53</i> mutation (adjusted odds ratio "
         f"{mo['TP53 in HR+ | met, panel, burden, lobular'][0]:.2f}) and was absent from the {n_esr} patients with an "
         f"<i>ESR1</i> missense mutation among {n_hrm} HR+ patients with a metastatic sample — the profile of "
         f"endocrine-resistant disease. NF1 loss was not independently associated with overall survival "
         f"(adjusted HR {HR_adj:.2f}, 95% CI {HR_ci[0]:.2f}–{HR_ci[1]:.2f}, on {n_death_lof} deaths among "
         f"{n_lof_sv} carriers, so this is underpowered rather than reassuring). METABRIC and MSK-CHORD point the "
         f"same way slightly more strongly (adjusted HR {MB_SURV[('OS','adjusted')]['HR']:.2f} and "
         f"{CH_SURV['adjusted (metastatic sample, TP53)']['HR']:.2f}), every interval crossing 1; see §4.7, full preprint."),
       Q(f"Rates by receptor subtype were " + "; ".join(
            f"{s_} {pct(r.rate)}" for s_, r in sub_tab.iterrows()) +
         f". The highest rate is in HR−/HER2+ tumours, on only {int(sub_tab.loc['HR−/HER2+', 'n'])} patients, so it "
         f"should not be read as a finding. In the much larger MSK-CHORD cohort ({CH_N:,} samples) the same subtype is "
         f"highest ({CH_SUB_TOP}, {CH_SUB_TOP_RATE:.1%}) and the same one lowest ({CH_SUB_BOT}, "
         f"{CH_SUB_BOT_RATE:.1%}); the middle two swap, {CH_SUB_MID_GAP:.1f} points apart. Outside MSK, TCGA "
         f"transcriptomes show raised RAS/MAPK output in NF1-deficient "
         f"tumours that is confined to Basal-like disease ({int(o_basal.n_lof)} tumours), while DepMap CRISPR screens "
         f"suggest NF1-deficient cell lines depend more on <i>HRAS</i> and <i>NRAS</i> — but not <i>KRAS</i>, which "
         f"argues for a multi-selective rather than KRAS-selective agent ({OD['n_nf1_deficient']} cell lines, q ≥ {o_dep_q:.2f}, not "
         f"resolved by subtype). We previously described both as pointing to Basal-like disease; that was one result, "
         f"not two. METABRIC's nearest Basal-like grouping shows nothing "
         f"(n = {int(MB_IC10.n_lof)} NF1 events, p = {MB_IC10.p_val:.2f})."),
       Q(f"<b>What has been tested so far, and by whom.</b> This is no longer an untested idea in HR+ disease. Lloyd et "
         f"al. (<i>eBioMedicine</i> 2025) knocked NF1 out of MCF7 and T47D cells and studied an NF1-mutant HR+/HER2− "
         f"organoid taken after progression on a CDK4/6 inhibitor. NF1 loss drove both MAPK and PI3K signalling and "
         f"reduced CDK4/6-inhibitor sensitivity; blocking RAS or AKT reversed it, while blocking MEK or ERK did not. "
         f"The implication is that RAS(ON) inhibition belongs in combination — with endocrine therapy and CDK4/6 "
         f"blockade — not as monotherapy."),
       Q(f"<b>But the preclinical picture is not settled.</b> Zheng et al. (<i>Sci Transl Med</i> 2025) report the "
         f"opposite direction: in ER+ models, NF1-<i>low</i> tumours were <i>more</i> sensitive to CDK4/6 inhibition. "
         f"The two studies differ in three ways at once — complete gene knockout versus reduced expression, drug-naive "
         f"versus already-progressing disease, and expression-defined versus mutation-defined NF1 loss — so neither "
         f"this cohort nor any single experiment separates the explanations. Clinically, the relevant point is that "
         f"most NF1 loss in patients is not a knockout: in METABRIC, where the copy-number platform can see it, "
         f"{Z_FRAC:.0%} of NF1 truncations sit alongside hemizygous loss of the second copy — unphased two-hit loss, "
         f"unlike either model system."),
       Q(f"<b>What our treatment-annotated data add.</b> Where therapy dates can be ordered against each sample's "
         f"collection date, NF1 loss was present in {CDK_ALL['rate_exposed']:.1%} of samples taken after "
         f"CDK4/6-inhibitor exposure against {CDK_ALL['rate_naive']:.1%} of inhibitor-naive samples "
         f"(odds ratio {CDK_ALL['OR_exact']:.2f}, 95% CI {CDK_ALL['lo95']:.2f}–{CDK_ALL['hi95']:.2f}); in HR+/HER2− "
         f"disease, {CDK_HR['rate_exposed']:.1%} against {CDK_HR['rate_naive']:.1%} "
         f"({CDK_HR['OR_exact']:.2f}, {CDK_HR['lo95']:.2f}–{CDK_HR['hi95']:.2f}). The direction agrees with Lloyd et "
         f"al., but the counts are small and the result does not clearly survive correction: q = {CDK_Q_HR:.3f} "
         f"correcting one row per stratum, {CDK_BH_SENS.get('q_all_rows', float('nan')):.3f} correcting every "
         f"reported row, and above 0.05 either way (q = {CDK_Q_ADJ:.3f} and {CDK_Q_ADJ_ALL:.3f}) once the estimate "
         f"allows for exposed samples being far more often metastatic. The data exclude an effect as large as that "
         f"for ESR1 mutation while remaining consistent with a modest one: suggestive, not established, and not on "
         f"its own evidence that NF1 loss causes resistance."),
       Q(f"The cautions are equally concrete. Selecting on NF1 alone has already disappointed: NF1-selected trametinib "
         f"produced a 4.3% response rate in NCI-MATCH. NF1 truncations have appeared as acquired resistance on "
         f"daraxonrasib in pancreatic cancer, so NF1 loss may be an escape route as well as a vulnerability. More than "
         f"90% of patients in the registrational pancreatic trial carried RAS G12 mutations, so the RAS-wild-type "
         f"evidence is sparse rather than negative, and ESMO's update recommends the drug for G12-mutant disease only."),
       Q(f"<b>Why this is hard to run.</b> The subgroup this cohort most supports — HR+/HER2−, NF1-deficient, with "
         f"metastatic disease — is {n_elig} patients, {pct(f_elig)} of the cohort. ComboMATCH EAY191-N2, which "
         f"randomised NF1-altered HR+ metastatic breast cancer to fulvestrant ± binimetinib, closed for slow accrual. "
         f"An NF1-selected breast trial has already failed to fill once."),
       Q(f"<b>What this does not show.</b> We analysed no drug-response data, so nothing here speaks to efficacy. "
         f"Panel sequencing cannot see non-genetic NF1 silencing, and it rarely resolves zygosity: only {n_biallelic} "
         f"of the {len(L)} carriers have direct evidence that both copies are lost, and {len(V - T - D)} rest on a "
         f"structural-variant call whose functional consequence is undetermined. That figure measures the assay, not "
         f"the disease — in METABRIC, where an array platform resolves copy number genome-wide, {Z_HEMI_TRUNC} of "
         f"{Z_TRUNC} truncations ({Z_FRAC:.0%}) are accompanied by hemizygous loss of the second copy: unphased two-hit loss, "
         f"not a knockout. Whether that state behaves "
         f"like the engineered knockouts used in the preclinical work is still unknown, and it is the question that "
         f"matters most for selecting patients. In the original cohort no treatment history is available, so endocrine "
         f"resistance is inferred there rather than observed; the treatment-annotated cohort records only therapy "
         f"delivered at that centre, so care given elsewhere is invisible."),
       Q(f"<b>Bottom line.</b> NF1 loss defines a small, RAS-mutation-negative breast cancer population with a coherent "
         f"biological rationale for RAS(ON) inhibition and contested preclinical support in HR+ disease, in combination "
         f"rather than alone. It remains a hypothesis to test, not a treatment option, and the useful next step is "
         f"preclinical: comparing complete with partial NF1 loss in models, matched to the state most patients "
         f"actually carry — a truncation alongside loss of the second copy — rather than to a full knockout."),
       Q(f"<b>Full methods and results.</b> Event-level deduplication and panel-aware analysis of indirect RAS-pathway "
         f"activation in targeted tumour sequencing. Code and aggregate results (plus v1 cohort): "
         f"https://github.com/mentatpsi/RandomizedCancerGenomics. "
         f"{orthogonal.availability_text(compact=True)}", "cap")]

def footer2(c, d_):
    c.saveState(); c.setFont("TNR-I", 8.5); c.setFillColorRGB(.3, .3, .3)
    c.drawString(inch, 0.62 * inch, "Summary of a preprint, not peer reviewed. Not medical advice.")
    c.drawRightString(letter[0] - inch, 0.62 * inch, str(d_.page)); c.restoreState()

doc2 = BaseDocTemplate(OUT2, pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.9 * inch,
                       bottomMargin=0.9 * inch, title="NF1 loss in breast cancer and RAS(ON) inhibition: clinical summary",
                       author="Shay Maor")
doc2.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc2.leftMargin, doc2.bottomMargin, doc2.width, doc2.height, id="f")],
                                    onPage=footer2)])
doc2.build(s2)
# The clinical summary is specified as a two-page handout; silently spilling onto a third page
# would change what a clinical reader actually receives, so the build refuses to pass it.
_n2 = page_count(OUT2) if page_count else None
if _n2 is not None:
    assert _n2 <= 2, (f"clinical summary is {_n2} pages: it is specified as a two-page handout. "
                      f"Shorten the body or tighten CS['sumbody'] leading; do not drop a result.")
print("wrote", OUT2, f"({_n2} pages)" if _n2 else "")

# ---- 5. keep the README's verification log in sync with results/ ---------------------------
# Same single-source-of-truth rule as the PDFs: the README table is generated, never typed.
import build_readme_log as _rl

_changed = _rl.write_readme(_rl.generated_block())
print(f"README verification log: {len([r for r in _rl.rows if r])} rows "
      f"({'updated' if _changed else 'already in sync'})")
if _rl.omitted:
    print(f"  OMITTED {len(_rl.omitted)} log item(s) with no source file on disk:")
    for _o in _rl.omitted:
        print(f"    - {_o}")
