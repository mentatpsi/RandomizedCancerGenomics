"""Computational-biology manuscript: methods, mathematics and reproducibility.

Run from the repo root:  python3 preprint/build_compbio.py
Every number in the text is computed here from breast_msk_2018/ and cross-checked against
'NF1 Indirect RAS Activation and Daraxonrasib.ipynb' with assertions.
"""
import os, re, sys, platform, warnings
import numpy as np
import pandas as pd
import orthogonal  # orthogonal TCGA/DepMap validation (results/orthogonal_*.csv)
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
eq("cox", r"$h_p(t)=h_0(t)\exp(x_p^{\top}\beta),\qquad R(t)=\{\,j:\ e_j<t\leq T_j\,\}$")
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
     "ref": ParagraphStyle("r", parent=base, fontSize=9, leading=11.5, leftIndent=14, firstLineIndent=-14, alignment=TA_LEFT, spaceAfter=3),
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
            f"({N_S:,} samples, {N_P:,} patients) to test whether NF1 loss, an indirect activator of wild-type RAS, defines a "
            f"population for RAS(ON) inhibition. "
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
            f"population this cohort actually contains, in which heterozygous truncations and SV-only calls outnumber "
            f"confirmed biallelic loss, together with the Basal-like and HER2+ disease that orthogonal transcriptomic "
            f"and CRISPR data implicate. Code and outputs are fully reproducible.", "abs")]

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
  "biological hypothesis that motivated it, including in two datasets outside MSK-IMPACT.")]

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
            f"was not before the end of follow-up were excluded.")]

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
  f"truncation or on an SV call alone, a limitation of panel data without allele-specific copy number.")]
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
  f"The data therefore provide no evidence for the proposed co-selection but cannot exclude a moderate effect.")]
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
  f"remains necessary in principle because entry is substantially delayed for many patients [24].")]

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
      "<b>Table 1.</b> Effect of each corrective step on the headline claims.")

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
  "lesson is that cohorts still distributed in the legacy fusion format need them applied explicitly. Each step is cheap, "
  "and together they changed the conclusions of the original analysis."),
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
  f"remains untested is most of what this cohort contains. Lloyd et al. used engineered knockouts and a defined "
  f"truncating mutation, whereas only {n_biallelic} of our {len(L)} NF1-LoF patients have direct evidence of biallelic "
  f"loss and a further {len(V - T - D)} rest on an SV call alone, whose functional consequence is undetermined; their cohort excluded "
  f"triple-negative and HER2+ disease, which is where the orthogonal layers and the subtype rates of Section 4.5 point; "
  f"and no prospective clinical trial has tested the combination in any of these groups."),
P(f"Their mechanism also bears on a null result of ours. NF1 loss in luminal cells raised both MAPK and PI3K/AKT "
  f"output, and MEK or ERK inhibition failed to reverse the resistance while AKT blockade succeeded, which implies the "
  f"consequential signal in HR+ disease need not be the MAPK arm. Our TCGA signature reads only that arm: ten MAPK "
  f"output genes, with no PI3K/AKT component. A flat result in LumA and LumB (Table 2) is therefore consistent with "
  f"NF1 loss acting there through a pathway the signature does not measure, rather than with its having no effect. We "
  f"did not test a PI3K/AKT signature, so this is an explanation the present data cannot distinguish from the "
  f"alternative that luminal strata are simply too thin on NF1 events; it is stated as a hypothesis, not a finding."),
P(f"<b>Feasibility.</b> Whatever the biology, a trial has to enrol. The subgroup this cohort most supports — HR+/HER2−, "
  f"NF1-LoF, with a metastatic sample — is {n_elig} patients, {f_elig:.1%} of {N_P:,}. That is the scale of the problem "
  f"rather than an estimate of accrual, since these are sequenced patients at one centre over years, but the direction is "
  f"corroborated: ComboMATCH EAY191-N2, which randomised NF1-altered HR+ metastatic breast cancer to fulvestrant with or "
  f"without binimetinib, was terminated for slow accrual [35]. An NF1-selected breast trial has therefore already failed to "
  f"fill once. This argues for the preclinical step before the clinical one — testing RAS(ON) inhibition with endocrine "
  f"therapy and CDK4/6 blockade in NF1-deficient models, comparing biallelic with heterozygous loss, since zygosity is the "
  f"axis this cohort cannot resolve and the one Section 4.3 shows is mostly unknown — and, if a trial follows, for a "
  f"basket design across receptor subtypes or one nested in an existing platform rather than a standalone NF1-selected study."),
P("<b>Orthogonal support.</b> The two datasets outside MSK-IMPACT (Section 4.8, Table 2) qualify that hypothesis in two "
  "ways. The pattern of dependency across paralogs is the more encouraging of them: raised reliance on HRAS and NRAS "
  "while KRAS is untouched is what loss of a GAP acting on all three should produce, and it argues for a multi-selective "
  "RAS(ON) inhibitor over a KRAS-selective agent, which would leave the other two paralogs carrying flux. The subtype is "
  f"the harder finding. Both layers point to Basal-like and triple-negative disease, whereas the MSK-IMPACT associations "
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
  f"other routes, carry that output on the PI3K/AKT arm our signature does not measure [32], or simply hold too few NF1 "
  f"events in the luminal strata to show a shift, is testable and untested. Neither layer is large enough to settle the "
  f"question alone.", "body"),
P("<b>Limitations.</b> Panel sequencing cannot detect non-genetic NF1 inactivation, and zygosity is inferred from a "
  "purity-free descriptor. SV event keys rely on identical breakpoint annotations; one alias-labelled event (SPOP–PHB/PHB1) "
  "was found and handled, but differently annotated records of one event would escape collapse. The burden covariate is a count on panels of different size, partly absorbed by the panel fixed "
  "effects. No treatment history is available, so endocrine resistance is inferred and we cannot identify the "
  "post-CDK4/6-inhibitor setting in which the preclinical evidence [32] applies. Receptor subtype is taken from the "
  "patient-level clinical review, and the HER2+ subgroups are small. The comparison literature derives from "
  "the same cohort. No drug-response data were analysed.")]

story += [P("Data and code availability", "h1"),
P("All input data are public (cBioPortal, breast_msk_2018). The analysis notebook (<i>NF1 Indirect RAS Activation and "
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
 "Jiang J, et al. Translational and therapeutic evaluation of RAS-GTP inhibition by RMC-6236 in RAS-driven cancers. <i>Cancer Discov</i>. 2024;14:994–1017.",
 "O'Reilly EM, Wainberg ZA, Hendifar AE, et al.; RASolute 302 Trial Investigators. Daraxonrasib or chemotherapy in previously treated metastatic pancreatic cancer. <i>N Engl J Med</i>. 2026. doi:10.1056/NEJMoa2605555.",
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
 "Bai RY, Xu M, Lu Y, Liu J, Staedtke V. Pan-RAS inhibitor RMC-7977 is efficacious in treating NF1-related tumors. <i>Neuro-Oncol Adv</i>. 2025. doi:10.1093/noajnl/vdaf065.",
 "Aronchik I, et al. Acquired resistance to the RAS(ON) multi-selective inhibitor daraxonrasib guides rational combination therapy strategies in pancreatic cancer. <i>Nat Med</i>. 2026.",
 "Wisinski KB, et al. Trametinib in NF1- and GNA11/GNAQ-mutated tumors: NCI-MATCH (EAY131) subprotocols S1 and S2. <i>JCO Precis Oncol</i>. 2023 (PMID 37053535).",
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
 "ESMO Guidelines Committee. ESMO Guidelines Express Update: daraxonrasib in metastatic pancreatic ductal adenocarcinoma (2026); and RASolute 302 genotype subgroup analysis, ESMO Congress 2026.",
 "Pearson A, et al. Inactivating NF1 mutations are enriched in advanced breast cancer and contribute to endocrine therapy resistance. <i>Clin Cancer Res</i>. 2020;26:608–622.",
 "ComboMATCH EAY191-N2: fulvestrant with or without binimetinib in NF1-altered HR+ metastatic breast cancer. ClinicalTrials.gov NCT05554354 (terminated for slow accrual, 2025).",
 "Nichols RJ, et al. RAS nucleotide cycling underlies the SHP2 phosphatase dependence of mutant BRAF-, NF1- and RAS-driven cancers. <i>Nat Cell Biol</i>. 2018;20:1064–1073.",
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
CS["sumbody"] = ParagraphStyle("sb", parent=base, fontSize=11, leading=15, alignment=TA_LEFT, spaceAfter=8)
CS["lead"] = ParagraphStyle("ld", parent=CS["sumbody"], fontSize=11.5, leading=16, spaceAfter=10)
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
         f"{n_lof_sv} carriers, so this is underpowered rather than reassuring)."),
       Q(f"Rates by receptor subtype were " + "; ".join(
            f"{s_} {pct(r.rate)}" for s_, r in sub_tab.iterrows()) +
         f". The highest rate is in HR−/HER2+ tumours, on only {int(sub_tab.loc['HR−/HER2+', 'n'])} patients, so it "
         f"should not be read as a finding. Outside this cohort, TCGA transcriptomes and DepMap CRISPR screens both "
         f"point instead towards Basal-like / triple-negative disease, where NF1-deficient tumours show raised RAS/MAPK "
         f"output and NF1-deficient cell lines depend more on <i>HRAS</i> and <i>NRAS</i> — but not <i>KRAS</i>, which "
         f"argues for a multi-selective rather than KRAS-selective agent. Those analyses rest on "
         f"{int(o_basal.n_lof)} tumours and {OD['n_nf1_deficient']} cell lines respectively."),
       Q(f"<b>What is already established, and by whom.</b> This is no longer an untested idea in HR+ disease. Lloyd et "
         f"al. (<i>eBioMedicine</i> 2025) knocked NF1 out of MCF7 and T47D cells and studied an NF1-mutant HR+/HER2− "
         f"organoid taken after progression on a CDK4/6 inhibitor. NF1 loss drove both MAPK and PI3K signalling and "
         f"reduced CDK4/6-inhibitor sensitivity; blocking RAS or AKT reversed it, while blocking MEK or ERK did not. "
         f"The implication is that RAS(ON) inhibition belongs in combination — with endocrine therapy and CDK4/6 "
         f"blockade — not as monotherapy."),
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
         f"structural-variant call whose functional consequence is undetermined. Whether a single heterozygous "
         f"truncation behaves like the engineered knockouts used in the preclinical work is unknown, and it is the question "
         f"that matters most for selecting patients. Treatment history is unavailable, so endocrine resistance is "
         f"inferred rather than observed."),
       Q(f"<b>Bottom line.</b> NF1 loss defines a small, RAS-mutation-negative breast cancer population with a coherent "
         f"biological rationale for RAS(ON) inhibition and genuine preclinical support in HR+ disease, in combination "
         f"rather than alone. It remains a hypothesis to test, not a treatment option, and the useful next step is "
         f"preclinical: comparing biallelic with heterozygous NF1 loss in models, which is the distinction this kind of "
         f"data cannot make."),
       Q(f"<b>Full methods and results.</b> Event-level deduplication and panel-aware analysis of indirect RAS-pathway "
         f"activation in targeted tumour sequencing. Code and data: "
         f"https://github.com/mentatpsi/RandomizedCancerGenomics. {orthogonal.availability_text()}", "cap")]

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
print("wrote", OUT2)
