"""Build the preprint PDF for the NF1 / daraxonrasib analysis.

Run from the repo root:  python3 preprint/build_preprint.py
Figures are regenerated from breast_msk_2018/ using the same definitions as
'NF1 Indirect RAS Activation and Daraxonrasib.ipynb'.
"""
import os, re
import numpy as np
import pandas as pd
import orthogonal  # orthogonal TCGA/DepMap validation (results/orthogonal_*.csv)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Image,
                                Table, TableStyle, KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "breast_msk_2018")
FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
OUT = os.path.join(HERE, "NF1_RAS-ON_Breast_Cancer_Preprint.pdf")

# ----------------------------------------------------------------------------------------------
# Data (same definitions as the notebook)
# ----------------------------------------------------------------------------------------------
mut  = pd.read_csv(f"{DATA}/data_mutations.txt", sep="\t", comment="#", low_memory=False)
fus  = pd.read_csv(f"{DATA}/data_fusions.txt", sep="\t")
cna  = pd.read_csv(f"{DATA}/data_cna.txt", sep="\t", index_col=0)
samp = pd.read_csv(f"{DATA}/data_clinical_sample.txt", sep="\t", skiprows=4)
pat  = pd.read_csv(f"{DATA}/data_clinical_patient.txt", sep="\t", skiprows=4).set_index("PATIENT_ID")
s2p = samp.set_index("SAMPLE_ID")["PATIENT_ID"]
to_pat = lambda s: set(s2p.reindex(list(s)).dropna())
TRUNC = {"Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins", "Splice_Site"}
def cna_samples(g, v):
    r = cna.loc[g]; return set(r[r.isin(v)].index)

nf1_lof = to_pat(set(mut[(mut.Hugo_Symbol == "NF1") & mut.Variant_Classification.isin(TRUNC)].Tumor_Sample_Barcode)
                 | cna_samples("NF1", [-2]) | set(fus.loc[fus.Hugo_Symbol == "NF1", "Tumor_Sample_Barcode"]))
HOT = {12, 13, 61, 117, 146}
ras = mut[mut.Hugo_Symbol.isin(["KRAS", "NRAS", "HRAS"]) & (mut.Variant_Classification == "Missense_Mutation")]
ras_pat = to_pat(ras[ras.HGVSp_Short.map(lambda h: bool(re.match(r"p\.[A-Z](\d+)[A-Z]", str(h)))
                     and int(re.match(r"p\.[A-Z](\d+)", str(h)).group(1)) in HOT)].Tumor_Sample_Barcode)
MAPK_HOT = {"BRAF": {600, 601, 597, 469, 464, 466}, "MAP2K1": {56, 57, 67, 203}, "PTPN11": {61, 69, 72, 76, 60}}
mk = mut[mut.Hugo_Symbol.isin(MAPK_HOT) & mut.Variant_Classification.isin({"Missense_Mutation", "In_Frame_Del"})]
mk = mk[mk.apply(lambda r: bool(re.match(r"p\.[A-Z](\d+)", str(r.HGVSp_Short))) and
                 int(re.match(r"p\.[A-Z](\d+)", str(r.HGVSp_Short)).group(1)) in MAPK_HOT[r.Hugo_Symbol], axis=1)]
mapk_pat = to_pat(mk.Tumor_Sample_Barcode)
amp_pat = set().union(*(to_pat(cna_samples(g, [2])) for g in ["KRAS", "NRAS", "BRAF", "RAF1", "MAP2K1"]))
tiers = [("RAS hotspots\n(KRAS/NRAS/HRAS)", ras_pat),
         ("+ BRAF / MAP2K1 /\nPTPN11 hotspots", ras_pat | mapk_pat),
         ("+ KRAS / NRAS / BRAF /\nRAF1 / MAP2K1 amplification", ras_pat | mapk_pat | amp_pat)]
tier_counts = [(lab, len(nf1_lof - c), len(c - nf1_lof), len(nf1_lof & c)) for lab, c in tiers]
assert tier_counts[0][1:] == (59, 15, 0), tier_counts  # guard: must match the notebook

pp = pd.DataFrame(index=sorted(samp.PATIENT_ID.unique()))
pp["sub"] = pat.reindex(pp.index)["OVERALL_RECEPTOR_STATUS_PATIENT"]
pp["met"] = samp.groupby("PATIENT_ID")["SAMPLE_TYPE"].apply(lambda s: (s == "Metastasis").any())
pp["nf1"] = pp.index.isin(nf1_lof)

# ----------------------------------------------------------------------------------------------
# Figures (no in-plot titles; captions carry the message)
# ----------------------------------------------------------------------------------------------
C_NF1, C_NF1_L, C_CMP, INK, INK2 = "#2a78d6", "#a9c8f0", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": "#e6e4de",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "savefig.dpi": 300})

# Fig 1 — pathway schematic
fig, ax = plt.subplots(figsize=(7.0, 3.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0.2, 6)
def box(x, y, t, fc, ec, w=2.4, h=0.8, tc=INK):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.3)); ax.text(x, y, t, ha="center", va="center", fontsize=8.5, color=tc)
def arr(x1, y1, x2, y2, col=INK2, st="-|>"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle=st, color=col, lw=1.5, shrinkA=4, shrinkB=4))
box(2.0, 5.2, "Growth-factor receptors\n(RTK → SOS1)", "#f4f3ef", INK2)
box(5.0, 5.2, "RAS-GDP (OFF)", "#f4f3ef", INK2)
box(5.0, 3.6, "RAS-GTP (ON)\nwild-type KRAS/NRAS/HRAS", "#fde9df", C_CMP, w=2.9)
box(1.6, 3.6, "NF1 (neurofibromin)\nRAS-GAP: switches RAS off", "#e3eefb", C_NF1, w=2.9)
box(8.4, 3.6, "KRAS G12/G13/Q61\n(direct activation)", "#fde9df", C_CMP)
box(5.0, 1.6, "RAF → MEK → ERK\nPI3K → AKT → mTOR", "#f4f3ef", INK2, w=2.9)
box(8.4, 1.6, "Daraxonrasib\nRAS(ON) tri-complex inhibitor", C_NF1, C_NF1, w=2.9, tc="white")
arr(3.2, 5.2, 3.8, 5.2); arr(5.0, 4.8, 5.0, 4.0); arr(3.05, 3.6, 3.55, 3.6, C_NF1, "-[")
arr(7.2, 3.6, 6.45, 3.6, C_CMP); arr(5.0, 3.2, 5.0, 2.0); arr(8.4, 2.0, 6.2, 3.2, C_NF1, "-[")
ax.text(1.6, 3.05, "NF1 loss removes the brake:\nwild-type RAS stays ON with\nno RAS mutation to detect",
        ha="center", va="top", fontsize=8, color=C_NF1)
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_pathway.png"); plt.close(fig)

# Fig 2 — eligibility gap across comparator definitions
fig, ax = plt.subplots(figsize=(7.0, 3.0))
y = np.arange(len(tier_counts)); h = 0.36
nf1_v = [t[1] for t in tier_counts]; cmp_v = [t[2] for t in tier_counts]
b1 = ax.barh(y - h/2, nf1_v, h, color=C_NF1, edgecolor="white", lw=1.5, label="NF1 loss-of-function, not in comparator")
b2 = ax.barh(y + h/2, cmp_v, h, color=C_CMP, edgecolor="white", lw=1.5, label="Comparator alteration, no NF1 loss")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_width() + 0.8, b.get_y() + b.get_height()/2, str(int(b.get_width())), va="center", fontsize=8.5, color=INK)
for i, t in enumerate(tier_counts):
    ax.text(68, i, f"{t[1]/t[2]:.1f} : 1\noverlap {t[3]}", va="center", fontsize=8, color=INK2)
ax.set_yticks(y, [t[0] for t in tier_counts], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 76)
ax.set_xlabel("Patients (n = 1,756)"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.45, -0.42), ncol=2)
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_gap.png"); plt.close(fig)

# Fig 3 — NF1-LoF prevalence by subtype and metastatic sampling (unadjusted)
groups = ["HR+/HER2-", "HR+/HER2+", "HR-/HER2+", "Triple Negative"]
d = pp.groupby(["sub", "met"]).nf1.agg(n="size", k="sum").reset_index()
fig, ax = plt.subplots(figsize=(7.0, 2.9)); x = np.arange(len(groups)); w = 0.36
for i, (m, col, lab) in enumerate([(False, C_NF1_L, "Primary sample only"), (True, C_NF1, "Has a metastatic sample")]):
    sdf = d[d.met == m].set_index("sub").reindex(groups)
    pct = 100 * sdf.k / sdf.n
    bars = ax.bar(x + (i - 0.5) * w, pct, w, color=col, edgecolor="white", lw=1.5, label=lab)
    for b, k, n, p in zip(bars, sdf.k, sdf.n, pct):
        ax.text(b.get_x() + b.get_width()/2, p + 0.25, f"{int(k)}/{int(n)}", ha="center", fontsize=7.5, color=INK2)
ax.set_xticks(x, groups); ax.set_ylabel("% with NF1 loss-of-function")
ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_subtype.png"); plt.close(fig)

# ----------------------------------------------------------------------------------------------
# Document
# ----------------------------------------------------------------------------------------------
FD = "/System/Library/Fonts/Supplemental/"
for name, f in [("TNR", "Times New Roman.ttf"), ("TNR-B", "Times New Roman Bold.ttf"),
                ("TNR-I", "Times New Roman Italic.ttf"), ("TNR-BI", "Times New Roman Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(name, FD + f))
addMapping("TNR", 0, 0, "TNR"); addMapping("TNR", 1, 0, "TNR-B"); addMapping("TNR", 0, 1, "TNR-I"); addMapping("TNR", 1, 1, "TNR-BI")

base = ParagraphStyle("base", fontName="TNR", fontSize=10.5, leading=14, alignment=TA_JUSTIFY, spaceAfter=6)
S = {
    "title": ParagraphStyle("t", parent=base, fontName="TNR-B", fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=10),
    "auth":  ParagraphStyle("a", parent=base, fontSize=11, alignment=TA_CENTER, spaceAfter=2),
    "aff":   ParagraphStyle("af", parent=base, fontName="TNR-I", fontSize=9.5, alignment=TA_CENTER, spaceAfter=12),
    "h1":    ParagraphStyle("h1", parent=base, fontName="TNR-B", fontSize=12, leading=15, spaceBefore=10, spaceAfter=5, alignment=TA_LEFT),
    "h2":    ParagraphStyle("h2", parent=base, fontName="TNR-BI", fontSize=10.5, spaceBefore=6, spaceAfter=3, alignment=TA_LEFT),
    "abs":   ParagraphStyle("abs", parent=base, fontSize=10, leading=13, leftIndent=24, rightIndent=24),
    "body":  base,
    "cap":   ParagraphStyle("cap", parent=base, fontSize=9, leading=11.5, spaceAfter=10),
    "ref":   ParagraphStyle("ref", parent=base, fontSize=9, leading=11.5, leftIndent=14, firstLineIndent=-14, alignment=TA_LEFT, spaceAfter=3),
    "cell":  ParagraphStyle("cell", parent=base, fontSize=8.5, leading=10.5, alignment=TA_LEFT, spaceAfter=0),
    "cellb": ParagraphStyle("cellb", parent=base, fontName="TNR-B", fontSize=8.5, leading=10.5, alignment=TA_LEFT, spaceAfter=0),
}
P = lambda t, s="body": Paragraph(t, S[s])
story = []

def figure(path, caption, width=6.5):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    story.append(KeepTogether([Image(path, width=width * inch, height=width * inch * ih / iw), Spacer(1, 4), P(caption, "cap")]))

def table(rows, widths, caption):
    data = [[Paragraph(c, S["cellb" if i == 0 else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    story.append(KeepTogether([P(caption, "cap"), t, Spacer(1, 10)]))

# ---- Title block
story += [P("NF1 loss-of-function as a candidate population for RAS(ON) inhibition in breast cancer: "
            "a reanalysis of the MSK-IMPACT breast cohort", "title"),
          P("Shay Maor", "auth"),
          P("Independent Researcher", "aff")]

# ---- Abstract
story += [P("Abstract", "h1"), P(
    "<b>Background.</b> Daraxonrasib (RMC-6236), a RAS(ON) multi-selective inhibitor that binds the active GTP-bound state of "
    "both mutant and wild-type RAS, improved overall survival in previously treated metastatic pancreatic cancer (RASolute 302) "
    "and was approved by the US FDA in August 2026. Loss of <i>NF1</i>, the GTPase-activating protein that inactivates RAS, "
    "activates wild-type RAS without a RAS mutation. Tumours with NF1 loss are therefore plausible candidates for RAS(ON) "
    "inhibition, but would be excluded by eligibility criteria that require a RAS mutation. "
    "<b>Methods.</b> We reanalysed the public MSK-IMPACT breast cancer cohort (1,918 samples, 1,756 patients; cBioPortal "
    "breast_msk_2018). NF1 loss-of-function (LoF) was defined from truncating mutations, deep deletions and structural variants. "
    "We compared its frequency with RAS-pathway driver alterations, characterised its clinical context with exact tests and "
    "adjusted logistic models, and re-examined an NF1–PPM1D co-fusion signal from earlier exploratory work. "
    "<b>Results.</b> 59 patients (3.4%) had NF1-LoF, none of whom carried a canonical RAS hotspot mutation (15 patients, 0.9%). "
    "The ratio of NF1-LoF to comparator patients was 3.9:1 against RAS hotspots, 2.6:1 when BRAF/MAP2K1/PTPN11 hotspots were "
    "added, and 1.1:1 when pathway amplifications were added. In hormone-receptor-positive (HR+) disease, NF1-LoF co-occurred with "
    "<i>TP53</i> mutation (adjusted OR 2.45, 95% CI 1.32–4.55) and was absent among ESR1-mutant HR+ metastatic patients (0 of 30; "
    "p = 0.009). An apparent enrichment in metastatic samples did not survive adjustment for sequencing panel and mutation "
    "burden. The earlier NF1–PPM1D signal was a single structural-variant record counted under both genes, and no NF1–PPM1D "
    "co-alteration was found. "
    "<b>Conclusions.</b> NF1-LoF is the most common alteration at the RAS node itself in this breast cohort, and its "
    "co-mutation pattern resembles endocrine-resistant disease. These patients are a rational but untested population for "
    "RAS(ON) inhibition, probably in combination with endocrine therapy. Current clinical evidence for daraxonrasib in "
    "RAS-wild-type tumours is weak, and this hypothesis requires preclinical testing before any clinical inference.", "abs")]

# ---- Introduction
story += [P("1. Introduction", "h1"),
P("RAS proteins act as a molecular switch: active when bound to GTP and inactive when bound to GDP. Many cancers keep this "
  "switch on through activating mutations in <i>KRAS</i>, <i>NRAS</i> or <i>HRAS</i>. A second route is indirect. "
  "Neurofibromin, encoded by <i>NF1</i>, accelerates GTP hydrolysis and so switches wild-type RAS off; its loss leaves "
  "wild-type RAS persistently active without any RAS mutation [1]. In breast cancer, NF1 loss is associated with resistance "
  "to endocrine therapy, is enriched in treated metastatic disease, and tends to be mutually exclusive with <i>ESR1</i> "
  "mutations [2–4]. Neurofibromin also acts as a direct co-repressor of oestrogen receptor-α, independently of its "
  "RAS-GAP activity [4]."),
P("Daraxonrasib (RMC-6236) is a non-covalent tri-complex inhibitor of the active, GTP-bound state of both mutant and "
  "wild-type RAS isoforms [5, 6]. In the phase 3 RASolute 302 trial in previously treated metastatic pancreatic ductal "
  "adenocarcinoma, median overall survival was 13.2 versus 6.7 months with chemotherapy (HR 0.40) [7]. The FDA approved "
  "the drug in August 2026 for this setting without a RAS-mutation requirement [8], but trials in other tumour types "
  "generally enrol on RAS mutations. Because the drug engages wild-type RAS-GTP, tumours that activate RAS indirectly "
  "through NF1 loss are a mechanistically plausible but unstudied population."),
P("This hypothesis arose from exploratory co-occurrence analysis of structural-variant ('fusion') data in this cohort, which "
  "flagged an NF1–PPM1D pair. Here we (i) re-examine that signal, (ii) define NF1 loss-of-function across all available data "
  "types, (iii) size the NF1-LoF population relative to RAS-pathway driver alterations, (iv) characterise its clinical "
  "context, and (v) grade the evidence linking it to RAS(ON) inhibition.")]

# ---- Methods
story += [P("2. Methods", "h1"),
P("<b>Data.</b> The MSK-IMPACT breast cancer cohort (breast_msk_2018) [2] was obtained from cBioPortal: somatic mutations, "
  "structural variants, discrete copy number (GISTIC-style −2 to +2), segmented copy number (hg19), and sample- and "
  "patient-level clinical data. Samples were sequenced on IMPACT341 (n = 432), IMPACT410 (n = 968) or IMPACT468 (n = 518). "
  "Analyses were at patient level; a patient was considered altered if any sequenced sample was altered."),
P("<b>NF1 loss-of-function.</b> NF1-LoF was defined as any of: a truncating mutation (nonsense, frameshift or canonical "
  "splice site), a deep deletion (copy number −2), or any NF1 record in the structural-variant table. A strict definition "
  "excluded structural variants. Missense and in-frame variants (largely of uncertain significance) and shallow losses "
  "(−1.5) were excluded. Allele fractions and copy number were used to assess likely zygosity."),
P("<b>RAS-pathway comparators.</b> Canonical RAS hotspots were missense mutations at codons 12, 13, 61, 117 or 146 of "
  "<i>KRAS</i>, <i>NRAS</i> or <i>HRAS</i>. Broader comparators added hotspot mutations in <i>BRAF</i> (codons 464, 466, 469, "
  "597, 600, 601), <i>MAP2K1</i> (56, 57, 67, 203) and <i>PTPN11</i> (60, 61, 69, 72, 76), and then amplification (+2) of "
  "<i>KRAS</i>, <i>NRAS</i>, <i>BRAF</i>, <i>RAF1</i> or <i>MAP2K1</i>."),
P("<b>Statistics.</b> Associations were tested with two-sided Fisher's exact tests, Cochran–Mantel–Haenszel tests stratified by "
  "HR status, and logistic regression adjusting for sequencing panel, log non-NF1/non-TP53 mutation count, HR status and "
  "lobular histology. Because <i>PPM1D</i> is not covered by IMPACT341 (its copy number is zero-filled for those samples), "
  "PPM1D analyses were restricted to patients with an IMPACT410/468 sample (n = 1,384). Overall survival was analysed with a "
  "Cox model using delayed entry at first sequencing to account for left truncation, adjusting for HR status, metastatic "
  "sampling and <i>TP53</i>. Analyses used Python (pandas, SciPy, statsmodels). All code and outputs are in the accompanying "
  "Jupyter notebook (see Data and code availability)."),
P("<b>Independent review.</b> After the initial analysis, every numerical claim was re-derived from raw data and every "
  "external claim was checked against primary sources by a separate automated review, and key corrections were "
  "spot-checked by the author (see Use of AI tools). Corrections from that review are incorporated throughout.")]

# ---- Results
story += [P("3. Results", "h1"),
P("3.1 The original NF1–PPM1D signal was a single record", "h2"),
P("In the patient driving the NF1–PPM1D pair, both 'fusions' are one structural-variant record: a junction annotated as a "
  "~29 Mb deletion from <i>NF1</i> intron 32 to an intergenic point ~39 kb upstream of <i>PPM1D</i>, listed once under each "
  "gene. Segmented copy number showed no loss across the interval; the NF1 breakpoint lies at the edge of a focal gain in an "
  "<i>ERBB2</i>-amplified tumour, suggesting one junction of a complex 17q rearrangement. The RAD51C–PPM1D pair had the same "
  "structure. These pairs therefore reflect double counting, not two independent alterations, so the original "
  "co-occurrence claim is not supported."),
P("3.2 NF1 loss-of-function is uncommon but larger than the RAS-mutant group", "h2"),
P("NF1-LoF was present in 59 of 1,756 patients (3.4%): 48 through truncating mutations, 3 through deep deletion and 8 through "
  "structural variants alone (strict definition: 51 patients, 2.9%). A further 33 patients had NF1 missense or in-frame "
  "variants only. All 57 NF1 truncations occurred without an NF1 copy-number call (median variant allele fraction 0.27); 23% "
  "had an allele fraction below half the sample maximum, and only 5 patients carried two truncations in one sample. Biallelic "
  "loss, which is required for full RAS activation, is therefore confirmed for only a minority of patients."),
P("None of the 59 NF1-LoF patients carried a canonical RAS hotspot mutation, which was found in 15 patients (0.9%; 12 KRAS, 3 "
  "HRAS). The size of this 'eligibility gap' depends on the comparator (Figure 2): 3.9:1 against RAS hotspots, 2.6:1 after "
  "adding BRAF/MAP2K1/PTPN11 hotspots (4 overlapping patients), and 1.1:1 after adding pathway amplifications (6 overlapping). "
  "Twelve of the 59 NF1-LoF patients were also <i>ERBB2</i>-amplified.")]
figure(f"{FIG}/fig1_pathway.png",
       "<b>Figure 1.</b> Direct and indirect activation of RAS. Activating RAS mutations lock RAS in the GTP-bound state directly. "
       "Loss of NF1, the RAS GTPase-activating protein, leaves wild-type RAS in the GTP-bound state without a RAS mutation. "
       "Daraxonrasib binds the active GTP-bound state of both mutant and wild-type RAS, so in principle it addresses both routes.",
       width=6.2)
figure(f"{FIG}/fig2_gap.png",
       "<b>Figure 2.</b> NF1-LoF patients compared with RAS-pathway driver alterations under three comparator definitions. Bars show "
       "patients with NF1-LoF but no comparator alteration (blue) and patients with a comparator alteration but no NF1-LoF (orange); "
       "the ratio and number of overlapping patients are shown at right. NF1-LoF clearly exceeds RAS hotspot mutations, but not "
       "the full set of pathway alterations.", width=6.3)

story += [P("3.3 Clinical context", "h2"),
P("NF1-LoF frequency by receptor subtype and sampling is shown in Figure 3. Crude frequency was higher in patients with a "
  "metastatic sample (4.3% vs 2.4%; OR 1.87, 95% CI 1.08–3.23), but this was confounded by sequencing panel, which differs "
  "sharply in its share of metastatic samples (23% on IMPACT468 vs ~63% on the other panels). After adjustment for panel and "
  "mutation burden the association was not significant (OR 1.16, 0.63–2.15; Table 1)."),
P("Within HR+ tumours, NF1-LoF co-occurred with <i>TP53</i> mutation (23 of 45 NF1-LoF patients; crude OR 2.79), and this "
  "persisted after full adjustment (OR 2.45, 1.32–4.55, p = 0.004). Among 788 HR+ patients with a metastatic sample, none of the "
  "30 with NF1-LoF had an <i>ESR1</i> missense mutation, although 128 of these 788 patients were ESR1-mutant (about 5 "
  "overlaps expected; Fisher p = 0.009). This mirrors the published mutual exclusivity of MAPK-pathway and ESR1 alterations in "
  "endocrine-resistant disease [2]. Because this cohort is the same one analysed in that report, our result is a "
  "re-derivation with a different NF1 definition rather than an independent replication.")]
table([["Model", "Odds ratio (95% CI)", "p"],
       ["Metastatic sample → NF1-LoF, crude", "1.87 (1.08–3.23)", "0.025"],
       ["  + sequencing panel", "1.53 (0.85–2.76)", "0.15"],
       ["  + panel + mutation burden", "1.16 (0.63–2.15)", "0.63"],
       ["  + panel + burden + HR status + lobular histology", "1.20 (0.65–2.21)", "0.57"],
       ["TP53 → NF1-LoF within HR+, crude", "2.79 (1.54–5.06)", "&lt;0.001"],
       ["TP53 → NF1-LoF within HR+, fully adjusted", "2.45 (1.32–4.55)", "0.004"]],
      [3.6, 1.6, 0.8],
      "<b>Table 1.</b> Logistic models for NF1-LoF. The TP53 association is robust to adjustment; the metastatic enrichment is not.")
figure(f"{FIG}/fig3_subtype.png",
       "<b>Figure 3.</b> Percentage of patients with NF1-LoF by overall receptor subtype and whether any sequenced sample was a "
       "metastasis (unadjusted). Labels show altered/total patients. The HR−/HER2+ metastatic group is small (n = 36).", width=6.3)

story += [P("3.4 No NF1–PPM1D co-alteration and no independent survival association", "h2"),
P("Restricted to patients sequenced on panels covering <i>PPM1D</i>, NF1-LoF and PPM1D gain (amplification or truncating "
  "mutation) overlapped in 2 patients (OR 0.78, exact 95% CI 0.09–3.10; HR-stratified CMH OR 0.85, p = 0.83). The test is "
  "underpowered and cannot exclude a moderate positive association, but it provides no support for the originally proposed "
  "NF1–PPM1D subgroup."),
P("In 1,747 patients with 382 deaths, NF1-LoF was not independently associated with overall survival (adjusted HR 1.05, "
  "0.64–1.71; unadjusted HR 1.53, 0.94–2.48). With 17 deaths among NF1-LoF patients this analysis is underpowered.")]

# ---- Discussion
story += [P("4. Discussion", "h1"),
P("Daraxonrasib might work in breast cancers that have lost NF1. The drug targets the same switch NF1 normally controls, and "
  "it inhibits that switch whether or not it is mutated. NF1-LoF is the most common alteration at the RAS node itself in this "
  "cohort, roughly four times as common as RAS hotspot mutations, and these patients would be excluded from trials that enrol "
  "on RAS mutation. Its co-occurrence with <i>TP53</i> and exclusivity with <i>ESR1</i> in HR+ disease suggest that the most "
  "relevant patients have endocrine-resistant metastatic disease, consistent with prior work [2–4]."),
P("The evidence for the hypothesis is uneven. Each mechanistic link is established: NF1 is the RAS GTPase-activating protein "
  "[1]; daraxonrasib inhibits wild-type RAS-GTP [5, 6]; and it is clinically active in a RAS-driven cancer [7]. Preclinical "
  "data are supportive: the related tool compound RMC-7977 was active in NF1-associated tumour models [9], and NF1-null "
  "tumours depend on upstream RAS cycling [10]. Three lines of evidence point the other way. First, although the FDA label is not "
  "restricted by genotype, more than 90% of RASolute 302 patients had RAS G12 mutations, so the non-G12 and RAS-wild-type "
  "subgroups were small and underpowered. They did not show a clear progression-free survival benefit, and the ESMO guideline "
  "update recommends the drug for RAS G12-mutant disease only [11]. The evidence in RAS-wild-type tumours is therefore weak "
  "because it is sparse, not because a large trial was negative. Second, truncating NF1 mutations were among the "
  "alterations acquired at progression on daraxonrasib in pancreatic cancer [12], suggesting NF1 loss can be a route of escape "
  "rather than sensitivity. Third, selecting tumours on NF1 mutation alone has performed poorly for downstream MAPK "
  "inhibition: trametinib produced an objective response rate of 4.3% in NCI-MATCH arm S1 [13]."),
P("Two further considerations shape how the hypothesis could be tested. Because neurofibromin also co-represses oestrogen "
  "receptor-α independently of RAS [4], RAS(ON) inhibition alone would not reverse all effects of NF1 loss in HR+ disease, and "
  "combination with a selective oestrogen receptor degrader is the more rational design, as in preclinical MEK-inhibitor "
  "studies [3, 4]. The population is also small: only 25 patients here (1.4%) were HR+/HER2−, NF1-LoF and had a metastatic "
  "sample, and an NF1-selected breast trial of fulvestrant ± binimetinib (ComboMATCH EAY191-N2, NCT05554354) closed for slow "
  "accrual [14]. A practical first step is therefore preclinical: testing daraxonrasib, alone and with fulvestrant, in "
  "NF1-deficient ER+ breast cancer models, ideally comparing biallelic with heterozygous loss."),
P("RAS(ON) inhibition has since been evaluated preclinically in this setting. Lloyd et al. [15] knocked NF1 out of the HR+ "
  "lines MCF7 and T47D and studied an NF1-mutant HR+/HER2− organoid taken after progression on a CDK4/6 inhibitor: NF1 loss "
  "induced both MAPK and PI3K signalling, and blockade of RAS or AKT, but not of MEK or ERK, reversed the resistance. That "
  "supports the combination proposed here, with CDK4/6 blockade alongside endocrine therapy, in engineered knockouts and "
  "one NF1-mutant organoid. It leaves untested the single-hit truncations and structural-variant-only calls that make up most of this cohort, "
  "and the triple-negative and HER2+ disease their study excluded."),
P(orthogonal.paragraph_text()),
P("<b>Limitations.</b> (1) Single cohort with targeted panel sequencing, which cannot detect non-genetic NF1 inactivation. "
  "(2) Zygosity is uncertain for most NF1 truncations. (3) Most NF1 structural variants are annotated as of undetermined "
  "functional significance, and 3 of 8 structural-variant-only cases occurred in ERBB2-amplified tumours. (4) No treatment "
  "history is available, so endocrine resistance is inferred. (5) The comparison literature [2] derives from the same cohort. "
  "(6) No drug-response data were analysed; this study characterises a population and does not show efficacy. (7) Drug and "
  "trial status are current as of December 2026."),
P("<b>Conclusion.</b> NF1 loss-of-function defines a small, RAS-mutation-negative breast cancer population in which wild-type "
  "RAS is plausibly active. Daraxonrasib's mechanism makes these patients a rational candidate population for RAS(ON) "
  "inhibition, probably combined with endocrine therapy and CDK4/6 blockade [15], but no clinical trial has tested it and "
  "current clinical evidence in RAS-wild-type tumours is weak. It is a reasonable idea to test, not a treatment option.")]

# ---- Back matter
story += [P("Data and code availability", "h1"),
P("All data are public (cBioPortal, breast_msk_2018). The full analysis, including code, outputs and the independent review, "
  "is available at https://github.com/mentatpsi/RandomizedCancerGenomics (notebook: "
  "<i>NF1 Indirect RAS Activation and Daraxonrasib.ipynb</i>; this manuscript's figures: <i>preprint/build_preprint.py</i>). " + orthogonal.availability_text()),
P("Use of AI tools", "h1"),
P("The analysis code, figures and manuscript text were drafted with Claude (Anthropic), an AI assistant, under the author's "
  "direction. A separate AI review agent independently re-derived every reported number from the raw data, tested "
  "robustness to alternative analysis choices, and checked clinical and drug claims against primary sources; its corrections "
  "are incorporated. The author verified key results and corrections and takes full responsibility for the content."),
P("Competing interests and funding", "h1"),
P("The author declares no competing interests and received no funding for this work. This manuscript presents a research "
  "hypothesis and is not medical advice."),
P("Acknowledgements", "h1"),
P("This work extends a data-science project begun in the Boston University CS 677 course. The author thanks the patients and "
  "investigators who contributed to the MSK-IMPACT cohort and cBioPortal for making the data public.")]

refs = [
 "Ratner N, Miller SJ. A RASopathy gene commonly mutated in cancer: the neurofibromatosis type 1 tumour suppressor. <i>Nat Rev Cancer</i>. 2015;15:290–301.",
 "Razavi P, et al. The genomic landscape of endocrine-resistant advanced breast cancers. <i>Cancer Cell</i>. 2018;34:427–438.",
 "Pearson A, et al. Inactivating NF1 mutations are enriched in advanced breast cancer and contribute to endocrine therapy resistance. <i>Clin Cancer Res</i>. 2020;26:608–622.",
 "Zheng ZY, et al. Neurofibromin is an estrogen receptor-α transcriptional co-repressor in breast cancer. <i>Cancer Cell</i>. 2020;37:387–402.",
 "Holderfield M, et al. Concurrent inhibition of oncogenic and wild-type RAS-GTP for cancer therapy. <i>Nature</i>. 2024;629:919–926.",
 "Jiang J, et al. Translational and therapeutic evaluation of RAS-GTP inhibition by RMC-6236 in RAS-driven cancers. <i>Cancer Discov</i>. 2024;14:994–1017.",
 "O'Reilly EM, Wainberg ZA, Hendifar AE, et al.; RASolute 302 Trial Investigators. Daraxonrasib or chemotherapy in previously treated metastatic pancreatic cancer. <i>N Engl J Med</i>. 2026. doi:10.1056/NEJMoa2605555 (PMID 42223072).",
 "US Food and Drug Administration. FDA approves daraxonrasib for metastatic pancreatic adenocarcinoma. 26 August 2026. <link href=\"https://www.fda.gov/drugs/resources-information-approved-drugs/fda-approves-daraxonrasib-metastatic-pancreatic-adenocarcinoma\" color=\"#1a4f9c\">https://www.fda.gov/drugs/resources-information-approved-drugs/fda-approves-daraxonrasib-metastatic-pancreatic-adenocarcinoma</link>",
 "Bai RY, Xu M, Lu Y, Liu J, Staedtke V. Pan-RAS inhibitor RMC-7977 is efficacious in treating NF1-related tumors. <i>Neuro-Oncol Adv</i>. 2025. doi:10.1093/noajnl/vdaf065.",
 "Nichols RJ, et al. RAS nucleotide cycling underlies the SHP2 phosphatase dependence of mutant BRAF-, NF1- and RAS-driven cancers. <i>Nat Cell Biol</i>. 2018;20:1064–1073.",
 "ESMO Guidelines Committee. ESMO Guidelines Express Update: daraxonrasib in metastatic pancreatic ductal adenocarcinoma (2026); and RASolute 302 genotype subgroup analysis, ESMO Congress 2026.",
 "Aronchik I, et al. Acquired resistance to the RAS(ON) multi-selective inhibitor daraxonrasib guides rational combination therapy strategies in pancreatic cancer. <i>Nat Med</i>. 2026. <link href=\"https://www.nature.com/articles/s41591-026-04537-w\" color=\"#1a4f9c\">https://www.nature.com/articles/s41591-026-04537-w</link>",
 "Wisinski KB, et al. Trametinib in NF1- and GNA11/GNAQ-mutated tumors: NCI-MATCH (EAY131) subprotocols S1 and S2. <i>JCO Precis Oncol</i>. 2023 (PMID 37053535).",
 "ComboMATCH EAY191-N2: fulvestrant with or without binimetinib in NF1-altered HR+ metastatic breast cancer. ClinicalTrials.gov NCT05554354 (terminated for slow accrual, 2025).",
 "Lloyd MR, Chica-Parrado R, Weipert CM, et al. A bedside-to-bench translational analysis of NF1 alterations and CDK4/6 inhibitor resistance in hormone receptor-positive metastatic breast cancer. <i>eBioMedicine</i>. 2025;118:105828. doi:10.1016/j.ebiom.2025.105828.",
]
story.append(P("References", "h1"))
for i, r in enumerate(refs, 1):
    story.append(P(f"{i}. {r}", "ref"))

# ---- Page template with running footer
def footer(c, doc):
    c.saveState(); c.setFont("TNR-I", 8); c.setFillColor(colors.HexColor("#52514e"))
    c.drawString(inch, 0.55 * inch, "Preprint, not peer reviewed. Not medical advice.")
    c.drawRightString(letter[0] - inch, 0.55 * inch, str(doc.page)); c.restoreState()
doc = BaseDocTemplate(OUT, pagesize=letter, leftMargin=inch, rightMargin=inch, topMargin=0.9 * inch, bottomMargin=0.9 * inch,
                      title="NF1 loss-of-function as a candidate population for RAS(ON) inhibition in breast cancer",
                      author="Shay Maor")
doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")],
                                   onPage=footer)])
doc.build(story)
print("wrote", OUT)
