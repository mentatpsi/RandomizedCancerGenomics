# Pre-specification — v2 multi-cohort replication

Written **before** any v2 test statistic or p-value was computed. Committed ahead of the
analysis scripts so the record is auditable. Anything added after seeing results is marked
post hoc in the results tables and in the manuscript.

## 1. PI3K/AKT transcriptional signature (TCGA BRCA and METABRIC)

**Chosen, before computing:** `HALLMARK_PI3K_AKT_MTOR_SIGNALING` (MSigDB systematic name
M5923, Liberzon et al. 2015, PMID 26771021), downloaded from the MSigDB primary endpoint and
hashed into `results/signature_definitions.json`.

**Why this one, and only this one.** The motivating observation is from Lloyd et al.
(*eBioMedicine* 2025): in NF1-knockout luminal models, NF1 loss raised both MAPK and PI3K
output, and AKT blockade — but not MEK or ERK blockade — reversed CDK4/6-inhibitor
resistance. Our existing 10-gene RAS/MAPK signature reads only the MAPK arm, so a flat luminal
result may reflect an unmeasured arm rather than no effect. Testing that requires exactly one
PI3K/AKT readout chosen in advance.

HALLMARK was selected over a bespoke published breast-cancer signature because: it is version
controlled and retrievable from a primary source, so the exact gene list is verifiable and
hashable; it is curated to be non-redundant across hallmark sets; and it requires no judgement
calls from us about which genes to include. Its known weakness is recorded here in advance: it
is a *pathway membership* set, not a pure transcriptional-output set like the 10-gene MAPK
signature, so it is a noisier readout of pathway activity. That weakness is a reason to
interpret a null cautiously, not a reason to swap signatures afterwards.

**Rule, fixed in advance:** exactly one PI3K/AKT signature is tested. If the result is null,
it is reported as null. No second signature will be tried, and no gene-level subsetting of
HALLMARK will be reported as a headline result. Any exploratory follow-up is labelled post hoc.

**Scoring:** identical to the existing RAS/MAPK procedure — per-gene Z-score across analysed
tumours, then the mean Z across signature genes present in the expression matrix. Genes absent
from the matrix are dropped and their number recorded.

## 2. CCND1-dropped MAPK signature

The 10-gene RAS/MAPK signature contains `CCND1`, which is directly oestrogen-regulated and
amplified in ~15% of luminal breast cancers. In a PAM50-stratified comparison this risks
reading ER biology rather than MAPK output. **Pre-specified check:** rerun the identical
analysis with the 9 remaining genes. This is a robustness check on an existing result, not a
new hypothesis. Both the 10-gene and 9-gene results are reported side by side regardless of
which is more favourable.

## 3. Strata and multiple testing

- TCGA PAM50 strata tested: `Basal`, `Her2`, `LumA`, `LumB` (`Normal` and `Unknown` excluded in
  advance for insufficient n, matching v1).
- METABRIC strata: ER/PR/HER2 status, PAM50 / 3-gene subtype, and IntClust. Any stratum with
  fewer than 3 NF1-deficient tumours is excluded **before** testing and the exclusion recorded.
- Benjamini–Hochberg correction is applied across the strata within each signature family.
  Overall (unstratified) comparisons are single uncorrected tests, labelled as such.
- IntClust `IC1` (17q23/PPM1D), `IC5` (17q12/ERBB2) and `IC10` (Basal-like) are named in
  advance as the clusters of interest, because they bear directly on claims v1 already makes.
  They are still corrected across all tested clusters.

## 4. Directional expectations, recorded in advance

So that a null is legible as a null rather than reframed afterwards:

1. NF1 mRNA is **lower** in genomically NF1-deficient tumours (sanity check; v1 confirmed in TCGA).
2. The RAS/MAPK signature is **higher** in NF1-deficient tumours, most clearly in Basal-like.
3. If Lloyd et al. generalises, the PI3K/AKT signature is **higher** in NF1-deficient luminal
   tumours, where the MAPK signature was flat. A null here weakens, and does not support, the
   explanation offered in the v6 Discussion for the flat luminal MAPK result.
4. METABRIC is a primary-tumour cohort, so `ESR1` mutation prevalence is expected to be very
   low and the v1 ESR1-exclusivity test is expected to be underpowered there.

## 5. Zygosity

The MSK-IMPACT discrete CNA matrix is the v1 basis for biallelic calls. Segment log-ratios are
a *sensitivity* readout only. Any statement about shallow loss must be reported against two
baselines fixed in advance: the same sample's own chromosome-17 and genome-wide weighted
log-ratio, and the distribution in samples with no NF1 alteration. Raw "fraction with negative
log-ratio" is not reportable on its own, because a cohort-wide negative shift would produce it.

## 6. Cohort independence and double-counting

`breast_msk_2018` (v1 baseline) and `msk_chord_2024` are both MSK internal cohorts and overlap
by construction. They are **never pooled**. `breast_msk_2018` remains the untouched v1 audit
cohort, and is the only cohort used for the legacy one-gene-per-row fusion-format SV-collapse
audit. `msk_chord_2024` is labelled throughout as an **expanded, overlapping internal MSK
cohort**, never as independent external replication.

Genuinely independent cohorts, in the sense that they share no sequencing centre with the v1
baseline: TCGA BRCA, METABRIC, DepMap 24Q4, and `brca_mbcproject_2022`.

External multi-centre panel replication (AACR Project GENIE) was considered and **dropped**
for third-party data-access reasons, not because of any result. No GENIE data was ever
downloaded or analysed.

## 7. New-cohort pre-specification (msk_chord_2024, brca_mbcproject_2022)

Fixed before any test statistic was computed in either study:

1. NF1-LoF uses the **same Eq. 3 definition** as v1 (truncating, deep deletion, SV), with the
   same strict variant and the same clonality proxy. No cohort-specific redefinition.
2. The same three signatures as TCGA/METABRIC, unchanged: 10-gene RAS/MAPK, 9-gene
   CCND1-dropped, and the single pre-specified HALLMARK PI3K/AKT set.
3. Treatment-exposure strata in `msk_chord_2024` are defined by **temporal ordering against the
   sample collection date**: exposed before sampling, naive at sampling, or unknown timing.
   Unknown is reported separately and never merged with either. Treatment started *after*
   sampling is never read as resistance present at sampling.
4. Any stratum with fewer than 10 NF1-altered samples is reported as **underpowered
   directional corroboration** with exact counts and nonparametric descriptives, never as
   formal replication.
5. ctDNA/blood samples are never pooled with solid-tissue samples without reporting both
   denominators separately.
