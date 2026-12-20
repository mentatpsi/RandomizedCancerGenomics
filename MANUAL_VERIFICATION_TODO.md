# Manual verification queue

Items that could not be verified from data on hand or from a primary source during the v2
audit. Nothing in this list has been filled in from memory, and nothing depending on an open
item has been written into the manuscript as fact.

Status key: **OPEN** = needs a human; **CLOSED** = resolved during the v2 peer review, kept
for the record because the earlier entry asserted the information was unobtainable;
**VERIFIED** = closed during the v2 audit itself.

---

## OPEN

### 1. MSK-IMPACT panel capture sizes in Mb — **CLOSED, and the earlier search was wrong**
`misc_data/data_gene_panel_impact*.txt` does carry a capture footprint: each file has a
`number_of_profiled_coding_base_pairs:` line, which the earlier search missed because it looked
for a BED or interval file and for the string "Mb". Read from those files:

| Panel | `number_of_profiled_coding_base_pairs` | Mb |
|---|---|---|
| IMPACT341 | 901,587 | 0.902 |
| IMPACT410 | 1,021,743 | 1.022 |
| IMPACT468 | 1,156,473 | 1.156 |

These are **coding** footprints, which is why they are smaller than the 0.98 / 1.06 / 1.22 Mb
figures circulating secondhand; those figures are not reproduced from any file here and are not
used. IMPACT505 (`msk_chord_2024`) has no definition file in this repository, so its footprint
is still unknown.

- Now in `audit_sensitivity_msk.py`, which records them in `results/sens_metadata.json` under
  `panel_capture_mb` with their source. Burden stays normalised per **gene assayed** as the
  primary definition — it is the quantity the models were specified on — with per-Mb available
  as a sensitivity.
- The conclusion was never at risk either way: the metastatic-enrichment odds ratio moves only
  from 1.16 to 1.28 across every burden definition tried, and stays null throughout.

### 2. IMPACT468 gene list contains 469 unique symbols
`misc_data/data_gene_panel_impact468.txt` lists **469** unique, non-duplicated gene symbols
despite the panel's name. Verified not to be a parsing artefact (469 tokens, 469 unique, no
duplicates, no malformed entries). This is a property of the source file as distributed, not
of our parsing.

- To close: confirm against the official MSK panel definition whether the published "468"
  excludes one gene (for example a control or a non-coding target), and add a footnote.

### 3. Zenodo v6 version DOI
The v6 deposit has not been made, so its version DOI does not exist yet. Both manuscripts cite
only the **concept DOI** `10.5281/zenodo.24753412`, which is correct and needs no rebuild when
v6 is minted.

- To close: after depositing v6, record its version DOI in the comment in `preprint/orthogonal.py`.
- (Refs 7 and 33 are no longer open: the verified citations recorded below were applied to the
  bibliography on 2026-12-20, so the queue and the manuscript now agree.)

### 4. MSK-IMPACT per-panel capture sizes — **CLOSED, see item 1**
This duplicated item 1 and is closed by the same finding: the footprints are in the panel
definition files under `number_of_profiled_coding_base_pairs` (0.902 / 1.022 / 1.156 Mb), the
secondhand 0.98 / 1.06 / 1.22 Mb figures are not used, and IMPACT505 remains unknown. The
optional per-Mb sensitivity is now computable and the burden-adjusted models are unchanged by
it.

The IMPACT468 / 469-symbol discrepancy is **not** closed by this and stays open as item 2.

### 5. NCCN guideline status for daraxonrasib
A secondary source states NCCN Pancreatic Adenocarcinoma v4.2026 added a second-line
daraxonrasib recommendation. **Not verified against NCCN** and **not cited anywhere** in the
manuscript. Listed only so it is not mistaken for an oversight.

---

## VERIFIED during this audit

| Item | Outcome |
|---|---|
| Ref 7 — O'Reilly, RASolute 302 | **N Engl J Med. 2026;395(4):325–337**, PMID 42223072, first pub 2026-05-31. Abstract states "A total of 500 patients, including 91.8% with RAS G12 mutations" — the manuscript's ">90% G12" claim is correct. No separate RAS-wild-type efficacy result is reported, so the manuscript's "too small to show clear benefit" wording is fair. Volume/issue/pages should be added to the reference. |
| Ref 8 — FDA approval page | URL live (HTTP 200, no redirect). Page states approval "On August 26, 2026", for adults with metastatic pancreatic adenocarcinoma after ≥1 prior systemic therapy or who are not candidates for multiagent therapy. Matches the manuscript. |
| Ref 19 — Aronchik, acquired resistance | **Nat Med. 2026;32(8):2865–2877**, doi:10.1038/s41591-026-04537-w, PMID 42581230, PMCID PMC13472880. Full text confirms "truncating mutations in *NF1* (2 of 44; 4%)" among alterations acquired at progression. Claim supported; consider adding "2 of 44" since the paper's "acquired" means absent from pretreatment ctDNA, not confirmed de novo. |
| Ref 33 — ESMO guideline | Previously a vague placeholder. Now verified: **Conroy T, Ducreux M, ESMO Guidelines Committee. ESMO Clinical Practice Guideline Express Update on daraxonrasib in the treatment of metastatic pancreatic cancer. *Ann Oncol*. 2026;37(11):1463–1466.** doi:10.1016/j.annonc.2026.08.003, PMID 42617733, published 2026-08-19. Recommends daraxonrasib for RAS **G12-mutated** disease, ECOG PS 0–1 [I, A]. The reference should be replaced with this. |
| Ref 35 — ComboMATCH EAY191-N2 | NCT05554354 confirmed **TERMINATED**, reason "Other - slow accrual"; target enrolment 95; actual primary completion 2025-04-04. Matches the manuscript. |
| **New citation — Zheng et al. 2025** | **Zheng ZY, Chen A, Jaehnig EJ, … Chang EC. NF1-depleted ER+ breast cancers are differentially sensitive to CDK4/6 inhibitors. *Sci Transl Med*. 2025;17(813):eadq5492.** doi:10.1126/scitranslmed.adq5492, PMID 40864686, PMCID PMC12697068, published 2025-08-27. Same first author as existing ref 21 (Zheng, *Cancer Cell* 2020). See the Phase 4 summary: this paper points **opposite** to Lloyd et al. and bears directly on our METABRIC zygosity result. |
| Eq. 11 risk-set convention | Probed `statsmodels` PHReg empirically with a synthetic left-truncation fixture: the log partial likelihood matches the **e_j ≤ t ≤ T_j** convention exactly (subject entering at an event time IS in the risk set). The manuscript's current `e_j < t ≤ T_j` is **wrong** and should be corrected. Affects the 4 tie-entry patients. |
| PDF glyph / text-layer audit | No missing-glyph markers in either PDF. `±`, `≤`, `≥`, `×`, `θ`, `ρ`, `δ`, `π`, `−`, en/em dashes all render. No `PPMID`, `RAFI`, or `NFI` OCR substitutions. Underscored paths extract intact. Algorithm 1 extracts as clean readable pseudocode. **The reported "logit typo in Eq. 10" does not reproduce** — the equation image reads `logit Pr(L_p = 1) = …` correctly. `∖` appears only inside equation images, which is intended. |
| Zenodo DOI consistency | Concept DOI `10.5281/zenodo.24753412` and v5 version DOI `10.5281/zenodo.25408724` both resolve (HTTP 200). Concept DOI used consistently in `README.md` and `preprint/orthogonal.py`; version DOI appears only in a code comment. No mismatch. |
| METABRIC platform masking | My "profiled-flag" intersection gives 2,097 samples with both mutation and CNA data; the portal's own `brca_metabric_cnaseq` list gives 2,051. Mine is a strict superset (46 extra, 0 missing). The profiled flag is the correct masking semantic (profiled-but-unaltered is wild type, not missing), so it is used; the difference is documented in `results/metabric_metadata.json`. |

| **Ref 6 — Jiang, RMC-6236** | Original confirmed: *Cancer Discov*. 2024;14(6):994–1017, doi:10.1158/2159-8290.CD-24-0027, PMID 38593348. A **published correction exists** and is now cited: doi:10.1158/2159-8290.CD-25-1519, posted 2025-10-06 (PMC12498095). Its content, per the notice: a compositor **duplicated LXFA2250** in Figure 3A, misaligning the NSCLC xenograft model names, **and** the notice restores omitted assay-format wording in the Methods "Cell Panel" section — so this is not a figure-only correction. The correction's own volume/issue/page could not be confirmed from the records retrieved, so the citation carries year and DOI only. |
| **Ref 18 — Bai, RMC-7977 in NF1 tumours** | Title, journal and DOI confirmed (doi:10.1093/noajnl/vdaf065); volume 7 (2025) supported, eLocator vdaf065 certain from the DOI. **Issue number not confirmed** and therefore not printed. The author list could not be verified from the records retrieved — the paper appears as an OUP advance article, and senior author V. Staedtke died in March 2025, so the final author line may differ. |
| **Ref 20 — Wisinski, NCI-MATCH trametinib** | Confirmed: *JCO Precis Oncol*. 2023;7:e2200421, doi:10.1200/PO.22.00421, PMID 37053535. The manuscript's 4.3% objective response rate is the **arm S1 (NF1) figure**: 2 partial responses among the 46 NF1-mutant patients who started therapy, 90% CI 0.8–13.1. Neither document prints a fraction, so no denominator is exposed; 2/50 would have been the wrong one (50 is S1 + S2 combined). |
| **Ref 32 — Lloyd, NF1 and CDK4/6i resistance** | Confirmed exactly as printed: *eBioMedicine*. 2025;118:105828, doi:10.1016/j.ebiom.2025.105828. |
| **Refs 1, 5, 9, 10, 21, 24, 34, 36** | Title, journal, volume and pages confirmed as printed against PubMed/Crossref records: Cheng 2015 (17:251–264), Holderfield 2024 (629:919–926), Ratner & Miller 2015 (15:290–301), Razavi 2018 (34:427–438), Zheng 2020 (37:387–402), Brown 2022 (8:287–291), Pearson 2020 (26:608–622), Nichols 2018 (20:1064–1073). |

### 6. `tcga_brca_nf1_orthogonal.parquet` in git history — your decision
`additional_analysis/orthogonal_cache/tcga_brca_nf1_orthogonal.parquet` held 1,082 per-sample
rows keyed by TCGA barcode and was committed in **`c8c5a42`** ("additional discoveries"), before
the hygiene rule existed. It has been **untracked** going forward and the cache directory is now
git-ignored, so it will not be committed again.

It remains reachable in history at `c8c5a42`. Removing it would require rewriting published
history, which has not been done and should not be done without a deliberate decision.

Context for that decision: TCGA barcodes are public, de-identified research identifiers and the
derived columns (expression, PAM50, mutation flags) are all open-access TCGA values, so this is a
policy violation of the repository's own aggregate-only rule rather than a disclosure of private
data.

- To close: decide whether to (a) accept it as-is given the data are public and open-access,
  (b) rewrite history to purge the blob, or (c) leave history and note the exception in the
  manuscript's data-availability statement.
