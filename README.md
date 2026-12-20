# *NF1* loss and wild-type RAS activation in breast cancer — a multi-cohort reanalysis

This repository holds a reproducible computational-oncology study asking whether *NF1*
loss-of-function defines a RAS-mutation-negative breast cancer population with a rationale for
RAS(ON) inhibition, and what the available public data can and cannot establish about it. The
analysis spans six cohorts — `breast_msk_2018`, TCGA BRCA, DepMap 24Q4, METABRIC, the expanded
and overlapping internal `msk_chord_2024`, and `brca_mbcproject_2022` — with pre-specified
signatures, panel-aware masking, and explicit separation of replication from corroboration.
Results are written up in
[`NF1_RAS_Computational_Methods_Preprint.pdf`](preprint/NF1_RAS_Computational_Methods_Preprint.pdf)
and a two-page
[`NF1_RAS_Clinical_Summary.pdf`](preprint/NF1_RAS_Clinical_Summary.pdf), both emitted from the
same computed state by `preprint/build_compbio.py`, so they cannot report different numbers.
The repository also serves as a worked example of disciplined agentic engineering applied to
research — every statistic is generated from data rather than transcribed, and the verification
log below records what that process caught and changed.

## Key Research Takeaways for Comp-Bio & Wet-Lab Readers

- **Targeted panels systematically understate *NF1* zygosity.** MSK-IMPACT supports biallelic
  loss in a small minority of carriers, but METABRIC's SNP6.0 arrays show most *NF1* truncations
  sit on a hemizygous segment — measured against an explicit cohort baseline, not against zero.
  Panel-derived zygosity is an assay readout, not a biological finding.
- **The preclinical literature is not settled.** Lloyd et al. (2025) find *NF1*-knockout HR+
  models CDK4/6i-**resistant**; Zheng et al. (2025) find *NF1*-low ER+ tumours **more**
  sensitive. The two differ simultaneously in dosage/zygosity, disease stage and treatment
  timing, and whether *NF1* loss is defined by expression or mutation — so no single experiment
  separates the causes, and clinical *NF1* loss matches neither model cleanly.
- **Two headline associations did not survive scrutiny.** An *NF1*–*PPM1D* co-fusion proved to be
  an annotation artefact on a panel that never measured *PPM1D*; metastatic enrichment collapses
  under panel and burden adjustment in **both** MSK cohorts, marking it a design effect. A
  treatment-annotated CDK4/6i analysis in `msk_chord_2024` leans weakly positive but does not
  clearly survive multiplicity correction.
- **Practical QC caveats worth borrowing.** Legacy fusion-format SV tables double-count events;
  genes absent from a panel are silently zero-filled rather than masked; and in
  `brca_mbcproject_2022`, deep-deletion calls track genome-wide aneuploidy and ctDNA specimens
  behave differently from solid tissue — pooling them manufactures associations that reverse once
  split.

<!-- VERIFICATION_LOG:START -->
## Agentic Verification & Revision Log

Auto-generated from `results/` by `preprint/build_readme_log.py`; no value is hand-entered. Each row is an initial claim or issue that verification changed.

| Category | Initial Claim, Assumption, or Issue | Verification Step | Before → After (from `results/`) | Status |
|---|---|---|---|---|
| A. Science | *NF1*–*PPM1D* co-fusion was a headline co-mutation hit | Event-level SV de-duplication (Algorithm 1); checked the breakpoint annotation | 543 SV records → 332 events; the pair rested on one patient, breakpoint ~39 kb upstream of *PPM1D* | `RETRACTED` |
| A. Science | Claimed `msk_chord_2024` was "statistically incompatible" with METABRIC on *NF1*–*PPM1D* | Replaced interval-bound comparison with a ratio-of-odds-ratios / Cochran Q test | CI bound 2.18 vs OR 2.19 "incompatible" → ROR 1.76 (0.70–4.45), Q = 1.44, p = 0.23: **not** heterogeneous | `REFRAMED` |
| A. Science | *NF1*–*PPM1D* co-selection in the baseline cohort | Panel-masked retest at scale, plus exact conditional power | v1 OR 0.78 → `msk_chord_2024` OR 1.24 (0.66–2.18) on 5,050, power 73% at θ=2 | `DOWNGRADED` |
| A. Science | METABRIC's nominal *PPM1D* hit could be read as supporting the retracted pair | Kept it separate; stratified by *ERBB2* and the 17q23 amplicon cluster IC1 | OR 2.19 (q = 0.046) overall, but 5/10 co-occurrences in IC1; outside IC1/IC5 OR 1.60 (p = 0.44) | `REFRAMED` |
| A. Science | *NF1* loss is enriched in metastatic samples | Adjusted for panel composition and per-gene mutational burden in both MSK cohorts | v1 OR 1.87 → 1.16; `msk_chord_2024` 1.33 → 0.95 (0.70–1.28) | `REFRAMED` |
| A. Science | Flat luminal MAPK explained by *NF1* acting through PI3K/AKT instead | Measured the invoked arm with a pre-specified Hallmark PI3K/AKT/mTOR signature | speculation → TCGA LumA Δ +0.020 (p = 0.67, n = 14); METABRIC LumA MAPK Δ -0.052 (p = 0.75, n = 11/662) — flat on both arms | `RETRACTED` |
| A. Science | "Both orthogonal layers point to Basal-like disease" | Reported each layer separately; added the *CCND1*-dropped nine-gene check | one claim → TCGA cohort-wide p = 0.053 → 0.022 without *CCND1*; DepMap q ≥ 0.12 (not subtype-resolved); METABRIC IC10 Δ +0.063, p = 0.95, n = 4 | `REFRAMED` |
| A. Science | Called post-CDK4/6i *NF1* loss an "informative null" because the *ESR1* control fired | Separated pipeline validation from statistical power; added exact CIs and power curves | "informative null" → OR 1.56 (0.86–2.65); power 71% at θ=2. *ESR1* OR 5.87 validates the pipeline only | `REFRAMED` |
| A. Science | HR+/HER2− post-CDK4/6i enrichment read as a positive finding | Stepwise confounder audit, Firth penalization, VIF, BH across pre-specified rows | p = 0.011 → q = 0.032 (0.054 if all rows corrected); prior ET is a negative confounder (1.72 → 2.01) | `DOWNGRADED` |
| B. Cohort QC | *PPM1D* copy number read as measured across all MSK panels | Checked the official panel definitions for gene membership | zero-filled on IMPACT341 → *PPM1D* absent from that panel; all *PPM1D* tests restricted to the covered set (5,050 of 5,368 in `msk_chord_2024`) | `FIXED` |
| B. Cohort QC | Modern one-event-per-row SV format needs no de-duplication | Re-ran Algorithm 1 on `msk_chord_2024`; checked gene-alias splitting (SPOP–PHB/PHB1 in v1) | assumed unnecessary → 1,638 rows → 1,621 events (1.0% collapse), so duplicate-partner and alias rows persist | `FIXED` |
| B. Cohort QC | `msk_chord_2024` treated as independent external replication | Computed the patient-identifier overlap locally, emitting counts only | "independent" → 1,442 of 1,756 v1 patients (82.1%) also in `msk_chord_2024`; labelled expanded and overlapping, never pooled | `REFRAMED` |
| B. Cohort QC | `brca_mbcproject_2022` ctDNA pooled with tissue; GISTIC −2 counted as *NF1*-LoF | Split specimens; held out −2 calls; retested both associations | *ERBB2* OR 2.45 (p = 0.0001199) → 0.75 (p = 1) reversed; *PPM1D* 3.34 (p = 0.0002231) → 2.96 (p = 0.13) underpowered at n11 = 3, not refuted | `FIXED` |
| B. Cohort QC | Stated rule R2 (−2 rate scales with aneuploidy) isolates an *NF1*-specific artefact | Tested the same correlation for every other cached gene in that study | "*NF1*-specific" → ρ = 0.347 does not exceed the background range (-0.240–0.429, n = 8); hold-out now rests on R1 + definitional mismatch | `REFRAMED` |
| B. Cohort QC | Only 8/59 biallelic ⇒ *NF1* loss is mostly monoallelic | Re-measured zygosity on METABRIC SNP6.0 arrays against a cohort hemizygous baseline | 8/59 (assay limit) → 32/42 (76%) truncations on hemizygous segments, OR 9.44, p = 1.3e-11 | `REFRAMED` |
| B. Cohort QC | 87% of truncations on negative-logR segments implies second-allele loss | Measured segment span and compared against unaltered controls before reporting | headline claim → median span 47.6 Mb (2 focal <10 Mb) and 64% of controls also negative; kept as corroboration only | `DOWNGRADED` |
| C. Engineering | Eq. 11 risk set written as `e_j < t ≤ T_j` | Probed `statsmodels` `PHReg.loglike` with a synthetic left-truncation fixture | `e_j < t ≤ T_j` → `e_j ≤ t ≤ T_j`; a subject entering at an event time is in the risk set | `FIXED` |
| C. Engineering | Aggregate-only outputs assumed free of patient-level data | `tests/test_repo_hygiene.py` scanning `results/` and everything git would add | 3 `results/sens_*.csv` held sample IDs (pre-commit) and 8 untracked `orthogonal_cache/` parquets were addable → distributions only; the cached per-sample payloads and the parquet frames derived from them are git-ignored, while two patient-free files in that directory stay tracked deliberately (the MSigDB signature definition and the rendered figure) | `FIXED` |
| C. Engineering | Hygiene test scanning only git-tracked files | Widened to `git ls-files --others --exclude-standard` | tracked-only → also catches untracked-but-addable; found tracked `tcga_brca_nf1_orthogonal.parquet` (1,082 per-sample rows, committed in `c8c5a42`), now untracked and flagged in `MANUAL_VERIFICATION_TODO.md`; history deliberately not rewritten | `BLOCKED` |
| C. Engineering | Capture sizes 0.98 / 1.06 / 1.22 Mb usable for per-Mb burden normalisation | Re-read the panel definitions in `misc_data/` line by line instead of trusting the earlier search | unverified → **found**: each definition carries `number_of_profiled_coding_base_pairs` (0.90 / 1.02 / 1.16 Mb for IMPACT341, IMPACT410, IMPACT468), so the figures quoted secondhand were wrong, not the file; these are coding footprints, not total capture, and IMPACT505 is still absent. Burden stays normalised per *gene assayed* and the per-Mb version is reported as a sensitivity | `FIXED` |
| C. Governance | AACR Project GENIE planned as external multi-centre replication | Reviewed Synapse access terms against passing restricted data through cloud AI inference | planned → omitted; no GENIE data was downloaded or analysed, and the omission is recorded as a governance decision, not a result | `EXCLUDED` |
| D. Literature | Lloyd et al. (2025) read as the settled preclinical position on *NF1* and CDK4/6i | Further primary-source search surfaced a contemporaneous study pointing the other way | one report → Zheng et al. (2025) finds *NF1*-low ER+ tumours **more** CDK4/6i-sensitive; framed across dosage/zygosity, stage/timing and assay-definition axes | `REFRAMED` |

<!-- VERIFICATION_LOG:END -->

## Agentic Research Workflow

- **Pre-specification.** Analyses, gene signatures and underpowered-reporting thresholds were
  fixed in `additional_analysis/PRESPECIFICATION_v2.md` before any v2 p-value was computed.
- **Multi-cohort QC before inference.** Each cohort's schema, panel coverage, specimen types and
  copy-number call behaviour are audited and logged to `results/*_metadata.json` before any
  association is tested; cohorts that overlap are never pooled.
- **Single source of truth.** `preprint/build_compbio.py` recomputes every number from raw data
  and fails the build on drift; both PDFs, `CHANGE_LOG_v2.md` and the log above are generated
  from that one state.
- **Independent adversarial review.** Each revision round is re-derived in a fresh context with
  no memory of the prior reasoning, which is what surfaced several of the retractions above.
- **Hygiene tests.** `tests/test_repo_hygiene.py` blocks raw tables and patient-level identifiers
  from `results/` and from anything git would commit.

Author, biostatistician and wet-lab judgment remain the governing layer: causal inference from
observational cohorts, the reading of underpowered nulls, verification of primary sources, and
the design of experimental follow-up are decisions this pipeline supports but does not make.

## Original course project (first commit 2022-04-28) — Boston University CS 677

An implementation of Machine Learning and Data Science on a Breast Cancer study from Memorial Sloan Kettering Cancer Center from 2018. This project was part of an intensive 7 week Boston University CS 677 course on Data Science Fundamentals. All data was made available on cBioPortal and I've added it here as well. 

## Instructions
Open the Jupyter Notebook (https://github.com/mentatpsi/BCDataScience/blob/main/Final%20Project%20Continued%20Work.ipynb). 

The notebook above was first implemented a few days after deadline as I couldn't put down the problem.

The whole Notebook should be loadable in browser. This can also be downloaded locally but requires installing Python and Jupyter (can be installed through pip install).

## Limitations
Some of the challenges were overcome through reading more manuals on Machine Learning, and recognizing how to inform Python of data types. While it's not perfect, I was able to resolve limitations of over generalization through changing sample difference in class as well.

## Features
In this study we perform relational data analysis, we perform several machine learning algorithms. We end it with creating a contingency table to find association between gene mutations to possibly help visualize relations across gene networks that were discovered in the decision tree step. The Genes choosen to build the contigency table is non-deterministic, running this locally will produce a different set each time. 

## Purpose
The purpose of this analysis was to help researchers with a collection of tools for data science. It contains query functions, dataframes based on clinical outcome, relational data mapping, and more. I have provided some analysis of the genetics based on small research into each gene mutation. My background is Computer Science, with some minor Computational Biology work. I have highlighted as well some genes that have only been present in each outcome.

I hope this serves a greater purpose to help out researchers.


### Algorithms

#### Random Tree Ensemble
A Random Tree Ensemble is a collection of Decision trees with non-deterministic properties designed to prevent over-fitting through random selection of sample training data and feature sets (columns - in our case gene mutations). They construct a decision tree through usuage of information entropy to enhance the gain of information across a decision node. These trees then form a collection of decision makers that vote on a classification together.

#### Neural Network
The neural network used focuses on a logistic regression activation function, which works through passing a linear regression through a sigmoid function to inspire logical classifcation (binary). In the case of activation, it uses this for propagation throughout the Neural network. We attempt to predict survival based on gene mutations.  

#### Naive Bayes
Naive Bayes employs conditional probabilities and Bayes Theorem to determine class. It is called Naive because it employs the notion of independence to determine class which allows for unique mathematical operations not possible in dependence.


### Continuation on May 2026

I implemented Claude Code to determine statistical significance through Permutation Null Model and Fisher Exact Test for co-mutations. Also added Claude analysis leveraging biology research capabilities.



### Orthogonal validation: TCGA BRCA and DepMap (December 2026)

`additional_analysis/audit_orthogonal_tcga_depmap.ipynb` tests the hypothesis from the MSK-IMPACT analysis, that *NF1* loss-of-function activates wild-type RAS in breast cancer and could make it a target for RAS(ON) inhibitors such as daraxonrasib (RMC-6236), in two independent datasets:

| Layer | Data | Result |
|---|---|---|
| MSK-IMPACT (main notebook) | Targeted DNA panel, 1,756 patients | 59 patients (3.4%) *NF1*-LoF, none with a RAS hotspot |
| TCGA BRCA PanCancer Atlas | RNA-seq, 1,074 *RAS*-wild-type tumours | *NF1* mRNA lower in *NF1*-deficient tumours (p = 4×10⁻¹²); RAS/MAPK signature borderline overall (p = 0.053) but clearly raised in Basal-like tumours (BH q = 0.016) |
| DepMap 24Q4 | CRISPR screens, 48 *RAS*-wild-type breast cell lines | 4 *NF1*-deficient lines (3 TNBC) more dependent on *HRAS* and *NRAS* (p = 0.017, 0.039) but not *KRAS*; not significant after correction (q ≈ 0.12–0.13) |

The notebook downloads everything it needs on first run: cBioPortal data through its public API, and the DepMap 24Q4 files (~2.2 GB, MD5-verified) from Figshare. To reproduce:

```bash
cd additional_analysis
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace audit_orthogonal_tcga_depmap.ipynb
cd ../preprint && python build_compbio.py
```

The notebook exports its result tables to `results/orthogonal_*.csv`, which `preprint/build_compbio.py` reads, so re-running the notebook and then the build script keeps the manuscript in sync.

The v2 cohorts come through the cBioPortal API, not the study tarballs. Any `.tar.gz` left in `data_local/cbio/` from an earlier attempt is **not data**: the datahub S3 bucket returns a 243-byte `AccessDenied` XML document for these studies, which the old download path cached under the bundle's filename. `additional_analysis/cbio.py` now checks that an archive opens as a real gzip tarball with the study's own `meta_study.txt` inside before accepting it, and deletes and reports anything that fails. The audits never read those files, so no result depended on them, but a reader reproducing from the bundle path would have been stopped by an opaque `tar` error.

`preprint/build_compbio.py` produces two PDFs from one set of computed values: the full manuscript (`NF1_RAS_Computational_Methods_Preprint.pdf`) and a two-page plain-language summary for clinical readers (`NF1_RAS_Clinical_Summary.pdf`). Because both are generated from the same variables, guarded by the same build-time assertions, they cannot report different numbers.

`preprint/archive/` holds the earlier standalone biology preprint and its build script, superseded in v6 when its content was folded into the main manuscript. It is kept for provenance and is no longer built or maintained.

Archived on Zenodo (concept DOI, all versions): https://doi.org/10.5281/zenodo.24753412
