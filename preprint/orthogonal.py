"""Orthogonal TCGA / DepMap validation text shared by build_preprint.py and build_compbio.py.

Numbers are read from the result tables exported by
additional_analysis/audit_orthogonal_tcga_depmap.ipynb, so re-running that notebook
and then the build scripts keeps the manuscripts in sync with the analysis.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
NOTEBOOK = "additional_analysis/audit_orthogonal_tcga_depmap.ipynb"
ZENODO_DOI = "10.5281/zenodo.24753412"   # concept DOI: covers all versions, resolves to the latest release
# Version DOIs are minted per release by Zenodo (v5: 10.5281/zenodo.25408724). The manuscripts cite the
# concept DOI so they do not need rebuilding each time a new version is deposited.


def _load():
    overall = pd.read_csv(os.path.join(RESULTS, "orthogonal_tcga_overall.csv"))
    pam50 = pd.read_csv(os.path.join(RESULTS, "orthogonal_tcga_pam50.csv")).set_index("PAM50")
    dep = pd.read_csv(os.path.join(RESULTS, "orthogonal_depmap_dependency.csv")).set_index("Gene")
    nf1 = overall[overall.Metric.str.startswith("NF1 mRNA")].iloc[0]
    sig = overall[overall.Metric.str.startswith("RAS/MAPK")].iloc[0]
    return nf1, sig, pam50, dep


def load():
    """Public accessor: (NF1 mRNA row, signature row, PAM50 table, DepMap table)."""
    return _load()


def metadata() -> dict:
    """Cohort counts and NF1-deficient cell-line identities (results/orthogonal_metadata.json)."""
    import json
    with open(os.path.join(RESULTS, "orthogonal_metadata.json")) as fh:
        return json.load(fh)


def signed(x, fmt=".2f"):
    return _signed(x, fmt)


def pfmt(p):
    return _p(p)


def _signed(x, fmt=".2f"):
    return f"{x:+{fmt}}".replace("-", "−")


_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def _p(p):
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"{m}×10<super>{int(e)}</super>".replace("-", "−")
    return f"{p:.3f}"


def paragraph_text() -> str:
    """One Discussion paragraph summarising the orthogonal layers (reportlab mini-HTML)."""
    nf1, sig, pam50, dep = _load()
    b = pam50.loc["Basal"]
    lum_p = min(pam50.loc["LumA", "p_val"], pam50.loc["LumB", "p_val"])
    h, n, k = dep.loc["HRAS"], dep.loc["NRAS"], dep.loc["KRAS"]
    q_min = dep["q_val_BH"].min()
    n_tot = int(nf1.n_lof + nf1.n_wt)
    return (
        f"<b>Orthogonal support.</b> We tested the same hypothesis in two datasets independent of MSK-IMPACT "
        f"(<i>{NOTEBOOK}</i>). In TCGA BRCA, NF1-deficient RAS-wild-type tumours ({int(nf1.n_lof)} of {n_tot:,}) had lower "
        f"<i>NF1</i> mRNA (median difference {_signed(nf1.delta_med)} log<sub>2</sub> RSEM, p = {_p(nf1.p_val)}) and a borderline "
        f"higher 10-gene RAS/MAPK signature ({_signed(sig.delta_med)} Z, p = {_p(sig.p_val)}). The shift was concentrated in "
        f"Basal-like tumours (n = {int(b.n_lof)}; {_signed(b.delta_med)} Z, BH q = {b.q_val_BH:.3f}) and absent in luminal subtypes "
        f"(p ≥ {lum_p:.2f}). In DepMap 24Q4 CRISPR screens, the {_WORDS.get(int(h.n_lof), int(h.n_lof))} NF1-deficient RAS-wild-type breast cell lines "
        f"(three of them triple-negative) showed higher dependency on <i>HRAS</i> (p = {_p(h.p_val)}) and <i>NRAS</i> "
        f"(p = {_p(n.p_val)}) but not <i>KRAS</i> (p = {_p(k.p_val)}); no gene survived correction across the seven tested "
        f"(BH q ≥ {q_min:.2f}). These results are consistent with activation of several wild-type RAS paralogs, which would "
        f"favour a multi-selective RAS(ON) inhibitor over a KRAS-selective one. However, they point to Basal-like / "
        f"triple-negative disease rather than the HR+ subgroup emphasised above, and both layers are small."
    )


def availability_text(compact: bool = False) -> str:
    """Data-availability sentence. compact=True is the clinical summary's two-page variant:
    same facts, fewer words, so the caption does not spill onto a third page."""
    if compact:
        return (
            f"Orthogonal TCGA BRCA and DepMap 24Q4 validation: <i>{NOTEBOOK}</i>, tables in "
            f"<i>results/orthogonal_*.csv</i>. Zenodo concept DOI https://doi.org/{ZENODO_DOI}, "
            f"covering all versions."
        )
    return (
        f"The orthogonal TCGA BRCA and DepMap 24Q4 validation is in <i>{NOTEBOOK}</i>, with result tables in "
        f"<i>results/orthogonal_*.csv</i> and cohort details in <i>results/orthogonal_metadata.json</i>. "
        f"Archived on Zenodo under the concept DOI https://doi.org/{ZENODO_DOI}, which covers all versions and "
        f"resolves to the latest release; each release also carries its own version DOI."
    )
