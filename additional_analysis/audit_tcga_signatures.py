"""Phase 0.4 — TCGA BRCA signature completion.

Two pre-specified checks (see PRESPECIFICATION_v2.md, written before any p-value here):
  (a) the existing 10-gene RAS/MAPK signature rerun WITHOUT CCND1 (9 genes), as a control for
      ER-driven luminal confounding;
  (b) exactly ONE PI3K/AKT signature, HALLMARK_PI3K_AKT_MTOR_SIGNALING (MSigDB M5923),
      fetched from the MSigDB primary endpoint and hashed.

The NF1-deficiency calls, the RAS-hotspot exclusion and the PAM50 strata are taken unchanged
from the v1 orthogonal cache so that the only thing varying is the signature.

Run:  python3 additional_analysis/audit_tcga_signatures.py
"""
import hashlib, io, json, os, sys
import numpy as np
import pandas as pd
import requests
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
CACHE = os.path.join(HERE, "orthogonal_cache")
os.makedirs(CACHE, exist_ok=True)
CBIO = "https://www.cbioportal.org/api"
STUDY = "brca_tcga_pan_can_atlas_2018"
PROFILE = f"{STUDY}_rna_seq_v2_mrna"   # raw RSEM: v1 log2-transforms and Z-scores within the cohort

RAS_MAPK_10 = ["SPRY2", "SPRY4", "ETV4", "ETV5", "DUSP4", "DUSP6", "CCND1", "EPHA2", "PHLDA1", "IER3"]
RAS_MAPK_9 = [g for g in RAS_MAPK_10 if g != "CCND1"]
HALLMARK = "HALLMARK_PI3K_AKT_MTOR_SIGNALING"

# ---------------------------------------------------------------- signature definition
def fetch_hallmark():
    p = os.path.join(CACHE, f"{HALLMARK}.json")
    if not os.path.exists(p):
        url = (f"https://www.gsea-msigdb.org/gsea/msigdb/human/download_geneset.jsp"
               f"?geneSetName={HALLMARK}&fileType=json")
        r = requests.get(url, timeout=60); r.raise_for_status()
        open(p, "w").write(r.text)
    raw = open(p).read()
    d = json.loads(raw)[HALLMARK]
    return d, hashlib.sha256(raw.encode()).hexdigest()[:16]

hm, hm_hash = fetch_hallmark()
PI3K = sorted(set(hm["geneSymbols"]))
print(f"{HALLMARK}: {len(PI3K)} genes, systematicName={hm['systematicName']}, "
      f"pmid={hm.get('pmid')}, sha256[:16]={hm_hash}")

# ---------------------------------------------------------------- v1 cohort definition
base = pd.read_parquet(os.path.join(CACHE, "tcga_brca_nf1_orthogonal.parquet"))
analysed = base[~base.RAS_Activating_Mut].copy()
print(f"v1 cohort: {len(base)} total, {len(analysed)} RAS-wild-type analysed, "
      f"{int(analysed.NF1_Deficient.sum())} NF1-deficient")

# ---------------------------------------------------------------- expression fetch
def fetch_expression(genes):
    """Raw RSEM for `genes`, cached on disk. Scoring replicates the v1 notebook exactly:
    log2(RSEM + 1), then Z-score against the mean/sd of THIS cohort (ddof=1)."""
    key = hashlib.sha256((",".join(sorted(genes))).encode()).hexdigest()[:12]
    p = os.path.join(CACHE, f"tcga_expr_{key}.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    ids = requests.post(f"{CBIO}/genes/fetch", json=sorted(genes),
                        params={"geneIdType": "HUGO_GENE_SYMBOL"}, timeout=120)
    ids.raise_for_status()
    gmap = {g["entrezGeneId"]: g["hugoGeneSymbol"] for g in ids.json()}
    missing = sorted(set(genes) - set(gmap.values()))
    r = requests.post(f"{CBIO}/molecular-profiles/{PROFILE}/molecular-data/fetch",
                      json={"entrezGeneIds": sorted(gmap), "sampleListId": f"{STUDY}_all"},
                      params={"projection": "SUMMARY"}, timeout=300)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        raise RuntimeError("empty expression response")
    df["gene"] = df.entrezGeneId.map(gmap)
    wide = df.pivot_table(index="sampleId", columns="gene", values="value", aggfunc="first")
    wide = np.log2(wide.clip(lower=0) + 1.0)
    wide = (wide - wide.mean()) / wide.std(ddof=1)        # cohort Z-score, exactly as v1
    wide.attrs["missing"] = missing
    wide.to_parquet(p)
    json.dump(missing, open(p + ".missing.json", "w"))
    return wide

need = sorted(set(RAS_MAPK_10) | set(PI3K))
expr = fetch_expression(need)
missing_path = [p for p in (os.path.join(CACHE, f) for f in os.listdir(CACHE)) if p.endswith(".missing.json")]
missing = json.load(open(missing_path[0])) if missing_path else []
print(f"expression matrix: {expr.shape[0]} samples x {expr.shape[1]} genes; "
      f"{len(missing)} requested genes absent from the profile")

# ---------------------------------------------------------------- scoring
def score(sig, label):
    present = [g for g in sig if g in expr.columns]
    absent = sorted(set(sig) - set(present))
    s = expr[present].mean(axis=1).rename(label)      # mean Z across signature genes, as v1
    return s, present, absent

scores, defs = {}, {}
for sig, lab in ((RAS_MAPK_10, "RAS_MAPK_10"), (RAS_MAPK_9, "RAS_MAPK_9_noCCND1"), (PI3K, "PI3K_AKT_MTOR")):
    s, present, absent = score(sig, lab)
    scores[lab] = s
    defs[lab] = {"n_requested": len(sig), "n_used": len(present), "n_absent": len(absent),
                 "absent": absent[:25], "genes": present}
    print(f"  {lab}: {len(present)}/{len(sig)} genes used")

d = analysed.set_index("sampleId").join(pd.DataFrame(scores))
# Reproduce the v1 RAS/MAPK score as a consistency check on the fetch path.
chk = d[["RAS_MAPK_zscore", "RAS_MAPK_10"]].dropna()
r_check = float(chk.RAS_MAPK_zscore.corr(chk.RAS_MAPK_10))
print(f"\nconsistency: refetched RAS_MAPK_10 vs cached v1 RAS_MAPK_zscore, r = {r_check:.4f} "
      f"on {len(chk)} samples")

# ---------------------------------------------------------------- tests
PAM50_TESTED = ["Basal", "Her2", "LumA", "LumB"]
rows = []
for lab in ("RAS_MAPK_10", "RAS_MAPK_9_noCCND1", "PI3K_AKT_MTOR"):
    sub = d.dropna(subset=[lab])
    a = sub.loc[sub.NF1_Deficient, lab]
    b = sub.loc[~sub.NF1_Deficient, lab]
    rows.append({"signature": lab, "stratum": "ALL (uncorrected)", "n_lof": len(a), "n_wt": len(b),
                 "med_lof": a.median(), "med_wt": b.median(), "delta_med": a.median() - b.median(),
                 "p_val": mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan})
    for s_ in PAM50_TESTED:
        t = sub[sub.PAM50 == s_]
        a2, b2 = t.loc[t.NF1_Deficient, lab], t.loc[~t.NF1_Deficient, lab]
        rows.append({"signature": lab, "stratum": s_, "n_lof": len(a2), "n_wt": len(b2),
                     "med_lof": a2.median(), "med_wt": b2.median(),
                     "delta_med": a2.median() - b2.median(),
                     "p_val": mannwhitneyu(a2, b2).pvalue if len(a2) >= 3 and len(b2) >= 3 else np.nan})
out = pd.DataFrame(rows)
# BH within each signature, across the PAM50 strata only (overall test stays uncorrected).
out["q_val_BH"] = np.nan
for lab in out.signature.unique():
    m = (out.signature == lab) & (out.stratum != "ALL (uncorrected)") & out.p_val.notna()
    if m.sum():
        out.loc[m, "q_val_BH"] = multipletests(out.loc[m, "p_val"], method="fdr_bh")[1]
out.to_csv(f"{RES}/tcga_signatures_v2.csv", index=False)

json.dump({"hallmark": {"name": HALLMARK, "systematicName": hm["systematicName"],
                        "pmid": hm.get("pmid"), "sha256_16": hm_hash, "n_genes": len(PI3K)},
           "signatures": defs, "pam50_tested": PAM50_TESTED,
           "n_analysed": int(len(analysed)), "n_nf1_deficient": int(analysed.NF1_Deficient.sum()),
           "refetch_consistency_r_vs_v1": round(r_check, 4),
           "profile": PROFILE},
          open(f"{RES}/signature_definitions.json", "w"), indent=2)

print("\n" + "=" * 92)
print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nwrote results/tcga_signatures_v2.csv and results/signature_definitions.json")
