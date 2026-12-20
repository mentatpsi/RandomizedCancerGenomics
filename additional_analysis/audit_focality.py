"""Is the negative segment log-ratio at NF1 focal, or part of a broader chromosome-level shift?

86% of NF1 truncations sit on a segment with negative log-ratio. That is only evidence of
allelic loss at NF1 if the segment is focal. Breast cancers routinely carry broad 17q changes,
and segment log-ratios are not purity-corrected, so a genome-wide downward shift would
produce the same number with no NF1-specific meaning. This script separates those cases.

Run:  python3 additional_analysis/audit_focality.py   ->  results/sens_focality.csv
"""
import json, os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu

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

g = load()
tr, s2p, samp, L = g["tr"], g["s2p"], g["samp"], g["L"]

seg = pd.read_csv(f"{DATA}/data_cna_hg19.seg", sep="\t")
seg.columns = [c.strip() for c in seg.columns]
seg["chrom"] = seg.chrom.astype(str)
NF1 = (17, 29_421_945, 29_709_134)

def rows_for(sample):
    d = seg[seg.ID == sample]
    c, s0, e0 = NF1
    hit = d[(d.chrom == str(c)) & (d["loc.end"] >= s0) & (d["loc.start"] <= e0)]
    if hit.empty or d.empty:
        return None
    w = (np.minimum(hit["loc.end"], e0) - np.maximum(hit["loc.start"], s0)).clip(lower=1)
    nf1_lr = float(np.average(hit["seg.mean"], weights=w))
    span = float((hit["loc.end"] - hit["loc.start"]).max())
    c17 = d[d.chrom == "17"]
    w17 = (c17["loc.end"] - c17["loc.start"]).clip(lower=1)
    wg = (d["loc.end"] - d["loc.start"]).clip(lower=1)
    return {
        "sample": sample,
        "nf1_logR": nf1_lr,
        "nf1_segment_span_mb": span / 1e6,
        "n_segments_chr17": len(c17),
        "chr17_weighted_logR": float(np.average(c17["seg.mean"], weights=w17)) if len(c17) else np.nan,
        "genome_weighted_logR": float(np.average(d["seg.mean"], weights=wg)),
        "genome_median_logR": float(d["seg.mean"].median()),
    }

rows = [r for r in (rows_for(s) for s in tr.Tumor_Sample_Barcode.unique()) if r]
f = pd.DataFrame(rows)
f["nf1_minus_chr17"] = f.nf1_logR - f.chr17_weighted_logR
f["nf1_minus_genome"] = f.nf1_logR - f.genome_weighted_logR
f["focal_lt_10mb"] = f.nf1_segment_span_mb < 10
emit_aggregate(f, f"{RES}/sens_focality.csv", "focality")

# Reference distribution: the same measurement in samples with no NF1 alteration at all.
ctrl_samples = [s for s in samp.SAMPLE_ID if s2p.get(s) not in L]
ctrl = pd.DataFrame([r for r in (rows_for(s) for s in ctrl_samples[:600]) if r])

print("=" * 78)
print(f"NF1-truncation samples with segment data: {len(f)}")
print(f"\nNF1 segment span (Mb):   median {f.nf1_segment_span_mb.median():.1f}   "
      f"IQR {f.nf1_segment_span_mb.quantile(.25):.1f}-{f.nf1_segment_span_mb.quantile(.75):.1f}")
print(f"  segments < 10 Mb (focal):    {int(f.focal_lt_10mb.sum())}/{len(f)}")
print(f"  segments > 50 Mb (arm-level): {int((f.nf1_segment_span_mb > 50).sum())}/{len(f)}")
print(f"\nNF1 logR                 median {f.nf1_logR.median():+.3f}")
print(f"chr17 weighted logR      median {f.chr17_weighted_logR.median():+.3f}")
print(f"genome weighted logR     median {f.genome_weighted_logR.median():+.3f}")
print(f"\nNF1 minus chr17 baseline median {f.nf1_minus_chr17.median():+.3f}  "
      f"(negative = NF1 lower than the rest of chr17)")
print(f"NF1 minus genome baseline median {f.nf1_minus_genome.median():+.3f}")

w = wilcoxon(f.nf1_minus_chr17.dropna())
print(f"\nWilcoxon signed-rank, NF1 vs its own chr17 baseline: p = {w.pvalue:.3g}")
w2 = wilcoxon(f.nf1_minus_genome.dropna())
print(f"Wilcoxon signed-rank, NF1 vs its own genome baseline: p = {w2.pvalue:.3g}")

if len(ctrl) > 30:
    u = mannwhitneyu(f.nf1_logR.dropna(), ctrl.nf1_logR.dropna())
    print(f"\nControl samples (no NF1 alteration), n = {len(ctrl)}")
    print(f"  NF1 logR median, truncated {f.nf1_logR.median():+.3f} vs control "
          f"{ctrl.nf1_logR.median():+.3f}; Mann-Whitney p = {u.pvalue:.3g}")
    print(f"  control genome weighted logR median {ctrl.genome_weighted_logR.median():+.3f}")
    frac_ctrl_neg = float((ctrl.nf1_logR < 0).mean())
    print(f"  fraction of CONTROL samples with negative NF1 logR: {frac_ctrl_neg:.1%}")
    print(f"  fraction of TRUNCATED samples with negative NF1 logR: {float((f.nf1_logR < 0).mean()):.1%}")

out = {
    "n_truncation_samples": int(len(f)),
    "nf1_segment_span_mb_median": round(float(f.nf1_segment_span_mb.median()), 2),
    "n_focal_lt_10mb": int(f.focal_lt_10mb.sum()),
    "n_broad_gt_50mb": int((f.nf1_segment_span_mb > 50).sum()),
    "median_nf1_logR": round(float(f.nf1_logR.median()), 4),
    "median_chr17_logR": round(float(f.chr17_weighted_logR.median()), 4),
    "median_genome_logR": round(float(f.genome_weighted_logR.median()), 4),
    "median_nf1_minus_chr17": round(float(f.nf1_minus_chr17.median()), 4),
    "median_nf1_minus_genome": round(float(f.nf1_minus_genome.median()), 4),
    "wilcoxon_p_vs_chr17": float(w.pvalue),
    "wilcoxon_p_vs_genome": float(w2.pvalue),
}
if len(ctrl) > 30:
    out.update({
        "n_control_samples": int(len(ctrl)),
        "control_median_nf1_logR": round(float(ctrl.nf1_logR.median()), 4),
        "control_frac_negative_nf1_logR": round(float((ctrl.nf1_logR < 0).mean()), 4),
        "truncated_frac_negative_nf1_logR": round(float((f.nf1_logR < 0).mean()), 4),
        "mannwhitney_p_trunc_vs_control": float(mannwhitneyu(f.nf1_logR.dropna(), ctrl.nf1_logR.dropna()).pvalue),
    })
with open(f"{RES}/sens_focality.json", "w") as fh:
    json.dump(out, fh, indent=2)
print(f"\nwrote results/sens_focality.csv and sens_focality.json")
