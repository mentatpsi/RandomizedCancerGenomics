"""Step 1.2 - formal heterogeneity test for NF1 x PPM1D between METABRIC and msk_chord_2024.

Replaces the informal "the CI upper bound sits at the other cohort's point estimate" language
with a ratio-of-odds-ratios test on the log scale (Woolf / Cochran Q), which is the correct way
to ask whether two cohorts disagree.

The comparison is not apples-to-apples and the output says so: METABRIC measures PPM1D gain from
SNP6.0 arrays genome-wide, msk_chord_2024 from targeted-panel discrete CNA calls restricted to
panels that carry PPM1D. A heterogeneity test treats them as estimates of one quantity, which is
an assumption, not a fact.

Reads the aggregate outputs of the two cohort audits; downloads nothing.

Run:  python3 additional_analysis/audit_ppm1d_heterogeneity.py
"""
import json, os
import numpy as np
import pandas as pd
from scipy.stats import chi2, fisher_exact
from statsmodels.stats.contingency_tables import StratifiedTable

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))

CH = json.load(open(f"{RES}/msk_chord_metadata.json"))
MB = json.load(open(f"{RES}/metabric_metadata.json"))
MB_ASSOC = pd.read_csv(f"{RES}/metabric_associations.csv")
Q17 = pd.read_csv(f"{RES}/metabric_ppm1d_17q.csv")

out = {"question": ("Do METABRIC and msk_chord_2024 disagree about NF1 x PPM1D, or is the "
                    "larger cohort simply uninformative at the smaller cohort's effect size?")}

# ---------------------------------------------------------------------------------------------
# Reconstruct both 2x2 tables from the published aggregates. Cell counts are recovered from the
# reported n, n11 and marginals so the test uses the same numbers the manuscript quotes.
print("=" * 92)
print("NF1 x PPM1D HETEROGENEITY: METABRIC vs msk_chord_2024")

ch = CH["ppm1d"]["amp_only"]
print(f"  msk_chord_2024 (panel discrete CNA, amplification only): n = {ch['n']:,}, "
      f"n11 = {ch['n11']}, OR = {ch['OR']:.2f} (95% CI {ch['lo95']:.2f}-{ch['hi95']:.2f}), "
      f"p = {ch['p']:.3f}")
mb_row = MB_ASSOC[MB_ASSOC.test.str.startswith("PPM1D")].iloc[0]
print(f"  METABRIC (SNP6.0 arrays, gain): n = {int(mb_row.n):,}, n11 = {int(mb_row.n11)}, "
      f"OR = {float(mb_row.OR):.2f}, p = {float(mb_row.p):.4f}, BH q = {float(mb_row.q_val_BH):.4f}")

# Woolf test on log odds ratios: Q = sum w_i (log OR_i - log OR_pooled)^2, w_i = 1/var_i.
# Variances come from the reported Wald/exact intervals, which is the only information the
# aggregate files carry; this is noted as an approximation.
def logor_se_from_ci(lo, hi):
    """SE of log(OR) implied by a 95% interval."""
    return (np.log(hi) - np.log(lo)) / (2 * 1.959963985)


or_ch, se_ch = ch["OR"], logor_se_from_ci(ch["lo95"], ch["hi95"])
# METABRIC's interval is not stored, so derive the SE from the cell counts via Woolf's formula.
n_mb, n11_mb = int(mb_row.n), int(mb_row.n11)
or_mb = float(mb_row.OR)
# Recover the METABRIC table from zygosity counts: NF1-LoF total and PPM1D-gain total.
n_lof_mb = MB["zygosity"]["n_lof"]
# a=n11, b=LoF without gain, c=gain without LoF, d=rest. Solve from OR and margins.
# gain_total is not stored directly; back it out from OR = a*d / (b*c).
a = n11_mb
b = n_lof_mb - a
# OR = a*d/(b*c) with c = gain_total - a and d = n - a - b - c
# => solve for gain_total numerically
def or_for_gain(g):
    c = g - a
    dd = n_mb - a - b - c
    if c <= 0 or dd <= 0:
        return np.inf
    return (a * dd) / (b * c)


g_lo, g_hi = a + 1, n_mb - b - 1
gain_total = min(range(g_lo, g_hi), key=lambda g: abs(or_for_gain(g) - or_mb))
c = gain_total - a
dd = n_mb - a - b - c
tbl_mb = np.array([[dd, b], [c, a]], dtype=int)
se_mb = float(np.sqrt(1 / a + 1 / b + 1 / c + 1 / dd))
print(f"  METABRIC 2x2 recovered from aggregates: a={a} b={b} c={c} d={dd} "
      f"(implied PPM1D-gain total {gain_total}, check OR = {or_for_gain(gain_total):.3f})")
assert abs(or_for_gain(gain_total) - or_mb) < 0.05, "table reconstruction did not reproduce the OR"

# ---- the test --------------------------------------------------------------------------------
y = np.array([np.log(or_mb), np.log(or_ch)])
se = np.array([se_mb, se_ch])
w = 1.0 / se ** 2
pooled = float((w * y).sum() / w.sum())
Q = float((w * (y - pooled) ** 2).sum())
p_Q = float(1 - chi2.cdf(Q, df=1))
ror = float(np.exp(y[0] - y[1]))
se_ror = float(np.sqrt(se_mb ** 2 + se_ch ** 2))
ror_lo, ror_hi = float(np.exp(np.log(ror) - 1.96 * se_ror)), float(np.exp(np.log(ror) + 1.96 * se_ror))
I2 = max(0.0, (Q - 1) / Q) if Q > 0 else 0.0

print(f"\n  ratio of odds ratios (METABRIC / msk_chord_2024) = {ror:.2f} "
      f"(95% CI {ror_lo:.2f}-{ror_hi:.2f})")
print(f"  Cochran Q = {Q:.3f} on 1 df, p = {p_Q:.3f}; I^2 = {I2:.1%}")
print(f"  pooled log-OR = {pooled:.4f} -> pooled OR = {np.exp(pooled):.2f}")
verdict = ("The two cohorts are NOT statistically heterogeneous: the difference between them is "
           "within sampling error, so the larger cohort does not contradict the smaller one. "
           "What it does is fail to reproduce it at a precision that would have detected it."
           if p_Q >= 0.05 else
           "The two cohorts are statistically heterogeneous: the estimates differ by more than "
           "sampling error, so at least one is measuring something the other is not.")
print(f"  -> {verdict}")

out["msk_chord_2024"] = {k: ch[k] for k in ("n", "n11", "OR", "lo95", "hi95", "p")}
out["msk_chord_2024"]["assay"] = "targeted panel discrete CNA, amplification only, panel-masked"
out["metabric"] = {"n": n_mb, "n11": a, "OR": or_mb, "p": float(mb_row.p),
                   "q_BH": float(mb_row.q_val_BH), "se_log_or": round(se_mb, 4),
                   "assay": "SNP6.0 array gain, genome-wide",
                   "table_reconstructed_from_aggregates": {"a": a, "b": b, "c": c, "d": dd}}
out["heterogeneity"] = {"ratio_of_odds_ratios": round(ror, 4),
                        "ror_lo95": round(ror_lo, 4), "ror_hi95": round(ror_hi, 4),
                        "cochran_Q": round(Q, 4), "df": 1, "p": round(p_Q, 4),
                        "I2": round(I2, 4), "pooled_OR": round(float(np.exp(pooled)), 4),
                        "verdict": verdict}
out["assay_caveat"] = ("METABRIC measures PPM1D gain from genome-wide SNP6.0 arrays; "
                       "msk_chord_2024 from targeted-panel discrete calls on panels carrying "
                       "PPM1D. A heterogeneity test assumes both estimate one quantity. They may "
                       "not, in which case the non-significant Q reflects wide intervals rather "
                       "than genuine agreement.")

# ---- 17q context, kept explicit ---------------------------------------------------------------
q = {r["stratum"]: r for r in Q17.to_dict("records")}
ic1, out_ic = q["IC1 (17q23 gain)"], q["outside IC1 and IC5"]
print(f"\n  17q context (METABRIC): IC1 is the 17q23 amplicon cluster -- "
      f"{int(ic1['n11'])} of {a} co-occurrences fall in it (n = {int(ic1['n'])}); "
      f"outside IC1 and IC5, OR {out_ic['OR']:.2f} (p = {out_ic['p']:.2f}) on "
      f"{int(out_ic['n11'])} co-occurrences")
out["17q_context"] = {
    "IC1_label": "IC1 = the 17q23 amplicon cluster (PPM1D lies at 17q23)",
    "IC1_n11": int(ic1["n11"]), "IC1_n": int(ic1["n"]), "metabric_total_n11": a,
    "outside_IC1_IC5_OR": float(out_ic["OR"]), "outside_IC1_IC5_p": float(out_ic["p"]),
    "outside_IC1_IC5_n11": int(out_ic["n11"]),
    "mantel_haenszel_on_ERBB2": MB.get("ppm1d_17q_check_mh", {}),
    "reading": ("The association survives conditioning on ERBB2 amplification but concentrates "
                "in the 17q23 amplicon cluster, so a broad-amplicon explanation is not excluded "
                "by the ERBB2 adjustment alone.")}

pd.DataFrame([{**out["heterogeneity"],
               "metabric_OR": or_mb, "msk_chord_OR": ch["OR"],
               "metabric_n": n_mb, "msk_chord_n": ch["n"]}]).to_csv(
    f"{RES}/ppm1d_heterogeneity.csv", index=False)
json.dump(out, open(f"{RES}/ppm1d_heterogeneity.json", "w"), indent=2, default=str)
print(f"\nwrote results/ppm1d_heterogeneity.{{csv,json}}")
