"""Sensitivity of the reversal (targeting budget, high-value cut-off, revenue-weighted value),
H3 across economies, H4 by group, and the GSMA 2024 regulation interaction.
Run after 02_measures.py and 03_stages_fairness.py (uses _cache/M.pkl, A.pkl, main.pkl)."""
import numpy as np, pandas as pd, lightgbm as lgb, statsmodels.formula.api as smf
from common import ROOT, OUT, CACHE, FEATURES, LGB, oof
M = pd.read_pickle(CACHE / "M.pkl"); A = pd.read_pickle(CACHE / "A.pkl"); main = pd.read_pickle(CACHE / "main.pkl")
w = lambda D, c: np.average(D[c], weights=D.wn)
def eo_gap(Ad, score, high, q, dis, adv):
    sel = score >= np.quantile(score, 1 - q); f = lambda m: np.average(sel[m & high], weights=Ad.wn.values[m & high]); return f(dis) - f(adv)
def tpr_gap(q, dis, adv):
    fl = M.p_dorm.values >= np.quantile(M.p_dorm, 1 - q); d = M.dormant_fi.values == 1
    f = lambda m: np.average(fl[m & d], weights=M.wn.values[m & d]); return f(dis) - f(adv)
inc, edu = (A.poor40.values == 1, A.poor40.values == 0), (A.educ.values == 1, A.educ.values == 3)
incM, eduM = (M.poor40.values == 1, M.poor40.values == 0), (M.educ.values == 1, M.educ.values == 3)
rows = []
for q in [0.10, 0.20, 0.30]:
    for cut in [4, 5, 6]:
        hi = A.V_obs.values >= cut
        rows.append(dict(check=f"budget {int(q*100)}%, high value = V>={cut}", share_high=round(np.average(hi, weights=A.wn), 3),
                         TPR_gap_income=tpr_gap(q, *incM), EO_gap_income=eo_gap(A, A.v_hat.values, hi, q, *inc),
                         TPR_gap_educ=tpr_gap(q, *eduM), EO_gap_educ=eo_gap(A, A.v_hat.values, hi, q, *edu)))
mg = pd.read_csv(ROOT / "Data" / "Raw" / "WorldBank_margins" / "bank_margins_by_country.csv")
A2 = A.merge(mg[["iso3", "nim_mean_2017_2021"]], left_on="economycode", right_on="iso3", how="left")
A2["nim"] = A2.nim_mean_2017_2021.fillna(A2.nim_mean_2017_2021.median()) / A2.nim_mean_2017_2021.median()
A2["V_rev"] = (2.0 * A2.nim * A2[["v_borrow_formal", "v_credit_card"]].sum(1) + 1.5 * A2[["v_insurance", "v_inflow_account"]].sum(1)
               + 1.0 * A2.nim * A2[["v_save_formal", "v_interest", "v_store_balance", "v_wage_left"]].sum(1))
A2["vr_hat"] = oof(lambda: lgb.LGBMRegressor(**LGB), A2[FEATURES].astype(float), A2.V_rev.values, A2.economy.values, A2.wn.values, "reg")
hi_r = A2.V_rev.values >= np.quantile(A2.V_rev, 0.8)
rows.append(dict(check="revenue-weighted value (margin-weighted credit 2x, fees 1.5x), budget 20%, top 20%", share_high=round(hi_r.mean(), 3),
                 TPR_gap_income=tpr_gap(0.2, *incM), EO_gap_income=eo_gap(A2, A2.vr_hat.values, hi_r, 0.2, A2.poor40.values == 1, A2.poor40.values == 0),
                 TPR_gap_educ=tpr_gap(0.2, *eduM), EO_gap_educ=eo_gap(A2, A2.vr_hat.values, hi_r, 0.2, A2.educ.values == 1, A2.educ.values == 3)))
S = pd.DataFrame(rows); print(S.round(3).to_string(index=False)); S.to_csv(OUT / "sensitivity_budget_cutoff_revenue.csv", index=False)

A["sel"] = A.v_hat.values >= np.quantile(A.v_hat, 0.8); eco = []
for e, d in A.groupby("economy"):
    p, r = d[d.poor40 == 1], d[d.poor40 == 0]; ph, rh = p[p.high == 1], r[r.high == 1]
    if min(len(ph), len(rh)) < 15: continue
    eco.append(dict(economy=e, mean_value_diff=w(r, "V_obs") - w(p, "V_obs"), eo_gap=w(ph, "sel") - w(rh, "sel"), n_high=len(ph) + len(rh)))
E = pd.DataFrame(eco); m3 = smf.wls("eo_gap ~ mean_value_diff", data=E, weights=E.n_high).fit(cov_type="HC1")
print("H3 across economies: n=%d slope=%.3f SE=%.3f p=%.4f" % (len(E), m3.params.mean_value_diff, m3.bse.mean_value_diff, m3.pvalues.mean_value_diff))
E.to_csv(OUT / "h3_across_economies.csv", index=False)

M["pay_link"] = ((main.receive_wages == 1) | (main.receive_transfers == 1) | (main.receive_pensions == 1)).astype(int).values
h4 = []
for g in ["female", "rural", "poor40"]:
    m = smf.wls(f"dormant_fi ~ pay_link * {g} + educ + inc_q + age + in_workforce + C(economy)", data=M, weights=M.wn).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(M.economy)[0]})
    h4.append(dict(group=g, pay_link=m.params["pay_link"], interaction=m.params[f"pay_link:{g}"], se_int=m.bse[f"pay_link:{g}"], p_int=m.pvalues[f"pay_link:{g}"]))
H4 = pd.DataFrame(h4); print(H4.round(4).to_string(index=False)); H4.to_csv(OUT / "h4_by_group.csv", index=False)

gs = pd.read_excel(ROOT / "Data" / "Raw" / "GSMA" / "Mobile_Money_Regulatory_Index_Database_2024.xlsx", sheet_name="Data", header=2)
gs = gs.rename(columns={"ISO alpha-3": "iso3", "Index": "mmri"})[["iso3", "mmri"]]; gs["mmri"] = pd.to_numeric(gs.mmri, errors="coerce"); gs = gs.dropna()
M2 = M.merge(gs, left_on="economycode", right_on="iso3", how="inner"); M2["mmri_z"] = (M2.mmri - M2.mmri.mean()) / M2.mmri.std()
m5 = smf.wls("dormant_fi ~ pay_link * mmri_z + female + educ + inc_q + age + rural + in_workforce + C(economy)", data=M2, weights=M2.wn).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(M2.economy)[0]})
pd.DataFrame([dict(economies=M2.economy.nunique(), n=len(M2), pay_link=m5.params.pay_link, p_pay_link=m5.pvalues.pay_link,
                   interaction=m5.params["pay_link:mmri_z"], se=m5.bse["pay_link:mmri_z"], p=m5.pvalues["pay_link:mmri_z"])]).to_csv(OUT / "gsma2024_interaction.csv", index=False)
print("GSMA 2024 interaction p=%.3f" % m5.pvalues["pay_link:mmri_z"])
