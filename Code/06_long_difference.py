"""Step 6: economy-level long difference, 2021 to 2024.
NOTE: in the cleaned file, 2021 variables keep their official 2021 meaning, which differs from 2024:
2021 fin9 = made any deposit, fin10 = withdrew, fin10b = used account to store money
(2021 fin5-fin8 are phone/internet access and credit card items, not activity items)."""
import statsmodels.formula.api as smf
from common import *
raw = load_raw()

def econ_panel(year):
    w = raw[(raw.year == year) & ~raw.economy.isin(NOT_FIELDED)].copy()
    if year == 2021:
        a = w[w.account_fin == 1].copy()
        a["dorm"] = np.where((a.fin9 == 1) | (a.fin10 == 1), 0.0, np.where((a.fin9 == 0) & (a.fin10 == 0), 1.0, np.nan))
        store = a.fin10b; rp = "receive_pension"
    else:
        a = dormancy_2024(w[w.account == 1].copy()); a = a[a.account_fin == 1]; a["dorm"] = a.dormant_fi
        store = a.fin8; rp = "receive_pensions"
    a = a[a.dorm.notna()].copy()
    a["V4"] = (a.fin17a.fillna(0).clip(0, 1) + a.fin22a.fillna(0).clip(0, 1) + store.fillna(0).clip(0, 1)
               + ((a.receive_wages == 1) | (a.receive_transfers == 1) | (a[rp] == 1)).astype(int))
    w["g2p_acct"] = (w.receive_transfers == 1).astype(int); w["wage_acct"] = (w.receive_wages == 1).astype(int); w["mm"] = w.account_mob.fillna(0)
    f = lambda D, c: np.average(D[c], weights=D.wgt); rows = []
    for e, d in a.groupby("economy"):
        act = d[d.dorm == 0]; pa, ra = d[d.poor40 == 1], d[d.poor40 == 0]; apr, arr_ = act[act.poor40 == 1], act[act.poor40 == 0]
        if min(len(pa), len(ra), len(apr), len(arr_)) < 30: continue
        ww = w[w.economy == e]
        rows.append(dict(economy=e, year=year, regionwb=d.regionwb.iloc[0], dorm=f(d, "dorm"), dorm_gap=f(pa, "dorm") - f(ra, "dorm"),
                         V=f(act, "V4"), V_gap=f(arr_, "V4") - f(apr, "V4"), g2p_acct=f(ww, "g2p_acct"), wage_acct=f(ww, "wage_acct"),
                         mm=f(ww, "mm"), log_gdp=ww.log_gdppc_ppp.iloc[0], n=len(d)))
    return pd.DataFrame(rows)

P = pd.concat([econ_panel(2021), econ_panel(2024)])
W = P.pivot(index="economy", columns="year")
both = W.dropna(subset=[("dorm", 2021), ("dorm", 2024)]).index
LD = pd.DataFrame({k: W.loc[both, (k, 2024)] - W.loc[both, (k, 2021)] for k in ["dorm", "dorm_gap", "V", "V_gap", "g2p_acct", "wage_acct", "mm", "log_gdp"]})
LD["region"] = W.loc[both, ("regionwb", 2024)]; LD = LD.dropna()
res = []
for yv in ["dorm", "dorm_gap", "V", "V_gap"]:
    m = smf.ols(f"{yv} ~ g2p_acct + wage_acct + mm + log_gdp + C(region)", data=LD).fit(cov_type="HC1")
    for x in ["g2p_acct", "wage_acct", "mm"]:
        res.append(dict(outcome="change in " + yv, shock="change in " + x, coef=m.params[x], se=m.bse[x], p=m.pvalues[x], n=int(m.nobs), r2=m.rsquared))
res = pd.DataFrame(res); print("Economies:", len(LD)); print(res.round(3).to_string(index=False))
P.to_csv(OUT / "economy_panel_2021_2024.csv", index=False); res.to_csv(OUT / "long_difference.csv", index=False)
