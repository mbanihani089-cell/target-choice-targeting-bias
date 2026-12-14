"""H4: economy panel of Global Findex 2017, 2021 and 2024 (emerging economies).
Dormancy on bank accounts: 2017 and 2021 use fin9 (any deposit) and fin10 (any withdrawal), past 12 months;
2024 uses fin5/fin6 frequency confirmed by fin7. 2017 yes/no items are coded 1 = yes, 2 = no, 3-4 = don't know/refused.
Economy and year fixed effects; standard errors clustered by economy."""
import zipfile, numpy as np, pandas as pd, statsmodels.formula.api as smf
from common import ROOT, OUT, NOT_FIELDED, load_raw, dormancy_2024

raw = load_raw()
z = zipfile.ZipFile(ROOT / "Data" / "Raw" / "Findex2017" / "WLD_2017_FINDEX_v02_M_CSV.zip")
r17 = pd.read_csv(z.open("WLD_2017_FINDEX_v02_M_CSV/micro_world.csv"), low_memory=False, encoding="latin1")
r17 = r17[r17.economy.isin(set(raw.economy.unique()))].copy()
for c in ["fin9", "fin10", "fin17a", "fin22a"]:
    r17[c] = r17[c].map({1: 1.0, 2: 0.0})

def panel(w, year):
    w = w[~w.economy.isin(NOT_FIELDED)].copy()
    if year in (2017, 2021):
        a = w[w.account_fin == 1].copy()
        a["dorm"] = np.where((a.fin9 == 1) | (a.fin10 == 1), 0.0, np.where((a.fin9 == 0) & (a.fin10 == 0), 1.0, np.nan))
        rp = "receive_pension"
    else:
        a = dormancy_2024(w[w.account == 1].copy()); a = a[a.account_fin == 1]; a["dorm"] = a.dormant_fi; rp = "receive_pensions"
    a = a[a.dorm.notna()].copy()
    a["V3"] = a.fin17a.fillna(0).clip(0, 1) + a.fin22a.fillna(0).clip(0, 1) + ((a.receive_wages == 1) | (a.receive_transfers == 1) | (a[rp] == 1)).astype(int)
    a["poor40"] = (a.inc_q <= 2).astype(int)
    w["g2p_acct"] = (w.receive_transfers == 1).astype(int); w["wage_acct"] = (w.receive_wages == 1).astype(int); w["mm"] = w.account_mob.fillna(0)
    f = lambda D, c: np.average(D[c], weights=D.wgt); rows = []
    for e, d in a.groupby("economy"):
        act = d[d.dorm == 0]; pa, ra = d[d.poor40 == 1], d[d.poor40 == 0]; apr, arr_ = act[act.poor40 == 1], act[act.poor40 == 0]
        if min(len(pa), len(ra), len(apr), len(arr_)) < 30: continue
        ww = w[w.economy == e]
        rows.append(dict(economy=e, year=year, region=d.regionwb.iloc[0], dorm=f(d, "dorm"), dorm_gap=f(pa, "dorm") - f(ra, "dorm"),
                         V=f(act, "V3"), V_gap=f(arr_, "V3") - f(apr, "V3"), g2p_acct=f(ww, "g2p_acct"), wage_acct=f(ww, "wage_acct"), mm=f(ww, "mm"), n=len(d)))
    return pd.DataFrame(rows)

P = pd.concat([panel(r17, 2017), panel(raw[raw.year == 2021], 2021), panel(raw[raw.year == 2024], 2024)])
cnt = P.groupby("economy").year.nunique(); P = P[P.economy.isin(cnt[cnt >= 2].index)]
res = []
for spec, sample in [("all economies, 2+ waves", P), ("balanced, 3 waves", P[P.economy.isin(cnt[cnt == 3].index)]),
                     ("2017 and 2021 only (same question wording)", P[P.year.isin([2017, 2021])])]:
    sample = sample[sample.economy.isin(sample.groupby("economy").year.nunique().pipe(lambda s: s[s >= 2].index))]
    for yv in ["dorm", "dorm_gap", "V_gap"]:
        m = smf.ols(f"{yv} ~ wage_acct + g2p_acct + mm + C(economy) + C(year)", data=sample).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(sample.economy)[0]})
        for x in ["wage_acct", "g2p_acct", "mm"]:
            res.append(dict(sample=spec, outcome=yv, regressor=x, coef=m.params[x], se=m.bse[x], p=m.pvalues[x], n=int(m.nobs), economies=sample.economy.nunique()))
res = pd.DataFrame(res); print(res.round(3).to_string(index=False))
P.to_csv(OUT / "economy_panel_2017_2021_2024.csv", index=False); res.to_csv(OUT / "h4_three_wave_panel.csv", index=False)
