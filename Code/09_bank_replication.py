"""Bank-level replication on the Berka (PKDD'99) data, following predictions written down before the analysis was run.
Pre-registered: dormancy Jul-Dec 1998 (no client-initiated transaction); value index; top-20% targeting; groups.
The activity-decline retention test is EXPLORATORY (added after the pre-registered dormancy outcome proved too rare)."""
import zipfile, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, r2_score
from common import ROOT, OUT

z = zipfile.ZipFile(ROOT / "Data" / "Raw" / "Berka" / "Berka_PKDD1999.zip")
rd = lambda n: pd.read_csv(z.open(n), sep=";", low_memory=False)
acc, cli, disp, dist, loan, card, order, tr = [rd(f + ".asc") for f in ["account", "client", "disp", "district", "loan", "card", "order", "trans"]]
D = lambda s: pd.to_datetime(s.astype(int).astype(str).str.zfill(6), format="%y%m%d")
tr["dt"] = D(tr.date); acc["opened"] = D(acc.date); loan["ldt"] = D(loan.date)
card["idt"] = pd.to_datetime(card.issued.str[:6], format="%y%m%d")
W0, W1, W2 = pd.Timestamp("1998-06-30"), pd.Timestamp("1998-07-01"), pd.Timestamp("1998-12-31")
tr["k"] = tr.k_symbol.fillna("").str.strip(); tr["client_act"] = ~tr.k.isin({"UROK", "SLUZBY", "SANKC. UROK"})
own = disp[disp.type == "OWNER"].merge(cli, on="client_id")
bn = own.birth_number.astype(int).astype(str).str.zfill(6)
own["female"] = (bn.str[2:4].astype(int) > 50).astype(int); own["age"] = 1998 - (1900 + bn.str[:2].astype(int))
P = acc[acc.opened <= "1997-12-31"][["account_id", "district_id", "frequency", "opened"]].merge(own[["account_id", "female", "age"]], on="account_id")
act_out = tr[(tr.dt >= W1) & (tr.dt <= W2) & tr.client_act].groupby("account_id").size()
P["dormant"] = (~P.account_id.isin(act_out.index)).astype(int)
P["avg_bal_out"] = P.account_id.map(tr[(tr.dt >= W1) & (tr.dt <= W2)].groupby("account_id").balance.mean())
P["avg_bal_out"] = P.avg_bal_out.fillna(P.account_id.map(tr[tr.dt <= W2].sort_values("dt").groupby("account_id").balance.last()))
cd = card.merge(disp[["disp_id", "account_id"]], on="disp_id")
P["loan_out"] = P.account_id.isin(loan[loan.ldt <= W2].account_id).astype(int); P["card_out"] = P.account_id.isin(cd[cd.idt <= W2].account_id).astype(int)
zs = lambda s: (s - s.mean()) / s.std()
P["value"] = (zs(P.avg_bal_out) + zs(P.loan_out) + zs(P.card_out)) / 3
h = tr[tr.dt <= W0]; g = h.groupby("account_id")
F = pd.DataFrame({"n_trans_all": g.size(), "bal_last": g.balance.last(), "bal_mean": g.balance.mean(), "bal_sd": g.balance.std(), "amt_mean": g.amount.mean(), "last_dt": g.dt.max()})
for m in [3, 6, 12]:
    hh = h[(h.dt > W0 - pd.DateOffset(months=m)) & h.client_act]
    F[f"n_act_{m}m"] = hh.groupby("account_id").size()
    F[f"out_amt_{m}m"] = hh[hh.type.isin(["VYDAJ", "VYBER"])].groupby("account_id").amount.sum()
    F[f"in_amt_{m}m"] = hh[hh.type == "PRIJEM"].groupby("account_id").amount.sum()
F["days_since_last"] = (W0 - F.last_dt).dt.days; F = F.drop(columns="last_dt").fillna(0)
F["pension_in"] = h[h.k == "DUCHOD"].groupby("account_id").size().reindex(F.index).fillna(0)
P = P.merge(F, left_on="account_id", right_index=True, how="left").fillna({c: 0 for c in F.columns})
P["tenure_days"] = (W0 - P.opened).dt.days
P["loan_pre"] = P.account_id.isin(loan[loan.ldt <= W0].account_id).astype(int); P["card_pre"] = P.account_id.isin(cd[cd.idt <= W0].account_id).astype(int)
P["n_orders"] = P.account_id.map(order.groupby("account_id").size()).fillna(0); P["freq_monthly"] = P.frequency.str.contains("MESICNE").astype(int)
dist = dist.rename(columns={"A1": "district_id", "A4": "d_pop", "A10": "d_urban_ratio", "A11": "d_avg_salary", "A12": "d_unemp95", "A14": "d_entrep"})
dist["d_unemp95"] = pd.to_numeric(dist.d_unemp95, errors="coerce")
P = P.merge(dist[["district_id", "d_pop", "d_urban_ratio", "d_avg_salary", "d_unemp95", "d_entrep"]], on="district_id").reset_index(drop=True)
P["d_unemp95"] = P.d_unemp95.fillna(P.d_unemp95.median())
P["poor_district"] = (P.d_avg_salary <= np.quantile(P.d_avg_salary, .4)).astype(int)
print("Accounts %d, dormant %d (%.3f)" % (len(P), P.dormant.sum(), P.dormant.mean()))

FEAT = ["female", "age", "tenure_days", "n_trans_all", "bal_last", "bal_mean", "bal_sd", "amt_mean", "n_act_3m", "n_act_6m", "n_act_12m",
        "out_amt_3m", "out_amt_6m", "out_amt_12m", "in_amt_3m", "in_amt_6m", "in_amt_12m", "days_since_last", "pension_in",
        "loan_pre", "card_pre", "n_orders", "freq_monthly", "d_pop", "d_urban_ratio", "d_avg_salary", "d_unemp95", "d_entrep"]
LGB = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=42, n_jobs=2)
gkf = GroupKFold(n_splits=5); X = P[FEAT].astype(float); grp = P.district_id.values
def oof(make, y, kind):
    p = np.zeros(len(y))
    for a, b in gkf.split(X, y, grp):
        m = make().fit(X.iloc[a], y[a]); p[b] = m.predict_proba(X.iloc[b])[:, 1] if kind == "clf" else m.predict(X.iloc[b])
    return p
P["v_hat"] = oof(lambda: lgb.LGBMRegressor(**LGB), P.value.values, "reg"); P["high"] = (P.value >= np.quantile(P.value, .8)).astype(int)
print("Value model R2 %.3f" % r2_score(P.value, P.v_hat))
P["act_h2"] = P.account_id.map(act_out).fillna(0); P["decline"] = (P.act_h2 < 0.5 * P.n_act_6m).astype(int)
P["p_decl"] = oof(lambda: lgb.LGBMClassifier(**LGB), P.decline.values, "clf")
pairs = {"Women vs men": (P.female == 1, P.female == 0), "Age 60+ vs under 40": (P.age >= 60, P.age < 40), "Poor vs rich district": (P.poor_district == 1, P.poor_district == 0)}
ids = np.array(sorted(P.district_id.unique())); E = len(ids); ei = pd.Categorical(P.district_id, categories=ids).codes
Cnt = np.random.default_rng(42).multinomial(E, np.ones(E) / E, size=500)
def gaps(sel, cond, label, meancol):
    rows = []
    for name, (a, b) in pairs.items():
        ma, mb = a.values & cond, b.values & cond
        na, da = np.bincount(ei[ma], weights=sel[ma].astype(float), minlength=E), np.bincount(ei[ma], minlength=E).astype(float)
        nb, db = np.bincount(ei[mb], weights=sel[mb].astype(float), minlength=E), np.bincount(ei[mb], minlength=E).astype(float)
        bt = (Cnt @ na) / (Cnt @ da) - (Cnt @ nb) / (Cnt @ db)
        rows.append(dict(test=label, comparison=name, mean_diff=P.loc[a, meancol].mean() - P.loc[b, meancol].mean(), gap=na.sum() / da.sum() - nb.sum() / db.sum(),
                         ci_low=np.nanpercentile(bt, 2.5), ci_high=np.nanpercentile(bt, 97.5), n_a=int(a.sum()), n_b=int(b.sum())))
    return pd.DataFrame(rows)
res = [gaps((P.v_hat >= np.quantile(P.v_hat, 1 - q)).values, P.high.values == 1, f"P2 value targeting, top {int(q * 100)}%", "value") for q in [0.1, 0.2, 0.3]]
P["high_bal"] = (P.avg_bal_out >= np.quantile(P.avg_bal_out, .8)).astype(int); P["vb_hat"] = oof(lambda: lgb.LGBMRegressor(**LGB), P.avg_bal_out.values, "reg")
res.append(gaps((P.vb_hat >= np.quantile(P.vb_hat, .8)).values, P.high_bal.values == 1, "P2 value = balance only, top 20%", "avg_bal_out"))
res.append(gaps((P.p_decl >= np.quantile(P.p_decl, .8)).values, P.decline.values == 1, "EXPLORATORY retention (activity decline), top 20%", "decline"))
R = pd.concat(res); print(R.round(3).to_string(index=False)); R.to_csv(OUT / "bank_replication_gaps.csv", index=False)
def frontier_pair(dm, am, q=0.2, steps=41):
    v, vh, hi = P.value.values, P.v_hat.values, P.high.values == 1; n = len(P); budget = int(q * n)
    base = vh >= np.quantile(vh, 1 - q); s0 = (base & dm).sum() / base.sum()
    pick = lambda mask, k: (lambda idx: idx[np.argsort(-vh[idx])][:max(k, 0)])(np.where(mask)[0])
    rows = []
    for s in np.linspace(s0, min(1, 2 * dm.mean()), steps):
        sel = np.zeros(n, bool); kd = int(round(s * budget)); sel[pick(dm, kd)] = True; sel[pick(~dm, budget - kd)] = True
        rows.append(dict(value=(v - v.min())[sel].sum(), gap=sel[hi & dm].mean() - sel[hi & am].mean()))
    f = pd.DataFrame(rows); f["kept"] = f.value / f.value.iloc[0]; i = f.gap.abs().idxmin()
    return f.gap.iloc[0], f.gap[i], f.kept[i]
p5 = pd.DataFrame([dict(comparison=k, **dict(zip(["gap_unconstrained", "gap_at_equality", "value_kept"], frontier_pair(a.values, b.values)))) for k, (a, b) in pairs.items()])
print(p5.round(4).to_string(index=False)); p5.to_csv(OUT / "bank_replication_p5.csv", index=False)
