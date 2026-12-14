"""Revision fixes requested in the review of the analysis:
 1. group-blind model (no gender, age, education, income or location features)
 2. both targets scored on one common sample (all bank-account holders)
 3. frontier with the same education comparison as Table 3, value kept in counts and in revenue terms
 4. weighted and unweighted AUC side by side
 5. H3 across economies: slope, SE and inclusion rule
 6. sample loss from missing covariates, by group
 7. high value defined within each economy
 8. thresholded version of the stylized model (simulation)
 The refitting bootstrap is in 13_refit_bootstrap.py.
Run after 02-11. Inputs: _cache/M.pkl, A.pkl, main.pkl, a24.pkl."""
import os, time
import numpy as np, pandas as pd, lightgbm as lgb, statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from common import ROOT, OUT, CACHE, FEATURES, LGB, GKF, oof

M = pd.read_pickle(CACHE / "M.pkl"); A = pd.read_pickle(CACHE / "A.pkl")
rng = np.random.default_rng(42)
mkc = lambda s=42: (lambda: lgb.LGBMClassifier(**{**LGB, "random_state": s}))
mkr = lambda s=42: (lambda: lgb.LGBMRegressor(**{**LGB, "random_state": s, "objective": "poisson"}))
PAIRS = {"income": ("poor40", 1, 0), "education": ("educ", 1, 3)}

def rate(sel, cond, mask, w):
    m = mask & cond
    return np.average(sel[m], weights=w[m])

def gaps(D_ret, p, D_val, vh, q=0.2, high=None):
    """Retention TPR gap and value equal-opportunity gap (disadvantaged minus comparison)."""
    fl = p >= np.quantile(p, 1 - q); se = vh >= np.quantile(vh, 1 - q)
    dy = D_ret.dormant_fi.values == 1; hi = (D_val.high.values == 1) if high is None else high
    out = {}
    for k, (col, d, a) in PAIRS.items():
        out[f"TPR_gap_{k}"] = rate(fl, dy, D_ret[col].values == d, D_ret.wn.values) - rate(fl, dy, D_ret[col].values == a, D_ret.wn.values)
        out[f"EO_gap_{k}"] = rate(se, hi, D_val[col].values == d, D_val.wn.values) - rate(se, hi, D_val[col].values == a, D_val.wn.values)
    return out

def econ_ci(D_ret, p, D_val, vh, B=500, high=None):
    """Economy bootstrap with predictions held fixed (as in Table 3)."""
    eco = np.array(sorted(D_ret.economy.unique())); idx_r = {e: np.where(D_ret.economy.values == e)[0] for e in eco}
    idx_v = {e: np.where(D_val.economy.values == e)[0] for e in eco}
    hi = (D_val.high.values == 1) if high is None else high
    draws = []
    for _ in range(B):
        es = rng.choice(eco, len(eco), replace=True)
        ir = np.concatenate([idx_r[e] for e in es]); iv = np.concatenate([idx_v[e] for e in es])
        draws.append(gaps(D_ret.iloc[ir], p[ir], D_val.iloc[iv], vh[iv], high=hi[iv]))
    return pd.DataFrame(draws).quantile([0.025, 0.975])

rows = []
def record(label, D_ret, p, D_val, vh, high=None):
    g = gaps(D_ret, p, D_val, vh, high=high); ci = econ_ci(D_ret, p, D_val, vh, high=high)
    for k, v in g.items():
        rows.append(dict(spec=label, metric=k, gap=v, ci_low=ci.loc[0.025, k], ci_high=ci.loc[0.975, k]))
    print(label, {k: round(v, 3) for k, v in g.items()})

# 0. main specification, for reference
record("Main (Table 3)", M, M.p_dorm.values, A, A.v_hat.values)

# 1. group-blind model
GROUP = ["female", "age", "age2", "educ", "inc_q", "rural"]
FB = [f for f in FEATURES if f not in GROUP]
pb = oof(mkc(), M[FB].astype(float), M.dormant_fi.astype(int).values, M.economy.values, M.wn.values)
vb = oof(mkr(), A[FB].astype(float), A.V_obs.values, A.economy.values, A.wn.values, "reg")
record("Group-blind model", M, pb, A, vb)
auc_blind = roc_auc_score(M.dormant_fi.astype(int), pb, sample_weight=M.wn)

# 2. common sample: value model fitted and evaluated on all bank-account holders
M2 = M.copy(); M2["high"] = (M2.V_obs >= 5).astype(int)
vc = oof(mkr(), M2[FEATURES].astype(float), M2.V_obs.values, M2.economy.values, M2.wn.values, "reg")
record("Common sample (all account holders)", M, M.p_dorm.values, M2, vc)

# 7. high value defined within each economy (top 16.5% of active customers in each economy)
thr = A.groupby("economy").V_obs.transform(lambda s: s.quantile(1 - 0.165))
hi_e = (A.V_obs.values >= thr.values) & (A.V_obs.values > 0)
record("High value defined within economy", M, M.p_dorm.values, A, A.v_hat.values, high=hi_e)
R = pd.DataFrame(rows); R.to_csv(OUT / "revision_specs.csv", index=False)

# 3. frontier: education primary vs tertiary (as Table 3); value kept in counts and revenue
mg = pd.read_csv(ROOT / "Data" / "Raw" / "WorldBank_margins" / "bank_margins_by_country.csv")
A2 = A.merge(mg[["iso3", "nim_mean_2017_2021"]], left_on="economycode", right_on="iso3", how="left")
nim = A2.nim_mean_2017_2021.fillna(A2.nim_mean_2017_2021.median()) / A2.nim_mean_2017_2021.median()
A["V_rev"] = (2.0 * nim * A2[["v_borrow_formal", "v_credit_card"]].sum(1) + 1.5 * A2[["v_insurance", "v_inflow_account"]].sum(1)
              + 1.0 * nim * A2[["v_save_formal", "v_interest", "v_store_balance", "v_wage_left"]].sum(1)).values

def frontier(A, col, d, a, q=0.2, steps=81):
    w = A.wn.values; vh = A.v_hat.values; hi = A.high.values == 1
    dm = A[col].values == d; am = A[col].values == a
    base = vh >= np.quantile(vh, 1 - q); budget = w[base].sum(); s0 = w[base & dm].sum() / budget
    def pick(mask, wb):
        idx = np.where(mask)[0]; idx = idx[np.argsort(-vh[idx])]; return idx[np.cumsum(w[idx]) <= wb]
    eo = lambda sel, m: w[sel & hi & m].sum() / w[hi & m].sum()
    val = lambda sel: ((w * A.V_obs.values)[sel].sum(), (w * A.V_rev.values)[sel].sum())
    v0 = val(base); out = [dict(dis_share=s0, EO_gap=eo(base, dm) - eo(base, am), kept_count=1.0, kept_revenue=1.0, point="common cut-off")]
    for s in np.linspace(s0, 0.8, steps)[1:]:
        sel = np.zeros(len(A), bool); sel[pick(dm, s * budget)] = True; sel[pick(~dm, (1 - s) * budget)] = True
        v = val(sel); g = eo(sel, dm) - eo(sel, am)
        out.append(dict(dis_share=s, EO_gap=g, kept_count=v[0] / v0[0], kept_revenue=v[1] / v0[1], point=""))
        if g > 0.05: break
    return pd.DataFrame(out)

F = []
for name, (col, d, a) in PAIRS.items():
    f = frontier(A, col, d, a); f.insert(0, "comparison", name)
    i_eq = f.EO_gap.iloc[1:].abs().idxmin(); f.loc[i_eq, "point"] = "equal opportunity"
    half = (f.EO_gap.iloc[1:] - f.EO_gap.iloc[0] / 2).abs().idxmin(); f.loc[half, "point"] = f.loc[half, "point"] or "gap halved"
    F.append(f); print(f[f.point != ""].round(3).to_string(index=False))
pd.concat(F).to_csv(OUT / "frontier_v3.csv", index=False)

# 4. AUC: weighted (Table 2) and unweighted (Table 6 robustness rows)
auc = pd.DataFrame([dict(model="LightGBM main", AUC_weighted=roc_auc_score(M.dormant_fi.astype(int), M.p_dorm, sample_weight=M.wn),
                         AUC_unweighted=roc_auc_score(M.dormant_fi.astype(int), M.p_dorm)),
                    dict(model="LightGBM group-blind", AUC_weighted=auc_blind, AUC_unweighted=roc_auc_score(M.dormant_fi.astype(int), pb))])
auc.to_csv(OUT / "auc_weighted_unweighted.csv", index=False); print(auc.round(4).to_string(index=False))

# 5. H3 across economies
w_ = lambda D, c: np.average(D[c], weights=D.wn)
A["sel"] = A.v_hat.values >= np.quantile(A.v_hat, 0.8); eco = []
for e, dd in A.groupby("economy"):
    p_, r_ = dd[dd.poor40 == 1], dd[dd.poor40 == 0]; ph, rh = p_[p_.high == 1], r_[r_.high == 1]
    if min(len(ph), len(rh)) < 15: continue
    eco.append(dict(economy=e, mean_value_diff=w_(r_, "V_obs") - w_(p_, "V_obs"), eo_gap=w_(ph, "sel") - w_(rh, "sel"), n_high=len(ph) + len(rh)))
E = pd.DataFrame(eco); m3 = smf.wls("eo_gap ~ mean_value_diff", data=E, weights=E.n_high).fit(cov_type="HC1")
h3 = pd.DataFrame([dict(rule="economies with at least 15 high-value customers in both the poorest 40% and the richest 60%",
                        economies=len(E), slope=m3.params.mean_value_diff, se_HC1=m3.bse.mean_value_diff, p=m3.pvalues.mean_value_diff,
                        weights="number of high-value customers")])
h3.to_csv(OUT / "h3_summary.csv", index=False); print(h3.round(4).T)

# 6. sample loss from missing covariates, by group (bank-account holders whose dormancy is known), from raw data
from common import load_raw, dormancy_2024, NOT_FIELDED
raw = load_raw()
b = dormancy_2024(raw[(raw.year == 2024) & (raw.account == 1) & ~raw.economy.isin(NOT_FIELDED)].copy())
b = b[b.dormant_fi.notna()].copy(); cov = ["educ", "inc_q", "in_workforce", "rural", "age"]; b["kept"] = b[cov].notna().all(1)
grp = {"All": np.ones(len(b), bool), "Women": b.female == 1, "Men": b.female == 0, "Rural": b.rural == 1, "Urban": b.rural == 0,
       "Poorest 40%": b.inc_q <= 2, "Richest 60%": b.inc_q >= 3, "Primary or less": b.educ == 1, "Tertiary": b.educ == 3,
       "Dormant": b.dormant_fi == 1, "Active": b.dormant_fi == 0}
loss = pd.DataFrame([dict(group=k, n=int(np.sum(m)), share_dropped=1 - b.kept[np.asarray(m)].mean()) for k, m in grp.items()])
loss.to_csv(OUT / "sample_loss_by_group.csv", index=False); print(loss.round(3).to_string(index=False))
b[cov].isna().mean().to_csv(OUT / "sample_loss_by_variable.csv"); b.groupby("economy").kept.mean().sort_values().to_csv(OUT / "sample_kept_by_economy.csv")

# 6b. accuracy and value cost of the group-blind model (value per targeted customer, survey weighted)
from sklearn.metrics import r2_score
wA = A.wn.values
def captured(vh):
    sel = vh >= np.quantile(vh, 0.8)
    return np.average(A.V_obs.values[sel], weights=wA[sel]), np.average(A.V_rev.values[sel], weights=wA[sel])
c0, cb = captured(A.v_hat.values), captured(vb)
pd.DataFrame([dict(model="full", AUC_dorm_weighted=roc_auc_score(M.dormant_fi.astype(int), M.p_dorm, sample_weight=M.wn),
                   value_R2=r2_score(A.V_obs, A.v_hat, sample_weight=wA), mean_value_targeted=c0[0], mean_revenue_value_targeted=c0[1], kept_count=1.0, kept_revenue=1.0),
              dict(model="group-blind", AUC_dorm_weighted=auc_blind, value_R2=r2_score(A.V_obs, vb, sample_weight=wA),
                   mean_value_targeted=cb[0], mean_revenue_value_targeted=cb[1], kept_count=cb[0] / c0[0], kept_revenue=cb[1] / c0[1])]).to_csv(OUT / "group_blind_cost.csv", index=False)

# 8. thresholded stylized model: binary outcome, shrinkage predictor
def sim(n=200000, gap=1.0, s=0.4, tau=0.5, q=0.2, target="value"):
    g = rng.integers(0, 2, n)  # 1 = disadvantaged
    mu = np.where(g == 1, 0.0, gap) if target == "value" else np.where(g == 1, gap, 0.0)
    y = mu + rng.normal(0, 1, n); yhat = mu + s * (y - mu) + rng.normal(0, tau, n)
    pos = y >= np.quantile(y, 1 - 0.165); sel = yhat >= np.quantile(yhat, 1 - q)
    return sel[pos & (g == 1)].mean() - sel[pos & (g == 0)].mean()
S = pd.DataFrame([dict(target=t, s=s, gap=gp, tpr_gap=sim(gap=gp, s=s, target=t)) for t in ["value", "churn"] for s in [0.2, 0.4, 0.6, 0.8, 1.0] for gp in [0.5, 1.0]])
S.to_csv(OUT / "simulation_thresholded_model.csv", index=False); print(S.round(3).to_string(index=False))
