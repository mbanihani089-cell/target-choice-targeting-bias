"""Step 4: decompose the value gap: (a) access products vs use, (b) SHAP attribution of the predicted gap,
(c) twofold Oaxaca-Blinder with pooled coefficients on observed value."""
import lightgbm as lgb, shap
from common import *
A = pd.read_pickle(CACHE / "A.pkl")
BLOCKS = {"Economic position (income, education, work)": ["inc_q", "educ", "in_workforce"],
          "Payment links and mobile money": ["acc_mobile", "opened_for_payment"],
          "Digital capability": ["phone", "smartphone", "phone_pin", "internet"],
          "Demographics (gender, age, rural)": ["female", "age", "age2", "rural"],
          "Country environment": CTRY}
ACCESS = ["v_borrow_formal", "v_insurance", "v_credit_card", "v_inflow_account", "v_interest"]
USE = ["v_save_formal", "v_store_balance", "v_wage_left"]
wm = lambda D, c: np.average(D[c], weights=D.wn)
COMP = [("Poorest 40% vs richest 60%", lambda D: D.poor40 == 1, lambda D: D.poor40 == 0),
        ("Primary or less vs tertiary", lambda D: D.educ == 1, lambda D: D.educ == 3)]
rows = []
for name, dis, adv in COMP:
    Dd, Da = A[dis(A)], A[adv(A)]; tot = wm(Da, "V_obs") - wm(Dd, "V_obs")
    acc = sum(wm(Da, c) - wm(Dd, c) for c in ACCESS); use = sum(wm(Da, c) - wm(Dd, c) for c in USE)
    rows.append(dict(comparison=name, total_gap=tot, access_products=acc, use_given_account=use, access_share=acc / tot))
comp = pd.DataFrame(rows); print(comp.round(3).to_string(index=False))

mv = lgb.LGBMRegressor(**LGB, objective="poisson").fit(A[FEATURES].astype(float), A.V_obs, sample_weight=A.wn)
sidx = np.random.default_rng(7).choice(len(A), 12000, replace=False); As = A.iloc[sidx]
svd = pd.DataFrame(shap.TreeExplainer(mv).shap_values(As[FEATURES].astype(float)), columns=FEATURES, index=As.index)
rows = []
for name, dis, adv in COMP:
    m, a_ = dis(As), adv(As)
    diff = {b: np.average(svd.loc[a_, c].sum(1), weights=As.wn[a_]) - np.average(svd.loc[m, c].sum(1), weights=As.wn[m]) for b, c in BLOCKS.items()}
    tot = sum(diff.values()); rows += [dict(comparison=name, block=b, contribution_log=d, share=d / tot) for b, d in diff.items()]
shp = pd.DataFrame(rows); print(shp.round(3).to_string(index=False))

rows = []
for name, dis, adv in COMP:
    m, a_ = dis(A), adv(A); P = A[m | a_]; Xp = sm.add_constant(P[FEATURES].astype(float))
    beta = sm.WLS(P.V_obs, Xp, weights=P.wn).fit().params
    am, mm = a_[m | a_].values, m[m | a_].values
    dx = pd.Series(np.average(Xp[am], axis=0, weights=P.wn[am]) - np.average(Xp[mm], axis=0, weights=P.wn[mm]), index=Xp.columns)
    gap = wm(P[am], "V_obs") - wm(P[mm], "V_obs")
    expl = {b: float((dx[c] * beta[c]).sum()) for b, c in BLOCKS.items()}
    rows += [dict(comparison=name, block=b, explained=e, share_of_gap=e / gap) for b, e in expl.items()]
    rows.append(dict(comparison=name, block="Unexplained (coefficients)", explained=gap - sum(expl.values()), share_of_gap=(gap - sum(expl.values())) / gap))
    rows.append(dict(comparison=name, block="TOTAL GAP", explained=gap, share_of_gap=1.0))
ob = pd.DataFrame(rows); print(ob.round(3).to_string(index=False))
comp.to_csv(OUT / "decomp_components.csv", index=False); shp.to_csv(OUT / "decomp_shap.csv", index=False); ob.to_csv(OUT / "decomp_oaxaca.csv", index=False)
