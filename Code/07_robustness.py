"""Step 8: robustness of the sign reversal: seeds, weights, model families, information set,
symmetric dormancy, leave-one-region-out."""
import lightgbm as lgb
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from common import *
M = pd.read_pickle(CACHE / "M.pkl"); A = pd.read_pickle(CACHE / "A.pkl"); sym = pd.read_pickle(CACHE / "sym.pkl")

def gaps_from(Mx, Ax, ycol, weighted=True):
    wM = Mx.wn.values if weighted else np.ones(len(Mx)); wA = Ax.wn.values if weighted else np.ones(len(Ax))
    fl = Mx.p.values >= np.quantile(Mx.p, .8); se = Ax.vh.values >= np.quantile(Ax.vh, .8)
    dy = Mx[ycol].values == 1; hi = Ax.high.values == 1; out = {}
    for name, dM, aM, dA, aA in [("income", Mx.poor40 == 1, Mx.poor40 == 0, Ax.poor40 == 1, Ax.poor40 == 0),
                                 ("education", Mx.educ == 1, Mx.educ == 3, Ax.educ == 1, Ax.educ == 3)]:
        tpr = lambda m: np.average(fl[m & dy], weights=wM[m & dy]); eo = lambda m: np.average(se[m & hi], weights=wA[m & hi])
        out[f"TPR_gap_{name}"] = tpr(dM.values) - tpr(aM.values); out[f"EO_gap_{name}"] = eo(dA.values) - eo(aA.values)
    return out

rows = []
def run_spec(label, Mx, Ax, feats, make_c, make_r, ycol="dormant_fi", weighted=True):
    Mx, Ax = Mx.copy(), Ax.copy()
    wm_ = Mx.wn.values if weighted else np.ones(len(Mx)); wa_ = Ax.wn.values if weighted else np.ones(len(Ax))
    Mx["p"] = oof(make_c, Mx[feats].astype(float), Mx[ycol].astype(int).values, Mx.economy.values, wm_)
    Ax["vh"] = oof(make_r, Ax[feats].astype(float), Ax.V_obs.values, Ax.economy.values, wa_, "reg")
    r = gaps_from(Mx, Ax, ycol, weighted); r["spec"] = label; r["AUC_dorm"] = roc_auc_score(Mx[ycol].astype(int), Mx.p); rows.append(r)
mkc = lambda s=42: (lambda: lgb.LGBMClassifier(**{**LGB, "random_state": s}))
mkr = lambda s=42: (lambda: lgb.LGBMRegressor(**{**LGB, "random_state": s, "objective": "poisson"}))
run_spec("Main (LightGBM, weighted)", M, A, FEATURES, mkc(), mkr())
for s in [1, 2, 3, 4, 5]: run_spec(f"Seed {s}", M, A, FEATURES, mkc(s), mkr(s))
run_spec("Unweighted", M, A, FEATURES, mkc(), mkr(), weighted=False)
run_spec("Logit and Poisson GLM", M, A, FEATURES, WLogit, WPois)
run_spec("HistGradientBoosting", M, A, FEATURES, lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42),
         lambda: HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05, random_state=42))
run_spec("Group and country features only", M, A, ["female", "age", "age2", "educ", "inc_q", "rural", "in_workforce"] + CTRY, mkc(), mkr())
S_ = sym.copy(); S_["dormant_sym"] = S_.dormant_sym.astype(int)
As = S_[S_.dormant_sym == 0].copy(); As["high"] = (As.V_obs >= 5).astype(int)
run_spec("Symmetric dormancy (bank or mobile money)", S_, As, FEATURES + ["acc_fi"], mkc(), mkr(), ycol="dormant_sym")
rob = pd.DataFrame(rows).set_index("spec"); print(rob.round(3).to_string())

lr = []
for reg in M.regionwb.unique():
    trM, teM = M.regionwb != reg, M.regionwb == reg; trA, teA = A.regionwb != reg, A.regionwb == reg
    mc = lgb.LGBMClassifier(**LGB).fit(M.loc[trM, FEATURES].astype(float), M.loc[trM, "dormant_fi"].astype(int), sample_weight=M.loc[trM, "wn"])
    mr = lgb.LGBMRegressor(**LGB, objective="poisson").fit(A.loc[trA, FEATURES].astype(float), A.loc[trA, "V_obs"], sample_weight=A.loc[trA, "wn"])
    Mt, At = M[teM].copy(), A[teA].copy()
    Mt["p"] = mc.predict_proba(Mt[FEATURES].astype(float))[:, 1]; At["vh"] = mr.predict(At[FEATURES].astype(float))
    r = gaps_from(Mt, At, "dormant_fi"); r["region"] = reg; r["n"] = int(teM.sum()); r["AUC_dorm"] = roc_auc_score(Mt.dormant_fi.astype(int), Mt.p); lr.append(r)
lro = pd.DataFrame(lr).set_index("region"); print(lro.round(3).to_string())
rob.to_csv(OUT / "robustness_specs.csv"); lro.to_csv(OUT / "robustness_leave_region_out.csv")
