"""Step 2: stage 1 (dormancy), stages 2-3 (breadth, observed value), SHAP driver rankings (H1),
fairness audit with 95% economy-bootstrap intervals (B = 500, predictions held fixed)."""
import lightgbm as lgb, shap
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, r2_score, mean_absolute_error
from common import *

M = pd.read_pickle(CACHE / "main.pkl")
X = M[FEATURES].astype(float); y = M.dormant_fi.astype(int).values; g = M.economy.values; wt = M.wn.values
p_log = oof(WLogit, X, y, g, wt)
p_gbm = oof(lambda: lgb.LGBMClassifier(**LGB), X, y, g, wt)
s1 = pd.DataFrame([dict(model=n, ROC_AUC=roc_auc_score(y, p, sample_weight=wt), PR_AUC=average_precision_score(y, p, sample_weight=wt),
                        Brier=brier_score_loss(y, p, sample_weight=wt), base_rate=np.average(y, weights=wt))
                   for n, p in [("Weighted logit (country controls)", p_log), ("LightGBM (weighted)", p_gbm)]])
print(s1.round(4).to_string(index=False))
Xfe = pd.concat([X[IND], pd.get_dummies(M.economy, drop_first=True, dtype=float)], axis=1)
fe = sm.GLM(y, sm.add_constant(Xfe), family=sm.families.Binomial(), freq_weights=wt).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0]})
ci = fe.conf_int()
orr = pd.DataFrame({"odds_ratio": np.exp(fe.params[IND]), "ci_low": np.exp(ci.loc[IND, 0]),
                    "ci_high": np.exp(ci.loc[IND, 1]), "p": fe.pvalues[IND]})
print(orr.round(3).to_string())

A = M[M.dormant_fi == 0].reset_index(drop=True)
Xa = A[FEATURES].astype(float); ga = A.economy.values; wa = A.wn.values
b_gbm = oof(lambda: lgb.LGBMRegressor(**LGB, objective="poisson"), Xa, A.breadth.values, ga, wa, "reg")
v_gbm = oof(lambda: lgb.LGBMRegressor(**LGB, objective="poisson"), Xa, A.V_obs.values, ga, wa, "reg")
s23 = pd.DataFrame([dict(stage="2 breadth", R2=r2_score(A.breadth, b_gbm, sample_weight=wa), MAE=mean_absolute_error(A.breadth, b_gbm, sample_weight=wa)),
                    dict(stage="3 observed value", R2=r2_score(A.V_obs, v_gbm, sample_weight=wa), MAE=mean_absolute_error(A.V_obs, v_gbm, sample_weight=wa))])
print(s23.round(4).to_string(index=False))

rng = np.random.default_rng(42)
def shap_imp(model, Xf, yf, wf, n=8000):
    model.fit(Xf, yf, sample_weight=wf); idx = rng.choice(len(Xf), min(n, len(Xf)), replace=False)
    sv = shap.TreeExplainer(model).shap_values(Xf.iloc[idx]); sv = sv[1] if isinstance(sv, list) else sv
    return pd.Series(np.abs(sv).mean(0), index=Xf.columns)
imp = pd.DataFrame({"dormancy": shap_imp(lgb.LGBMClassifier(**LGB), X, y, wt),
                    "breadth": shap_imp(lgb.LGBMRegressor(**LGB, objective="poisson"), Xa, A.breadth.values, wa),
                    "value": shap_imp(lgb.LGBMRegressor(**LGB, objective="poisson"), Xa, A.V_obs.values, wa)})
h1 = pd.DataFrame([dict(pair=f"{a} vs {b}", spearman=spearmanr(imp[a], imp[b])[0], p=spearmanr(imp[a], imp[b])[1])
                   for a, b in [("dormancy", "breadth"), ("dormancy", "value"), ("breadth", "value")]])
print(h1.round(3).to_string(index=False))

M["p_dorm"] = p_gbm; A["v_hat"] = v_gbm; A["high"] = (A.V_obs >= 5).astype(int)
M["flag"] = (M.p_dorm >= np.quantile(M.p_dorm, .8)).astype(int); A["sel"] = (A.v_hat >= np.quantile(A.v_hat, .8)).astype(int)
eco = np.array(sorted(M.economy.unique())); E = len(eco)
gm, gA = groups(M), groups(A); G = list(gm)
def sums(D, gmask, col, cond=None):
    num = np.zeros((E, len(G))); den = np.zeros((E, len(G)))
    ei = pd.Categorical(D.economy, categories=eco).codes
    base = np.ones(len(D), bool) if cond is None else cond
    for j, k in enumerate(G):
        m = gmask[k].values & base
        num[:, j] = np.bincount(ei[m], weights=(D.wn.values * D[col].values)[m], minlength=E)
        den[:, j] = np.bincount(ei[m], weights=D.wn.values[m], minlength=E)
    return num, den
S = {"dorm_obs": sums(M, gm, "dormant_fi"), "TPR_retention": sums(M, gm, "flag", (M.dormant_fi == 1).values),
     "high_value_share": sums(A, gA, "high"), "selection_rate": sums(A, gA, "sel"),
     "EO_value": sums(A, gA, "sel", (A.high == 1).values)}
point = pd.DataFrame({k: v[0].sum(0) / v[1].sum(0) for k, v in S.items()}, index=G)
Cnt = np.random.default_rng(42).multinomial(E, np.ones(E) / E, size=500)
boot = {k: (Cnt @ v[0]) / (Cnt @ v[1]) for k, v in S.items()}
tab = point.copy()
for k in S:
    lo, hi = np.nanpercentile(boot[k], 2.5, 0), np.nanpercentile(boot[k], 97.5, 0)
    tab[k] = [f"{p:.3f} [{l:.3f}, {h:.3f}]" for p, l, h in zip(point[k], lo, hi)]
tab["n_bank_holders"] = [int(gm[k].sum()) for k in G]; tab["n_active"] = [int(gA[k].sum()) for k in G]
pairs = [("Women", "Men"), ("Rural", "Urban"), ("Poorest 40%", "Richest 60%"), ("Primary or less", "Tertiary"),
         ("Age 65+", "Age 15-24"), ("Poor rural women", "Rich urban men")]
rows = []
for lo_g, hi_g in pairs:
    i, j = G.index(lo_g), G.index(hi_g)
    for k in ["TPR_retention", "EO_value"]:
        d = boot[k][:, i] - boot[k][:, j]
        rows.append(dict(comparison=f"{lo_g} minus {hi_g}", metric=k, gap=point.loc[lo_g, k] - point.loc[hi_g, k],
                         ci_low=np.nanpercentile(d, 2.5), ci_high=np.nanpercentile(d, 97.5)))
gaps = pd.DataFrame(rows); print(gaps.round(3).to_string(index=False))

s1.to_csv(OUT / "stage1_performance_v2.csv", index=False); orr.to_csv(OUT / "stage1_fe_logit_v2.csv")
s23.to_csv(OUT / "stage23_performance_v2.csv", index=False); imp.to_csv(OUT / "shap_importance_v2.csv")
h1.to_csv(OUT / "h1_v2.csv", index=False); tab.to_csv(OUT / "fairness_ci_v2.csv"); gaps.to_csv(OUT / "fairness_gaps_ci_v2.csv", index=False)
M.to_pickle(CACHE / "M.pkl"); A.to_pickle(CACHE / "A.pkl")
