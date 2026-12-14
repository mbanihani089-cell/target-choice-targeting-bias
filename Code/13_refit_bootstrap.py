"""Economy bootstrap that refits both models in every draw (B from CHURN_BOOT, default 100).
Each draw resamples economies with replacement, relabels repeated economies as separate groups,
refits out-of-fold LightGBM for dormancy and value, and recomputes the headline gaps."""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from common import OUT, CACHE, FEATURES, LGB, GKF
M = pd.read_pickle(CACHE / "M.pkl"); A = pd.read_pickle(CACHE / "A.pkl")
B = int(os.environ.get("CHURN_BOOT", 100)); rng = np.random.default_rng(2026)
P = dict(LGB, n_jobs=2)
def oof(make, X, y, g, w):
    p = np.zeros(len(y))
    for tr, te in GKF.split(X, y, g):
        m = make(); m.fit(X[tr], y[tr], sample_weight=w[tr])
        p[te] = m.predict_proba(X[te])[:, 1] if hasattr(m, "predict_proba") else m.predict(X[te])
    return p
def rate(sel, cond, mask, w):
    m = mask & cond; return np.average(sel[m], weights=w[m])
def draw(seed):
    eco = np.array(sorted(M.economy.unique())); es = rng.choice(eco, len(eco), replace=True)
    parts_m, parts_a = [], []
    for k, e in enumerate(es):
        parts_m.append(M[M.economy == e].assign(g=k)); parts_a.append(A[A.economy == e].assign(g=k))
    m_, a_ = pd.concat(parts_m), pd.concat(parts_a)
    p = oof(lambda: lgb.LGBMClassifier(**P), m_[FEATURES].to_numpy(float), m_.dormant_fi.astype(int).to_numpy(), m_.g.to_numpy(), m_.wn.to_numpy())
    v = oof(lambda: lgb.LGBMRegressor(**{**P, "objective": "poisson"}), a_[FEATURES].to_numpy(float), a_.V_obs.to_numpy(), a_.g.to_numpy(), a_.wn.to_numpy())
    fl = p >= np.quantile(p, .8); se = v >= np.quantile(v, .8); dy = m_.dormant_fi.to_numpy() == 1; hi = a_.high.to_numpy() == 1
    out = {}
    for name, col, d, c in [("income", "poor40", 1, 0), ("education", "educ", 1, 3)]:
        out[f"TPR_gap_{name}"] = rate(fl, dy, m_[col].to_numpy() == d, m_.wn.to_numpy()) - rate(fl, dy, m_[col].to_numpy() == c, m_.wn.to_numpy())
        out[f"EO_gap_{name}"] = rate(se, hi, a_[col].to_numpy() == d, a_.wn.to_numpy()) - rate(se, hi, a_[col].to_numpy() == c, a_.wn.to_numpy())
    return out
rows = []; t0 = time.time()
for b in range(B):
    rows.append(draw(b))
    if b % 10 == 0: print(b, round(time.time() - t0), flush=True)
D = pd.DataFrame(rows); D.to_csv(OUT / "refit_bootstrap_draws.csv", index=False)
S = D.agg(["mean", lambda s: s.quantile(.025), lambda s: s.quantile(.975)]).T; S.columns = ["mean", "ci_low", "ci_high"]
S["draws"] = B; S.to_csv(OUT / "refit_bootstrap_summary.csv"); print(S.round(3))
