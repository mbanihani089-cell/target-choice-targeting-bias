"""Step 3: profit-fairness frontier for value targeting (fixed 20% budget)."""
from common import *
A = pd.read_pickle(CACHE / "A.pkl")

def frontier(A, dis_mask, q=0.20, steps=41):
    w = A.wn.values; v = A.V_obs.values; vh = A.v_hat.values; hi = A.high.values == 1; dm = dis_mask.values
    budget = q * w.sum()
    def pick(mask, wb):
        idx = np.where(mask)[0]; idx = idx[np.argsort(-vh[idx])]
        return idx[np.cumsum(w[idx]) <= wb]
    base = vh >= np.quantile(vh, 1 - q)
    s0 = w[base & dm].sum() / w[base].sum(); pop = w[dm].sum() / w.sum()
    rows = []
    for s in np.linspace(s0, min(1.0, 2 * pop), steps):
        sel = np.zeros(len(A), bool); sel[pick(dm, s * budget)] = True; sel[pick(~dm, (1 - s) * budget)] = True
        eo_d = w[sel & hi & dm].sum() / w[hi & dm].sum(); eo_a = w[sel & hi & ~dm].sum() / w[hi & ~dm].sum()
        rows.append(dict(dis_share_of_budget=s, value_captured=(w * v)[sel].sum(), EO_dis=eo_d, EO_adv=eo_a, EO_gap=eo_d - eo_a))
    f = pd.DataFrame(rows)
    oi = np.argsort(-v); oracle = np.zeros(len(A), bool); oracle[oi[np.cumsum(w[oi]) <= budget]] = True
    f["value_rel_unconstrained"] = f.value_captured / f.value_captured.iloc[0]
    f["value_rel_oracle"] = f.value_captured / (w * v)[oracle].sum()
    return f, s0, pop

for name, mask in [("income", A.poor40 == 1), ("education", A.educ == 1)]:
    f, s0, pop = frontier(A, mask); i_eq = f.EO_gap.abs().idxmin()
    print(f"{name}: population share {pop:.3f}, unconstrained selection share {s0:.3f}, unconstrained EO gap {f.EO_gap.iloc[0]:.3f}, "
          f"value kept at equal opportunity {f.value_rel_unconstrained[i_eq]:.4f}")
    f.to_csv(OUT / f"frontier_{name}.csv", index=False)
