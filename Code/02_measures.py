"""Step 1: dormancy (bank accounts, fin7-confirmed; symmetric version), observed value, features, weights.
Writes _cache/a24.pkl, _cache/main.pkl, _cache/sym.pkl."""
from common import *

raw = load_raw()
a = raw[(raw.year == 2024) & (raw.account == 1) & ~raw.economy.isin(NOT_FIELDED)].copy()
a = dormancy_2024(a)
a["v_save_formal"] = a.fin17a.fillna(0).clip(0, 1); a["v_interest"] = a.fin17e.fillna(0).clip(0, 1)
a["v_insurance"] = a.fin19.fillna(0).clip(0, 1)
a["v_borrow_formal"] = ((a.fin22a == 1) | (a.fin22a_1 == 1)).astype(int)
a["v_credit_card"] = a.fin22g.fillna(0).clip(0, 1); a["v_store_balance"] = a.fin8.fillna(0).clip(0, 1)
a["v_wage_left"] = (a.fin36 == 2).astype(int)
a["v_inflow_account"] = ((a.receive_wages == 1) | (a.receive_transfers == 1) | (a.receive_pensions == 1)).astype(int)
a["V_obs"] = a[[c for c in a.columns if c.startswith("v_")]].sum(1)
BREADTH = ["anydigpayment", "merchantpay_dig", "fin26a", "fin26b", "fin8", "fin9b", "fin17a", "fin17b",
           "fin22a", "fin22a_1", "fin19", "fin28", "fin29"]
a["breadth"] = a[BREADTH].fillna(0).clip(0, 1).sum(1)
a["age2"] = a.age ** 2 / 100
a["phone"] = (a.con1 == 1).astype(float); a["smartphone"] = ((a.con1 == 1) & (a.con9 == 1)).astype(float)
a["phone_pin"] = (a.con18 == 1).astype(float); a["opened_for_payment"] = (a.fin4 == 1).astype(float)
a["internet"] = a.internet_use.fillna(0); a["acc_mobile"] = a.account_mob.fillna(0); a["acc_fi"] = a.account_fin.fillna(0)
for c in CTRY:
    a[c] = a.groupby("regionwb")[c].transform(lambda s: s.fillna(s.median()))
a = a.dropna(subset=["educ", "inc_q", "in_workforce", "rural", "age"])
a["wn"] = a.wgt / a.groupby("economy").wgt.transform("mean")
main = a[a.dormant_fi.notna()].reset_index(drop=True)
sym = a[a.dormant_sym.notna()].reset_index(drop=True)
a.to_pickle(CACHE / "a24.pkl"); main.to_pickle(CACHE / "main.pkl"); sym.to_pickle(CACHE / "sym.pkl")
w = lambda x, c: np.average(x[c], weights=x.wgt)
print("Main: n=%d, economies=%d, dormant=%d, weighted rate=%.3f" % (len(main), main.economy.nunique(), main.dormant_fi.sum(), w(main, "dormant_fi")))
print("Symmetric: n=%d, dormant=%d, weighted rate=%.3f" % (len(sym), sym.dormant_sym.sum(), w(sym, "dormant_sym")))
