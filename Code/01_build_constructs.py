"""
01_build_constructs.py
Builds the 2024 analysis sample for "Beyond Customer Churn Prediction":
account dormancy (churn-risk proxy), engagement breadth and intensity,
and the components of the value-potential index.

Input : ../Data/Raw/findex_emerging_2021_2024_with_controls.zip
Output: ../Data/Cleaned/churn_sample_2024.zip
        ../Results/sample_flow_2024.csv
        ../Results/dormancy_by_group_2024.csv
        ../Results/dormancy_by_economy_2024.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "Data" / "Raw" / "findex_emerging_2021_2024_with_controls.zip"
OUT = ROOT / "Data" / "Cleaned"
RES = ROOT / "Results"
OUT.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

# Economies where the account activity module (fin5, fin6) was not fielded in 2024
NOT_FIELDED = ["Algeria", "China", "Iran, Islamic Rep.", "Libya", "Mauritius",
               "Russian Federation", "Ukraine"]

d = pd.read_csv(RAW, low_memory=False)
d = d[d.year == 2024].copy()
flow = [("2024 wave, emerging economies", len(d), d.economy.nunique())]

a = d[d.account == 1].copy()
flow.append(("Account holders", len(a), a.economy.nunique()))

# ---- Dormancy ---------------------------------------------------------
# Financial institution account: fin5 deposit frequency, fin6 withdrawal frequency
# (1 weekly, 2 monthly, 3 less than monthly, 4 never); fin7 = any deposit or
# withdrawal in the past 12 months, asked of less-than-monthly users.
fi_active = a.fin5.isin([1, 2]) | a.fin6.isin([1, 2]) | (a.fin7 == 1)
fi_dormant = (a.fin7 == 0) | ((a.fin5 == 4) & (a.fin6 == 4))
# Mobile money: fin13a deposits, fin13b sends, fin13c cash-outs
mm_active = a.fin13a.isin([1, 2, 3]) | a.fin13b.isin([1, 2, 3]) | a.fin13c.isin([1, 2, 3])
mm_dormant = (a.fin13a == 4) & (a.fin13b == 4) & (a.fin13c == 4)

active = fi_active | mm_active
dormant = ~active & (fi_dormant | mm_dormant)
a["dormant"] = np.where(dormant, 1.0, np.where(active, 0.0, np.nan))
a["dormant_fi_only"] = np.where(fi_dormant & ~fi_active, 1.0,
                                np.where(fi_active, 0.0, np.nan))

und = a.dormant.isna()
nf = a.economy.isin(NOT_FIELDED)
flow.append(("  undetermined: module not fielded (7 economies)", int((und & nf).sum()), a[und & nf].economy.nunique()))
flow.append(("  undetermined: don't know / refused or skipped", int((und & ~nf).sum()), a[und & ~nf].economy.nunique()))

s = a[~nf & a.dormant.notna()].copy()
flow.append(("Analysis sample (dormancy determined)", len(s), s.economy.nunique()))
flow.append(("  of which dormant", int(s.dormant.sum()), None))
flow.append(("  of which active (Stage 2 and 3 sample)", int((s.dormant == 0).sum()), None))

# ---- Engagement breadth (13 uses; 0/1 each, missing treated as 0) -----
BREADTH = ["anydigpayment", "merchantpay_dig", "fin26a", "fin26b", "fin8", "fin9b",
           "fin17a", "fin17b", "fin22a", "fin22a_1", "fin19", "fin28", "fin29"]
s["breadth"] = s[BREADTH].fillna(0).clip(0, 1).sum(axis=1)

# ---- Engagement intensity: most frequent money movement --------------
# 3 = weekly, 2 = monthly, 1 = less often, 0 = never/none reported
freq_cols = ["fin5", "fin6", "fin13a", "fin13b", "fin13c"]
def to_int(x):
    return x.map({1: 3, 2: 2, 3: 1, 4: 0})
s["intensity"] = pd.concat([to_int(s[c]) for c in freq_cols], axis=1).max(axis=1)

# ---- Value-potential components (V) ----------------------------------
s["v_save_formal"] = s.fin17a.fillna(0).clip(0, 1)
s["v_interest"] = s.fin17e.fillna(0).clip(0, 1)
s["v_insurance"] = s.fin19.fillna(0).clip(0, 1)
s["v_borrow_formal"] = ((s.fin22a == 1) | (s.fin22a_1 == 1)).astype(int)
s["v_credit_card"] = s.fin22g.fillna(0).clip(0, 1)
s["v_store_balance"] = s.fin8.fillna(0).clip(0, 1)
s["v_wage_left"] = (s.fin36 == 2).astype(int)
s["v_inflow_account"] = ((s.receive_wages == 1) | (s.receive_transfers == 1) |
                         (s.receive_pensions == 1)).astype(int)
VCOLS = [c for c in s.columns if c.startswith("v_")]
s["V_raw"] = s[VCOLS].sum(axis=1)

# ---- Groups for the fairness audit -----------------------------------
s["young"] = (s.age <= 24).astype(int)
s["older"] = (s.age >= 65).astype(int)
s["low_educ"] = (s.educ == 1).astype(int)

keep = (["year", "economy", "economycode", "regionwb", "wpid_random", "wgt",
         "female", "age", "age_group", "educ", "inc_q", "poor40", "in_workforce", "rural",
         "account_fin", "account_mob", "dig_account", "fin4", "fin36", "fin40",
         "con1", "con9", "internet_use", "fin11_2", "con18",
         "dormant", "dormant_fi_only", "breadth", "intensity", "V_raw", "young", "older", "low_educ"]
        + BREADTH + VCOLS +
        ["gdppc_ppp", "log_gdppc_ppp", "gdp_growth", "inflation", "internet_users_pct",
         "mobile_subs_per100", "private_credit_gdp", "bank_branches_per100k", "atms_per100k",
         "urban_pop_pct", "female_lfp", "wgi_regulatory_quality", "wgi_rule_of_law",
         "wgi_gov_effectiveness", "wgi_control_corruption"])
keep = list(dict.fromkeys(c for c in keep if c in s.columns))
s[keep].to_csv(OUT / "churn_sample_2024.zip", index=False,
               compression={"method": "zip", "archive_name": "churn_sample_2024.csv"})

pd.DataFrame(flow, columns=["step", "respondents", "economies"]).to_csv(RES / "sample_flow_2024.csv", index=False)

def wmean(x, col):
    return np.average(x[col], weights=x.wgt)

rows = [("All", "", len(s), wmean(s, "dormant"))]
for g, lab in [("female", {0: "Men", 1: "Women"}), ("rural", {0: "Urban", 1: "Rural"}),
               ("poor40", {0: "Richest 60%", 1: "Poorest 40%"}),
               ("educ", {1: "Primary or less", 2: "Secondary", 3: "Tertiary"}),
               ("young", {1: "Age 15-24"}), ("older", {1: "Age 65+"})]:
    for k, grp in s.groupby(g):
        if k in lab:
            rows.append((g, lab[k], len(grp), wmean(grp, "dormant")))
pd.DataFrame(rows, columns=["group", "level", "n", "dormancy_rate_weighted"]).round(4) \
  .to_csv(RES / "dormancy_by_group_2024.csv", index=False)

eco = s.groupby(["economy", "regionwb"]).apply(
    lambda x: pd.Series({"n": len(x), "dormancy_rate_weighted": wmean(x, "dormant"),
                         "breadth_mean_active": np.average(x.loc[x.dormant == 0, "breadth"],
                                                           weights=x.loc[x.dormant == 0, "wgt"])}),
    include_groups=False).reset_index().sort_values("dormancy_rate_weighted", ascending=False)
eco.round(4).to_csv(RES / "dormancy_by_economy_2024.csv", index=False)

print(pd.DataFrame(flow, columns=["step", "respondents", "economies"]).to_string(index=False))
print(pd.read_csv(RES / "dormancy_by_group_2024.csv").to_string(index=False))
