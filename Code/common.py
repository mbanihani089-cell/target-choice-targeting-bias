"""Shared settings and helpers for the Beyond Customer Churn Prediction analysis.
Input and output folders can be set with the environment variables CHURN_ROOT and CHURN_OUT;
by default they are this project folder and its Results/ subfolder."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import GroupKFold

ROOT = Path(os.environ.get("CHURN_ROOT", Path(__file__).resolve().parents[1]))
OUT = Path(os.environ.get("CHURN_OUT", ROOT / "Results"))
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "_cache"; CACHE.mkdir(exist_ok=True)
RAW = ROOT / "Data" / "Raw" / "findex_emerging_2021_2024_with_controls.zip"

# Economies where the 2024 account-activity module (fin5, fin6) was not fielded
NOT_FIELDED = ["Algeria", "China", "Iran, Islamic Rep.", "Libya", "Mauritius", "Russian Federation", "Ukraine"]
IND = ["female", "age", "age2", "educ", "inc_q", "in_workforce", "rural", "acc_mobile",
       "opened_for_payment", "phone", "smartphone", "phone_pin", "internet"]
CTRY = ["log_gdppc_ppp", "internet_users_pct", "mobile_subs_per100", "private_credit_gdp",
        "bank_branches_per100k", "wgi_regulatory_quality", "wgi_rule_of_law"]
FEATURES = IND + CTRY
LGB = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=42, n_jobs=4)
GKF = GroupKFold(n_splits=5)


def load_raw():
    return pd.read_csv(RAW, low_memory=False)


def dormancy_2024(a):
    """2024 items: fin5 deposit and fin6 withdrawal frequency (1 weekly, 2 monthly, 3 less often, 4 never);
    fin7 any deposit or withdrawal in past 12 months (asked of infrequent users); fin13a-c mobile money."""
    fi_act = a.fin5.isin([1, 2]) | a.fin6.isin([1, 2]) | (a.fin7 == 1)
    fi_dor = (a.fin7 == 0) | ((a.fin5 == 4) & (a.fin6 == 4) & (a.fin7 != 1))
    a["dormant_fi"] = np.where(a.account_fin == 1, np.where(fi_act, 0.0, np.where(fi_dor, 1.0, np.nan)), np.nan)
    mm_act = a.fin13a.isin([1, 2, 3]) | a.fin13b.isin([1, 2, 3]) | a.fin13c.isin([1, 2, 3])
    mm_dor = (a.fin13a == 4) & (a.fin13b == 4) & (a.fin13c == 4)
    act = fi_act | mm_act
    a["dormant_sym"] = np.where(~act & (fi_dor | mm_dor), 1.0, np.where(act, 0.0, np.nan))
    return a


def oof(make, X, y, groups, w, kind="clf"):
    """Out-of-fold predictions, folds grouped by economy."""
    p = np.zeros(len(y))
    for tr, te in GKF.split(X, y, groups):
        m = make(); m.fit(X.iloc[tr], y[tr], sample_weight=w[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1] if kind == "clf" else m.predict(X.iloc[te])
    return p


class WLogit:
    def fit(self, X, y, sample_weight=None):
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        self.m = sm.GLM(y, sm.add_constant((X - self.mu) / self.sd), family=sm.families.Binomial(),
                        freq_weights=sample_weight).fit()
        return self

    def predict_proba(self, X):
        p = self.m.predict(sm.add_constant((X - self.mu) / self.sd, has_constant="add"))
        return np.c_[1 - p, p]


class WPois:
    def fit(self, X, y, sample_weight=None):
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        self.m = sm.GLM(y, sm.add_constant((X - self.mu) / self.sd), family=sm.families.Poisson(),
                        freq_weights=sample_weight).fit()
        return self

    def predict(self, X):
        return self.m.predict(sm.add_constant((X - self.mu) / self.sd, has_constant="add"))


def groups(D):
    f, r, p = D.female == 1, D.rural == 1, D.poor40 == 1
    return {"Women": f, "Men": ~f, "Rural": r, "Urban": ~r, "Poorest 40%": p, "Richest 60%": ~p,
            "Primary or less": D.educ == 1, "Tertiary": D.educ == 3, "Age 15-24": D.age <= 24, "Age 65+": D.age >= 65,
            "Poor rural women": p & r & f, "Poor rural men": p & r & ~f,
            "Rich urban women": ~p & ~r & f, "Rich urban men": ~p & ~r & ~f}
