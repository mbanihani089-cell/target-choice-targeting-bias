"""Reversal figure: (a) targeting gaps under retention and value targets with 95% intervals;
(b) value kept as the value-targeting gap closes. Plain matplotlib.
Inputs: Results/fairness_gaps_ci_v2.csv (argument 1) and Results/frontier_v3.csv (argument 2)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
gaps_csv = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "Results" / "fairness_gaps_ci_v2.csv"
front_csv = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "Results" / "frontier_v3.csv"
out = HERE.parent / "Figures" / "fig_reversal_frontier.png"

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight"})
gp = pd.read_csv(gaps_csv); fr = pd.read_csv(front_csv)
labs = {"Women minus Men": "Women vs men", "Rural minus Urban": "Rural vs urban", "Poorest 40% minus Richest 60%": "Poorest 40%\nvs richest 60%",
        "Primary or less minus Tertiary": "Primary vs\ntertiary education", "Age 65+ minus Age 15-24": "Age 65+ vs 15 to 24",
        "Poor rural women minus Rich urban men": "Poor rural women\nvs rich urban men"}
comps = list(labs)
BLUE, RED, PURP = "#2c7fb8", "#c0392b", "#6a3d9a"

# Methods:
# 1. Panel a: gaps from Results/fairness_gaps_ci_v2.csv (out-of-fold LightGBM, 20% budget); intervals from 500 economy bootstrap draws with predictions held fixed.
# 2. Retention gap = disadvantaged minus comparison share of truly dormant flagged; value gap = same for truly high-value customers selected.
# 3. Panel b: fixed survey-weighted budget of 20% of active customers; the disadvantaged group's budget share rises from the common cut-off.
# 4. Value kept = observed value (product count) of targeted customers relative to the common cut-off; education is primary vs tertiary.
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.4, 3.0), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.45))
for k, (met, col, lab, mk) in enumerate([("TPR_retention", BLUE, "Retention targeting", "o"), ("EO_value", RED, "Value targeting", "s")]):
    sub = gp[gp.metric == met].set_index("comparison").loc[comps]
    yy = np.arange(len(comps)) + (k - 0.5) * 0.28
    a1.errorbar(sub.gap, yy, xerr=[sub.gap - sub.ci_low, sub.ci_high - sub.gap], fmt=mk, ms=3.5, color=col, elinewidth=1, capsize=0, label=lab)
a1.axvline(0, color="#888888", lw=0.8, zorder=0)
a1.set_yticks(range(len(comps))); a1.set_yticklabels([labs[c] for c in comps]); a1.invert_yaxis()
a1.set_xticks([-0.6, -0.3, 0, 0.3]); a1.set_xlabel("Gap in true positives targeted\n(disadvantaged minus comparison)")
a1.legend(loc="lower left", bbox_to_anchor=(-0.05, 1.0), ncol=1, handletextpad=0.3, borderaxespad=0.2)
a1.margins(x=0.06, y=0.06)
for comp, col, ls, lab in [("income", RED, "-", "Income"), ("education", PURP, "--", "Education")]:
    t = fr[fr.comparison == comp]
    a2.plot(t.EO_gap, t.kept_count * 100, color=col, lw=1.4, ls=ls)
    a2.scatter(t.EO_gap.iloc[0], 100, color=col, s=14, zorder=3)
    eq = t[t.point == "equal opportunity"].iloc[0]
    a2.scatter(eq.EO_gap, eq.kept_count * 100, color=col, marker="D", s=16, zorder=3)
    a2.annotate(lab, (t.EO_gap.iloc[0], 100), xytext=(0, 4), textcoords="offset points", fontsize=8, color=col, ha="left", va="bottom")
a2.axvline(0, color="#888888", lw=0.8, zorder=0)
a2.set_xlabel("Equal-opportunity gap\nin value targeting"); a2.set_ylabel("Value kept (%)")
a2.margins(x=0.05, y=0.08)
for ax, letter, dx in [(a1, "a", -0.75), (a2, "b", -0.3)]:
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
fig.savefig(out); plt.close(fig)
print("saved", out)
