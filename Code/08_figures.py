"""Figure: (a) sign reversal of targeting bias with 95% intervals; (b) profit-fairness frontier. Plain matplotlib."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
gp = pd.read_csv(OUT / "fairness_gaps_ci_v2.csv")
fi, fe_ = pd.read_csv(OUT / "frontier_income.csv"), pd.read_csv(OUT / "frontier_education.csv")
labs = {"Women minus Men": "Women vs men", "Rural minus Urban": "Rural vs urban", "Poorest 40% minus Richest 60%": "Poorest 40% vs richest 60%",
        "Primary or less minus Tertiary": "Primary vs tertiary education", "Age 65+ minus Age 15-24": "Age 65+ vs 15-24",
        "Poor rural women minus Rich urban men": "Poor rural women vs rich urban men"}
comps = list(labs)
fig = plt.figure(figsize=(6.9, 3.4))
a1 = fig.add_axes([0.28, 0.15, 0.27, 0.66]); a2 = fig.add_axes([0.72, 0.15, 0.27, 0.66])
for k, (met, col, lab) in enumerate([("TPR_retention", "#2c7fb8", "Retention targeting"), ("EO_value", "#c0392b", "Value targeting")]):
    sub = gp[gp.metric == met].set_index("comparison").loc[comps]
    yy = np.arange(len(comps)) + (k - 0.5) * 0.25
    a1.errorbar(sub.gap, yy, xerr=[sub.gap - sub.ci_low, sub.ci_high - sub.gap], fmt="o", ms=3.5, color=col, elinewidth=1, capsize=0, label=lab)
a1.axvline(0, color="#888888", lw=0.8, zorder=0)
a1.set_yticks(range(len(comps))); a1.set_yticklabels([labs[c] for c in comps]); a1.invert_yaxis()
a1.set_xlabel("Gap in true positives targeted\n(disadvantaged minus comparison)"); a1.set_title("Same data, opposite bias", loc="left")
a1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0); a1.margins(x=0.05)
for f_, col, lab in [(fi, "#c0392b", "Income"), (fe_, "#7a3b9e", "Education")]:
    t = f_[f_.EO_gap <= 0.05]
    a2.plot(t.EO_gap, t.value_rel_unconstrained * 100, color=col, lw=1.4, label=lab); a2.scatter(t.EO_gap.iloc[0], 100, color=col, s=14, zorder=3)
a2.axvline(0, color="#888888", lw=0.8, zorder=0); a2.margins(0.05)
a2.set_xlabel("Equal-opportunity gap\nin value targeting"); a2.set_ylabel("Value captured (%)"); a2.set_title("Fairness costs 2 to 4% of value", loc="left")
a2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, handlelength=1.2, borderaxespad=0)
fig.text(0.005, 0.95, "a", fontweight="bold", fontsize=10); fig.text(0.615, 0.95, "b", fontweight="bold", fontsize=10)
fig.savefig(OUT / "fig_reversal_frontier.png"); plt.close(fig)
print("saved", OUT / "fig_reversal_frontier.png")
