"""Figure: conceptual framework (black and white). Plain matplotlib, saved to figures/fig_framework.png."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "Figures" / "fig_framework.png"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "savefig.dpi": 400, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(6.3, 5.0))
ax.set_xlim(-0.5, 101); ax.set_ylim(0, 80); ax.axis("off")
K = "black"

def box(x, y, w, h, title, sub=None, lw=0.9, ls="-", fill="white", bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", lw=lw, ls=ls, ec=K, fc=fill))
    fw = "bold" if bold else "normal"
    if sub:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=7.5, fontweight=fw)
        ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=7, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=7.5 if bold else 7.5, fontweight=fw, linespacing=1.2)

def arrow(x1, y1, x2, y2, ls="-", lw=0.9, rad=0.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=K, lw=lw, ls=ls, mutation_scale=8,
                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))

def tag(x, y, s):
    ax.text(x, y, s, ha="center", va="center", fontsize=7.5, fontstyle="italic", fontweight="bold")

for x, s in [(9.5, "Customer\ncharacteristics"), (34, "Engagement\nfunnel"), (60, "Provider's\nprediction target"), (88, "Targeting\noutcome")]:
    ax.text(x, 76.5, s, ha="center", va="center", fontsize=8, fontstyle="italic", linespacing=1.1)

# customer characteristics
box(0.5, 57, 19, 12, "Payment links", "wages or transfers\npaid into account")
box(0.5, 39, 19, 12, "Economic position", "income, education,\nwork status")
box(0.5, 21, 19, 12, "Digital capability", "phone, smartphone,\ninternet use")

# engagement funnel
ax.add_patch(FancyBboxPatch((24, 19), 20, 52, boxstyle="round,pad=0.2,rounding_size=1", lw=0.6, ls=(0, (3, 2)), ec=K, fc="#eeeeee"))
box(25.5, 58, 17, 10, "Activity vs\ndormancy (churn)")
box(25.5, 40, 17, 10, "Engagement\nbreadth")
box(25.5, 22, 17, 10, "Customer value\n(CLV proxy)")
arrow(34, 58, 34, 50.3); arrow(34, 40, 34, 32.3)
arrow(19.8, 63, 25.3, 63)
tag(22.5, 65.5, "H4")
arrow(19.8, 45, 23.8, 45)
arrow(19.8, 27, 23.8, 27)

# prediction target
box(50, 56, 20, 12, "Retention target", "rank customers by\npredicted churn risk")
box(50, 22, 20, 12, "Value target", "rank customers by\npredicted value")
arrow(42.8, 63, 49.8, 62); arrow(42.8, 27, 49.8, 28)

# outcomes
box(76, 56, 23.8, 12, "Disadvantaged\nchurners flagged\nmore often")
box(76, 22, 23.8, 12, "Disadvantaged\nhigh-value customers\nselected less often")
arrow(70.2, 62, 75.8, 62); arrow(70.2, 28, 75.8, 28)
tag(73.0, 65, "H1"); tag(73.0, 25, "H2")

# moderator (H3), between the two rows
box(50, 40.5, 49.8, 9, "Moderators (H3): group difference in mean outcome\nand the model's share of individual signal $s$", lw=0.8, ls=(0, (4, 2)), bold=False)
arrow(73.0, 49.8, 73.0, 61.3, ls=(0, (4, 2)), lw=0.8)
arrow(73.0, 40.2, 73.0, 28.7, ls=(0, (4, 2)), lw=0.8)

# correction (H5)
box(50, 3, 49.8, 9, "Correction (H5): group-specific budget shares give\nequal opportunity at a small loss of captured value", lw=0.8, bold=False)
arrow(60, 12.3, 60, 21.7, lw=0.8)

fig.savefig(OUT); plt.close(fig); print("saved", OUT)
