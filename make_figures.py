"""
Make Figures 1-3 of the paper from the saved results.

  figures/fig1_replication.pdf  Err(bagging) - Err(default forest) across SNRs (Experiment 1)
  figures/fig2_df_low.pdf       degrees of freedom vs reduction in test error, SNR 0.05 (Experiment 2)
  figures/fig3_df_high.pdf      the same at SNR 6 (Experiment 2)

A PNG copy of each figure is saved as well (for the README).

Usage:  python make_figures.py
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from bias_variance import gain_split

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)

# ---------------------------------------------------------------- style
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
BLUE, INK, MUTED, GRID = "#2a78d6", "#1f1f1e", "#6b6a64", "#e9e8e4"
C_RF, C_OTHER, C_BAG = "#1f5fa8", "#d9622b", "#2b2b2a"
WIDTH = 5.0                     # inches, about 0.9 x the NeurIPS text width
HALO = [pe.withStroke(linewidth=2.6, foreground="white")]


def load(name):
    return json.loads((HERE / "results" / name).read_text())["rows"]


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


# ================================================================ Figure 1
def figure1():
    rows = [r for r in load("replication.json") if r["method"] == "Random features 0.2" and r["snr"] <= 6.01]
    rows.sort(key=lambda r: r["snr"])
    snr = np.array([r["snr"] for r in rows])
    diff = np.array([r["diff_vs_bagging"] for r in rows])
    se = np.array([r["diff_se"] for r in rows])
    # values read off Figure 4 (MARS, n = 200) of Mentch and Zhou (2020)
    paper = {0.05: 48, 0.09: 25.5, 0.14: 17, 0.25: 8.7, 0.42: 4.2, 0.71: 1.3,
             1.22: -0.3, 2.07: -1.9, 3.52: -2.5, 6.0: -3.2}

    fig, ax = plt.subplots(figsize=(WIDTH, 2.15))
    ax.axhline(0, color=MUTED, lw=0.7, ls=(0, (4, 3)))
    ax.fill_between(snr, diff - 2 * se, diff + 2 * se, color=BLUE, alpha=0.18, lw=0)
    ax.plot(snr, diff, color=BLUE, lw=1.6, marker="o", ms=3.2, label="This replication (mean $\\pm$ 2 s.e.)")
    ax.plot(list(paper), list(paper.values()), ls="none", marker="o", ms=4.5, mfc="white", mec=INK, mew=0.9,
            label="Mentch and Zhou (2020), Figure 4")
    ax.set_xscale("log")
    ticks = list(paper)
    ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
    ax.set_xlabel("Signal-to-noise ratio (log scale)")
    ax.set_ylabel("Err(bagging) $-$ Err(forest)")
    ax.legend(frameon=False, loc="upper right", handlelength=1.6)
    style(ax)
    save(fig, "fig1_replication")


# ================================================================ Figures 2-3
RANDOM_FEATURES = ["Random features 0.2", "Random features 0.4", "Random features 0.6",
                   "Random features 0.8", "Bagging"]          # the blue path, ending at bagging
OTHERS = ["Random split (20 best)", "Random subspace",
          "Randomized outputs", "Linear combinations", "Random weights"]

# label positions (offset in points, alignment), chosen by hand so that labels do not overlap
LABELS = {
    0.05: {"Random split (20 best)": (-4, 9, "left"),
           "Random subspace": (9, 3, "left"), "Randomized outputs": (9, -3, "left"),
           "Linear combinations": (9, 1, "left"), "Random weights": (-8, 7, "right"),
           "Random features 0.2": (7, 3, "left"), "Random features 0.4": (-7, -2, "right"),
           "Random features 0.6": (-7, -2, "right"), "Random features 0.8": (-7, -4, "right"),
           "Bagging": (7, -9, "left")},
    6.0: {"Random split (20 best)": (5, -9, "left"),
          "Random subspace": (9, 0, "left"), "Randomized outputs": (9, -1, "left"),
          "Linear combinations": (9, 0, "left"), "Random weights": (-6, 9, "right"),
          "Random features 0.2": (8, -2, "left"), "Random features 0.4": (-1, 9, "center"),
          "Random features 0.6": (1, 9, "center"), "Random features 0.8": (8, 3, "left"),
          "Bagging": (7, -10, "left")},
}
TITLES = {0.05: "SNR = 0.05: fewer degrees of freedom, larger reduction in error",
          6.0: "SNR = 6: similar degrees of freedom, very different reductions in error"}


def df_figure(snr, name, ylim):
    rows = load("randomizations.json")
    df = {r["method"]: r["df"] for r in rows if r["snr"] == snr}
    gain = {m: gain_split(rows, m, snr)[0] for m in df}
    methods = RANDOM_FEATURES + OTHERS
    x_all = np.array([df[m] for m in methods]); y_all = np.array([gain[m] for m in methods])
    rho = spearmanr(x_all, y_all).correlation

    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    # shaded band: methods whose degrees of freedom are close to those of bagging
    lo, hi = df["Bagging"] - 6, df["Bagging"] + 4
    ax.axvspan(lo, hi, color="#eef0f3", lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.6, ls=(0, (4, 3)), zorder=1)

    if snr < 1:   # low SNR: least-squares trend across all eleven methods
        b1, b0 = np.polyfit(x_all, y_all, 1)
        xx = np.array([79, 160])
        ax.plot(xx, b0 + b1 * xx, color="#9a9890", lw=1.0, ls=(0, (6, 3)), zorder=2,
                label="Linear trend across all methods")
    else:         # high SNR: bracket showing the spread inside the band
        inside = (x_all >= lo) & (x_all <= hi)
        y0, y1 = y_all[inside].min(), y_all[inside].max()
        xb = lo - 1.6
        ax.plot([xb, xb], [y0, y1], color=C_BAG, lw=0.8, zorder=2)
        for yy in (y0, y1):
            ax.plot([xb - 0.6, xb + 0.6], [yy, yy], color=C_BAG, lw=0.8, zorder=2)
        ax.text(xb - 1.4, -26, f"Range among methods\nwith similar df:\n{y1 - y0:.1f} percentage points",
                fontsize=8, color=C_BAG, va="center", ha="right", linespacing=1.15, path_effects=HALO)

    # blue path: random features with mtry = 0.2 ... 0.8, joined to bagging
    xs = [df[m] for m in RANDOM_FEATURES]; ys = [gain[m] for m in RANDOM_FEATURES]
    ax.plot(xs, ys, color=C_RF, lw=1.5, zorder=3)
    ax.plot(xs[:-1], ys[:-1], ls="none", marker="o", ms=5.5, color=C_RF, mec="white", mew=0.7, zorder=4,
            label="Random features at each split ($\\mathtt{mtry}$ = 0.2 to 0.8)")
    ax.plot(xs[-1], ys[-1], ls="none", marker="D", ms=5.5, color=C_BAG, mec="white", mew=0.7, zorder=5)
    for m in RANDOM_FEATURES:
        dx, dy, ha = LABELS[snr][m]
        text, color = ("Bagging", C_BAG) if m == "Bagging" else (m.split()[-1], C_RF)
        ax.annotate(text, (df[m], gain[m]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=8, color=color, path_effects=HALO, zorder=6)

    # orange points: Breiman's other randomizations
    for i, m in enumerate(OTHERS):
        ax.plot(df[m], gain[m], ls="none", marker="o", ms=5.5, color=C_OTHER, mec="white", mew=0.7, zorder=4,
                label="Other randomizations in Breiman's list" if i == 0 else None)
        dx, dy, ha = LABELS[snr][m]
        ax.annotate(m, (df[m], gain[m]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=8, color=INK, path_effects=HALO, zorder=6)

    ax.set_xlim(78, 162); ax.set_ylim(*ylim)
    ax.set_title(TITLES[snr] + f" (rank correlation {rho:+.2f})".replace("-", "$-$").replace("+", "$+$"),
                 loc="left", fontsize=8.8, color=INK, pad=6)
    ax.set_xlabel("Estimated degrees of freedom (df)")
    ax.set_ylabel("Reduction in test error\nrelative to bagging (%)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=8,
              handlelength=1.4, columnspacing=1.8)
    style(ax)
    save(fig, name)


if __name__ == "__main__":
    figure1()
    df_figure(0.05, "fig2_df_low", ylim=(-3.6, 5.6))
    df_figure(6.0, "fig3_df_high", ylim=(-37, 19))
    print("saved to", FIGURES)
