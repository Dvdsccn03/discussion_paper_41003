"""
Make Table 1 of the paper and list every other number quoted in the text.

  results/table1.tex         the body of Table 1 (LaTeX rows)
  results/paper_numbers.txt  all numbers quoted in Section 3 of the paper, with where they come from

Usage:  python make_tables.py
"""
import json
from pathlib import Path

from scipy.stats import spearmanr

from bias_variance import gain_split

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def load(name):
    return json.loads((RESULTS / name).read_text())["rows"]


def row(rows, method, snr):
    return next(r for r in rows if r["method"] == method and abs(r["snr"] - snr) < 1e-9)


def fmt(x):
    """Number as in the paper: one decimal, LaTeX minus sign."""
    x = round(x, 1) + 0.0          # avoid "-0.0"
    return f"${x:.1f}$" if x < 0 else f"{x:.1f}"


# ================================================================ Table 1
def table1():
    rows = load("randomizations.json")
    names = {"Bagging": "Bagging",
             "Random features 0.2": r"\quad \mtry{} $=0.2$ (default)",
             "Random features 0.4": r"\quad \mtry{} $=0.4$",
             "Random features 0.6": r"\quad \mtry{} $=0.6$",
             "Random features 0.8": r"\quad \mtry{} $=0.8$",
             "Random split (20 best)": r"\quad Random split (20 best)",
             "Random subspace": r"\quad Random subspace",
             "Randomized outputs": r"\quad Randomized outputs",
             "Linear combinations": r"\quad Linear combinations",
             "Random weights": r"\quad Random weights"}
    lines = []
    for m, label in names.items():
        if m == "Random features 0.2":
            lines.append(r"\addlinespace[0.2em]\multicolumn{9}{@{}l}{\emph{Random features at each split}}\\")
        if m == "Random split (20 best)":
            lines.append(r"\addlinespace[0.2em]\multicolumn{9}{@{}l}{\emph{Other randomizations}}\\")
        cells = []
        for snr in (0.05, 6.0):                      # df reported at each SNR (not averaged)
            cells.append(f"{row(rows, m, snr)['df']:.0f}")
            cells += [fmt(x) for x in gain_split(rows, m, snr)[:3]]
        lines.append(f"{label} & " + " & ".join(cells) + r"\\")
    (RESULTS / "table1.tex").write_text("\n".join(lines) + "\n")


# ================================================================ numbers in the text
def paper_numbers():
    out = []
    say = out.append

    # ---- Experiment 1: replication with Mentch and Zhou's protocol (Figure 1, Section 3.1)
    rep = load("replication.json")
    say("EXPERIMENT 1 - replication, MARS, n = 200, new data in every replication (Figure 1, Section 3.1)")
    for r in sorted((r for r in rep if r["method"] == "Random features 0.2"), key=lambda r: r["snr"]):
        best = max(["Random features 0.2", "Random features 0.4", "Random features 0.6", "Random features 0.8"],
                   key=lambda m: row(rep, m, r["snr"])["gain_vs_bagging"])
        say(f"  SNR {r['snr']:7.2f}: Err(bagging) - Err(default) = {r['diff_vs_bagging']:7.2f} +- {r['diff_se']:.2f}"
            f"   best mtry {best.split()[-1]}")

    # ---- Experiment 2: Breiman's randomizations (Figures 2-3, Table 1, Sections 3.2-3.3)
    rnd = load("randomizations.json")
    methods = list(dict.fromkeys(r["method"] for r in rnd))
    say("\nEXPERIMENT 2 - Breiman's randomizations, MARS, n = 200, fixed inputs (Figures 2-3, Table 1)")
    for s in (0.05, 6.0):
        dfs = [row(rnd, m, s)["df"] for m in methods]
        gains = [gain_split(rnd, m, s)[0] for m in methods]
        bag_df = row(rnd, "Bagging", s)["df"]
        band = [g for d, g in zip(dfs, gains) if bag_df - 6 <= d <= bag_df + 4]
        say(f"  SNR {s}: rank correlation(df, gain) = {spearmanr(dfs, gains).correlation:+.2f};"
            f" range within the shaded band [{bag_df - 6:.1f}, {bag_df + 4:.1f}]: {min(band):.1f} to {max(band):.1f}"
            f" (spread {max(band) - min(band):.1f})")
        say(f"    largest standard error of a gain: {max(gain_split(rnd, m, s)[3] for m in methods):.2f} points;"
            f" largest df standard error: {max(row(rnd, m, s)['df_se'] for m in methods):.2f}")
        for m in methods:
            t, bi, va, se = gain_split(rnd, m, s)
            say(f"    {m:24s} df {row(rnd, m, s)['df']:6.1f}   gain {t:6.1f} = bias {bi:6.1f} + variance {va:6.1f}")

    (RESULTS / "paper_numbers.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    table1()
    paper_numbers()
    print("saved results/table1.tex and results/paper_numbers.txt")
