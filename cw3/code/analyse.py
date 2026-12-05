"""Analyse results.csv for COMP3222 coursework 3.

From the project folder:

    python code/analyse.py

Needs matplotlib (pip install matplotlib). Writes everything to analysis/:

    dataset_means.csv        accuracy per dataset and strategy, averaged over resamples
    dataset_means_bacc.csv   the same for balanced accuracy
    summary_<part>.csv/.tex  mean accuracy, mean rank, W/D/L vs reference, cost
    pairwise_<part>.csv/.tex Wilcoxon signed-rank tests, Holm-corrected, with W/D/L
    tests.txt                Friedman tests for both research questions
    scatter_<part>.pdf/.png  pairwise scatter plots of dataset mean accuracies
    cost.pdf/.png            mean train vs predict time per strategy (log scale)

All comparisons use the per-dataset means over resamples, as the brief requires.
"""

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import friedmanchisquare, wilcoxon  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUT = PROJECT_DIR / "analysis"

PARTS = {
    "A": ["A_full", "A_tuned", "A_grid", "A_top_m", "A_bagged"],
    "B": ["B_best", "B_full", "B_weighted", "B_greedy"],
}
# Reference strategy for the W/D/L column of each summary table.
REFERENCE = {"A": "A_tuned", "B": "B_best"}
# Pairs to plot: (x axis, y axis). Points above the diagonal favour y.
SCATTER = {
    "A": [("A_full", "A_tuned"), ("A_tuned", "A_grid"),
          ("A_tuned", "A_top_m"), ("A_full", "A_bagged")],
    "B": [("B_best", "B_full"), ("B_best", "B_weighted"),
          ("B_best", "B_greedy"), ("B_full", "B_weighted")],
}
DRAW_TOL = 1e-9  # dataset means equal to within rounding count as a draw
ALPHA = 0.05


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the original order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def wdl(a, b):
    """Wins, draws and losses of a against b over datasets."""
    d = a - b
    return int((d > DRAW_TOL).sum()), int((abs(d) <= DRAW_TOL).sum()), \
        int((d < -DRAW_TOL).sum())


def ranks(means):
    """Rank strategies within each dataset: 1 = most accurate, ties averaged."""
    return means.rank(axis=1, ascending=False, method="average")


def to_latex(df, path, caption, label, floatfmt="{:.4f}"):
    """Minimal LaTeX tabular writer (avoids pandas' jinja2 dependency)."""
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering",
             rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\hline",
             " & ".join([df.index.name or ""] + cols).replace("_", r"\_")
             + r" \\", r"\hline"]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for v in row:
            cells.append(floatfmt.format(v) if isinstance(v, float) else str(v))
        lines.append(" & ".join(cells).replace("_", r"\_") + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    Path(path).write_text("\n".join(lines) + "\n")


def analyse_part(part, acc, bacc, cost, log):
    strategies = PARTS[part]
    m = acc[strategies]
    ref = REFERENCE[part]

    # ---- Friedman test across all strategies of this part
    stat, p = friedmanchisquare(*[m[s].values for s in strategies])
    r = ranks(m)
    log.append(f"RQ{'1' if part == 'A' else '2'} (Part {part}), accuracy: "
               f"Friedman chi2 = {stat:.3f}, df = {len(strategies) - 1}, "
               f"p = {p:.4g}, N = {len(m)} datasets")
    mb = bacc[strategies]
    stat_b, p_b = friedmanchisquare(*[mb[s].values for s in strategies])
    log.append(f"   balanced accuracy: Friedman chi2 = {stat_b:.3f}, "
               f"p = {p_b:.4g}")
    log.append("   mean ranks (accuracy): " + ", ".join(
        f"{s} {r[s].mean():.2f}" for s in r.mean().sort_values().index))

    # ---- Summary table
    summary = pd.DataFrame(index=pd.Index(strategies, name="strategy"))
    summary["mean_acc"] = m.mean()
    summary["mean_bacc"] = mb.mean()
    summary["mean_rank"] = r.mean()
    summary[f"W/D/L vs {ref}"] = [
        "-" if s == ref else "/".join(map(str, wdl(m[s], m[ref])))
        for s in strategies]
    summary["train_s"] = cost.loc[strategies, "train_time"]
    summary["predict_s"] = cost.loc[strategies, "predict_time"]
    summary["n_clf"] = cost.loc[strategies, "n_classifiers"]
    summary.to_csv(OUT / f"summary_{part}.csv")
    to_latex(summary, OUT / f"summary_{part}.tex",
             f"Part {part}: accuracy and balanced accuracy averaged over "
             f"resamples then datasets, mean rank over {len(m)} datasets "
             f"(1 = best), wins/draws/losses against {ref}, and mean "
             f"training and prediction time in seconds.",
             f"tab:summary_{part.lower()}")

    # ---- Pairwise Wilcoxon signed-rank tests with Holm correction
    rows = []
    for a, b in combinations(strategies, 2):
        d = m[a] - m[b]
        if (abs(d) <= DRAW_TOL).all():
            pv = 1.0
        else:
            # zero_method="wilcox" drops tied datasets, the classic version
            pv = wilcoxon(m[a], m[b], zero_method="wilcox").pvalue
        w, dr, lo = wdl(m[a], m[b])
        rows.append({"A": a, "B": b, "mean_diff": d.mean(),
                     "W/D/L (A vs B)": f"{w}/{dr}/{lo}", "p": pv})
    pw = pd.DataFrame(rows)
    pw["p_holm"] = holm(pw["p"])
    pw["significant"] = np.where(pw["p_holm"] < ALPHA, "yes", "no")
    pw = pw.set_index(pw["A"] + " vs " + pw["B"]).drop(columns=["A", "B"])
    pw.index.name = "comparison"
    pw.to_csv(OUT / f"pairwise_{part}.csv")
    to_latex(pw, OUT / f"pairwise_{part}.tex",
             f"Part {part}: pairwise two-sided Wilcoxon signed-rank tests on "
             f"dataset mean accuracies, with Holm correction for "
             f"{len(pw)} comparisons ($\\alpha={ALPHA}$).",
             f"tab:pairwise_{part.lower()}")
    log.append(pw.to_string(float_format=lambda x: f"{x:.4f}"))
    log.append("")

    # ---- Scatter plots
    pairs = SCATTER[part]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.2 * len(pairs), 3.3))
    for ax, (x, y) in zip(axes, pairs):
        lo = min(m[x].min(), m[y].min()) - 0.02
        hi = min(1.0, max(m[x].max(), m[y].max())) + 0.02
        ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8, zorder=0)
        ax.scatter(m[x], m[y], s=18, color="#2c6fbb", zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        w, d, l = wdl(m[y], m[x])
        ax.set_title(f"{y} W/D/L {w}/{d}/{l}", fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"scatter_{part}.{ext}", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(PROJECT_DIR / "results.csv")

    # Average over resamples first, then compare across datasets.
    by_ds = df.groupby(["dataset", "strategy"])
    acc = by_ds["accuracy"].mean().unstack()
    bacc = by_ds["balanced_accuracy"].mean().unstack()
    acc.to_csv(OUT / "dataset_means.csv", float_format="%.4f")
    bacc.to_csv(OUT / "dataset_means_bacc.csv", float_format="%.4f")
    # Cost: mean over resamples per dataset, then mean over datasets.
    cost = by_ds[["train_time", "predict_time", "n_classifiers"]].mean() \
        .groupby("strategy").mean()

    n_res = df.groupby("dataset")["resample"].nunique()
    log = [f"{len(acc)} datasets, resamples per dataset: "
           f"{sorted(set(n_res))}", ""]
    for part in PARTS:
        analyse_part(part, acc, bacc, cost, log)

    # ---- Cost plot: every strategy on one log-log chart
    fig, ax = plt.subplots(figsize=(5.5, 4))
    # Strategies whose points coincide on the log-log plot share one label.
    groups = []
    for s in PARTS["A"] + PARTS["B"]:
        t = max(cost.loc[s, "train_time"], 1e-4)
        p = cost.loc[s, "predict_time"]
        for g in groups:  # within 0.25 decades on both axes: same label
            _, t0, p0 = g[0]
            if abs(np.log10(t / t0)) < 0.25 and abs(np.log10(p / p0)) < 0.25:
                g.append((s, t, p))
                break
        else:
            groups.append([(s, t, p)])
    for members in groups:
        for s, t, p in members:
            ax.scatter(t, p, marker="o" if s[0] == "A" else "s",
                       color="#2c6fbb" if s[0] == "A" else "#d1495b")
        s, t, p = members[0]
        ax.annotate(" / ".join(m[0] for m in members), (t, p), fontsize=7,
                    xytext=(5, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    tmax = max(m[1] for g in groups for m in g)
    ax.set_xlim(5e-5, tmax * 30)  # room for labels on the right
    ax.set_xlabel("mean training time (s); 0 plotted at 1e-4")
    ax.set_ylabel("mean prediction time (s)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"cost.{ext}", dpi=200)
    plt.close(fig)

    (OUT / "tests.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"Wrote tables and figures to {OUT}")


if __name__ == "__main__":
    main()