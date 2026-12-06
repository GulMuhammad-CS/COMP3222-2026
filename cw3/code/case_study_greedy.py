"""Case study: which distances does greedy selection choose, and why does it so
rarely build an ensemble?

Uses the cached distance matrices and the same tuned candidates as
build_results.py (one tuned 1-NN per distance). Everything that chooses a
subset uses LOOCV predictions on the training data only; test data is used
only to measure accuracy afterwards.

From the project folder:

    python code/case_study_greedy.py                      # focus on TwoLeadECG
    python code/case_study_greedy.py --dataset SonyAIBORobotSurface1

Writes to case_study/:

    all_runs.csv           one row per dataset and resample (all 20 datasets):
                           greedy size, ties at the top, oracle, best pair and
                           best triple LOOCV accuracies, disagreement, test accs
    summary.txt            the headline numbers printed below
    <ds>_candidates.csv    focus dataset: per distance, how often greedy starts
                           with / selects it, chosen parameters, LOOCV and test
                           accuracy and their gap (LOOCV optimism)
    <ds>_paths.csv         focus dataset: greedy path and scores per resample
    <ds>_disagreement.pdf/.png  focus dataset: mean pairwise LOOCV disagreement
    <ds>_loocv_vs_test.pdf/.png focus dataset: LOOCV vs test accuracy per candidate
    greedy_size.pdf/.png   greedy ensemble size against number of classes
"""

import argparse
from collections import Counter
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from build_results import (  # noqa: E402  (also sets COMP3222_UCR_DIR)
    CACHE,
    PROJECT_DIR,
    cand_name,
    loocv_predictions,
    nn_predictions,
    tune,
    vote,
)
from coursework3_greedy import greedy_select  # noqa: E402
from coursework3_setup import DATASETS, DISTANCES, GRIDS, N_RESAMPLES  # noqa: E402

OUT = PROJECT_DIR / "case_study"


def tuned_candidates(name, r):
    """The Part B candidate pool for one resample, as in build_results.py."""
    d = CACHE / name / f"r{r}"
    y_train = np.load(d / "y_train.npy")
    y_test = np.load(d / "y_test.npy")
    loo, test, names, params = [], [], [], []
    for dist in DISTANCES:
        D_tr = np.load(d / f"{dist}_train.npy")
        D_te = np.load(d / f"{dist}_test.npy")
        preds = np.array([loocv_predictions(D, y_train) for D in D_tr])
        best, _ = tune(preds, y_train)
        loo.append(preds[best])
        test.append(nn_predictions(D_te[best], y_train))
        names.append(cand_name(dist, GRIDS[dist][best]))
        params.append(GRIDS[dist][best])
    return np.array(loo), np.array(test), y_train, y_test, names, params


def best_subset(loo, y, classes, size):
    """Exhaustive search for the size-k subset with the best LOOCV vote.
    Ties go to the first subset in itertools order (lowest indices)."""
    best_acc, best_idx = -1.0, None
    for idx in combinations(range(len(loo)), size):
        acc = np.mean(vote(loo[list(idx)], classes) == y)
        if acc > best_acc:
            best_acc, best_idx = acc, list(idx)
    return best_idx, best_acc


def disagreement(preds):
    """Pairwise proportion of cases on which two candidates predict differently."""
    k = len(preds)
    D = np.zeros((k, k))
    for i, j in combinations(range(k), 2):
        D[i, j] = D[j, i] = np.mean(preds[i] != preds[j])
    return D


def run_one(name, r):
    loo, test, y_tr, y_te, names, _ = tuned_candidates(name, r)
    classes = np.unique(y_tr)
    loo_acc = np.mean(loo == y_tr, axis=1)
    test_acc = np.mean(test == y_te, axis=1)

    selected, scores = greedy_select(loo, y_tr, classes)
    pair_idx, pair_acc = best_subset(loo, y_tr, classes, 2)
    tri_idx, tri_acc = best_subset(loo, y_tr, classes, 3)
    dis = disagreement(loo)

    return {
        "dataset": name, "resample": r, "n_classes": len(classes),
        "n_train": len(y_tr),
        "greedy_size": len(selected),
        "greedy_first": DISTANCES[selected[0]],
        "best_single_loocv": loo_acc.max(),
        "n_tied_at_best": int(np.sum(loo_acc == loo_acc.max())),
        # proportion of cases at least one candidate gets right: an upper
        # bound on what any combination of the pool could achieve on LOOCV
        "oracle_loocv": np.mean((loo == y_tr).any(axis=0)),
        "best_pair_loocv": pair_acc,
        "best_triple_loocv": tri_acc,
        "greedy_loocv": scores[-1],
        "mean_disagreement": dis[np.triu_indices(len(loo), 1)].mean(),
        "greedy_test": np.mean(vote(test[selected], classes) == y_te),
        # an exploratory alternative chosen on LOOCV only: the best triple
        "best_triple_test": np.mean(vote(test[tri_idx], classes) == y_te),
        "best_triple": "+".join(names[i] for i in tri_idx),
        "weighted_test": np.mean(vote(test, classes, weights=loo_acc) == y_te),
    }, (loo_acc, test_acc, names, selected, scores, dis)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="TwoLeadECG")
    args = parser.parse_args()
    focus = args.dataset
    OUT.mkdir(exist_ok=True)

    rows, focus_runs = [], []
    for name in DATASETS:
        for r in range(N_RESAMPLES):
            row, detail = run_one(name, r)
            rows.append(row)
            if name == focus:
                focus_runs.append((r, *detail))
        print(f"{name} done", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "all_runs.csv", index=False, float_format="%.4f")

    # ------------------------------------------------ across all datasets
    log = []
    n = len(runs)
    two = runs["n_classes"] == 2
    log.append(f"Runs: {n} ({two.sum()} two-class, {(~two).sum()} multi-class)")
    log.append("Greedy ensemble size counts: "
               f"{dict(sorted(Counter(runs['greedy_size']).items()))}")
    log.append("Mean greedy size, two-class: "
               f"{runs.loc[two, 'greedy_size'].mean():.2f}; multi-class: "
               f"{runs.loc[~two, 'greedy_size'].mean():.2f}")
    log.append("Runs where several candidates tie for the best LOOCV accuracy: "
               f"{(runs['n_tied_at_best'] > 1).sum()} / {n}")
    pair_gain = runs["best_pair_loocv"] > runs["best_single_loocv"]
    tri_gain = runs["best_triple_loocv"] > runs["best_single_loocv"]
    stuck = (runs["greedy_size"] == 1) & tri_gain
    log.append(f"Runs where SOME pair beats the best single on LOOCV: "
               f"{pair_gain.sum()} / {n}")
    log.append(f"Runs where SOME triple beats the best single on LOOCV: "
               f"{tri_gain.sum()} / {n}")
    log.append(f"  ... of which greedy stopped at one candidate: {stuck.sum()}")
    log.append("Mean LOOCV accuracy: best single "
               f"{runs['best_single_loocv'].mean():.4f}, best pair "
               f"{runs['best_pair_loocv'].mean():.4f}, best triple "
               f"{runs['best_triple_loocv'].mean():.4f}, oracle "
               f"{runs['oracle_loocv'].mean():.4f}")
    log.append("Mean test accuracy: greedy "
               f"{runs['greedy_test'].mean():.4f}, best triple (chosen on LOOCV) "
               f"{runs['best_triple_test'].mean():.4f}, weighted "
               f"{runs['weighted_test'].mean():.4f}")
    log.append("First candidate chosen by greedy: "
               f"{dict(Counter(runs['greedy_first']).most_common())}")

    # greedy size vs number of classes
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, n)
    ax.scatter(runs["n_classes"] + jitter, runs["greedy_size"]
               + jitter[::-1], s=10, alpha=0.5, color="#2c6fbb")
    ax.set_xlabel("number of classes")
    ax.set_ylabel("greedy ensemble size")
    ax.set_yticks(range(1, int(runs["greedy_size"].max()) + 1))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"greedy_size.{ext}", dpi=200)
    plt.close(fig)

    # ------------------------------------------------ focus dataset
    f = runs[runs["dataset"] == focus]
    log += ["", f"Focus dataset: {focus} ({f['n_classes'].iloc[0]} classes, "
                f"{f['n_train'].iloc[0]} training cases)"]
    log.append(f.drop(columns=["dataset", "n_classes", "n_train"])
               .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    k = len(DISTANCES)
    loo_accs = np.array([run[1] for run in focus_runs])     # (R, k)
    test_accs = np.array([run[2] for run in focus_runs])
    chosen = Counter(), Counter()
    params = {d: Counter() for d in DISTANCES}
    path_rows = []
    for r, _, _, names, selected, scores, _ in focus_runs:
        chosen[0][DISTANCES[selected[0]]] += 1
        for i in selected:
            chosen[1][DISTANCES[i]] += 1
        for d, nm in zip(DISTANCES, names):
            params[d][nm] += 1
        path_rows.append({"resample": r,
                          "path": " -> ".join(names[i] for i in selected),
                          "scores": " -> ".join(f"{s:.4f}" for s in scores)})
    pd.DataFrame(path_rows).to_csv(OUT / f"{focus}_paths.csv", index=False)
    cand = pd.DataFrame({
        "distance": DISTANCES,
        "greedy_first": [chosen[0][d] for d in DISTANCES],
        "greedy_selected": [chosen[1][d] for d in DISTANCES],
        "loocv_acc": loo_accs.mean(axis=0),
        "test_acc": test_accs.mean(axis=0),
        "loocv_minus_test": (loo_accs - test_accs).mean(axis=0),
        "chosen_params": ["; ".join(f"{p} x{c}" for p, c in
                                    params[d].most_common()) for d in DISTANCES],
    })
    cand.to_csv(OUT / f"{focus}_candidates.csv", index=False,
                float_format="%.4f")
    log += ["", cand.to_string(index=False, float_format=lambda x: f"{x:.4f}")]

    # disagreement heatmap (mean over resamples)
    dis = np.mean([run[6] for run in focus_runs], axis=0)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(dis, cmap="Blues")
    ax.set_xticks(range(k), DISTANCES, rotation=45, ha="right")
    ax.set_yticks(range(k), DISTANCES)
    for i in range(k):
        for j in range(k):
            if i != j:
                ax.text(j, i, f"{dis[i, j]:.2f}", ha="center", va="center",
                        fontsize=6,
                        color="white" if dis[i, j] > dis.max() * 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="LOOCV disagreement")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{focus}_disagreement.{ext}", dpi=200)
    plt.close(fig)

    # LOOCV vs test accuracy per candidate (mean over resamples)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    lo = min(loo_accs.mean(0).min(), test_accs.mean(0).min()) - 0.02
    hi = min(1.0, max(loo_accs.mean(0).max(), test_accs.mean(0).max())) + 0.02
    ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8)
    ax.scatter(loo_accs.mean(0), test_accs.mean(0), color="#2c6fbb")
    for d, x, y in zip(DISTANCES, loo_accs.mean(0), test_accs.mean(0)):
        ax.annotate(d, (x, y), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("mean LOOCV accuracy (tuned)")
    ax.set_ylabel("mean test accuracy")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{focus}_loocv_vs_test.{ext}", dpi=200)
    plt.close(fig)

    (OUT / "summary.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"Wrote case study outputs to {OUT}")


if __name__ == "__main__":
    main()