"""Build results.csv for COMP3222 coursework 3 from the cached distance matrices.

Run compute_distances.py first. Then, from the project folder:

    python code/build_results.py

Writes:
    results.csv          one row per dataset, resample and strategy (the brief's format)
    candidates.csv       LOOCV and test accuracy of every distance and parameter
                         setting, for the case study and for checking

Cost accounting (state this in the paper):
    train_time   = time of the train-train distance matrices a strategy needs for
                   tuning, weighting or selection, plus the time of that
                   tuning/selection step itself. A strategy that needs no LOOCV
                   (full-window DTW, grid ensemble, bagging) has no matrix cost here.
    predict_time = time of the test-train distance matrices the strategy's final
                   classifiers need, plus the time to take the nearest neighbours
                   and vote.
Matrix times come from the *_times.npy files written by compute_distances.py.
"""

import os
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
os.environ.setdefault("COMP3222_UCR_DIR", str(PROJECT_DIR / "data" / "ucr"))

from coursework3_greedy import greedy_select  # noqa: E402
from coursework3_setup import (  # noqa: E402
    DATASETS,
    DISTANCES,
    DTW_WINDOWS,
    GRIDS,
    N_RESAMPLES,
)

# Fixed before seeing any test results: odd (no two-class ties among the
# members), small relative to the 10-window grid.
TOP_M = 3

CACHE = PROJECT_DIR / "cache"
COLUMNS = ["dataset", "resample", "strategy", "accuracy", "balanced_accuracy",
           "train_time", "predict_time", "n_classifiers", "selected"]

assert DTW_WINDOWS[-1] == 1.0, "the DTW grid should end with the full window"
FULL = len(DTW_WINDOWS) - 1  # index of the full window in GRIDS["dtw"]
K = len(DTW_WINDOWS)


# ---------------------------------------------------------------- helpers

def loocv_predictions(D_train, y_train):
    """1-NN LOOCV predictions: ignore the diagonal so no case matches itself.
    np.argmin takes the first minimum, i.e. the lower training index on ties."""
    D = D_train.copy()
    np.fill_diagonal(D, np.inf)
    return y_train[np.argmin(D, axis=1)]


def nn_predictions(D_test, y_train):
    return y_train[np.argmin(D_test, axis=1)]


def vote(preds, classes, weights=None):
    """Weighted vote over rows of preds. np.argmax gives tied votes to the class
    that comes first in classes (= np.unique(y_train))."""
    preds = np.asarray(preds)
    w = np.ones(len(preds)) if weights is None else np.asarray(weights, float)
    scores = np.zeros((preds.shape[1], len(classes)))
    cols = np.arange(preds.shape[1])
    for p, wi in zip(preds, w):
        scores[cols, np.searchsorted(classes, p)] += wi
    return classes[np.argmax(scores, axis=1)]


def tune(loocv_preds, y_train):
    """Index of the best LOOCV accuracy; np.argmax takes the first in grid order."""
    accs = np.mean(loocv_preds == y_train, axis=1)
    return int(np.argmax(accs)), accs


def param_str(params):
    return ";".join(f"{k}={v}" for k, v in params.items())


def cand_name(dist, params):
    return dist if not params else f"{dist}({param_str(params)})"


def row(name, r, strategy, y_test, pred, train_time, predict_time, n, selected):
    return {
        "dataset": name, "resample": r, "strategy": strategy,
        "accuracy": f"{np.mean(pred == y_test):.4f}",
        "balanced_accuracy": f"{balanced_accuracy_score(y_test, pred):.4f}",
        "train_time": f"{train_time:.6f}", "predict_time": f"{predict_time:.6f}",
        "n_classifiers": n, "selected": selected,
    }


# ---------------------------------------------------------------- one resample

def run_resample(name, r):
    d = CACHE / name / f"r{r}"
    y_train = np.load(d / "y_train.npy")
    y_test = np.load(d / "y_test.npy")
    classes = np.unique(y_train)
    rows, cand_rows = [], []

    # Per distance: LOOCV and test predictions for every setting, plus times.
    loo, test, times = {}, {}, {}
    for dist in DISTANCES:
        D_tr = np.load(d / f"{dist}_train.npy")
        D_te = np.load(d / f"{dist}_test.npy")
        times[dist] = np.load(d / f"{dist}_times.npy")  # (n_params, 2)
        loo[dist] = np.array([loocv_predictions(D, y_train) for D in D_tr])
        test[dist] = np.array([nn_predictions(D, y_train) for D in D_te])
        if dist == "dtw":
            D_test_full = D_te[FULL]
        for i, params in enumerate(GRIDS[dist]):
            cand_rows.append({
                "dataset": name, "resample": r, "distance": dist,
                "param_index": i, "params": param_str(params),
                "loocv_accuracy": f"{np.mean(loo[dist][i] == y_train):.4f}",
                "test_accuracy": f"{np.mean(test[dist][i] == y_test):.4f}",
                "train_matrix_time": f"{times[dist][i, 0]:.6f}",
                "test_matrix_time": f"{times[dist][i, 1]:.6f}",
            })

    dtw_train_t = times["dtw"][:, 0]
    dtw_test_t = times["dtw"][:, 1]
    win = [str(w) for w in DTW_WINDOWS]

    # ------------------------------------------------ Part A
    # A_full: no tuning; one full-window classifier.
    t0 = time.perf_counter()
    pred = test["dtw"][FULL]
    rows.append(row(name, r, "A_full", y_test, pred, 0.0,
                    dtw_test_t[FULL] + time.perf_counter() - t0, 1, win[FULL]))

    # A_tuned: best window by LOOCV (smallest window on ties).
    t0 = time.perf_counter()
    best, dtw_accs = tune(loo["dtw"], y_train)
    sel_t = time.perf_counter() - t0
    rows.append(row(name, r, "A_tuned", y_test, test["dtw"][best],
                    dtw_train_t.sum() + sel_t, dtw_test_t[best], 1, win[best]))

    # A_grid: every window, equal vote. Needs no LOOCV.
    t0 = time.perf_counter()
    pred = vote(test["dtw"], classes)
    rows.append(row(name, r, "A_grid", y_test, pred, 0.0,
                    dtw_test_t.sum() + time.perf_counter() - t0, K, "+".join(win)))

    # A_top_m: the TOP_M best windows by LOOCV; stable sort keeps grid order on ties.
    t0 = time.perf_counter()
    top = np.argsort(-dtw_accs, kind="stable")[:TOP_M]
    sel_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = vote(test["dtw"][top], classes)
    vote_t = time.perf_counter() - t0
    rows.append(row(name, r, f"A_top_m", y_test, pred,
                    dtw_train_t.sum() + sel_t,
                    dtw_test_t[top].sum() + vote_t, TOP_M,
                    "+".join(win[i] for i in top)))

    # A_bagged: K full-window 1-NN on bootstrap samples, seeded with r.
    # Sorting each sample keeps the lower-training-index tie rule.
    t0 = time.perf_counter()
    rng = np.random.default_rng(r)
    n = len(y_train)
    samples = [np.sort(rng.integers(0, n, n)) for _ in range(K)]
    bag_train_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    bag_preds = [y_train[idx[np.argmin(D_test_full[:, idx], axis=1)]]
                 for idx in samples]
    pred = vote(bag_preds, classes)
    rows.append(row(name, r, "A_bagged", y_test, pred, bag_train_t,
                    dtw_test_t[FULL] + time.perf_counter() - t0, K,
                    f"{K}x{win[FULL]}"))

    # ------------------------------------------------ Part B
    # One tuned candidate per distance; DTW's is A_tuned's.
    t0 = time.perf_counter()
    chosen = {dist: tune(loo[dist], y_train)[0] for dist in DISTANCES}
    tune_t = time.perf_counter() - t0
    all_train_t = sum(times[dist][:, 0].sum() for dist in DISTANCES) + tune_t
    c_loo = np.array([loo[dist][chosen[dist]] for dist in DISTANCES])
    c_test = np.array([test[dist][chosen[dist]] for dist in DISTANCES])
    c_test_t = np.array([times[dist][chosen[dist], 1] for dist in DISTANCES])
    c_acc = np.mean(c_loo == y_train, axis=1)
    c_name = [cand_name(dist, GRIDS[dist][chosen[dist]]) for dist in DISTANCES]
    nd = len(DISTANCES)

    # B_best: highest LOOCV accuracy, first in DISTANCES on ties.
    t0 = time.perf_counter()
    b = int(np.argmax(c_acc))
    sel_t = time.perf_counter() - t0
    rows.append(row(name, r, "B_best", y_test, c_test[b], all_train_t + sel_t,
                    c_test_t[b], 1, c_name[b]))

    # B_full: all candidates, equal vote.
    t0 = time.perf_counter()
    pred = vote(c_test, classes)
    rows.append(row(name, r, "B_full", y_test, pred, all_train_t,
                    c_test_t.sum() + time.perf_counter() - t0, nd,
                    "+".join(c_name)))

    # B_weighted: votes weighted by LOOCV accuracy (as in the Elastic Ensemble).
    t0 = time.perf_counter()
    pred = vote(c_test, classes, weights=c_acc)
    rows.append(row(name, r, "B_weighted", y_test, pred, all_train_t,
                    c_test_t.sum() + time.perf_counter() - t0, nd,
                    "+".join(c_name)))

    # B_greedy: reference forward selection on the LOOCV predictions.
    t0 = time.perf_counter()
    selected, _ = greedy_select(c_loo, y_train, classes)
    sel_t = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = vote(c_test[selected], classes)
    rows.append(row(name, r, "B_greedy", y_test, pred, all_train_t + sel_t,
                    c_test_t[selected].sum() + time.perf_counter() - t0,
                    len(selected), "+".join(c_name[i] for i in selected)))

    return rows, cand_rows


def main():
    import pandas as pd

    results, cands, missing = [], [], []
    for name in DATASETS:
        for r in range(N_RESAMPLES):
            if not all((CACHE / name / f"r{r}" / f"{dist}_times.npy").exists()
                       for dist in DISTANCES):
                missing.append(f"{name} r{r}")
                continue
            rows, cand_rows = run_resample(name, r)
            results += rows
            cands += cand_rows
        print(f"{name} done", flush=True)

    pd.DataFrame(results, columns=COLUMNS).to_csv(PROJECT_DIR / "results.csv",
                                                  index=False)
    pd.DataFrame(cands).to_csv(PROJECT_DIR / "candidates.csv", index=False)
    print(f"Wrote {len(results)} rows to results.csv "
          f"(expected {len(DATASETS) * N_RESAMPLES * 9}).")
    if missing:
        print("MISSING (report these in README.md):", ", ".join(missing))


if __name__ == "__main__":
    main()