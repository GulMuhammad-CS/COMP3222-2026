"""Compute and cache every distance matrix for COMP3222 coursework 3.

For each dataset, resample and distance, this saves:

    cache/<dataset>/r<resample>/<distance>_train.npy  shape (n_params, n_train, n_train)
    cache/<dataset>/r<resample>/<distance>_test.npy   shape (n_params, n_test, n_train)
    cache/<dataset>/r<resample>/<distance>_times.npy  shape (n_params, 2): seconds for
                                                      [train matrix, test matrix]
    cache/<dataset>/r<resample>/y_train.npy, y_test.npy

The parameter axis follows the order of GRIDS[distance], so index i is
GRIDS[distance][i]. Files that already exist are skipped, so the script can
be stopped and restarted at any time.

Usage (from the project folder):

    python code/compute_distances.py                      # everything
    python code/compute_distances.py --datasets Coffee --resamples 1   # quick test
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
# The setup module looks for data/ucr next to itself (code/data/ucr). Point it
# at the project's data/ucr folder instead, unless the user has set it already.
os.environ.setdefault("COMP3222_UCR_DIR", str(PROJECT_DIR / "data" / "ucr"))

from aeon.distances import pairwise_distance  # noqa: E402
from aeon.utils.numba.general import z_normalise_series_3d  # noqa: E402

from coursework3_setup import (  # noqa: E402
    DATASETS,
    DISTANCES,
    GRIDS,
    N_RESAMPLES,
    load_resample,
)

# Decide this once, before seeing any results, and state it in README.md.
NORMALISE = True


def save_atomic(path, array):
    """Write to a temporary file and rename, so a crash never leaves half a file."""
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


def warm_up(n_jobs):
    """Call every distance once on tiny data so numba compiles before timing."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4, 1, 12))
    b = rng.standard_normal((3, 1, 12))
    for dist in DISTANCES:
        for params in GRIDS[dist]:
            pairwise_distance(a, method=dist, n_jobs=n_jobs, **params)
            pairwise_distance(b, a, method=dist, n_jobs=n_jobs, **params)
    print("Warm-up done (numba compiled).", flush=True)


def compute_one(X_train, X_test, dist, n_jobs):
    grid = GRIDS[dist]
    n_tr, n_te = len(X_train), len(X_test)
    D_train = np.empty((len(grid), n_tr, n_tr))
    D_test = np.empty((len(grid), n_te, n_tr))
    times = np.empty((len(grid), 2))
    for i, params in enumerate(grid):
        t0 = time.perf_counter()
        D_train[i] = pairwise_distance(X_train, method=dist, n_jobs=n_jobs, **params)
        t1 = time.perf_counter()
        D_test[i] = pairwise_distance(
            X_test, X_train, method=dist, n_jobs=n_jobs, **params
        )
        t2 = time.perf_counter()
        times[i] = (t1 - t0, t2 - t1)
    return D_train, D_test, times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--resamples", type=int, default=N_RESAMPLES,
                        help="number of resamples to run, starting at 0")
    parser.add_argument("--distances", nargs="*", default=DISTANCES)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--cache", default=str(PROJECT_DIR / "cache"))
    args = parser.parse_args()

    n_jobs = os.cpu_count() if args.n_jobs == -1 else args.n_jobs
    cache = Path(args.cache)
    print(f"Normalise: {NORMALISE}  n_jobs: {n_jobs}  cache: {cache}", flush=True)
    warm_up(n_jobs)

    start = time.perf_counter()
    for name in args.datasets:
        for r in range(args.resamples):
            out = cache / name / f"r{r}"
            todo = [d for d in args.distances
                    if not (out / f"{d}_times.npy").exists()]
            if not todo:
                continue
            out.mkdir(parents=True, exist_ok=True)

            X_train, y_train, X_test, y_test = load_resample(name, r)
            if NORMALISE:
                X_train = z_normalise_series_3d(X_train)
                X_test = z_normalise_series_3d(X_test)
            save_atomic(out / "y_train.npy", np.asarray(y_train).astype(str))
            save_atomic(out / "y_test.npy", np.asarray(y_test).astype(str))

            for dist in todo:
                D_train, D_test, times = compute_one(X_train, X_test, dist, n_jobs)
                save_atomic(out / f"{dist}_train.npy", D_train)
                save_atomic(out / f"{dist}_test.npy", D_test)
                # times is written last: its presence marks the distance as done
                save_atomic(out / f"{dist}_times.npy", times)
                elapsed = time.perf_counter() - start
                print(f"[{elapsed/60:6.1f} min] {name} r{r} {dist:9s} "
                      f"{times.sum():7.2f}s", flush=True)

    print(f"All done in {(time.perf_counter() - start)/60:.1f} min.")


if __name__ == "__main__":
    main()