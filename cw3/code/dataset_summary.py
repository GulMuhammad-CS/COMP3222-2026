"""Table of dataset characteristics for the paper.

From the project folder:

    python code/dataset_summary.py

Writes analysis/datasets.csv and analysis/datasets.tex with, for each dataset,
the default train and test sizes, series length, number of classes, and class
balance (smallest and largest class as a percentage of all cases). Resamples
keep the same sizes and class distributions, so resample 0 describes them all.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
os.environ.setdefault("COMP3222_UCR_DIR", str(PROJECT_DIR / "data" / "ucr"))

from coursework3_setup import DATASETS, load_resample  # noqa: E402


def main():
    rows = []
    for name in DATASETS:
        X_train, y_train, X_test, y_test = load_resample(name, 0)
        y = np.concatenate([y_train, y_test])
        _, counts = np.unique(y, return_counts=True)
        rows.append({
            "dataset": name,
            "train": len(y_train),
            "test": len(y_test),
            "length": X_train.shape[2],
            "classes": len(counts),
            "min_class_pct": 100 * counts.min() / len(y),
            "max_class_pct": 100 * counts.max() / len(y),
        })
    df = pd.DataFrame(rows).set_index("dataset")
    out = PROJECT_DIR / "analysis"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "datasets.csv", float_format="%.1f")

    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{The 20 UCR datasets: default train and test sizes, "
             r"series length, number of classes, and the smallest and largest "
             r"class as a percentage of all cases.}",
             r"\label{tab:datasets}",
             r"\begin{tabular}{lrrrrrr}", r"\hline",
             r"Dataset & Train & Test & Length & Classes & Min \% & Max \% \\",
             r"\hline"]
    for name, r in df.iterrows():
        lines.append(f"{name} & {int(r['train'])} & {int(r['test'])} & "
                     f"{int(r['length'])} & {int(r['classes'])} & "
                     f"{r['min_class_pct']:.1f} & "
                     f"{r['max_class_pct']:.1f} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (out / "datasets.tex").write_text("\n".join(lines) + "\n")
    print(df.to_string(float_format=lambda x: f"{x:.1f}"))


if __name__ == "__main__":
    main()