"""Split anomalous samples within each object/defect pair. Keep normal references fixed."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr


def distances(centers):
    vectors = np.stack(centers)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return (1 - vectors @ vectors.T)[np.triu_indices(len(vectors), 1)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--features", type=Path, default=Path("outputs/mvtec_rsa/visual_features_29.npz"))
    cli.add_argument("--out", type=Path, default=Path("outputs/rsa34"))
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--repeats", type=int, default=200)
    args = cli.parse_args()
    with np.load(args.features, allow_pickle=False) as data:
        objects, defects = data["objects"], data["defects"]
        residual = data["anomaly"].astype(float) - data["reference"].astype(float)
    groups = []
    for label in np.unique(defects):
        by_object = []
        for obj in np.unique(objects[defects == label]):
            indices = np.flatnonzero((objects == obj) & (defects == label))
            if len(indices) < 2:
                raise ValueError(f"Need two or more samples for {obj}/{label}")
            by_object.append(indices)
        groups.append(by_object)
    if len(groups) != 48 or args.repeats < 1:
        raise ValueError("Expected 48 defect labels and a positive number of repeats.")
    rng = np.random.default_rng(args.seed)
    scores = []
    for _ in range(args.repeats):
        left, right = [], []
        for by_object in groups:
            first, second = [], []
            for indices in by_object:
                shuffled = rng.permutation(indices)
                mid = len(indices) // 2
                first.append(residual[shuffled[:mid]].mean(axis=0))
                second.append(residual[shuffled[mid:]].mean(axis=0))
            left.append(np.mean(first, axis=0))
            right.append(np.mean(second, axis=0))
        scores.append(spearmanr(distances(left), distances(right)).statistic)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "split_half.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["repeat", "spearman"])
        writer.writerows(enumerate(scores, 1))
    stats = np.quantile(scores, [0.1, 0.5, 0.9])
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "repeats", "p10", "median", "p90"])
        writer.writerow([args.seed, args.repeats, *stats])
    print("Visual split-half Spearman, p10 / median / p90", stats)


if __name__ == "__main__":
    main()
