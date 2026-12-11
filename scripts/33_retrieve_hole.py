"""Leave one material out. Use other materials' annotated hole regions as the query."""
from pathlib import Path

import numpy as np
import argparse
import csv

def unit(vector):
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--features", type=Path, default=Path("outputs/mvtec_rsa/visual_features_29.npz"))
    cli.add_argument("--out", type=Path, default=Path("outputs/rsa33"))
    args = cli.parse_args()
    data = np.load(args.features, allow_pickle=False)
    keep = np.isin(data["objects"], ["carpet", "hazelnut", "wood"])
    obj, defect = data["objects"][keep], data["defects"][keep]
    if len(np.unique(obj[defect == "hole"])) != 3:
        raise ValueError("Expected hole samples on carpet, hazelnut and wood.")
    residuals = data["anomaly"][keep].astype(float) - data["reference"][keep].astype(float)
    rows = []
    for target in np.unique(obj):
        source_centers = [unit(residuals[(obj == o) & (defect == "hole")].mean(axis=0))
                          for o in np.unique(obj) if o != target]
        query = unit(np.mean(source_centers, axis=0))
        candidates = (obj == target)
        scores = unit(residuals[candidates]) @ query
        positive = defect[candidates] == "hole"
        # Scores are distinct for this dataset. Stop if ties require grouped AP.
        assert len(np.unique(scores)) == len(scores)
        ranked = positive[np.argsort(-scores)]
        precision = ranked.cumsum() / np.arange(1, len(ranked) + 1)
        rows.append(dict(target=target, positives=int(positive.sum()), candidates=len(scores),
                         AP=precision[ranked].mean(), prevalence=positive.mean(),
                         first_hole_rank=int(np.flatnonzero(ranked)[0] + 1)))
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "hole_retrieval.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__ == "__main__":
    main()
