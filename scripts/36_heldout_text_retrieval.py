"""Retrieve GT regions by Spearman similarity to reference defects with held-out names."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score



def unit(rows):
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(lengths < 1e-12):
        raise ValueError("Constant or empty representation")
    return rows / lengths

def rank_profile(distances):
    ranks = rankdata(distances, axis=1)
    return unit(ranks - ranks.mean(axis=1, keepdims=True))

def save(out, name, records):
    with (out / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--features", type=Path, default=Path("outputs/mvtec_rsa/visual_features_29.npz"))
    cli.add_argument("--rdms", type=Path, default=Path("outputs/mvtec_rsa/rsa30"))
    cli.add_argument("--out", type=Path, default=Path("outputs/rsa36"))
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with np.load(args.features, allow_pickle=False) as data:
        defects, objects, labels = data["defects"], data["objects"], data["classes"]
        residual = data["anomaly"].astype(float) - data["reference"].astype(float)
    results = []
    models = ["clip", "mpnet", "roberta", "llama"]
    language_matrices = {}
    for model in models:
        with np.load(args.rdms / model / "rdms.npz", allow_pickle=False) as rdm:
            if not np.array_equal(labels, rdm["labels"]):
                raise ValueError(f"Label order mismatch for {model}")
            language_matrices[model] = rdm["generic_res"]
    for obj in np.unique(objects):
        test = objects == obj
        queries = np.unique(defects[test])
        if len(queries) < 2:
            continue
        anchors = np.setdiff1d(labels, queries)
        centers = []
        for label in anchors:
            keep = (defects == label) & ~test
            per_object = [residual[keep & (objects == other)].mean(axis=0)
                          for other in np.unique(objects[keep])]
            centers.append(np.mean(per_object, axis=0))
        visual = rank_profile(1 - unit(residual[test]) @ unit(np.stack(centers)).T)
        query_ids = [np.flatnonzero(labels == q).item() for q in queries]
        anchor_ids = [np.flatnonzero(labels == a).item() for a in anchors]
        for model in models:
            language = rank_profile(language_matrices[model][np.ix_(query_ids, anchor_ids)])
            scores = visual @ language.T
            for j, query in enumerate(queries):
                positive = defects[test] == query
                all_ap = np.array([average_precision_score(positive, column) for column in scores.T])
                results.append(dict(model=model, object=obj, query=query, anchors=len(anchors),
                                    positives=int(positive.sum()), candidates=len(positive),
                                    ap=all_ap[j], wrong_query_ap=np.delete(all_ap,j).mean()))
    save(args.out, "by_query.csv", results)
    summaries = []
    for model in models:
        rows = [r for r in results if r["model"] == model]
        correct = np.array([r["ap"] for r in rows])
        wrong = np.array([r["wrong_query_ap"] for r in rows])
        summaries.append(dict(model=model, queries=len(rows), mean_ap=correct.mean(),
                              mean_wrong_query_ap=wrong.mean(), difference=(correct-wrong).mean(),
                              wins=int(sum(correct>wrong))))
    save(args.out, "summary.csv", summaries)

if __name__ == "__main__":
    main()
