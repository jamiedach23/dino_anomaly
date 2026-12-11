"""Repeat the four-class pilot using the 28 outputs and matching Llama 3 prompts from 31."""
import argparse
import json
from pathlib import Path
import csv
from itertools import permutations, combinations

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr


def write_table(root, name, rows):
    with (root / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--features", type=Path, default=Path("outputs/pilot/features.npz"))
    cli.add_argument("--pilot", type=Path, default=Path("outputs/rsa28"))
    cli.add_argument("--llama", type=Path, default=Path("outputs/mvtec_rsa/rsa30/llama/text_vectors.npz"))
    cli.add_argument("--out", type=Path, default=Path("outputs/rsa32"))
    args = cli.parse_args()
    data = np.load(args.features, allow_pickle=False)
    prompts = data["prompts"].tolist()
    embeddings = {"clip": data["text"]}
    for key in ["mpnet", "roberta"]:
        folder = args.pilot / key
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if config["prompts"] != prompts:
            raise ValueError(f"Pilot prompt mismatch for {key}")
        embeddings[key] = np.load(folder / "text_vectors.npy", allow_pickle=False)
    with np.load(args.llama, allow_pickle=False) as llama:
        indexes = [np.flatnonzero(llama["prompts"] == phrase).item() for phrase in prompts]
        embeddings["llama"] = llama["vectors"][indexes]
    args.out.mkdir(exist_ok=True, parents=True)
    labels = data["classes"]
    per_image_label = np.array([p.split("/")[-2] for p in data["files"]])
    regions = data["anomaly"] - data["reference"]
    proto = np.stack([regions[per_image_label == c].mean(axis=0) for c in labels])
    visual = pdist(proto, metric="cosine")
    pairs = [dict(first=a, second=b, visual_res=d)
             for (a,b),d in zip(combinations(labels, 2), visual)]
    results = []
    for model in ["clip", "mpnet", "roberta", "llama"]:
        vectors = unit(embeddings[model])
        raw = pdist(vectors[1:], metric="cosine")
        residual = pdist(vectors[1:] - vectors[0], metric="cosine")
        matrix = squareform(residual)
        rho = spearmanr(visual, residual).statistic
        null = []
        for ordering in permutations(range(len(labels))):
            permuted = matrix[np.ix_(ordering, ordering)]
            null.append(spearmanr(visual, squareform(permuted)).statistic)
        results.append(dict(model=model, raw_text_rho=spearmanr(visual, raw).statistic,
                            residual_text_rho=rho,
                            exact_p_positive=np.mean(np.array(null) >= rho - 1e-12)))
        for row, d in zip(pairs, residual):
            row[model + "_text_res"] = d
    write_table(args.out, "model_comparison.csv", results)
    write_table(args.out, "six_pairs.csv", pairs)

if __name__ == "__main__":
    main()
