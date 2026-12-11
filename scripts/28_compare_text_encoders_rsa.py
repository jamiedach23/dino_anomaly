"""Compare text encoders against the same saved hazelnut DINOv2 representations."""
import argparse
import csv
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"mpnet": "sentence-transformers/all-mpnet-base-v2",
          "roberta": "FacebookAI/roberta-base", "llama": "meta-llama/Llama-3.2-1B"}


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm < 1e-12) or not np.isfinite(norm).all():
        raise ValueError("Invalid or constant feature.")
    return x / norm


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def upper_distances(proto):
    proto = unit(proto)
    i, j = np.triu_indices(proto.shape[-2], 1)
    return 1 - (proto[..., i, :] * proto[..., j, :]).sum(axis=-1)


def centered_unit(x):
    y = x - x.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(y, axis=-1, keepdims=True)
    return np.divide(y, norm, out=np.full_like(y, np.nan), where=norm > 1e-12)


def corr(x, y, ranked):
    if ranked:
        x, y = rankdata(x, axis=-1), rankdata(y, axis=-1)
    return (centered_unit(x) * centered_unit(y)).sum(axis=-1)


def encode(key, checkpoint, prompts, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    options = {"add_pooling_layer": False} if key == "roberta" else {}
    model = AutoModel.from_pretrained(checkpoint, torch_dtype=torch.float32, **options).eval().to(device)
    vectors = []
    with torch.inference_mode():
        for prompt in prompts:
            # One sentence at a time: no padding and no chat template.
            inputs = tokenizer(prompt, return_tensors="pt", return_special_tokens_mask=True)
            special = inputs.pop("special_tokens_mask")[0].bool()
            valid = inputs["attention_mask"][0].bool()
            content = valid & ~special
            hidden = model(**inputs.to(device)).last_hidden_state[0]
            if key == "mpnet":
                # Official sentence-transformer mean pooling includes special tokens.
                vector = hidden[valid.to(device)].mean(dim=0)
            elif key == "roberta":
                vector = hidden[content.to(device)].mean(dim=0)
            else:
                # Causal LM: the last content token has all previous words in context.
                vector = hidden[content.nonzero()[-1].item()]
            vectors.append(vector.float().cpu().numpy())
    return unit(vectors)


def main(args):
    with np.load(args.features, allow_pickle=False) as f:
        prompts, classes = f["prompts"].tolist(), f["classes"].tolist()
        if classes != ["crack", "cut", "hole", "print"] or prompts[1:] != [
                prompts[0] + " with a " + c for c in classes]:
            raise ValueError("Expected the original four-class hazelnut experiment.")
        labels = np.array([Path(p).parent.name for p in f["files"]])
        raw = np.stack([f["anomaly"][labels == c] for c in classes])
        ref = np.stack([f["reference"][labels == c] for c in classes])
        clip = unit(f["text"])
    if raw.shape[:2] != (4, 5):
        raise ValueError("Expected five images per class.")
    residual = raw - ref
    visual = {"raw": raw.mean(axis=1), "res": residual.mean(axis=1)}
    # Fixed nested samples across all models; same 20 normal references.
    rng = np.random.default_rng(42)
    order = rng.random((1000, 4, 5)).argsort(axis=-1)
    sample_distances = {}
    for k in [1, 2, 3, 5]:
        centers = np.stack([residual[c][order[:, c, :k]].mean(axis=1) for c in range(4)], axis=1)
        sample_distances[k] = upper_distances(centers)

    args.out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    gaps = []
    for key in dict.fromkeys(args.models):
        source = "saved CLIP text projection" if key == "clip" else getattr(args, key)
        if key == "clip":
            emb = clip
        elif args.cache:
            source = str(args.cache / (key + ".npy"))
            emb = unit(np.load(source, allow_pickle=False))
            if emb.shape != (len(prompts), 768) or key not in ("mpnet", "roberta"):
                raise ValueError("Expected the five original MPNet or RoBERTa vectors.")
        else:
            emb = encode(key, source, prompts, args.device)
        out = args.out / key
        out.mkdir(exist_ok=True)
        (out / "config.json").write_text(json.dumps(dict(model=key, source=source, prompts=prompts,
            classes=classes, seed=42, samples=1000), indent=2), encoding="utf-8")
        np.save(out / "text_vectors.npy", emb)
        text = {"raw": emb[1:], "res": emb[1:] - emb[0]}
        rows = []
        for vk, vp in visual.items():
            v = upper_distances(vp)
            for tk, tp in text.items():
                t = upper_distances(tp)
                row = dict(model=key, vision=vk, text=tk)
                perm_dists = np.array([upper_distances(tp[list(p)]) for p in permutations(range(4))])
                for metric, ranked in [("spearman", True), ("pearson", False)]:
                    score = float(corr(v, t, ranked))
                    null = corr(v, perm_dists, ranked)
                    row[metric] = score
                    row["p_positive_" + metric] = float(np.mean(null >= score - 1e-12)) if np.isfinite(score) else np.nan
                rows.append(row)
        write_csv(out / "rsa.csv", rows)
        all_rows.extend(rows)
        gap = dict(model=key, visual_res_text_raw=rows[2]["spearman"],
                   dual_res=rows[3]["spearman"], delta=rows[3]["spearman"]-rows[2]["spearman"],
                   dual_p=rows[3]["p_positive_spearman"])
        gaps.append(gap)
        print(key, "raw text -> residual text:", round(gap["visual_res_text_raw"],4),
              "->", round(gap["dual_res"],4), "delta", round(gap["delta"],4), flush=True)
        subsets = []
        for count in (3, 4):
            for chosen in combinations(range(4),count):
                d = list(chosen)
                rho = corr(upper_distances(visual["res"][d]), upper_distances(text["res"][d]), True)
                subsets.append(dict(kept="+".join(classes[i] for i in chosen), k=count, spearman=rho))
        write_csv(out / "class_subsets.csv", subsets)
        shots = []
        for k, vd in sample_distances.items():
            rhos = corr(vd, upper_distances(text["res"]), True)
            lo, med, hi = np.nanquantile(rhos, [.1,.5,.9])
            shots.append(dict(images_per_class=k, p10=lo, median=med, p90=hi))
        write_csv(out / "images_per_class.csv", shots)
    # Keep summaries from separate model selections when LLaMA is run later.
    stem = "_".join(r["model"] for r in gaps)
    write_csv(args.out / ("comparison_" + stem + ".csv"), gaps)
    write_csv(args.out / ("all_rsa_" + stem + ".csv"), all_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=ROOT / "features.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--models", nargs="+", choices=["clip", *MODELS], default=["clip","mpnet","roberta"])
    parser.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    parser.add_argument("--cache", type=Path, help="Directory with pilot mpnet.npy and roberta.npy in the five original prompt rows")
    for name, checkpoint in MODELS.items():
        parser.add_argument("--"+name, default=checkpoint, help="Hugging Face model ID or local model directory.")
    main(parser.parse_args())
