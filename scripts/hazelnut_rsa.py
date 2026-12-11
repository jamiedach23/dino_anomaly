"""Region-level RSA on the original ZIP, with fixed prompts and exact label permutations."""
from pathlib import Path
from itertools import permutations
from zipfile import ZipFile
import argparse
import csv

import numpy as np
from PIL import Image
from scipy.stats import rankdata

CLASSES = ["crack", "cut", "hole", "print"]
BASE = "a photo of a hazelnut"
PAIRS = np.triu_indices(4, 1)


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm < 1e-10):
        raise ValueError("Degenerate feature")
    return x / norm


def session(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def image(z, name, mode):
    with z.open(name) as f, Image.open(f) as im:
        return im.convert(mode)


def patch_features(encoder, im):
    arr = np.asarray(im.resize((224, 224), Image.Resampling.BICUBIC), np.float32) / 255
    arr = (arr - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    tokens = encoder.run(["last_hidden_state"], {"pixel_values": arr.transpose(2, 0, 1)[None]})[0]
    assert tokens.shape == (1, 257, 768)
    return tokens[0, 1:]  # Drop the global CLS token.


def extract(args):
    from tokenizers import Tokenizer
    enc = session(args.models / "model.onnx")
    rows, anomalies, references = [], [], []
    with ZipFile(args.input) as z:
        members = sorted(z.namelist())
        normal_names = [p for p in members if p.startswith("hazelnut/train/good/") and p.endswith(".png")]
        if len(normal_names) != 20:
            raise ValueError("Expected 20 normal references")
        bank = np.stack([patch_features(enc, image(z, p, "RGB")) for p in normal_names])
        for label in CLASSES:
            imgs = [p for p in members if p.startswith(f"hazelnut/test/{label}/") and p.endswith(".png")]
            if len(imgs) != 5:
                raise ValueError(f"Expected five {label} images")
            for name in imgs:
                mask = image(z, f"hazelnut/ground_truth/{label}/{Path(name).stem}_mask.png", "L")
                im = image(z, name, "RGB")
                if im.size != mask.size or im.size != (1024, 1024):
                    raise ValueError(name)
                # A 16x16 DINO patch grid covers 64x64 source pixels per cell.
                weights = (np.asarray(mask) > 0).reshape(16, 64, 16, 64).sum(axis=(1, 3)).ravel()
                weights = weights / weights.sum()
                anomalies.append(unit(weights @ patch_features(enc, im)))
                references.append(unit(weights @ bank).mean(axis=0))
                rows.append({"class":label, "file":name})
    del enc
    enc = session(args.models / "text_model.onnx")
    tok = Tokenizer.from_file(str(args.models / "tokenizer.json"))
    prompts = [BASE] + [f"{BASE} with a {c}" for c in CLASSES]
    text = []
    for prompt in prompts:
        ids = np.asarray([tok.encode(prompt).ids], np.int64)
        text.append(unit(enc.run(["text_embeds"], {"input_ids": ids})[0][0].astype(np.float64)))
    np.savez_compressed(args.out / "features.npz", anomaly=anomalies, reference=references,
                        text=text, prompts=prompts, classes=CLASSES, files=[row["file"] for row in rows],
                        normals=normal_names)


def table(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def rdm(proto):
    y = unit(proto)
    d = np.clip(1 - y @ y.T, 0, 2)
    np.fill_diagonal(d, 0)
    return d


def correlations(a, b):
    x, y = a[PAIRS], b[PAIRS]
    return np.array([np.corrcoef(rankdata(x), rankdata(y))[0, 1], np.corrcoef(x, y)[0, 1]])


def analyze(out, features=None):
    data = np.load(features or out / "features.npz", allow_pickle=False)
    raw = data["anomaly"].reshape(4, 5, -1)
    res = (data["anomaly"] - data["reference"]).reshape(4, 5, -1)
    text = data["text"]
    matrices = dict(visual_raw=rdm(raw.mean(axis=1)), visual_res=rdm(res.mean(axis=1)),
                    text_raw=rdm(text[1:]), text_res=rdm(text[1:] - text[0]))
    for name, d in matrices.items():
        table(out / (name + ".csv"), ["defect", *CLASSES], [[c, *row] for c, row in zip(CLASSES, d)])
    table(out / "six_pairs.csv", ["a","b",*matrices],
          [[CLASSES[i],CLASSES[j], *(d[i,j] for d in matrices.values())] for i,j in zip(*PAIRS)])
    results = []
    for im in ["visual_raw", "visual_res"]:
        for txt in ["text_raw", "text_res"]:
            a, b = matrices[im], matrices[txt]
            actual = correlations(a,b)
            null = np.array([correlations(a, b[np.ix_(p,p)]) for p in permutations(range(4))])
            # Exact one-sided p for pre-specified positive association, ties included.
            p = np.mean(null >= actual - 1e-12, axis=0)
            results.append([im, txt, *actual, *p])
    table(out / "rsa.csv", ["vision","text","spearman","pearson","p_pos_spearman","p_pos_pearson"], results)
    # Single-image deletions, retaining all other images and the 20 reference normals.
    loo = []
    for i in range(4):
        for j in range(5):
            centers = res.mean(axis=1)
            centers[i] = np.delete(res[i], j, axis=0).mean(axis=0)
            loo.append([data["files"][i*5+j], *correlations(rdm(centers), matrices["text_res"])])
    table(out / "leave_one_image_out.csv", ["omitted","spearman","pearson"], loo)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("hazelnut_rsa_01.zip"))
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--reuse-features", action="store_true", help="Recompute RSA from the provided features.npz")
    p.add_argument("--features", type=Path, help="Use an existing features.npz without image inference")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not (args.reuse_features or args.features):
        extract(args)
    analyze(args.out, args.features)
