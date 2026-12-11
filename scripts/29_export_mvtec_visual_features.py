"""Export one compact NumPy archive for fixed-vision MVTec AD text-encoder RSA."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

OBJECTS = "bottle cable capsule carpet grid hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper".split()


def inventory(root):
    groups = []
    for obj in OBJECTS:
        folder = root / obj
        if not folder.is_dir():
            continue
        normals = sorted((folder / "train" / "good").glob("*.png"))[:20]
        tests = sorted((folder / "test").glob("*/*.png"))
        pairs = []
        for p in tests:
            defect = p.parent.name
            if defect == "good":
                continue
            gt = folder / "ground_truth" / defect / (p.stem + "_mask.png")
            if not gt.is_file():
                raise ValueError(f"Missing GT: {gt}")
            pairs.append((defect, p, gt))
        if not normals or not pairs:
            raise ValueError(f"Incomplete train/good or test in {folder}")
        groups.append((obj, normals, pairs))
    if not groups:
        raise ValueError("Point --data at the parent of bottle/, carpet/, hazelnut/, etc.")
    return groups


def local_model(arg):
    if arg:
        return arg
    candidates = []
    for cfg in sorted(Path("models").rglob("config.json")):
        d = json.loads(cfg.read_text(encoding="utf-8"))
        if d.get("model_type") == "dinov2" and d.get("hidden_size") == 768:
            if any(cfg.parent.glob("*.safetensors")) or any(cfg.parent.glob("pytorch_model*.bin")):
                candidates.append(str(cfg.parent))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError(f"Choose one with --model: {candidates}")
    return "facebook/dinov2-base"


def overlap(axis_size):
    # Fractional pixel overlaps for 16 equal cells, even if 16 does not divide the side.
    edges = np.linspace(0, axis_size, 17)[:, None]
    left = np.arange(axis_size)
    return np.maximum(0, np.minimum(edges[1:], left+1) - np.maximum(edges[:-1], left)).astype(np.float32)


def mask_weights(path, size):
    with Image.open(path) as mask:
        if mask.size != size:
            raise ValueError(f"Image/mask size mismatch: {path}")
        a = (np.asarray(mask.convert("L")) > 0).astype(np.float32)
    counts = overlap(a.shape[0]) @ a @ overlap(a.shape[1]).T
    total = counts.sum()
    if total == 0:
        raise ValueError(f"Empty GT mask: {path}")
    return (counts/total).reshape(-1)


def main(args):
    groups = inventory(args.data)
    labels = sorted({d for _, _, pairs in groups for d, _, _ in pairs})
    for obj, normals, pairs in groups:
        print(obj, "references:",len(normals),"test:",len(pairs),"types:",len({p[0] for p in pairs}))
    missing = sorted(set(OBJECTS) - {g[0] for g in groups})
    print("Objects:", len(groups), "Distinct raw labels:", len(labels), "Missing objects:", missing, flush=True)
    if args.inspect:
        return
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = local_model(args.model)
    model = AutoModel.from_pretrained(checkpoint).eval().to(device)
    if model.config.model_type != "dinov2" or model.config.hidden_size != 768:
        raise ValueError("Use the standard DINOv2-base model.")
    mean = np.array([.485,.456,.406], np.float32)
    std = np.array([.229,.224,.225], np.float32)

    def tokens(path):
        with Image.open(path) as im:
            size = im.size
            im = im.convert("RGB").resize((224,224), Image.Resampling.BICUBIC)
            arr = (np.asarray(im,dtype=np.float32)/255 - mean)/std
        x = torch.from_numpy(arr.transpose(2,0,1).copy())[None].to(device)
        h = model(pixel_values=x).last_hidden_state[0,1:]
        if tuple(h.shape) != (256,768):
            raise ValueError(f"Unexpected token grid {h.shape}")
        return h, size

    image_names, objects, defects, anomalies, references, normal_names = [], [], [], [], [], []
    with torch.inference_mode():
        for obj, normals, pairs in groups:
            bank = torch.stack([tokens(p)[0] for p in normals])
            normal_names.extend(p.relative_to(args.data).as_posix() for p in normals)
            for d,p,gt in pairs:
                h,size = tokens(p)
                w = torch.from_numpy(mask_weights(gt,size)).to(device)
                anomalies.append(F.normalize(w @ h,dim=0).cpu().numpy())
                ref = torch.einsum("p,npd->nd",w,bank)
                references.append(F.normalize(ref,dim=1).mean(0).cpu().numpy())
                image_names.append(p.relative_to(args.data).as_posix())
                objects.append(obj)
                defects.append(d)
            print("Encoded",obj,flush=True)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    temp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(temp,anomaly=np.stack(anomalies),reference=np.stack(references),
                        files=image_names,objects=objects,defects=defects,classes=labels,
                        normals=normal_names,model=checkpoint,missing_objects=missing)
    with np.load(temp,allow_pickle=False) as saved:
        for key in ("anomaly","reference"):
            if saved[key].shape != (len(image_names),768) or not np.isfinite(saved[key]).all():
                raise ValueError(f"Invalid output: {key}")
    temp.replace(args.out)
    print("Upload:",args.out.resolve(),f"({args.out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",required=True,type=Path,help="MVTec AD root containing the object folders")
    parser.add_argument("--model",help="DINOv2-base Hugging Face folder or repo ID")
    parser.add_argument("--device",help="cuda or cpu; automatic by default")
    parser.add_argument("--out",type=Path,default=Path("outputs/mvtec_rsa/visual_features_29.npz"))
    parser.add_argument("--inspect",action="store_true",help="Check input inventory without loading a model")
    main(parser.parse_args())
