"""Compare MVTec defect-class representational geometry across text encoders."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

CHECKPOINTS = {
    "clip": "openai/clip-vit-base-patch32",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "roberta": "FacebookAI/roberta-base",
    "llama": "meta-llama/Llama-3.2-1B",
}
NOUN = {"object": "an object", "carpet": "a carpet", "grid": "a grid", "leather": "a piece of leather",
        "wood": "a piece of wood", "metal_nut": "a metal nut"}
PHRASE = {
    "bent": "a bend", "bent_lead": "a bent lead", "bent_wire": "a bent wire",
    "broken": "a break", "broken_large": "a large break", "broken_small": "a small break",
    "broken_teeth": "broken teeth", "cable_swap": "swapped cables", "color": "discoloration",
    "combined": "multiple defects", "contamination": "contamination", "crack": "a crack",
    "cut": "a cut", "cut_inner_insulation": "a cut in the inner insulation",
    "cut_lead": "a cut lead", "cut_outer_insulation": "a cut in the outer insulation",
    "damaged_case": "a damaged case", "defective": "a defect",
    "fabric_border": "damage at the fabric border", "fabric_interior": "damage inside the fabric",
    "faulty_imprint": "a faulty imprint", "flip": "a flipped orientation", "fold": "a fold",
    "glue": "glue residue", "glue_strip": "a strip of glue", "gray_stroke": "a gray stroke",
    "hole": "a hole", "liquid": "liquid on the surface", "manipulated_front": "damage at the front",
    "metal_contamination": "metal contamination", "misplaced": "a misplaced part",
    "missing_cable": "a missing cable", "missing_wire": "a missing wire", "oil": "an oil stain",
    "pill_type": "an incorrect pill type", "poke": "a puncture",
    "poke_insulation": "a puncture in the insulation", "print": "a print",
    "rough": "a rough surface", "scratch": "a scratch", "scratch_head": "a scratch on the head",
    "scratch_neck": "a scratch on the neck", "split_teeth": "split teeth",
    "squeeze": "a squeezed area", "squeezed_teeth": "squeezed teeth", "thread": "a stray thread",
    "thread_side": "thread damage on the side", "thread_top": "thread damage on the top",
}


def prompt_pair(obj, label):
    base = "a photo of " + NOUN.get(obj, "a " + obj)
    return base, base + " with " + PHRASE[label]


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(n < 1e-12) or not np.all(np.isfinite(n)):
        raise ValueError("Zero or nonfinite feature")
    return x / n


def read_data(path):
    with np.load(path, allow_pickle=False) as f:
        a, ref = f["anomaly"], f["reference"]
        obj, lab, files = f["objects"], f["defects"], f["files"]
        labels = sorted(set(lab))
        if a.shape != ref.shape or a.ndim != 2 or len(a) != len(files):
            raise ValueError("Inconsistent feature arrays")
        if len(set(files)) != len(files) or not (len(files) == len(obj) == len(lab)):
            raise ValueError("Invalid sample labels or duplicated paths")
        if not np.isfinite(a).all() or not np.isfinite(ref).all():
            raise ValueError("Nonfinite features")
        for p, o, d in zip(files, obj, lab):
            if Path(p).parts[:3] != (o, "test", d):
                raise ValueError(f"Path does not match labels: {p}")
        if set(f["classes"]) != set(labels) or f["missing_objects"].size:
            raise ValueError("Incomplete inventory")
        if len(labels) != 48 or len(set(obj)) != 15:
            raise ValueError("Expected complete 48-label MVTec inventory")
    pairs = sorted(set(zip(obj, lab)))
    return a, ref, obj, lab, pairs, labels


def encode(key, checkpoint, prompts):
    import torch
    from transformers import AutoModel, AutoTokenizer, CLIPTextModelWithProjection

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cls = CLIPTextModelWithProjection if key == "clip" else AutoModel
    opts = {"add_pooling_layer": False} if key == "roberta" else {}
    model = cls.from_pretrained(checkpoint, **opts).eval().to(device)
    vectors = []
    with torch.inference_mode():
        for prompt in prompts:
            tokens = tokenizer(prompt, return_tensors="pt", return_special_tokens_mask=True)
            special = tokens.pop("special_tokens_mask")[0].bool().to(device)
            tokens.pop("token_type_ids", None)
            tokens = tokens.to(device)
            result = model(**tokens)
            if key == "clip":
                v = result.text_embeds[0]
            else:
                h = result.last_hidden_state[0]
                valid = tokens.attention_mask[0].bool()
                if key == "mpnet":
                    v = h[valid].mean(0)
                elif key == "roberta":
                    v = h[valid & ~special].mean(0)
                else:
                    v = h[valid & ~special][-1]
            vectors.append(v.float().cpu().numpy())
    return unit(vectors)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def distances(rows):
    u = unit(rows)
    return 1 - u @ u.T


def scaled(v, ranks):
    x = rankdata(v, axis=-1) if ranks else v
    return unit(x - x.mean(axis=-1, keepdims=True))


def correlation(a, b, ranks):
    return np.sum(scaled(a, ranks) * scaled(b, ranks), axis=-1)


def matrix_test(v, t, perms):
    i, j = np.triu_indices(len(v), 1)
    result = {}
    for ranks, name in [(True, "spearman"), (False, "pearson")]:
        x, y = scaled(v[i, j], ranks), scaled(t[i, j], ranks)
        observed = float(x @ y)
        m = np.zeros_like(t)
        m[i, j] = m[j, i] = y
        hits = 0
        for start in range(0, len(perms), 128):
            p = perms[start:start+128]
            null = m[p[:, i], p[:, j]] @ x
            hits += np.count_nonzero(null >= observed - 1e-12)
        result[name] = observed
        result["p_positive_" + name] = (hits+1)/(len(perms)+1)
    return result


def prototypes(group_vectors, pairs, labels):
    # One vote per object within a defect class. Normalize only at cosine-distance time.
    defects = np.array([d for o, d in pairs])
    return np.stack([group_vectors[defects == d].mean(axis=0) for d in labels])


def main(args):
    a, ref, obj, lab, pairs, labels = read_data(args.features)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    prompts = sorted({p for o, d in pairs for name in (o, "object") for p in prompt_pair(name, d)})
    groups = [(obj == o) & (lab == d) for o, d in pairs]
    write_csv(out/"prompts.csv", [dict(object=o, defect=d, n_images=int(g.sum()),
        normal=prompt_pair(o,d)[0], anomaly=prompt_pair(o,d)[1]) for (o,d),g in zip(pairs,groups)])
    vision = {}
    for name, data in [("raw", a), ("res", a-ref)]:
        means = np.array([data[g].mean(axis=0, dtype=np.float64) for g in groups])
        vision[name] = distances(prototypes(means,pairs,labels))
    n = len(labels)
    rng = np.random.default_rng(42)
    perm = np.array([rng.permutation(n) for _ in range(4999)])
    orders = np.array([rng.permutation(n) for _ in range(1000)])
    # Same label draws and ordering in every model, even across independent runs.
    np.savez_compressed(out/"class_draws.npz", labels=labels, nested_orders=orders, seed=42)
    owners = [{o for o,d in pairs if d == label} for label in labels]
    single = np.array([i for i,s in enumerate(owners) if len(s) == 1])
    blocks = [[j for j,i in enumerate(single) if o in owners[i]] for o in sorted(set(obj))]
    blocked = np.tile(np.arange(len(single)), (len(perm),1))
    for b in blocks:
        if len(b) > 1:
            blocked[:,b] = np.array([rng.permutation(b) for _ in range(len(perm))])
    for key in args.models:
        folder = out/key
        folder.mkdir(exist_ok=True)
        cache = None if args.vectors_dir is None else args.vectors_dir/(key+"_vectors.npz")
        if cache is not None:
            with np.load(cache,allow_pickle=False) as f:
                if f["prompts"].tolist() != prompts:
                    raise ValueError("Cached prompt mismatch")
                vectors = unit(f["vectors"])
        else:
            vectors = encode(key, getattr(args,key), prompts)
        np.savez_compressed(folder/"text_vectors.npz", prompts=prompts, vectors=vectors)
        lookup = dict(zip(prompts, vectors, strict=True))
        results, subsets = [], []
        matrices = {"visual_"+k:v for k,v in vision.items()}
        for context in ["named", "generic"]:
            p = [prompt_pair(o if context=="named" else "object", d) for o,d in pairs]
            normal = np.array([lookup[b] for b,t in p])
            text = np.array([lookup[t] for b,t in p])
            for tn, vec in [("raw",text),("res",text-normal)]:
                t = distances(prototypes(vec,pairs,labels))
                matrices[context+"_"+tn] = t
                for vn,v in vision.items():
                    results.append(dict(model=key,context=context,vision=vn,text=tn,n=n,
                        test="unrestricted",**matrix_test(v,t,perm)))
                if context == "named" and tn == "res":
                    ix = np.ix_(single,single)
                    results.append(dict(model=key,context=context,vision="res",text=tn,n=len(single),
                        test="within_object_singletons",**matrix_test(vision["res"][ix],t[ix],blocked)))
                    for size in [n,34,24,10]:
                        draws = np.arange(n)[None,:] if size==n else orders[:,:size]
                        i,j = np.triu_indices(size,1)
                        vi = vision["res"][draws[:,i],draws[:,j]]
                        ti = t[draws[:,i],draws[:,j]]
                        scores = correlation(vi,ti,True)
                        low,med,high = np.quantile(scores,[.1,.5,.9])
                        subsets.append(dict(model=key,classes=size,draws=len(scores),p10=low,
                                            median=med,p90=high,mean=scores.mean()))
        np.savez_compressed(folder/"rdms.npz", labels=labels, **matrices)
        write_csv(folder/"rsa.csv", results)
        write_csv(folder/"class_subsets.csv", subsets)
        print(key, "dual residual Spearman", round(subsets[0]["median"],4), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--features",type=Path,default=Path("outputs/mvtec_rsa/visual_features_29.npz"))
    cli.add_argument("--out",type=Path,default=Path("outputs/mvtec_rsa/rsa30"))
    cli.add_argument("--models",nargs="+",choices=list(CHECKPOINTS),default=list(CHECKPOINTS))
    cli.add_argument("--vectors-dir",type=Path,help="Reuse verified ordered text vector archives.")
    for key, repo in CHECKPOINTS.items():
        cli.add_argument("--"+key,default=repo,help="Model directory or Hugging Face checkpoint.")
    main(cli.parse_args())
