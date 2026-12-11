"""Read the single-shard Meta Llama 3 8B locally and run experiment 30 on plain text."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np


def plain_ids(directory, prompts):
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe

    ranks = load_tiktoken_bpe(str(directory / "tokenizer.model"))
    if len(ranks) != 128000:
        raise ValueError("Expected the 128000 ordinary tokens of Meta Llama 3.")
    # For experiment 30's lowercase English words separated by single spaces,
    # the official Llama 3 splitting expression reduces to one optional space + word.
    # Reject other text instead of silently applying this simplification to it.
    tokenizer = tiktoken.Encoding(name="llama3_rsa", pat_str=r" ?[a-z]+",
                                  mergeable_ranks=ranks, special_tokens={})
    encoded = []
    for text in prompts:
        if not re.fullmatch(r"[a-z]+(?: [a-z]+)*", text):
            raise ValueError(f"Unsupported prompt for this plain-text probe: {text!r}")
        ids = tokenizer.encode_ordinary(text)
        if tokenizer.decode(ids) != text:
            raise ValueError(f"Tokenizer round-trip failed for {text!r}")
        encoded.append([len(ranks), *ids])  # Original BOS, then content; no EOS.
    return encoded


def rotary_rows(weight, heads):
    rows, width = weight.shape
    return weight.reshape(heads, rows // (2 * heads), 2, width).transpose(1, 2).reshape(rows, width)


def encoder_weights(source, config):
    result = {"embed_tokens.weight": source.pop("tok_embeddings.weight"),
              "norm.weight": source.pop("norm.weight")}
    source.pop("output.weight")  # Vocabulary prediction head, unused for hidden states.
    for layer in range(config.num_hidden_layers):
        prefix = f"layers.{layer}."
        for src, dst in [
            ("attention.wq", "self_attn.q_proj"), ("attention.wk", "self_attn.k_proj"),
            ("attention.wv", "self_attn.v_proj"), ("attention.wo", "self_attn.o_proj"),
            ("attention_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm"),
            ("feed_forward.w1", "mlp.gate_proj"), ("feed_forward.w2", "mlp.down_proj"),
            ("feed_forward.w3", "mlp.up_proj"),
        ]:
            value = source.pop(prefix + src + ".weight")
            if src == "attention.wq":
                value = rotary_rows(value, config.num_attention_heads)
            elif src == "attention.wk":
                value = rotary_rows(value, config.num_key_value_heads)
            result[prefix + dst + ".weight"] = value
    if set(source) - {"rope.freqs", "freqs_cis"}:
        raise ValueError(f"Unexpected original checkpoint keys: {list(source)[:12]}")
    return result


def encode(directory, batch_ids):
    import torch
    from transformers import LlamaConfig, LlamaModel

    params = json.loads((directory / "params.json").read_text())
    spec = tuple(params.get(k) for k in ("dim", "n_layers", "n_heads", "n_kv_heads", "rope_theta"))
    if spec != (4096, 32, 32, 8, 500000):
        raise ValueError(f"Expected original Meta Llama 3 8B architecture, found {spec}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. Check CUDA_VISIBLE_DEVICES and the active Python.")
    # Keep rotary frequencies and initialization in float32 on CPU.
    # Float32 fits a 48 GiB GPU; use BF16 on a smaller available card.
    free, _ = torch.cuda.mem_get_info()
    if free < 17 * 1024**3:
        raise RuntimeError("Less than 17 GiB free on the selected GPU; choose a freer GPU.")
    dtype = torch.float32 if free >= 33 * 1024**3 else torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name()} | dtype: {dtype}", flush=True)
    print("Reading the local single-shard checkpoint...", flush=True)
    source = torch.load(directory / "consolidated.00.pth", map_location="cpu", weights_only=True)
    config = LlamaConfig(
        vocab_size=128256, hidden_size=4096, num_hidden_layers=32, num_attention_heads=32,
        num_key_value_heads=8, intermediate_size=source["layers.0.feed_forward.w1.weight"].shape[0],
        rms_norm_eps=params["norm_eps"], rope_theta=500000.0,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        max_position_embeddings=8192, bos_token_id=128000, eos_token_id=128009,
        use_cache=False, tie_word_embeddings=False,
    )
    mapped = encoder_weights(source, config)
    model = LlamaModel(config).eval()
    model.load_state_dict(mapped, strict=True)
    del source, mapped
    model.to(device="cuda", dtype=dtype)
    print("All encoder weights loaded. Encoding the RSA prompts...", flush=True)
    rows = []
    with torch.inference_mode():
        for ids in batch_ids:
            tokens = torch.tensor([ids], device="cuda", dtype=torch.long)
            hidden = model(input_ids=tokens, use_cache=False).last_hidden_state
            rows.append(hidden[0, -1].float().cpu().numpy())
    return np.stack(rows), str(dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path("models/Meta-Llama-3-8B-Instruct"))
    parser.add_argument("--features", type=Path, default=Path("outputs/mvtec_rsa/visual_features_29.npz"))
    parser.add_argument("--out", type=Path, default=Path("outputs/mvtec_rsa/rsa30_llama3_8b_instruct"))
    args = parser.parse_args()
    rsa_script = Path(__file__).resolve().with_name("30_mvtec_rsa.py")
    spec = importlib.util.spec_from_file_location("rsa30", rsa_script)
    rsa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rsa)
    pairs = rsa.read_data(args.features)[-2]
    prompts = sorted({p for o,d in pairs for name in (o,"object") for p in rsa.prompt_pair(name,d)})
    source = args.source.resolve()
    for name in ("params.json", "tokenizer.model", "consolidated.00.pth"):
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    ids = plain_ids(source, prompts)
    print(f"Local inputs OK: {len(prompts)} prompts, checkpoint at {source}", flush=True)
    vectors, dtype = encode(source, ids)
    vectors = rsa.unit(vectors)
    if vectors.shape != (len(prompts),4096):
        raise ValueError(f"Unexpected encoding shape {vectors.shape}")
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out) as staging:
        np.savez_compressed(Path(staging)/"llama_vectors.npz", prompts=prompts, vectors=vectors)
        rsa.main(argparse.Namespace(features=args.features, out=args.out, models=["llama"],
                                    vectors_dir=Path(staging)))
    provenance = dict(model=source.name, source=str(source), dtype=dtype, pooling="last content token",
                      prompts=len(prompts), chat_template=False)
    (args.out/"llama"/"checkpoint.json").write_text(json.dumps(provenance, indent=2))
    print(f"Results: {(args.out / 'llama' / 'rsa.csv').resolve()}")


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"] = "1"
    main()
