"""PyTorch copy of Ternary-Bonsai-2-4B: GGUF tensors mapped back to the Hugging Face Qwen3.5 text layout.

The inverse of the fork's conversion/qwen.py (Qwen3_5TextModel). swap.py (hadamard, unrotate) must be importable.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "kaggle/swap"))
from swap import unrotate

NAMES = {
    "token_embd": "embed_tokens", "output_norm": "norm",
    "attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
    "attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z", "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_beta": "linear_attn.in_proj_b", "ssm_out": "linear_attn.out_proj", "ssm_norm": "linear_attn.norm",
    "ssm_conv1d": "linear_attn.conv1d", "ssm_dt": "linear_attn.dt_bias", "ssm_a": "linear_attn.A_log",
    "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}


def untile(x, dim, nk, rep, hd):
    """V heads from the GGUF's tiled [repeat][key head] order back to HF's grouped [key head][repeat] along dim."""
    s = x.shape
    return x.reshape(*s[:dim], rep, nk, hd, *s[dim + 1:]).transpose(dim, dim + 1).reshape(s)


def hf_state_from_gguf(reader, dtype=torch.float32):
    """(name in Qwen3_5ForCausalLM, tensor) for every tensor of the GGUF."""
    from gguf import GGMLQuantizationType as T
    from gguf.quants import Q2_0, dequantize

    def kv(key):
        return reader.fields[key].contents()

    arch = kv("general.architecture")
    nk, nv = kv(f"{arch}.ssm.group_count"), kv(f"{arch}.ssm.time_step_rank")
    hd, key_dim = kv(f"{arch}.ssm.inner_size") // nv, kv(f"{arch}.ssm.state_size") * nk
    signs = {}
    if "prism.hadamard.sign_widths" in reader.fields:
        widths = kv("prism.hadamard.sign_widths")
        values = np.array(kv("prism.hadamard.sign_values"), np.float32)
        signs = dict(zip(widths, np.split(values, np.cumsum(widths)[:-1])))

    for t in reader.tensors:
        parts = t.name.split(".")
        prefix = f"model.layers.{parts[1]}." if parts[0] == "blk" else "model."
        key = parts[2] if parts[0] == "blk" else parts[0]
        name = prefix + NAMES[key] + ("" if key in ("ssm_dt", "ssm_a") else ".weight")
        shape = [int(n) for n in t.shape[::-1]]
        if t.tensor_type == T.PQ2_0:  # same codec as Q2_0, group 128 instead of 64; chunked to bound the temporaries
            rows, n = shape
            blocks = t.data.reshape(rows, -1)
            x = torch.empty(rows, n, dtype=dtype)
            for i in range(0, rows, 4096):
                w = Q2_0.dequantize_blocks(np.array(blocks[i:i + 4096]).reshape(-1, 34)).reshape(-1, n)
                x[i:i + 4096] = torch.from_numpy(unrotate(w, signs[n], key == "ssm_out"))
        else:
            x = torch.from_numpy(dequantize(t.data, t.tensor_type).astype(np.float32)).reshape(shape)

        v_heads = (nk, nv // nk)
        if key in ("attn_qkv", "ssm_conv1d"):
            x[2 * key_dim:] = untile(x[2 * key_dim:], 0, *v_heads, hd)
        elif key == "attn_gate":
            x = untile(x, 0, *v_heads, hd)
        elif key in ("ssm_alpha", "ssm_beta", "ssm_dt", "ssm_a"):
            x = untile(x, 0, *v_heads, 1)
        elif key == "ssm_out":
            x = untile(x, 1, *v_heads, hd)

        if key == "ssm_a":
            x = torch.log(-x)
        elif key == "ssm_conv1d":
            x = x.unsqueeze(1)
        elif key.endswith("norm") and key != "ssm_norm":
            x = x - 1
        yield name, x.to(dtype)


def original(snap):
    """(name in Qwen3_5ForCausalLM, tensor) of the text model of the original checkpoint."""
    from safetensors import safe_open
    for file in sorted(Path(snap).glob("*.safetensors")):
        with safe_open(file, framework="pt") as f:
            for key in f.keys():
                if key.startswith("model.language_model."):
                    yield "model." + key.removeprefix("model.language_model."), f.get_tensor(key)


def build_model(base_dir, state, dtype=torch.float32):
    """Qwen3.5 text causal LM with the tensors of `state`, without allocating an initialised copy first."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen3_5ForCausalLM

    config = AutoConfig.from_pretrained(base_dir).get_text_config()
    config.tie_word_embeddings = True
    with init_empty_weights():
        model = Qwen3_5ForCausalLM(config)
    missing, unexpected = model.load_state_dict({n: t.to(dtype) for n, t in state}, strict=False, assign=True)
    model.tie_weights()
    assert missing in ([], ["lm_head.weight"]) and not unexpected, (missing, unexpected)
    assert model.lm_head.weight is model.model.embed_tokens.weight
    return model.eval()


def load_student(gguf_path, base_dir, dtype=torch.float32):
    from gguf import GGUFReader
    return build_model(base_dir, hf_state_from_gguf(GGUFReader(gguf_path), dtype), dtype)
