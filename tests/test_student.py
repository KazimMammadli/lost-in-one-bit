# Needs torch and the fork's gguf-py (PYTHONPATH=<llama.cpp>/gguf-py).
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from gguf import GGMLQuantizationType as T
from gguf import GGUFReader, GGUFValueType, GGUFWriter
from gguf.quants import Q2_0

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import student
import swap

NK, NV, HD, H = 16, 32, 128, 8
KEY = NK * HD


def tile(x, dim):
    """The converter's _reorder_v_heads: grouped [key head][repeat] to tiled [repeat][key head]."""
    s = x.shape
    return x.reshape(*s[:dim], NK, NV // NK, -1, *s[dim + 1:]).transpose(dim, dim + 1).reshape(s)


def tile_from(x, start):
    return torch.cat([x[:start], tile(x[start:], 0)])


torch.manual_seed(0)
r = lambda *shape: torch.randn(*shape)
# HF name: (GGUF name, HF tensor, the converter's transform from qwen.py)
CASES = {
    "model.layers.0.linear_attn.in_proj_qkv.weight": ("blk.0.attn_qkv.weight", r(2 * KEY + NV * HD, H), lambda x: tile_from(x, 2 * KEY)),
    "model.layers.0.linear_attn.in_proj_z.weight": ("blk.0.attn_gate.weight", r(NV * HD, H), lambda x: tile(x, 0)),
    "model.layers.0.linear_attn.in_proj_a.weight": ("blk.0.ssm_alpha.weight", r(NV, H), lambda x: tile(x, 0)),
    "model.layers.0.linear_attn.in_proj_b.weight": ("blk.0.ssm_beta.weight", r(NV, H), lambda x: tile(x, 0)),
    "model.layers.0.linear_attn.out_proj.weight": ("blk.0.ssm_out.weight", r(H, NV * HD), lambda x: tile(x, 1)),
    "model.layers.0.linear_attn.A_log": ("blk.0.ssm_a", r(NV), lambda x: tile(-torch.exp(x), 0)),
    "model.layers.0.linear_attn.dt_bias": ("blk.0.ssm_dt.bias", r(NV), lambda x: tile(x, 0)),
    "model.layers.0.linear_attn.conv1d.weight": ("blk.0.ssm_conv1d.weight", r(2 * KEY + NV * HD, 1, 4),
                                                 lambda x: tile_from(x.squeeze(), 2 * KEY)),
    "model.layers.0.linear_attn.norm.weight": ("blk.0.ssm_norm.weight", r(HD), lambda x: x),
    "model.layers.0.input_layernorm.weight": ("blk.0.attn_norm.weight", r(H), lambda x: x + 1),
    "model.layers.3.self_attn.q_norm.weight": ("blk.3.attn_q_norm.weight", r(H), lambda x: x + 1),
    "model.layers.3.self_attn.o_proj.weight": ("blk.3.attn_output.weight", r(H, H), lambda x: x),
    "model.norm.weight": ("output_norm.weight", r(H), lambda x: x + 1),
}


def read(write):
    with tempfile.TemporaryDirectory() as d:
        w = GGUFWriter(f"{d}/t.gguf", "qwen35")
        for key, value in (("group_count", NK), ("time_step_rank", NV), ("inner_size", NV * HD), ("state_size", HD)):
            w.add_uint32(f"qwen35.ssm.{key}", value)
        write(w)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return dict(student.hf_state_from_gguf(GGUFReader(f"{d}/t.gguf")))


def plain(w):
    for name, x, forward in CASES.values():
        w.add_tensor(name, np.ascontiguousarray(forward(x).numpy()))


state = read(plain)
assert set(state) == set(CASES)
for name, (_, x, _) in CASES.items():
    assert state[name].shape == x.shape and torch.allclose(state[name], x, atol=1e-5), name

# ternary: more rows than one chunk, fp16 scales, signs from the metadata
rng = np.random.default_rng(0)
rows, n = 5000, 512
blocks = rng.integers(0, 256, (rows, n // 128, 34), dtype=np.uint8)
blocks[..., :2] = np.frombuffer(np.float16(0.5).tobytes(), np.uint8)
signs = rng.choice([-1, 1], n)


def ternary(w):
    w.add_key_value("prism.hadamard.sign_widths", [n], GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
    w.add_key_value("prism.hadamard.sign_values", signs.tolist(), GGUFValueType.ARRAY, sub_type=GGUFValueType.INT32)
    w.add_tensor("blk.0.ffn_up.weight", blocks.reshape(rows, -1), raw_dtype=T.PQ2_0)


got = read(ternary)["model.layers.0.mlp.up_proj.weight"].numpy()
dense = Q2_0.dequantize_blocks(blocks.reshape(-1, 34)).reshape(rows, n)
assert np.allclose(got, swap.unrotate(dense, signs.astype(np.float32), False), atol=1e-5)
print("all tests passed")
