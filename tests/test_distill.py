# Needs torch, transformers and peft.
import gzip
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import distill

torch.manual_seed(0)
V, H, P = 50, 8, 2 * 7
weight = torch.randn(V, H)
hidden = torch.randn(2, 7, H)
teacher = torch.randn(2, 7, V) * 3

# tail mass and top-k
ids, logp, tail = distill.topk_targets(teacher, 5)
full = teacher.log_softmax(-1)
assert ids.dtype == torch.int32 and logp.dtype == tail.dtype == torch.float16
assert torch.allclose(logp.float(), full.topk(5).values, atol=1e-2)
assert torch.allclose(tail.float().exp(), 1 - full.topk(5).values.exp().sum(-1), atol=1e-3)
peaked = torch.zeros(V)
peaked[3] = 40.0  # 1 - sum(p_top) would be 0 in fp32
assert abs(distill.topk_targets(peaked, 1)[2].item() - (torch.tensor(V - 1.0).log() - 40).item()) < 0.02


def direct(h, ids, logp, tail):
    q = (h @ weight.T).log_softmax(-1)
    total = 0.0
    for pos in range(P):
        rest = [v for v in range(V) if v not in ids.reshape(P, -1)[pos].tolist()]
        top = logp.reshape(P, -1)[pos].float()
        t = tail.reshape(P)[pos].float()
        total += (top.exp() * (top - q.reshape(P, V)[pos][ids.reshape(P, -1)[pos].long()])).sum()
        total += t.exp() * (t - q.reshape(P, V)[pos][rest].logsumexp(0))
    return total / P


# chunked and checkpointed against the direct full-vocabulary computation, values and gradients
grads = []
for loss_fn in (lambda h: distill.kl_loss(h, weight, ids, logp, tail, chunk=3),
                lambda h: distill.kl_loss(h, weight, ids, logp, tail, chunk=1000), lambda h: direct(h, ids, logp, tail)):
    h = hidden.clone().requires_grad_()
    loss = loss_fn(h)
    loss.backward()
    grads.append((loss.detach(), h.grad))
for loss, grad in grads[:2]:
    assert torch.allclose(loss, grads[2][0], atol=1e-5) and torch.allclose(grad, grads[2][1], atol=1e-6) and grad.abs().sum() > 0

# student = teacher and k = vocabulary: KL 0, gradient finite
h = hidden.clone().requires_grad_()
loss = distill.kl_loss(h, weight, *distill.topk_targets(hidden @ weight.T, V), chunk=4)
loss.backward()
assert abs(loss.item()) < 1e-3 and torch.isfinite(h.grad).all(), loss

labels = torch.randint(V, (2, 7))
assert torch.allclose(distill.ce_loss(hidden, weight, labels, chunk=3),
                      F.cross_entropy((hidden @ weight.T).reshape(P, V), labels.reshape(P)))


# one token per character; documents keep their order, each ends with EOS, the cut is exact
class Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(c) for c in text])


with tempfile.TemporaryDirectory() as d:
    paths = []
    for name, docs in (("a", ["abc", "de"]), ("b", ["fgh", "never"])):
        paths.append(f"{d}/{name}.jsonl.gz")
        with gzip.open(paths[-1], "wt") as f:
            f.writelines(json.dumps({"text": t}) + "\n" for t in docs)
    got = distill.sequences(paths, Tokenizer(), 11, seq_len=5, eos=0)
    a, b, c, d_, e, f_, g = map(ord, "abcdefg")
    assert got.dtype == torch.int32 and got.tolist() == [[a, b, c, 0, d_], [e, 0, f_, g, ord("h")]], got
    try:
        distill.sequences(paths, Tokenizer(), 100, seq_len=5)
        raise SystemExit("a short text must fail")
    except AssertionError:
        pass

# the rsLoRA config as llama.cpp reads it (alpha / r) gives the delta peft trained with
from peft import LoraConfig, get_peft_model

model = torch.nn.Sequential(torch.nn.Linear(H, H, bias=False))
peft = get_peft_model(model, LoraConfig(r=5, lora_alpha=16, use_rslora=True, target_modules=["0"]))
x = torch.randn(3, H)
with torch.no_grad():
    for n, p in peft.named_parameters():
        if "lora_" in n:
            p.normal_()
    A, Bm = (next(p for n, p in peft.named_parameters() if key in n) for key in ("lora_A", "lora_B"))
    base = next(p for n, p in peft.named_parameters() if "base_layer" in n)
    delta = peft(x) - x @ base.T
    with tempfile.TemporaryDirectory() as d:
        peft.save_pretrained(d)
        distill.llama_lora_config(d)
        config = json.loads(Path(f"{d}/adapter_config.json").read_text())
    assert not config["use_rslora"]
    assert torch.allclose(delta, config["lora_alpha"] / config["r"] * x @ A.T @ Bm.T, atol=1e-4)

# a short fp16 q or k vector must not overflow the backward of the GDN normalisation
x = torch.full((1, 8), 1e-3, dtype=torch.float16, requires_grad=True)
(distill.modeling_qwen3_5.l2norm(x) * torch.arange(8.0)).sum().backward()
assert torch.isfinite(x.grad).all(), x.grad
print("all tests passed")
