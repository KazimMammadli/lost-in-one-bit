"""Distillation for the adapter of notes/adapter-plan.md: sequences, teacher targets, losses, NTREX dtype gate (G4)."""
import gzip
import hashlib
import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5 import modeling_qwen3_5

import student  # noqa: F401  puts swap.py on the path
from swap import CTX, NTREX, SKIP

EOS = 248044
FILL = torch.finfo(torch.float32).min  # a masked log-probability that keeps gradients finite, even if everything is masked
CHUNKS = 4  # NTREX windows of gate G2
WINDOW_TEXT = {"az": ("ref.aze-Latn", "90edee8c16867fbbf777687c4c59a6008aea7af0945bd331843ee69073f749a5"),
               "en": ("src.eng", "389e8f5796c66db4f646dfad33e1ec622d74767af5ef112b42a1f2cd814df3cc")}
# (tolerance, mean NLL over the windows in fp32): results/student/v1/check.json, nll.<lang>.torch_bf16 and torch_student
G4 = {"teacher": (0.02, {"az": 2.0104, "en": 2.3697}), "student": (0.03, {"az": 3.4321, "en": 2.8356})}


def _l2norm(x, dim=-1, eps=1e-6, l2norm=modeling_qwen3_5.l2norm):
    return l2norm(x.float(), dim, eps)


# The GDN blocks normalise q and k before their cast to fp32: for a short fp16 vector the backward of rsqrt overflows,
# and every LoRA gradient below that block becomes NaN.
modeling_qwen3_5.l2norm = _l2norm


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sequences(paths, tokenizer, n_tokens, seq_len=1024, eos=EOS):
    """int32 [n_tokens // seq_len, seq_len]: the documents of `paths` in order, each followed by EOS."""
    n, ids = n_tokens // seq_len * seq_len, []
    for path in paths:
        with (gzip.open if str(path).endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
            for line in f:
                if len(ids) >= n:
                    break
                ids += tokenizer.encode(json.loads(line)["text"], add_special_tokens=False).ids
                ids.append(eos)
    assert len(ids) >= n, f"text ran out: {len(ids)} of {n} tokens"
    return torch.tensor(ids[:n], dtype=torch.int32).reshape(-1, seq_len)


def topk_targets(logits, k=32):
    """(ids int32, top log-probs fp16, log of the remaining mass fp16) per position."""
    logp = logits.float().log_softmax(-1)
    top, ids = logp.topk(k)
    tail = logp.scatter(-1, ids, FILL).logsumexp(-1)  # summed directly: 1 - sum(p_top) would cancel
    return ids.int(), top.half(), tail.half()


def _per_position(score, hidden, weight, chunk, *targets):
    """Mean of score(log-probs, *targets) over positions; [chunk, vocab] logits at a time, recomputed in backward."""
    hidden = hidden.reshape(-1, hidden.shape[-1])
    targets = [t.reshape(len(hidden), -1) for t in targets]

    def part(h, *t):
        return score(F.linear(h.to(weight.dtype), weight).float().log_softmax(-1), *t).sum()

    return sum(checkpoint(part, hidden[i:i + chunk], *(t[i:i + chunk] for t in targets), use_reentrant=False)
               for i in range(0, len(hidden), chunk)) / len(hidden)


def kl_loss(hidden, lm_head_weight, top_ids, top_logp, tail_logp, chunk=128):
    """KL(teacher || student) over the teacher's top tokens plus one tail bucket."""
    def score(logp, ids, top, tail):
        ids, top, tail = ids.long(), top.float(), tail.float().clamp(min=-200)  # exp(-200) is 0 in fp32
        rest = logp.scatter(-1, ids, FILL).logsumexp(-1, keepdim=True)
        return (top.exp() * (top - logp.gather(-1, ids))).sum(-1) + (tail.exp() * (tail - rest)).sum(-1)

    return _per_position(score, hidden, lm_head_weight, chunk, top_ids, top_logp, tail_logp)


def ce_loss(hidden, lm_head_weight, labels, chunk=128):
    return _per_position(lambda logp, y: -logp.gather(-1, y.long()), hidden, lm_head_weight, chunk, labels)


def ntrex_windows(tokenizer, workdir):
    """{lang: [CHUNKS, CTX]}, the windows llama-perplexity reads from {workdir}/{lang}.txt."""
    windows = {}
    for lang, (name, sha) in WINDOW_TEXT.items():
        data = urllib.request.urlopen(f"{NTREX}{name}.txt", timeout=60).read()
        assert hashlib.sha256(data).hexdigest() == sha, f"sha256 mismatch: NTREX {lang}"
        text = "\n".join(data.decode().splitlines()[SKIP:])
        Path(f"{workdir}/{lang}.txt").write_text(text)
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:CHUNKS * CTX]
        windows[lang] = torch.tensor(ids).reshape(CHUNKS, CTX)
    return windows


@torch.inference_mode()
def window_nll(model, windows):
    """Mean NLL as llama-perplexity scores it: the second half of each window (the model adds no BOS)."""
    device = next(model.parameters()).device
    nll = []
    for w in windows.to(device):
        logits = model(input_ids=w[None], use_cache=False, logits_to_keep=CTX // 2).logits[0, :-1]
        nll.append(F.cross_entropy(logits.float(), w[CTX // 2 + 1:]).item())
    return float(np.mean(nll))


def gate_dtype(load, kind, windows, device, log):
    """(model, dtype) for the first of fp16, bf16, fp32 (CPU: fp32) whose NTREX NLL passes gate G4."""
    tolerance, reference = G4[kind]
    for dtype in (torch.float16, torch.bfloat16, torch.float32) if device == "cuda" else (torch.float32,):
        model = load(dtype).to(device)
        diff = {lang: window_nll(model, w) - reference[lang] for lang, w in windows.items()}
        log[str(dtype)] = diff
        print("G4", kind, dtype, diff, flush=True)
        if all(abs(d) <= tolerance for d in diff.values()):  # a NaN fails
            return model, dtype
        del model
        torch.cuda.empty_cache()
    raise AssertionError(f"G4 failed for the {kind}: {log}")


def llama_lora_config(adapter_dir):
    """llama.cpp scales a LoRA by alpha / r, so an rsLoRA config (alpha / sqrt(r)) is rewritten before conversion."""
    path = Path(adapter_dir) / "adapter_config.json"
    config = json.loads(path.read_text())
    assert config["use_rslora"] and not config["rank_pattern"] and not config["alpha_pattern"], config
    config.update(use_rslora=False, lora_alpha=config["lora_alpha"] * math.sqrt(config["r"]))
    path.write_text(json.dumps(config))
