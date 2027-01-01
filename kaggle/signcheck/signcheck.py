# Which Qwen3 checkpoint was PrismML's 1-bit Bonsai made from? Compare weight signs on a few tensors.
# A model compressed from a base keeps most of its signs (>> 50%); an unrelated or shifted tensor gives ~50%.
# Reads only the needed tensor bytes with HTTP range requests. FP16 and BF16 share the sign bit (bit 15).
import json, struct, urllib.request
import numpy as np

REV = {  # repo: revision
    "prism-ml/Bonsai-4B-unpacked": "b2529e9641629dce5e6be5fa44492bc249f1a58a",
    "prism-ml/Ternary-Bonsai-4B-unpacked": "4485fae7a00129467b9329b738110d88b2942a1a",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3-4B-Base": "906bfd4b4dc7f14ee4320094d8b41684abff8539",
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "prism-ml/Bonsai-8B-unpacked": "376f381570d6115bc03f82adcfa4af0c7672ae54",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen3-8B-Base": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
}
PAIRS = [("prism-ml/Bonsai-4B-unpacked", ["Qwen/Qwen3-4B", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B-Instruct-2507"]),
         ("prism-ml/Ternary-Bonsai-4B-unpacked", ["Qwen/Qwen3-4B", "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B-Instruct-2507"]),
         ("prism-ml/Bonsai-8B-unpacked", ["Qwen/Qwen3-8B", "Qwen/Qwen3-8B-Base"])]
TENSORS = [f"model.layers.{i}.{t}.weight" for i in (0, 17, 35) for t in ("self_attn.q_proj", "mlp.down_proj")]


def url(repo, f):
    return f"https://huggingface.co/{repo}/resolve/{REV[repo]}/{f}"


def get(u, start=None, end=None):
    req = urllib.request.Request(u, headers={"Range": f"bytes={start}-{end}"} if start is not None else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def signs(repo, name, cache={}):
    if repo not in cache:
        cache[repo] = {"index": json.loads(get(url(repo, "model.safetensors.index.json")))["weight_map"], "headers": {}}
    shard = cache[repo]["index"][name]
    heads = cache[repo]["headers"]
    if shard not in heads:
        n = struct.unpack("<Q", get(url(repo, shard), 0, 7))[0]
        heads[shard] = (8 + n, json.loads(get(url(repo, shard), 8, 7 + n)))
    base, head = heads[shard]
    meta = head[name]
    assert meta["dtype"] in ("F16", "BF16"), meta["dtype"]
    a, b = meta["data_offsets"]
    raw = np.frombuffer(get(url(repo, shard), base + a, base + b - 1), dtype="<u2")
    return raw >> 15, (raw & 0x7FFF) != 0  # sign bit, nonzero mask


def main():
    out = []
    for comp, bases in PAIRS:
        for name in TENSORS:
            s_c, nz_c = signs(comp, name)
            for base in bases:
                s_b, nz_b = signs(base, name)
                m = nz_c & nz_b
                agree = float((s_c[m] == s_b[m]).mean())
                shifted = float((s_c[m] == np.roll(s_b, 1)[m]).mean())  # control: misaligned base, expect ~0.5
                out.append({"compressed": comp, "base": base, "tensor": name, "agree": round(agree, 4),
                            "control_shifted": round(shifted, 4), "nonzero_frac": round(float(m.mean()), 4)})
                print(out[-1], flush=True)
    json.dump({"revisions": REV, "rows": out}, open("/kaggle/working/signcheck.json", "w"), indent=1)


if __name__ == "__main__":
    main()
