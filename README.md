# Lost in One Bit

**How extreme (1-bit / ternary) compression of LLMs hurts Azerbaijani, where the damage sits, and how to repair it.**

> Status: steps 1-3 done (December 2026): a 30 MB adapter recovers 70% of the extra Azerbaijani loss. Ablations and more models in progress.

![Results](docs/results.png)

## Question

PrismML's Bonsai models compress Qwen LLMs to 1 bit or ternary weights (~1 GB for a 4B model), which makes them run
on phones and laptops. Does that compression cost low-resource languages like Azerbaijani more than English?
If so, why, and can a small add-on fix it?

## Results

**1. Azerbaijani loses about 5x more than English.** Qwen3.5-4B vs its ternary Bonsai version on
[Belebele](https://github.com/facebookresearch/belebele) (900 questions per language, 95% bootstrap CIs):

| Language | Full model | Ternary | Drop (pts) |
|---|---|---|---|
| English | 91.6 | 87.0 | 4.6 [2.7, 6.5] |
| Turkish | 79.3 | 70.1 | 9.2 [6.6, 12.0] |
| **Azerbaijani** | 72.4 | 49.6 | **22.9 [19.2, 26.6]** |

Across 22 languages the drop ranges from 4 (Chinese) to 32 points (Georgian); Azerbaijani is among the five most
damaged. The same pattern holds for Qwen3-4B and Qwen3-8B, in both their 1-bit and ternary versions
(Azerbaijani drops 19-27 points on Belebele, English at most 4). On the TUMLU exam benchmark, Azerbaijani loses 8-18
points (`results/phase1/summary.csv`, `results/langs/qwen35_4b/drops.csv`).

**2. The damage sits in the first three blocks.** Layer-swap experiments put ternary weights into the full model
one block at a time and measure the extra loss per language. Blocks 0-2 hold 93% of the language gap; from block 4 on it
is about zero. The extra loss caused by ternary blocks 0-7 ranks 12 languages almost exactly like their Belebele drop
(Spearman rho = 0.98, p < 0.0001). Putting full-precision blocks back does not repair the model, because later blocks
are adapted to the compressed early ones (`notes/swap-blocks.md`, `notes/swap-check.md`).

**3. A 30 MB adapter recovers 70% of the extra Azerbaijani loss.** A low-rank adapter is distilled from the full
model into the ternary one, on 6M tokens of Azerbaijani and English text. Designs and success rules were fixed before
training (`notes/adapter-plan.md`): (A) a high-rank adapter on blocks 0-2 only, as the diagnosis suggests, and (B) a
low-rank adapter on all 32 blocks with the same parameter count (15M). Both are exported to GGUF and evaluated in
llama.cpp (`--lora`), so the product is a ~1 GB offline model plus a 30 MB file.

| Belebele | Full model | Ternary | Ternary + adapter B | Rule |
|---|---|---|---|---|
| Azerbaijani | 72.4 | 49.8 | **63.6** (+13.8 [10.8, 17.0]) | >= +9.2 |
| English | 91.6 | 86.9 | 88.1 (+1.2) | >= -1.0 |
| Turkish | 79.3 | 70.1 | 68.9 (-1.2, n.s.) | |

All three rules pass (adapter size 30 MB < 57 MB). The extra Azerbaijani loss (Azerbaijani drop minus English
drop) falls from 17.9 to 5.3 points. B beats A by 3.3 points [1.1, 5.6]: although the damage is *measured* in
blocks 0-2, spreading the fix over all blocks works better. The cost is a small Turkish loss (TUMLU Turkish -3.1
[-5.2, -0.8]). An ablation with plain next-token loss instead of distillation (C) is training now
(`results/adapter/`, `results/train/full1/`).

**Compression level matters.** On Qwen3.5-9B, ordinary 4-bit quantization (Q4_K_M) costs Azerbaijani only 3.0
points and English 0.9, while ternary costs 20.3 and 7.0; the language gap is a property of extreme compression.

## How it is run

- Evaluation and training run as Kaggle kernels (`kaggle/`); every input is pinned by sha256 and every run logs its
  versions (`results/**/run_info.json`).
- Inference: PrismML's llama.cpp fork (ternary kernels); training: PyTorch + PEFT on a ternary model rebuilt from the
  GGUF file (`src/student.py`), checked against llama.cpp to 0.001 NLL before training.
- Training text is not included (web text); `kaggle/data/make_text.py` rebuilds it, and `results/text/text_info.json`
  pins its sha256.
- Tests: `tests/` (plain Python scripts).

| Path | What |
|---|---|
| `src/` | analysis, student model reconstruction, distillation |
| `kaggle/` | kernels: evaluation, layer swap, text data, teacher, training |
| `results/` | raw per-question outputs and summary tables |
| `notes/` | plans written before each experiment, and findings |

## Roadmap

- Distillation vs. plain fine-tuning ablation (C); other languages with the same recipe.
- Repeat on a second model family and on 9B / 27B models.
- Measure output-language drift after compression.
- Offline demo and paper.
- Extension: Azerbaijani document question answering (vision).

## Author

Kazim Mammadli
