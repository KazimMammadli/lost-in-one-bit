# Step 3: repair adapter (plan, written before any training, 30 Dec 2026)

Model: Ternary-Bonsai-2-4B (PQ2_0 GGUF) and its base Qwen3.5-4B. Diagnosis (`notes/swap-blocks.md`): the language gap sits in blocks 0-2.

## Success (from layihe-plani.md 5b, made exact)
Belebele, Qwen3.5-4B, from the 22-language run: az bf16 72.4, ternary 49.6 (drop 22.9); en drop 4.6. Extra az loss = 22.9 - 4.6 = 18.3 pts.
1. az accuracy with the adapter >= ternary + 9.2 pts (half the extra loss), lower bound of the paired bootstrap CI above ternary + 0.
2. en accuracy with the adapter >= ternary - 1.0 pt.
3. Adapter GGUF file < 5% of the ternary GGUF (1.15 GB), so < 57 MB.

## Adapters (same text, steps, learning rate, seed)
LoRA on every ternary linear tensor of the chosen blocks (GDN blocks: in_proj_qkv, in_proj_z, out_proj; attention blocks: q, k, v, o; all: gate, up, down).
Embedding, norms and the small F32 tensors are not trained.
- **A**: blocks 0-2, rank 85 (15.15 M parameters).
- **B**: all 32 blocks, rank 8 (15.24 M parameters; 30 MB in f16, 2.7%).
- **C**: as B, but plain next-token loss instead of distillation (the "ordinary LoRA" of the plan).
A and B: distillation, forward KL from Qwen3.5-4B BF16 over its top 32 tokens plus one tail bucket.

## Text
FineWeb-2 azj_Latn and FineWeb English, 80/20 by tokens, 6 M training tokens, 1,024-token sequences. Held-out dev: 200 k az, 100 k en.
Removed before use: any document sharing a 13-word sequence with Belebele (az, en, tr), FLORES-200 (az, en), TUMLU, AZ-Eval or NTREX-128; exact duplicates.

## Choosing, without looking at Belebele
- Each run keeps its last step. No early stopping.
- The product (the one the success rule is applied to) is A or B, whichever has the lower KL on the az dev text; ties (within 1%) go to A.
- Belebele (az, en, tr) and TUMLU are run once for ternary, A, B, C, all through llama.cpp with `--lora`, in the Phase 1 pipeline.
- A against B: paired bootstrap difference on Belebele az, reported with its CI; "A is as good as B" only if the lower bound > -2 pts.

## Validity gates (before any training; Kaggle CPU)
The adapter is trained in PyTorch on a copy of the ternary model and run in llama.cpp, so both must agree.
- G1: every tensor rebuilt from the GGUF in Hugging Face layout has cosine >= 0.7 (ternary) or >= 0.99 (others) with the Qwen3.5-4B tensor, and the shifted control stays below 0.05.
- G2: NLL on NTREX az and en, same windows as llama-perplexity: PyTorch teacher within 0.02 of llama.cpp bf16, PyTorch student within 0.03 of llama.cpp ternary (means over windows).
- G3: a random LoRA on A and B targets, exported with the fork's convert_lora_to_gguf: PyTorch and llama.cpp NLL within 0.03, while the LoRA itself moves NLL at least 10 times that.
If a gate fails, stop and find out why; do not train.

Amended 30 Dec, before the gate kernel ran: the control only makes sense for weight matrices (norms, `A_log`, `dt_bias` and `conv1d`
correlate with their own shifted copy), and PrismML retrained the small F32 tensors more than assumed (`in_proj_a/b` cosine 0.91-0.96 in the
GGUF comparison of `results/swap/langs12/swap.json`). New G1: ternary tensors cosine >= 0.7 and |control| < 0.05; other tensors cosine >= 0.9.
A wrong head order would push a cosine near 0, so this still catches mapping errors; G2 checks the whole model end to end.

## Compute
Gates: Kaggle CPU now. Teacher logits and training: GPU after the Kaggle quota resets (2027-01-02); first a short GPU smoke test (T4 has no fast bf16). If Kaggle cannot do it, a rented GPU within the agreed $10-20.

## Training details (added 30 Dec, before any training)
- Sequences: each document tokenized without BOS (the model adds none), followed by EOS 248044, all concatenated per language and cut
  into 1,024-token sequences; cut to the plan sizes (4.8 M az, 1.2 M en); az and en sequences shuffled together (seed 0). Same order for A, B, C.
- Teacher (Qwen3.5-4B, original weights): per position the top 32 log-probabilities and the tail mass, saved once and shared by A and B.
- Loss for A and B: KL(teacher || student) over the 32 teacher tokens plus one tail bucket. C: next-token cross entropy.
  Logits are computed in chunks of positions (vocabulary 248 k), never for the whole sequence at once.
- LoRA with rank-stabilised scaling (rsLoRA: alpha / sqrt(r), alpha 16), so ranks 8 and 85 can share one learning rate.
  AdamW, lr 2e-4, cosine with 30 warm-up steps, 8 sequences per step (about 730 steps), gradient checkpointing, seed 0.
- Frozen weights in fp16 on GPU if gate G4 passes, otherwise bf16 or fp32. LoRA weights and optimiser in fp32.
- G4 (on the GPU, before training): the student in the training dtype on the 4 NTREX windows of G2 within 0.03 of the fp32 values of G2.
- Monitor every 100 steps: KL on 64 az and 32 en dev sequences, not used to stop.
- Not done, with reason: matching only the hidden states after block 2 would be cheap, but putting the full blocks 0-7 into the ternary
  model gave back only 14% for az in the feasibility run (`notes/swap-feasibility.md`): later blocks are adapted to the ternary early
  blocks, so the loss has to be the model output.
