# Training (SFT)

Two supervised fine-tuning runs taught LFM3-VL-2B to copy the scripted solver. Code: `training/`.

- "ra1" used the Round A tools; its recipe is below.
- "fv2" used the fitter tools; its differences are in "The fv2 run" below.

## Recipe (from `training/train.py` and `training/go_ra.sh`)

| Setting | Value |
|---|---|
| Base model | `LiquidAI/LFM3-VL-2B`, revision `71d8e745d97c224984e0f20412f532a5ce9dfd3e`, bf16 |
| Method | LoRA (peft 0.21.2) on the language model only; the vision tower is frozen |
| LoRA targets | every language-model layer's `self_attn.{q,k,v,o}_proj`, `conv.{in,out}_proj`, `feed_forward.{w1,w2,w3}` |
| Rank / alpha / dropout | 64 / 64 / 0.0, no bias |
| Optimizer | AdamW, lr 1e-4, betas (0.9, 0.999), eps 1e-8, weight decay 0 |
| Schedule | cosine with 5 % linear warm-up (`get_cosine_schedule_with_warmup`) |
| Batch | one row at a time, gradients accumulated over 8 rows per optimizer step |
| Epochs | 2 over 17,071 rows, so 4,268 optimizer steps |
| Gradient clipping | max norm 1.0 |
| Max length | 16,000 tokens; a longer row stops the run (nothing is cut) |
| Gradient checkpointing | on, except for rows under 5,000 tokens |
| Loss | token mean over each assistant turn's tool-call markup plus `<|im_end|>`; user text, tool results and images get no loss |
| Seed | 20261121 |
| Checkpoints | every 200 steps, and at 0.25, 0.5, 1, 1.5 and 2 epochs |
| Held-out checks | 4 times per epoch, on a fixed 100-row sub-sample (40 full builds) |
| Hardware and cost | one rented RTX 5090; USD 15.74 |
| Software | transformers 5.22.1, peft 0.21.2, accelerate 1.15.0, tokenizers 0.23.3, safetensors 0.8.0 (`training/setup.sh`) |

The final adapter is the one at step 4,268.

## The fv2 run (from `training/go_fv2.sh` and its saved config)

A fresh LoRA on the same base model, with ra1's recipe except for these settings:

| Setting | fv2 value |
|---|---|
| Rows | 14,956 train / 303 held out: every new full build made with the fitter tools, plus ra1's short rows counted again under the fv2 system text (`tools/fitter/fv1_sft_prep.py`) |
| Steps | one pass, 1,870 optimizer steps (`train.py --max-steps`; the cap keeps every full build) |
| Max length | 17,500 tokens |
| Gradient checkpointing | off for rows under 20,000 tokens |
| Checkpoints and checks | at 0.25, 0.5, 0.75 and 1 pass |
| Hardware and cost | one rented RTX PRO 6000, 3.2 h of training, about USD 4.4 (the run's own count) |

The final adapter is the one at step 1,870.

## Chat format

`training/chat.py` and `training/common.py` render the conversation with LFM3's own chat template (thinking off):
system = the tool cheat sheet (`design/primitives/r2/system_r3a_code.txt`) and the tool schema; user = the task text
and the reference photos; assistant = the tool-call markup of one turn; tool = each call's result (text, then images).
`training/dry_run_train.py` (a script; run it by hand with an export folder) checks the loop end to end with a
stand-in model on CPU.

## Steps of the run (`training/go_ra.sh`)

```
check      every row through the real loader on the laptop (dry load)
prep       pack the export into tars and pick the checkpoint test turns
preflight  the scripted solver builds 14 development people on the laptop; the first 10 that fit become the live set
rent / setup / upload / build / bench    one GPU machine, code, pinned packages, data
train      training, with a driver that tests each numbered checkpoint beside it
loops      on the laptop: sync telemetry every 2 minutes, run live builds of new checkpoints
```

The rental steps call a client that is not part of this repository.

## What training does not do

- It does not use any example written by an AI model: every assistant turn is the scripted solver's.
- It does not see the eval or test people, and checkpoint choice does not look at them.
- It is imitation only. The model cannot learn moves the script never makes. That is what RL is for, and RL has
  not started (see `runner/reward_v3.py` for the reward it would use).
