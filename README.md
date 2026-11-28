# Dual RTX 2080 Ti · Local LLM deployment

**116.0 tok/s median decode · 1,908 tok/s median prefill · 17.24 s median time to first visible token.** Across three runs, decode ranged from **99.4 to 126.0 tok/s**. Each run used 32,768 input tokens, 4,096 output tokens and zero prompt-cache reuse. The benchmark used the cards’ stock ceilings (250 W and 260 W). Daily operation runs at 150 W per card.

I run Qwen3.8-Flash-Next on two memory-modded RTX 2080 Ti cards. This branch starts from [Strata Turing](https://github.com/cyw0715/strata-turing/tree/codex/qwen-expert-tp), based on [Niko1221/Strata](https://github.com/Niko1221/Strata), and carries the cached-continuation repair I validated on the machine. The fix keeps the draft cache current when a reply stops and replays the prefix when its conditioning token changes.

[Benchmark data](benchmarks/local-deployment/2026-11-28-stock-power.json) · [Deployment and validation](docs/local-deployment.md) · [Turing build instructions](docs/TURING.md)

## Measured performance

| Build | GPU power cap (per card) | Decode (tok/s) | Prefill (tok/s) |
|---|---|---:|---:|
| Strata 0.1.53 · October control | 150 W each | 56.55 | 1,011.85 |
| Strata 0.1.42 · November baseline | 150 W each | 66.8 | 1,030.3 |
| Turing trial · `a8c592f` | 150 W each | **92.7** | **1,525.7** |
| Turing with the MTP repair · stock power | 250 W / 260 W | **116.0** | **1,908.4** |

On the same three saved November prompts at **150 W per card**, the Turing trial raised median decode by **38.8%** and median prefill by **48.1%** compared with Strata 0.1.42. The builds used different serving settings and output lengths. All rows used 32,768 input tokens and zero prompt-cache reuse. The October control used 512 output tokens and a different prompt set. The stock-power run used the repaired build and a separate fixture with exactly 4,096 output tokens per trial.

### Stock-power trials

| Run | Prefill (tok/s) | Decode (tok/s) | First visible token | Total |
|---:|---:|---:|---:|---:|
| 1 | 1,936.8 | 126.0 | 16.97 s | 49.44 s |
| 2 | 1,908.4 | 116.0 | 17.24 s | 52.51 s |
| 3 | 1,902.4 | 99.4 | 17.29 s | 58.46 s |

## The machine

| Component | Setup |
|---|---|
| GPU | 2 × RTX 2080 Ti, 22 GiB VRAM each, connected over NVLink |
| CPU and board | Intel Core i3‑9100F, 4 cores, ASUS Prime Z370‑A |
| Memory and storage | 48 GB DDR4, 512 GB NVMe SSD and 1 TB SATA HDD |
| Runtime | Ubuntu 26.04 LTS, CUDA 13.0, NVIDIA driver 595.99.02 |
| Daily power limit | 150 W per GPU |

<img src="docs/media/dual-2080ti-build.jpeg" alt="Open-frame build with two RTX 2080 Ti cards and an NVLink bridge" width="440">

## What I run

| Route | Runtime |
|---|---|
| Qwen3.8-Flash-Next | Strata Turing split engine, IQ3_XXS, one serving slot, 196,608 configured context, MTP and GPU vision |
| Qwen3.8-Flash-Next with an optional uncensored preset | Same model weights with a process-fixed control vector and a separate engine process |
| Qwen3.8-27B Definitive | Separate vLLM backend using two-GPU tensor parallelism |

Cloudflare Access sits in front of the llama-swap gateway. Gateway API keys authorize requests, and llama-swap loads one GPU backend at a time so the routes can share the same cards.

## What broke and what I changed

A fresh 53K-token prompt completed, but a later request reusing a prefix stopped after three output tokens. Generation could exit after committing target tokens while leaving the speculative draft state stale. The repair updates the last committed window at EOS or the output limit, checks the extra token that conditions a cached draft, and keeps the draft layer out of the target model’s expert-cache bookkeeping.

The live checks covered 16 one-token continuations, eight successive agent turns, vision, streaming and tool calls on both Strata profiles. The long-context run processed **180,033 fresh tokens**, then completed a follow-up that reused **180,038 tokens**. These checks cover the one-slot CUDA split engine on this machine.

I use isolated worktrees for trials and point each launcher at a pinned binary and configuration. See the [deployment notes](docs/local-deployment.md) for the build provenance, acceptance checks and rollback approach.
