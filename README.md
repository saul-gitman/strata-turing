# Dual RTX 2080 Ti · Local LLM deployment

## Measured performance

| Build | GPU power cap (per card) | Decode (tok/s) | Prefill (tok/s) |
|---|---|---:|---:|
| Strata 0.1.53 · October control | 150 W each | 56.55 | 1,011.85 |
| Strata 0.1.42 · November baseline | 150 W each | 66.8 | 1,030.3 |
| Turing trial · `a8c592f` | 150 W each | **92.7** | **1,525.7** |
| Turing with the MTP repair · stock power | 250 W / 260 W | **116.0** | **1,908.4** |

**Results first. We all know why you opened this tab.** At the cards’ stock limits, the repaired build hit **116.0 tok/s median decode**, **1,908.4 tok/s median prefill**, and **17.24 s median time to first visible token**. Decode ranged from **99.4 to 126.0 tok/s** across three runs. The daily setup runs at **150 W per card**. My leg hair has a vested interest in keeping it that way.

At **150 W per card**, Turing raised median decode by **38.8%** and median prefill by **48.1%** over Strata 0.1.42 on the same three saved November prompts. The builds used different serving settings and generated different output lengths. Every row used 32,768 input tokens and zero prompt-cache reuse. The October control used a different prompt set and 512 output tokens. The stock-power run used the repaired build, a separate fixture, and exactly 4,096 output tokens per trial.

### Stock-power trials

| Run | Prefill (tok/s) | Decode (tok/s) | First visible token | Total |
|---:|---:|---:|---:|---:|
| 1 | 1,936.8 | 126.0 | 16.97 s | 49.44 s |
| 2 | 1,908.4 | 116.0 | 17.24 s | 52.51 s |
| 3 | 1,902.4 | 99.4 | 17.29 s | 58.46 s |

[Benchmark data](benchmarks/local-deployment/2026-11-28-stock-power.json) · [Deployment and validation](docs/local-deployment.md) · [Turing build instructions](docs/TURING.md)

I run Qwen3.8-Flash-Next on two memory-modded RTX 2080 Ti cards. Yes, the 2080 Tis are still employed. The [deployment branch](https://github.com/saul-gitman/strata-turing/tree/deploy/dual-2080ti) starts from [Strata Turing](https://github.com/cyw0715/strata-turing/tree/codex/qwen-expert-tp), which is based on [Niko1221/Strata](https://github.com/Niko1221/Strata). It includes the cached-continuation repair I validated on this machine. The fix keeps the draft cache current when a reply stops and replays the prefix if the token it depends on changes.

## The machine

| Component | Setup |
|---|---|
| GPU | 2 × RTX 2080 Ti, 22 GiB VRAM each, connected over NVLink |
| CPU and board | Intel Core i3‑9100F, 4 cores, ASUS Prime Z370‑A |
| Memory and storage | 48 GB DDR4, 512 GB NVMe SSD and 1 TB SATA HDD |
| Runtime | Ubuntu 26.04 LTS, CUDA 13.0, NVIDIA driver 595.99.02 |
| Daily power limit | 150 W per GPU |

<img src="docs/media/dual-2080ti-build.jpeg" alt="Open-frame build with two RTX 2080 Ti cards and an NVLink bridge" width="440">

Why 150 W? I want the GPUs to live longer, and I’d like to keep my leg hair. My desk already has a heater. It’s apparently this computer.

### The receipts

| Item | Original cost | Approx. HKD | Approx. USD |
|---|---:|---:|---:|
| 2 × RTX 2080 Ti | RMB 2,500 each | HK$5,883.06 | US$751.35 |
| 32 GB RAM | HK$1,000 | HK$1,000.00 | US$127.71 |
| Everything else | HK$1,500 | HK$1,500.00 | US$191.57 |
| **Total** | | **HK$8,383.06** | **US$1,070.63** |

The hardware table shows 48 GB installed. The RAM line in this budget covers the 32 GB purchase. I used the 27 November 2026 closing rates of RMB 6.6547 and HK$7.8300 per US dollar. [USD/CNY](https://www.investing.com/currencies/usd-cny-historical-data) · [USD/HKD](https://www.investing.com/currencies/usd-hkd-historical-data)

## What I run

| Route | Runtime |
|---|---|
| Qwen3.8-Flash-Next | Strata Turing split engine, IQ3_XXS, one serving slot, 196,608 configured context, MTP and GPU vision |
| Qwen3.8-Flash-Next with an optional uncensored preset | Same model weights with a process-fixed control vector and a separate engine process |
| Qwen3.8-27B Definitive | Separate vLLM backend using two-GPU tensor parallelism |

Cloudflare Access sits in front of llama-swap, and the gateway checks an API key on requests. Each GPU backend gets the cards to itself. llama-swap loads one backend at a time, because the three routes all think they own the place.

## What broke and what I changed

A fresh 53K-token prompt finished just fine. Then a request reusing a prefix made it **three whole output tokens** before falling over. Apparently the working first turn was a free trial.

The engine could commit the target tokens and exit with stale speculative draft state. The repair updates the last committed window at EOS or the output limit, checks the extra token that conditions a cached draft, and keeps the draft layer out of the target model’s expert-cache bookkeeping.

I took the fix through 16 one-token continuations, eight successive agent turns, vision, streaming, and tool calls on both Strata profiles. The long-context run processed **180,033 fresh tokens**. The follow-up completed with **180,038 reused tokens**. These checks cover the one-slot CUDA split engine on this machine.

Each trial gets an isolated worktree, and each launcher points to a pinned binary and configuration. If I need to roll back, I want the exact build, without having to reconstruct whatever past me was cooking. The [deployment notes](docs/local-deployment.md) cover build provenance, acceptance checks, and rollback.
