# Deployment and validation

## Build and serving settings

The branch starts at Turing commit [`dff57a0c`](https://github.com/cyw0715/strata-turing/commit/dff57a0c6dbeff4bc20649771d9e0d74a008f780), derived from [Strata 0.2.20 and engine 0.1.66](https://github.com/Niko1221/Strata/commit/2e87c08db18aa4577c22fd623d6ba53252719d63). The [Turing build instructions](TURING.md) cover the CUDA 13.0, SM75, two-GPU build and the [Turing preset](../presets/turing-dual-2080ti.json).

The daily deployment uses the Qwen3.8-Flash-Next IQ3_XXS native pack, its matching MTP assets and a separate vision projector. The regular launcher selects MTP with six draft tokens and lookup depth 15, one Strata serving slot, a 196,608-token context limit and K/V quantization. The tuned setup places 22 GiB of routed experts in host RAM. The published Turing preset has its own context and power assumptions.

The optional control-vector preset applies a per-layer projection at scale 1 over layers 4–44. It requires the local control-vector build and the matching vector artifact. Projection is fixed per process, so standard and vector requests use independent engine state. A request to turn projection off inside the vector process returned HTTP 400 without a reload.

## Request path

| Layer | Role |
|---|---|
| Cloudflare Access and Tunnel | Authenticate external access and forward traffic to llama-swap |
| llama-swap | Authenticate API requests, load routes on demand and evict competing GPU backends |
| GPU backends | Standard Strata, separate Strata control-vector process, or the two-GPU vLLM deployment |

Each Strata profile has its own launcher, versioned binary and configuration. I tested candidate builds in separate Git worktrees and recorded the source and binary hashes before switching the launchers. I kept the preceding launcher and binaries available for a deliberate rollback.

## Repair and evidence

- At EOS or the output limit, the last committed window now gets its MTP draft-state update before the request exits.
- Live-prefix reuse checks the extra conditioning token. A changed boundary triggers a cold replay.
- The MTP layer no longer derives an index by subtracting its pointer from the target layer array. Main-model cache bookkeeping uses a layer identity check.
- The optional finite-value diagnostics identify failing stages in the draft path.

| Check | Standard | Control vector |
|---|---:|---:|
| One-token continuations completed | 16 | 16 |
| Successive agent turns completed | 8 | 8 |
| Fresh prompt tokens processed | 180,033 | 180,033 |
| Follow-up prompt tokens / reused | 180,062 / 180,038 | 180,062 / 180,038 |
| Follow-up total request time | 0.884 s | 0.906 s |
| Changed boundary compared with fresh replay | Passed | Passed |
| Vision, SSE and Pi tool-result handling | Passed | Passed |

The acceptance suite covers the configured Linux/CUDA, two-card SM75 path with one serving slot. Batched MTP, parked conversation caches and the exact configured context boundary remain unverified. Benchmarks on the standard route characterize this deployment. Equivalent measurements for the vector route and an isolated repair speedup remain unmeasured.

## Benchmarks

The [November 28 run](../benchmarks/local-deployment/2026-11-28-stock-power.json) uses a synthetic source-code fixture, a 32,768-token prompt and a 4,096-token output budget. Pi with GPT‑6.1 Sol executed the harness over SSH. The replies and timings came from the local Qwen model. Each trial starts with a different prompt identifier to avoid reusing a prefix. TTFT is measured by the streaming client at the first visible content.

The benchmark used each card’s stock ceiling with the thermal guard active. The 150 W daily caps were restored when the benchmark ended. The [original fork measurements](../benchmarks/turing-sm75/README.md) used a different fixture and power policy, so compare within each recorded experiment.

The repair was AI-assisted. Hardware, performance and validation results come from this machine. Upstream and fork authors are credited in the [Turing documentation](TURING.md).
