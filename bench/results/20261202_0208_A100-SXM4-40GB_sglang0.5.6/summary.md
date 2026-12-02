# NLA inference profile: 20261202_0208_A100-SXM4-40GB_sglang0.5.6

GPU: **NVIDIA A100-SXM4-40GB**; SGLang 0.5.6; released client (`nla_inference.py`, sequential, JSON embeds); model `kitft/nla-qwen2.5-7b-L20-av`.

## Session stages

| # | stage | status | seconds |
|---|---|---|---|
| 0 | env | ok | 11 |
| 1 | workload | ok | 0 |
| 2 | smoke | ok | 283 |
| 3 | clean | ok | 1568 |
| 4 | pyspy | ok | 305 |
| 5 | timestamps | ok | 573 |
| 6 | nsys_timeline | ok | 211 |
| 7 | nsys_kernels | ok | 189 |
| 8 | torch_profiler | ok | 327 |
| 9 | package | ok | 80 |

Server start-up (s): smoke 83, clean 57, timestamps 58, nsys_timeline 67, nsys_kernels 60, torch_profiler 57, pyspy 54

## Headline (clean passes, no instrumentation)

- **2.428 s per explanation** (p50 2.430, p95 2.475); **0.412 explanations/s**
- Tokens per explanation: mean 143.1, p95 147, 0.0% hit the 200-token cap; 100% have `<explanation>` tags
- Request body: 5.77 MB; prompt_tokens {125: 600}
- Projected for 80,000 explanations (sequential, this setup): **53.9 GPU-hours**
- Pass-to-pass spread of mean s/explanation: 0.2% (OK)

| pass | n | mean s | p50 s | p95 s | expl/s | tok mean | tok p95 | at cap | tags |
|---|---|---|---|---|---|---|---|---|---|
| pass1 | 200 | 2.428 | 2.431 | 2.475 | 0.412 | 143.1 | 147.0 | 0.0% | 100% |
| pass2 | 200 | 2.425 | 2.428 | 2.464 | 0.412 | 143.0 | 146.0 | 0.0% | 100% |
| pass3 | 200 | 2.430 | 2.430 | 2.480 | 0.411 | 143.3 | 147.0 | 0.0% | 100% |

`nvidia-smi dmon` over the clean passes: SM util mean 71%, memory-activity mean 66%, power mean 240 W (1 s samples, n=1499).

Client-side timers (clean passes, ms per explanation, mean): embed_ms 28.60, serialize_ms 19.67, http_ms 2379.25, parse_ms 0.06, extract_ms 0.03

Output length distribution (tokens, 25-wide bins): 125: 600

## Server log evidence

| server | attn backend | decode log lines | #running-req | cuda graph | gen tok/s (mean) | cached/new prefill tokens |
|---|---|---|---|---|---|---|
| clean | flashinfer | 2409 | {1: 2409} | {'True': 2409} | 67.5 | 0/84133 |
| nsys_kernels | flashinfer | 129 | {1: 129} | {'True': 129} | 66.3 | 0/4507 |
| nsys_timeline | flashinfer | 143 | {1: 143} | {'True': 143} | 66.8 | 0/5007 |
| pyspy | flashinfer | 102 | {1: 102} | {'True': 102} | 63.2 | 0/3632 |
| smoke | flashinfer | 10 | {1: 10} | {'True': 10} | 63.2 | 0/507 |
| timestamps | flashinfer | 728 | {1: 728} | {'True': 728} | 67.6 | 0/25382 |
| torch_profiler | flashinfer | 255 | {1: 255} | {'False': 255} | 48.8 | 0/8882 |

## View 1: wall-clock per explanation by stage

Client timers + server timestamps (`--enable-metrics`, 200 requests; `time.time()` on the same host); scheduler stages from the server's `queue_time`, `prefill_launch_delay`, `prefill_launch_latency`; decode = (output tokens − 1) × 12.50 ms step period from the nsys timeline. The server's `prefill_finished_ts` is NOT the first token: SGLang 0.5.6 forwards a non-streaming request's output only every 50 tokens, so that stamp marks token 50 and is not used as a boundary.

| stage | ms / explanation | share |
|---|---|---|
| Client: embed build | 26.7 | 1.1% |
| Client: JSON serialization | 19.1 | 0.8% |
| HTTP transfer + FastAPI parse/validation | 473.8 | 19.6% |
| Tokenizer manager + IPC send | 10.1 | 0.4% |
| Scheduler: queue + batch/tensor build | 69.6 | 2.9% |
| Prefill | 18.8 | 0.8% |
| Decode | 1,780.7 | 73.6% |
| Scheduler: unattributed residual | 17.2 | 0.7% |
| Detokenize + response return | 1.979 | 0.1% |
| Client: JSON parse + extract | 0.106 | 0.0% |
| **sum of stages** | 2,418.1 | 100.0% |
| **client end-to-end** | 2,418.1 | 100% |

Stage sum vs end-to-end: -0.00% (the residual row closes the sum; its size is the check: 0.7% of end-to-end is unattributed). Server queue_time 0.74 ms, prefill_launch_delay 68.82 ms.
Pre-handler time (send → `request_received_ts`, i.e. HTTP + FastAPI parse/validation): **473.8 ms** vs 155 ms documented in docs/inference.md (H100 host).

Cross-check: GPU idle gap between consecutive requests' decode phases (nsys) = 656 ms; end-to-end minus decode from this table = 637 ms.

![fig1](figures/fig1_stage_breakdown.png)

![fig1b](figures/fig1b_stage_breakdown_excl_decode.png)

## Table 2: TTFT, TPOT, decode floor

| metric | value |
|---|---|
| TTFT, server (received → prefill done), mean / p95 (ms) | 98.5 / 101.1 |
| TTFT, client (embed start → prefill done), mean / p95 (ms) | 618.1 / 629.1 |
| (server `prefill_finished_ts` − received = token 50 arrival, mean ms) | 730.1 |
| TPOT = decode step period, nsys, p50 / p95 (ms) | 12.50 / 12.55 |
|   of which GPU (CUDA-graph replay), p50 (ms) | 12.25 |
|   of which host gap between steps, p50 (ms) | 0.25 |
| TPOT from server stamps, tokens 50→end, mean (ms) | 12.48 |
| Server log gen throughput (tok/s, mean; includes inter-request idle) | 67.6 |
| Weight bytes read per decode step (safetensors headers; embedding table excluded) | 14.14 GB |
| Spec DRAM bandwidth (spec) | 1555 GB/s |
| Analytic floor = bytes ÷ spec bandwidth (ms/step) | 9.09 |
| GPU step time ÷ floor | 1.35x |
| Effective weight-read bandwidth = bytes ÷ GPU step time | 1,155 GB/s (74% of spec) |

## CPU flame graph shares (py-spy, 90 s, 200 Hz, idle samples excluded)

One py-spy per process (py-spy 0.4.4 segfaults with `--subprocesses` on this server). Rows are classified by leaf first (what the CPU is doing), then by the innermost SGLang stage function. ms/expl = active seconds ÷ explanations completed in the window. Caveats: py-spy pauses the process for every sample, which slowed requests (Table 5), so ms/expl overstates CPU-bound stages; use the shares and view 1 for magnitudes. `gpu_wait (stream synchronize)` is the scheduler blocked on the GPU, not CPU work; `recv_requests` at batch size 1 is mostly an idle busy-poll of the ZMQ socket. Threads of one process are summed.

| process | stage (by function name) | CPU s | share in process | ms / expl |
|---|---|---|---|---|
| sglang::scheduler | gpu_wait (stream synchronize) | 42.5 | 45.4% | 1,417.3 |
| sglang::scheduler | other | 21.2 | 22.7% | 707.9 |
| sglang::scheduler | recv_requests | 19.8 | 21.1% | 659.9 |
| sglang::scheduler | forward_batch_generation | 5.715 | 6.1% | 190.7 |
| sglang::scheduler | prepare_for_extend | 4.155 | 4.4% | 138.6 |
| sglang::scheduler | process_batch_result | 0.235 | 0.3% | 7.840 |
| sglang::scheduler | handle_generate_request | 0.005 | 0.0% | 0.167 |
| main (http + tokenizer manager) | http: pydantic validation | 19.1 | 68.6% | 636.3 |
| main (http + tokenizer manager) | http_parse_validate | 4.840 | 17.4% | 161.5 |
| main (http + tokenizer manager) | http: JSON decode | 3.285 | 11.8% | 109.6 |
| main (http + tokenizer manager) | send_one_request | 0.580 | 2.1% | 19.3 |
| main (http + tokenizer manager) | generate_request | 0.025 | 0.1% | 0.834 |
| sglang::detokenizer | detokenize | 0.385 | 100.0% | 12.8 |

60 s `--native` captures (open at speedscope.app): `pyspy/pyspy_detokenizer_native.speedscope.json`, `pyspy/pyspy_main_native.speedscope.json`, `pyspy/pyspy_scheduler_native.speedscope.json`. If they were taken in blocking mode (no `--nonblocking` in session.log), the scheduler capture stalled the server and is not representative.

## View 2 / Figure 3: GPU timeline (nsys, CUDA graphs traced as one item)

| quantity | value |
|---|---|
| capture window (s) | 44.9 |
| GPU busy | 74.4% |
| GPU idle | 25.6% |
| decode (CUDA-graph replays) | 72.7% |
| prefill + other non-graph work | 1.9% |
| graph launches (= decode steps) | 2665 |
| decode step: GPU replay / period / host gap, p50 (ms) | 12.25 / 12.50 / 0.25 |
| GPU idle between requests, p50 (ms) | 656 |
| DRAM read bandwidth % during decode (all) | 74.2 (54.1) |
| DRAM write bandwidth % during decode (all) | 1.0 (0.7) |
| SMs active % during decode (all) | 80.2 (58.6) |
| Tensor active % during decode (all) | 23.7 (17.4) |
| SM issue % during decode (all) | 9.4 (6.9) |
| GR active % during decode (all) | 100.0 (74.1) |

![fig3](figures/fig3_gpu_timeline.png)

## Table 4a: kernels by name (nsys, CUDA-graph nodes traced)

705,214 kernels, 21.96 s summed kernel time over a 30.0 s window (73.2% — compare GPU busy 74.4% from stage 6).

| kernel | phase | class | total ms | share | count | avg µs | regs/thread | grid | block |
|---|---|---|---|---|---|---|---|---|---|
| ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn | decode | gemm (unattributed) | 9,996.3 | 45.5% | 49022 | 203.9 | 142 | 296x1x2 | 128x1x1 |
| ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_ | decode | gemm (unattributed) | 6,407.4 | 29.2% | 98043 | 65.4 | 146 | 56x1x1 | 128x1x1 |
| ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_relu_f2f_st | decode | gemm (unattributed) | 1,474.8 | 6.7% | 49022 | 30.1 | 146 | 72x1x1 | 128x1x1 |
| ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_ | decode | gemm (unattributed) | 1,310.4 | 6.0% | 1750 | 748.8 | 146 | 2376x1x1 | 128x1x1 |
| index_elementwise_kernel | decode | norms/elementwise | 572.8 | 2.6% | 98044 | 5.843 | 36 | 1x1x1 | 128x1x1 |
| BatchPrefillWithPagedKVCacheKernel | decode | attention | 471.2 | 2.1% | 49022 | 9.611 | 182 | 54x1x4 | 32x1x4 |
| act_and_mul_kernel | decode | norms/elementwise | 394.2 | 1.8% | 49022 | 8.041 | 33 | 1x1x1 | 1024x1x1 |
| FusedAddRMSNormKernel | decode | norms/elementwise | 349.1 | 1.6% | 98043 | 3.561 | 39 | 1x1x1 | 32x14x1 |
| PersistentVariableLengthMergeStatesKernel | decode | attention | 180.0 | 0.8% | 49022 | 3.672 | 40 | 108x1x1 | 16x8x1 |
| splitKreduce_kernel | decode | gemm (unattributed) | 156.8 | 0.7% | 49021 | 3.198 | 32 | 112x1x1 | 32x16x1 |
| BatchQKApplyRotaryPosIdsCosSinCacheHeadParallelismKernel | decode | norms/elementwise | 125.8 | 0.6% | 49022 | 2.567 | 40 | 1x32x1 | 16x8x1 |
| cunn_SoftMaxForward | non-graph | sampling | 109.8 | 0.5% | 1762 | 62.3 | 31 | 1x1x1 | 1024x1x1 |
| ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn | non-graph | gemm (unattributed) | 82.8 | 0.4% | 336 | 246.5 | 238 | 148x1x1 | 256x1x1 |
| reduce_kernel | non-graph | norms/elementwise | 58.1 | 0.3% | 7060 | 8.226 | 32 | 1x19x1 | 512x1x1 |
| vectorized_elementwise_kernel | non-graph | norms/elementwise | 46.9 | 0.2% | 15876 | 2.956 | 36 | 1x1x1 | 128x1x1 |
| ampere_bf16_s16816gemm_bf16_128x128_ldg8_f2f_stages_64x3_tn | non-graph | gemm (unattributed) | 41.9 | 0.2% | 336 | 124.7 | 246 | 28x1x3 | 128x1x1 |
| unrolled_elementwise_kernel | non-graph | norms/elementwise | 35.6 | 0.2% | 12388 | 2.876 | 32 | 1x1x1 | 128x1x1 |
| index_elementwise_kernel | non-graph | norms/elementwise | 14.0 | 0.1% | 2436 | 5.753 | 36 | 1x1x1 | 128x1x1 |
| _assert_async_cuda_kernel | non-graph | other | 13.4 | 0.1% | 3524 | 3.796 | 32 | 1x1x1 | 1x1x1 |
| ampere_bf16_s16816gemm_bf16_128x64_ldg8_relu_f2f_stages_64x4 | non-graph | gemm (unattributed) | 13.1 | 0.1% | 336 | 39.0 | 158 | 36x2x1 | 128x1x1 |
| ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn | non-graph | gemm (unattributed) | 11.1 | 0.1% | 336 | 33.1 | 158 | 28x2x1 | 128x1x1 |
| distribution_elementwise_grid_stride_kernel | non-graph | sampling | 9.646 | 0.0% | 1762 | 5.475 | 51 | 594x1x1 | 256x1x1 |
| elementwise_kernel | non-graph | norms/elementwise | 9.247 | 0.0% | 2098 | 4.407 | 19 | 594x1x1 | 128x1x1 |
| unrolled_elementwise_kernel | decode | norms/elementwise | 9.216 | 0.0% | 1750 | 5.266 | 32 | 297x1x1 | 128x1x1 |
| ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_ | non-graph | gemm (unattributed) | 9.048 | 0.0% | 12 | 754.0 | 146 | 2376x1x1 | 128x1x1 |

Kernel-name classes (nsys): gemm (unattributed) 88.8%, norms/elementwise 7.5%, attention 3.0%, sampling 0.5%, other 0.1%

## Table 4b: GPU time by layer type (torch profiler, CUDA graphs off)

Linear layers classified by recorded weight shape (MLP 3584↔18944, attention projections 3584→3584/512/4608, LM head 3584→vocab).

| phase | layer type | GPU ms | share |
|---|---|---|---|
| DECODE | mlp | 266.4 | 69.6% |
| DECODE | attn_proj | 47.6 | 12.4% |
| DECODE | norms/elementwise | 31.6 | 8.3% |
| DECODE | lm_head | 22.5 | 5.9% |
| DECODE | attention | 11.3 | 3.0% |
| DECODE | sampling | 2.576 | 0.7% |
| DECODE | other | 0.561 | 0.1% |
| EXTEND | mlp | 11.6 | 68.0% |
| EXTEND | attn_proj | 2.287 | 13.4% |
| EXTEND | norms/elementwise | 1.846 | 10.8% |
| EXTEND | lm_head | 0.758 | 4.5% |
| EXTEND | attention | 0.427 | 2.5% |
| EXTEND | sampling | 0.100 | 0.6% |
| EXTEND | other | 0.032 | 0.2% |

## Table 5: profiler overhead (vs clean passes)

Note: nsys rows include requests outside the capture window; per-token ms normalises for output length.

| condition | n | mean s / expl | ms / output token | vs clean |
|---|---|---|---|---|
| clean (reference) | 600 | 2.428 | 17.0 | +0.0% |
| py-spy attached | 28 | 3.004 | 20.9 | +23.8% |
| --enable-metrics | 200 | 2.418 | 16.9 | -0.4% |
| nsys, graph-level | 37 | 2.441 | 17.1 | +0.6% |
| nsys, node-level | 33 | 2.471 | 17.2 | +1.8% |
| torch profiler active (no graphs) | 18 | 3.453 | 24.1 | +42.2% |
| CUDA graphs off (no profiler) | 50 | 3.212 | 22.3 | +32.3% |

## What costs time (ranked)

1. Decode: 1780.7 ms (73.6%)
2. HTTP transfer + FastAPI parse/validation: 473.8 ms (19.6%)
3. Scheduler: queue + batch/tensor build: 69.6 ms (2.9%)
4. Client: embed build: 26.7 ms (1.1%)
5. Client: JSON serialization: 19.1 ms (0.8%)
6. Prefill: 18.8 ms (0.8%)
7. Scheduler: unattributed residual: 17.2 ms (0.7%)
8. Tokenizer manager + IPC send: 10.1 ms (0.4%)
9. Detokenize + response return: 2.0 ms (0.1%)
10. Client: JSON parse + extract: 0.1 ms (0.0%)
