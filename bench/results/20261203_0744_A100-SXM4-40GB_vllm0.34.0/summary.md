# vLLM migration, batch sweep and int8: 20261203_0744_A100-SXM4-40GB_vllm0.34.0

GPU: **NVIDIA A100-SXM4-40GB**; vLLM 0.34.0 in-process (`vllm.LLM`), prefix caching on (default); AV `kitft/nla-qwen2.5-7b-L20-av`; baseline: `20261202_0208_A100-SXM4-40GB_sglang0.5.6`.

## Headline

- One request at a time: **1.780 s per explanation** on vLLM bf16 against 2.428 s on the SGLang baseline (1.36x); decode step 12.37 ms against 12.50 ms.
- vLLM bf16: best **66.1 explanations/s** at batch 1,024 (0.34 GPU-hours per 80,000, 160x the baseline).
- vLLM int8: best **94.2 explanations/s** at batch 1,024 (0.24 GPU-hours per 80,000, 229x the baseline).
- int8 against bf16, explanations/s at the same batch size: 1.36x to 1.45x (batch 1: 1.45x, batch 1,024: 1.44x).
- Reconstruction quality, int8 minus bf16: FVE -0.0046 [-0.0085, -0.0012], mean cosine -0.0014 [-0.0026, -0.0004] (95% paired bootstrap).

## Comparison (same columns for every row)

### Throughput

| configuration | explanations/s (engine call) | explanations/s (incl. prompt building) | output tokens/s | GPU-hours per 80,000 explanations |
|---|---|---|---|---|
| SGLang 0.5.6, HTTP, sequential | 0.417 | 0.412 | 58.96 | 53.95 |
| vLLM bf16, batch 1 | 0.561 | 0.560 | 80.44 | 39.71 |
| vLLM bf16, batch 2 | 1.140 | 1.132 | 163.5 | 19.63 |
| vLLM bf16, batch 4 | 2.256 | 2.228 | 323.5 | 9.973 |
| vLLM bf16, batch 8 | 4.361 | 4.281 | 625.2 | 5.191 |
| vLLM bf16, batch 16 | 8.392 | 8.169 | 1,204 | 2.720 |
| vLLM bf16, batch 32 | 15.43 | 15.00 | 2,216 | 1.481 |
| vLLM bf16, batch 64 | 26.64 | 25.95 | 3,827 | 0.856 |
| vLLM bf16, batch 128 | 44.57 | 43.47 | 6,395 | 0.511 |
| vLLM bf16, batch 256 | 59.91 | 58.31 | 8,588 | 0.381 |
| vLLM bf16, batch 512 | 63.98 | 62.26 | 9,175 | 0.357 |
| vLLM bf16, batch 1,024 | 67.45 | 66.06 | 9,680 | 0.336 |
| vLLM int8, batch 1 | 0.816 | 0.812 | 117.0 | 27.36 |
| vLLM int8, batch 2 | 1.610 | 1.595 | 230.7 | 13.93 |
| vLLM int8, batch 4 | 3.168 | 3.115 | 454.0 | 7.135 |
| vLLM int8, batch 8 | 6.220 | 6.049 | 891.0 | 3.674 |
| vLLM int8, batch 16 | 12.01 | 11.61 | 1,722 | 1.915 |
| vLLM int8, batch 32 | 22.25 | 21.52 | 3,190 | 1.032 |
| vLLM int8, batch 64 | 38.29 | 37.20 | 5,493 | 0.597 |
| vLLM int8, batch 128 | 62.71 | 60.41 | 8,980 | 0.368 |
| vLLM int8, batch 256 | 81.30 | 78.00 | 11,649 | 0.285 |
| vLLM int8, batch 512 | 89.83 | 86.86 | 12,883 | 0.256 |
| vLLM int8, batch 1,024 | 97.04 | 94.21 | 13,915 | 0.236 |

### Latency

| configuration | s / explanation mean | p50 | p95 | s / batch | time to first token ms, mean | p95 | time per output token ms, p50 | p95 |
|---|---|---|---|---|---|---|---|---|
| SGLang 0.5.6, HTTP, sequential | 2.428 | 2.430 | 2.475 | 2.428 | 618.1† | 629.1† | 12.50† | 12.55† |
| vLLM bf16, batch 1 | 1.780 | 1.787 | 1.824 | 1.781 | 20.2 | 24.8 | 12.37 | 12.38 |
| vLLM bf16, batch 2 | 1.737 | 1.740 | 1.777 | 1.754 | 27.7 | 36.6 | 12.01 | 12.02 |
| vLLM bf16, batch 4 | 1.745 | 1.746 | 1.784 | 1.773 | 33.7 | 40.8 | 12.02 | 12.02 |
| vLLM bf16, batch 8 | 1.799 | 1.803 | 1.838 | 1.834 | 48.1 | 56.9 | 12.28 | 12.37 |
| vLLM bf16, batch 16 | 1.862 | 1.866 | 1.904 | 1.907 | 77.6 | 92.6 | 12.48 | 12.72 |
| vLLM bf16, batch 32 | 2.022 | 2.026 | 2.064 | 2.074 | 129.7 | 150.4 | 13.17 | 13.62 |
| vLLM bf16, batch 64 | 2.333 | 2.334 | 2.388 | 2.403 | 203.6 | 304.4 | 14.70 | 15.66 |
| vLLM bf16, batch 128 | 2.796 | 2.798 | 2.851 | 2.872 | 353.3 | 509.7 | 16.75 | 18.67 |
| vLLM bf16, batch 256 | 4.183 | 4.194 | 4.252 | 4.273 | 668.6 | 962.9 | 22.65 | 28.19 |
| vLLM bf16, batch 512 | 7.868 | 7.891 | 7.973 | 8.002 | 1,248.1 | 1,845.3 | 45.21 | 53.52 |
| vLLM bf16, batch 1,024 | 14.96 | 15.00 | 15.14 | 15.18 | 2,236.0 | 3,711.6 | 88.92 | 101.58 |
| vLLM int8, batch 1 | 1.225 | 1.228 | 1.255 | 1.225 | 15.8 | 20.1 | 8.50 | 8.50 |
| vLLM int8, batch 2 | 1.228 | 1.229 | 1.262 | 1.242 | 22.6 | 28.5 | 8.49 | 8.49 |
| vLLM int8, batch 4 | 1.243 | 1.244 | 1.273 | 1.263 | 27.8 | 33.4 | 8.54 | 8.54 |
| vLLM int8, batch 8 | 1.260 | 1.263 | 1.291 | 1.286 | 38.4 | 46.7 | 8.58 | 8.63 |
| vLLM int8, batch 16 | 1.300 | 1.303 | 1.333 | 1.333 | 56.6 | 65.6 | 8.70 | 8.84 |
| vLLM int8, batch 32 | 1.399 | 1.403 | 1.431 | 1.438 | 86.9 | 105.2 | 9.17 | 9.40 |
| vLLM int8, batch 64 | 1.626 | 1.628 | 1.663 | 1.671 | 134.5 | 180.6 | 10.18 | 10.85 |
| vLLM int8, batch 128 | 1.981 | 1.985 | 2.024 | 2.041 | 225.2 | 326.7 | 12.12 | 13.26 |
| vLLM int8, batch 256 | 3.079 | 3.088 | 3.133 | 3.149 | 400.1 | 618.9 | 18.60 | 20.75 |
| vLLM int8, batch 512 | 5.598 | 5.613 | 5.680 | 5.699 | 790.2 | 1,183.3 | 31.90 | 37.89 |
| vLLM int8, batch 1,024 | 10.39 | 10.42 | 10.54 | 10.55 | 1,452.8 | 2,406.1 | 61.13 | 70.58 |

### Output

| configuration | tokens / explanation mean | p95 | at 200-token cap % | with tags % | prompt tokens | prompt tokens from cache |
|---|---|---|---|---|---|---|
| SGLang 0.5.6, HTTP, sequential | 143.1 | 147 | 0.0 | 100.0 | 125 | 0 |
| vLLM bf16, batch 1 | 143.3 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 2 | 143.4 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 4 | 143.4 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 8 | 143.4 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 16 | 143.5 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 32 | 143.6 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 64 | 143.7 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 128 | 143.5 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 256 | 143.4 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 512 | 143.4 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM bf16, batch 1,024 | 143.5 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 1 | 143.3 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 2 | 143.3 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 4 | 143.3 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 8 | 143.3 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 16 | 143.4 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 32 | 143.3 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 64 | 143.4 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 128 | 143.2 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 256 | 143.3 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 512 | 143.4 | 147 | 0.0 | 100.0 | 125 | 64 |
| vLLM int8, batch 1,024 | 143.4 | 147 | 0.0 | 100.0 | 125 | 64 |

### Where time goes (ms per explanation, mean over requests)

| configuration | prompt building | transport | queue | prefill | decode | after last token |
|---|---|---|---|---|---|---|
| SGLang 0.5.6, HTTP, sequential | 28.60 | 503.0† | 69.60† | 18.8† | 1,780.7† | 19.3† |
| vLLM bf16, batch 1 | 5.87 | 3.25 | 0.01 | 16.5 | 1,760.8 | 0.8 |
| vLLM bf16, batch 2 | 6.33 | 7.74 | 0.01 | 19.7 | 1,709.8 | 17.1 |
| vLLM bf16, batch 4 | 5.55 | 11.52 | 0.02 | 22.4 | 1,710.9 | 28.1 |
| vLLM bf16, batch 8 | 4.31 | 14.42 | 0.02 | 34.3 | 1,750.0 | 35.6 |
| vLLM bf16, batch 16 | 3.25 | 19.42 | 0.04 | 59.7 | 1,783.1 | 44.2 |
| vLLM bf16, batch 32 | 1.83 | 25.77 | 0.08 | 108.9 | 1,886.9 | 52.5 |
| vLLM bf16, batch 64 | 0.99 | 50.34 | 0.10 | 160.0 | 2,122.6 | 69.5 |
| vLLM bf16, batch 128 | 0.57 | 74.38 | 0.17 | 292.6 | 2,429.3 | 75.1 |
| vLLM bf16, batch 256 | 0.46 | 130.60 | 0.34 | 566.8 | 3,485.1 | 90.5 |
| vLLM bf16, batch 512 | 0.43 | 253.55 | 9.94 | 1,045.3 | 6,559.5 | 134.2 |
| vLLM bf16, batch 1,024 | 0.31 | 461.09 | 381.20 | 1,508.3 | 12,611.0 | 218.9 |
| vLLM int8, batch 1 | 6.01 | 3.12 | 0.01 | 12.2 | 1,209.3 | 0.8 |
| vLLM int8, batch 2 | 6.02 | 7.47 | 0.01 | 14.9 | 1,205.9 | 13.7 |
| vLLM int8, batch 4 | 5.42 | 10.57 | 0.02 | 17.3 | 1,214.6 | 20.0 |
| vLLM int8, batch 8 | 4.55 | 14.10 | 0.02 | 24.9 | 1,221.0 | 26.2 |
| vLLM int8, batch 16 | 2.88 | 17.19 | 0.04 | 41.1 | 1,241.7 | 32.5 |
| vLLM int8, batch 32 | 1.52 | 26.00 | 0.06 | 64.9 | 1,308.1 | 38.9 |
| vLLM int8, batch 64 | 0.77 | 40.91 | 0.09 | 101.9 | 1,482.9 | 45.6 |
| vLLM int8, batch 128 | 0.61 | 67.17 | 0.14 | 170.4 | 1,743.4 | 60.2 |
| vLLM int8, batch 256 | 0.52 | 130.05 | 0.22 | 297.9 | 2,651.3 | 69.4 |
| vLLM int8, batch 512 | 0.38 | 219.70 | 12.70 | 615.1 | 4,750.2 | 101.7 |
| vLLM int8, batch 1,024 | 0.31 | 392.79 | 185.81 | 978.3 | 8,836.3 | 159.1 |

### GPU (`nvidia-smi dmon`, 1 s samples inside the batch windows)

| configuration | SM utilization % | memory activity % | power W | samples |
|---|---|---|---|---|
| SGLang 0.5.6, HTTP, sequential | 73.8 | 68.6 | 245 | 1,441 |
| vLLM bf16, batch 1 | 98.5 | 92.2 | 314 | 461 |
| vLLM bf16, batch 2 | 98.2 | 94.8 | 314 | 229 |
| vLLM bf16, batch 4 | 97.5 | 93.4 | 323 | 116 |
| vLLM bf16, batch 8 | 97.0 | 91.5 | 328 | 62 |
| vLLM bf16, batch 16 | 92.9 | 85.0 | 309 | 35 |
| vLLM bf16, batch 32 | 96.8 | 86.3 | 343 | 22 |
| vLLM bf16, batch 64 | 97.6 | 85.9 | 378 | 14 |
| vLLM bf16, batch 128 | 95.8 | 68.3 | 366 | 18 |
| vLLM bf16, batch 256 | 97.1 | 66.8 | 376 | 28 |
| vLLM bf16, batch 512 | 97.2 | 45.6 | 386 | 63 |
| vLLM bf16, batch 1,024 | 95.1 | 37.9 | 389 | 127 |
| vLLM int8, batch 1 | 98.7 | 79.7 | 262 | 138 |
| vLLM int8, batch 2 | 97.8 | 79.1 | 263 | 76 |
| vLLM int8, batch 4 | 95.2 | 76.5 | 265 | 39 |
| vLLM int8, batch 8 | 99.0 | 80.0 | 271 | 22 |
| vLLM int8, batch 16 | 100.0 | 81.0 | 278 | 12 |
| vLLM int8, batch 32 | 100.0 | 79.5 | 295 | 11 |
| vLLM int8, batch 64 | 100.0 | 75.0 | 311 | 8 |
| vLLM int8, batch 128 | 100.0 | 74.2 | 371 | 9 |
| vLLM int8, batch 256 | 97.4 | 63.0 | 389 | 19 |
| vLLM int8, batch 512 | 99.7 | 55.4 | 394 | 41 |
| vLLM int8, batch 1,024 | 98.7 | 54.5 | 391 | 84 |

### Arithmetic use

| configuration | positions/s | TFLOP/s (x 14.14 GFLOP) | % of 312 TFLOPS (bf16 peak) | % of 624 TOPS (int8 peak) |
|---|---|---|---|---|
| SGLang 0.5.6, HTTP, sequential | 110 | 1.56 | 0.50 | 0.25 |
| vLLM bf16, batch 1 | 115 | 1.62 | 0.52 | 0.26 |
| vLLM bf16, batch 2 | 233 | 3.29 | 1.06 | 0.53 |
| vLLM bf16, batch 4 | 461 | 6.52 | 2.09 | 1.04 |
| vLLM bf16, batch 8 | 891 | 12.60 | 4.04 | 2.02 |
| vLLM bf16, batch 16 | 1,716 | 24.27 | 7.78 | 3.89 |
| vLLM bf16, batch 32 | 3,157 | 44.64 | 14.31 | 7.15 |
| vLLM bf16, batch 64 | 5,452 | 77.10 | 24.71 | 12.36 |
| vLLM bf16, batch 128 | 9,114 | 128.87 | 41.30 | 20.65 |
| vLLM bf16, batch 256 | 12,243 | 173.11 | 55.48 | 27.74 |
| vLLM bf16, batch 512 | 13,077 | 184.91 | 59.27 | 29.63 |
| vLLM bf16, batch 1,024 | 13,794 | 195.05 | 62.52 | 31.26 |
| vLLM int8, batch 1 | 167 | 2.36 | 0.76 | 0.38 |
| vLLM int8, batch 2 | 329 | 4.65 | 1.49 | 0.75 |
| vLLM int8, batch 4 | 647 | 9.15 | 2.93 | 1.47 |
| vLLM int8, batch 8 | 1,270 | 17.96 | 5.76 | 2.88 |
| vLLM int8, batch 16 | 2,454 | 34.71 | 11.12 | 5.56 |
| vLLM int8, batch 32 | 4,547 | 64.30 | 20.61 | 10.30 |
| vLLM int8, batch 64 | 7,828 | 110.69 | 35.48 | 17.74 |
| vLLM int8, batch 128 | 12,806 | 181.07 | 58.04 | 29.02 |
| vLLM int8, batch 256 | 16,608 | 234.84 | 75.27 | 37.63 |
| vLLM int8, batch 512 | 18,363 | 259.65 | 83.22 | 41.61 |
| vLLM int8, batch 1,024 | 19,834 | 280.46 | 89.89 | 44.95 |

### Checks

| configuration | requests timed | requests in flight (min over batches) | preemptions | steps to admit a batch | pass-to-pass spread % | invalid batches |
|---|---|---|---|---|---|---|
| SGLang 0.5.6, HTTP, sequential | 600 | 1 |  |  | 0.2 | 0 of 600 |
| vLLM bf16, batch 1 | 600 | 1 | 0 | 1.0 | 0.2 | 0 of 600 |
| vLLM bf16, batch 2 | 600 | 2 | 0 | 1.7 | 0.1 | 0 of 300 |
| vLLM bf16, batch 4 | 600 | 4 | 0 | 1.9 | 0.1 | 0 of 150 |
| vLLM bf16, batch 8 | 600 | 8 | 0 | 2.0 | 0.1 | 0 of 75 |
| vLLM bf16, batch 16 | 624 | 16 | 0 | 2.0 | 0.2 | 0 of 39 |
| vLLM bf16, batch 32 | 672 | 32 | 0 | 2.4 | 0.3 | 0 of 21 |
| vLLM bf16, batch 64 | 768 | 64 | 0 | 3.5 | 1.1 | 0 of 12 |
| vLLM bf16, batch 128 | 1,152 | 128 | 0 | 4.1 | 0.4 | 0 of 9 |
| vLLM bf16, batch 256 | 2,304 | 256 | 0 | 4.4 | 0.4 | 0 of 9 |
| vLLM bf16, batch 512 | 4,608 | 512 | 0 | 5.8 | 0.4 | 0 of 9 |
| vLLM bf16, batch 1,024 | 9,216 | 1,024 | 0 | 7.3 | 0.2 | 0 of 9 |
| vLLM int8, batch 1 | 600 | 1 | 0 | 1.0 | 0.1 | 0 of 600 |
| vLLM int8, batch 2 | 600 | 2 | 0 | 1.8 | 0.2 | 0 of 300 |
| vLLM int8, batch 4 | 600 | 4 | 0 | 1.9 | 0.4 | 0 of 150 |
| vLLM int8, batch 8 | 600 | 8 | 0 | 2.0 | 0.4 | 0 of 75 |
| vLLM int8, batch 16 | 624 | 16 | 0 | 2.1 | 0.3 | 0 of 39 |
| vLLM int8, batch 32 | 672 | 32 | 0 | 2.9 | 0.4 | 0 of 21 |
| vLLM int8, batch 64 | 768 | 64 | 0 | 3.3 | 0.7 | 0 of 12 |
| vLLM int8, batch 128 | 1,152 | 128 | 0 | 4.6 | 0.5 | 0 of 9 |
| vLLM int8, batch 256 | 2,304 | 256 | 0 | 5.4 | 0.4 | 0 of 9 |
| vLLM int8, batch 512 | 4,608 | 512 | 0 | 6.3 | 0.2 | 0 of 9 |
| vLLM int8, batch 1,024 | 9,216 | 1,024 | 0 | 8.1 | 0.4 | 0 of 9 |

Notes:

- Each vLLM row pools all passes of one batch size; a batch is one `llm.generate` call of B requests after a prefix-cache reset and a one-token priming request with a held-out vector (reset and priming are not timed).
- explanations/s (engine call) divides by the time inside `llm.generate`; the second column adds prompt building. GPU-hours use the second column.
- s / explanation is each request's latency from the start of the call to its last token; in a batch all requests wait together, so it is close to s / batch.
- Time to first token is vLLM's `first_token_latency` (from request arrival in the engine front end); time per output token is decode time / (output tokens − 1).
- Where time goes: per-request means of queue = `scheduled_ts − queued_ts`, prefill = `first_token_ts − scheduled_ts`, decode = `last_token_ts − first_token_ts`, after = end of the call − `last_token_ts`. For vLLM the transport column is the in-process submit time (start of the call to `queued_ts`: input processing and hand-over to the engine process); there is no HTTP. These intervals overlap across the requests of a batch, so they add up to the batch time, not to 1/throughput.
- Arithmetic use: positions/s = (prompt tokens not served from cache + output tokens) / s of engine time; x 14.14 GFLOP per position (our estimate: 2 x the weights outside the embedding table) against the A100's Tensor Core peaks. Both shares are shown for every row; the bf16 peak applies to bf16 rows and the int8 peak to int8 rows.
- Steps to admit a batch = distinct `scheduled_ts` values among its requests.
- Baseline cells marked † are copied from the baseline's `summary.md` (its stage split needs the server-timestamp stage and its per-token time the nsys timeline); the other baseline cells are recomputed from `clean/pass*.jsonl` and `dmon_clean.txt`. Baseline transport = JSON serialization + HTTP and request validation + tokenizer-manager IPC; baseline time to first token is the client-side one (embed start to prefill done).
- The baseline's explanations/s (engine call) excludes its client-side embed build; the second column is its end-to-end rate (the 0.412 reported before).

![explanations/s](figures/fig_expl_per_s_vs_batch.png)

![time per output token](figures/fig_tpot_vs_batch.png)

Token counting: vLLM's output token count includes the end-of-turn token (`<|im_end|>`, id 151645, is the last token id of 100.0% of outputs), the way SGLang's `completion_tokens` does, so tokens per explanation are comparable. vLLM leaves the end-of-turn token out of the returned text.

## Engine settings and start-up

| precision | engine dtype in log | token budget | CUDA-graph setting | decode graphs | weights GiB | peak activation GiB | graphs GiB | KV cache tokens | cache block (tokens) | engine start s |
|---|---|---|---|---|---|---|---|---|---|---|
| bf16 | bfloat16 | 16,384 | max_cudagraph_capture_size | 83 sizes, max 1024 | 14.29 | 2.000 | 0.930 | 349,184 | 64 | 47.80 |
| int8 | bfloat16 | 16,384 | max_cudagraph_capture_size | 83 sizes, max 1024 | 8.180 | 2.290 | 0.990 | 450,560 | 64 | 86.90 |

## Checks (plan section 11.B)

| check | result | detail |
|---|---|---|
| 1 embedding inputs (bf16) | pass | 3/3 tagged, prompt 125, cached [64] (plan expected 96) |
| 2 prefix reuse is correct | FAIL | greedy text after reset == after priming: False; reset == reset again: True; cached {'after_reset': 0, 'after_prime': 64, 'after_reset_again': 0} |
| 2b prefix reuse, numerically | pass | 4 vectors, greedy with top-5 logprobs. First-token logprobs with the cached prefix differ from the uncached run by at most 0.2500 nats; an uncached run in a different batch shape differs by at most 0.2500. First differing output token (cached, uncached other batch) per vector: [(5, 5), (74, 64), (104, 9), (45, 62)]; top-2 logprob gap where the cached run diverges: 0.000, 0.125, 0.125, 0.250 nats |
| 3 engine settings | pass | KV cache 349,184 tokens (plan minimum 245,856; worst case with real block size 327,744); graphs up to 1024; batch 1,024: 1024 in flight, 0 preemptions |
| 4 int8 checkpoint | pass | build as expected: True; 3/3 tagged; INT8 GEMM: PASS (int8 GEMM 72.7% of kernel time, bf16 GEMM 8.7%) |
| 5 AR scores | pass | cosines 0.875, 0.922, 0.890 |

int8 checkpoint: 196 int8 weight tensors (mlp.down_proj x28, mlp.gate_proj x28, mlp.up_proj x28, self_attn.k_proj x28, self_attn.o_proj x28, self_attn.q_proj x28, self_attn.v_proj x28) in 28 blocks; int8 tensors elsewhere: 0; left in bf16: lm_head.weight, model.embed_tokens.weight and the norms; folder 8.13 GiB; llm-compressor 0.15.0, compressed-tensors 0.20.1; built in 142.3 s without calibration data (scheme W8A8: static per-channel int8 weights, per-token dynamic int8 activations).

## Token-budget sensitivity (bf16, one pass)

| batch | explanations/s, budget 2,048 | explanations/s, budget 16,384 | 2,048 against 16,384 | steps to admit, 2,048 | steps to admit, 16,384 |
|---|---|---|---|---|---|
| 256 | 60.37 | 59.91 | +0.8% | 10.0 | 4.4 |
| 512 | 63.15 | 63.98 | -1.3% | 19.0 | 5.8 |
| 1,024 | 62.65 | 67.45 | -7.1% | 43.0 | 7.3 |

`max_num_batched_tokens` 2,048 is vLLM's default; 16,384 is what every other run uses. One pass of three batches per size at 2,048 against three passes at 16,384.

Token-budget run: `gpu_memory_utilization` was set to 0.95 for this run only. With the default memory sizing and budget 2,048, vLLM sized the KV cache at 395,264 tokens (its start-up profile sees a smaller activation peak with the smaller budget) and batch 1,024 ran out of GPU memory in the LM head; batches 256 and 512 completed. That attempt is kept in `budget_bf16_default_mem_oom/`.

## Reconstruction quality (AR)

| explanations | n | mean cosine | mean direction MSE | FVE | with tags % |
|---|---|---|---|---|---|
| bf16_seed1 | 200 | 0.894 | 0.211 | 0.657 | 100.0 |
| bf16_seed2 | 200 | 0.896 | 0.209 | 0.661 | 100.0 |
| int8_seed1 | 200 | 0.894 | 0.212 | 0.656 | 100.0 |
| int8_seed2 | 200 | 0.893 | 0.214 | 0.653 | 100.0 |
| sglang | 200 | 0.894 | 0.211 | 0.657 | 100.0 |

Cosine and MSE come from the released `NLACritic.score`; FVE uses the released formula (both vectors normalized to `mse_scale`, mean of the normalized golds left un-normalized) over the 200-vector subset. The released FVE of 0.752 was measured on the authors' data and is context, not a target.

| difference | mean cosine | mean direction MSE | FVE |
|---|---|---|---|
| int8 − bf16 (both seeds averaged) | -0.0014 [-0.0026, -0.0004] | +0.0029 [+0.0007, +0.0051] | -0.0046 [-0.0085, -0.0012] |
| sampling noise: bf16 seed 2 − seed 1 | +0.0013 [-0.0001, +0.0029] | -0.0026 [-0.0057, +0.0003] | +0.0043 [-0.0004, +0.0093] |
| sampling noise: int8 seed 2 − seed 1 | -0.0011 [-0.0027, +0.0005] | +0.0023 [-0.0009, +0.0055] | -0.0037 [-0.0089, +0.0015] |
| vLLM bf16 (both seeds) − SGLang | +0.0006 [-0.0008, +0.0020] | -0.0011 [-0.0041, +0.0016] | +0.0018 [-0.0026, +0.0067] |

Intervals: 95% paired bootstrap over the 200 vectors (2,000 resamples). A difference whose interval includes 0, or that is no larger than the seed-to-seed rows, is within sampling noise.

## Kernel traces (Nsight Systems)

### bf16: kernel names and classes (CUDA-graph nodes traced)

| batch | window s | kernels | GPU busy % | gemm bf16 % | attention % | norms/elementwise % | sampling % | gemm other % | other % |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 13.2 | 392,219 | 95.6 | 89.4 | 6.2 | 3.3 | 0.2 | 0.7 | 0.1 |
| 64 | 12.7 | 331,584 | 94.0 | 86.9 | 5.9 | 5.6 | 0.5 | 0.9 | 0.1 |
| 1,024 | 15.8 | 64,846 | 95.9 | 83.6 | 8.9 | 6.4 | 1.0 | 0.0 | 0.1 |

Top kernels, batch 1:

| kernel | class | total ms | share % | count | avg µs |
|---|---|---|---|---|---|
| `ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn` | gemm bf16 | 5,732.9 | 45.7 | 28,227 | 203.1 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | gemm bf16 | 3,709.9 | 29.5 | 56,651 | 65.5 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_relu_f2f_stages_64x6_` | gemm bf16 | 860.8 | 6.9 | 28,424 | 30.3 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | gemm bf16 | 766.7 | 6.1 | 1,022 | 750.2 |
| `flash_fwd_splitkv_combine_kernel` | attention | 453.8 | 3.6 | 28,228 | 16.1 |
| `flash_fwd_splitkv_kernel` | attention | 237.5 | 1.9 | 28,620 | 8.3 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn` | gemm bf16 | 119.6 | 1.0 | 588 | 203.4 |
| `splitKreduce_kernel` | gemm other | 91.1 | 0.7 | 28,619 | 3.2 |

Top kernels, batch 64:

| kernel | class | total ms | share % | count | avg µs |
|---|---|---|---|---|---|
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn` | gemm bf16 | 8,137.8 | 68.0 | 41,020 | 198.4 |
| `ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stages_64x3_tn` | gemm bf16 | 700.1 | 5.8 | 1,349 | 518.9 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_relu_f2f_stages_64x6_` | gemm bf16 | 694.8 | 5.8 | 20,449 | 34.0 |
| `flash_fwd_splitkv_kernel` | attention | 629.4 | 5.3 | 21,233 | 29.6 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x6_tn` | gemm bf16 | 558.7 | 4.7 | 20,653 | 27.1 |
| `elementwise_kernel` | norms/elementwise | 195.4 | 1.6 | 60,732 | 3.2 |
| `triton_poi_fused_mul_silu_slice_1` | norms/elementwise | 163.7 | 1.4 | 21,233 | 7.7 |
| `splitKreduce_kernel` | gemm other | 108.3 | 0.9 | 21,121 | 5.1 |

Top kernels, batch 1,024:

| kernel | class | total ms | share % | count | avg µs |
|---|---|---|---|---|---|
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_f2f_stages_64x3_tn` | gemm bf16 | 6,353.2 | 42.2 | 8,602 | 738.6 |
| `ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn` | gemm bf16 | 5,115.5 | 34.0 | 4,317 | 1,185.0 |
| `flash_fwd_splitkv_kernel` | attention | 1,281.9 | 8.5 | 4,438 | 288.9 |
| `ampere_bf16_s16816gemm_bf16_256x128_ldg8_relu_f2f_stages_64x3_tn` | gemm bf16 | 824.4 | 5.5 | 4,060 | 203.1 |
| `triton_poi_fused_mul_silu_slice_1` | norms/elementwise | 472.6 | 3.1 | 4,439 | 106.5 |
| `ampere_bf16_s16816gemm_bf16_128x256_ldg8_relu_f2f_stages_64x3_tn` | gemm bf16 | 233.5 | 1.6 | 140 | 1,668.0 |
| `elementwise_kernel` | norms/elementwise | 171.6 | 1.1 | 12,432 | 13.8 |
| `_gumbel_sample_kernel` | sampling | 150.3 | 1.0 | 159 | 945.3 |

### bf16: GPU busy and hardware counters (graphs traced as one item)

Kernels inside a replayed graph are not listed one by one in this mode, so no kernel-class split is given here (see the node trace); GPU busy counts graph replays plus the kernels outside them.

| batch | window s | GPU busy % | graph replays | replay ms p50 | DRAM read bandwidth % | DRAM write bandwidth % | GR active % | SM issue % | SMs active % | Tensor active % |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 12.3 | 97.6 | 1,310 | 11.49 | 72.0 | 1.0 | 97.7 | 9.3 | 77.8 | 23.4 |
| 64 | 12.6 | 94.4 | 1,053 | 13.31 | 59.2 | 2.0 | 94.5 | 11.4 | 72.1 | 38.9 |
| 1,024 | 16.3 | 93.4 | 207 | 72.45 | 23.5 | 4.9 | 92.5 | 20.2 | 84.8 | 67.0 |

### int8: kernel names and classes (CUDA-graph nodes traced)

| batch | window s | kernels | GPU busy % | gemm int8 % | attention % | activation quantization % | gemm bf16 % | norms/elementwise % | sampling % | other % |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 13.0 | 681,116 | 95.7 | 72.8 | 8.8 | 7.1 | 8.8 | 2.0 | 0.3 | 0.2 |
| 64 | 12.5 | 554,462 | 93.3 | 70.3 | 8.9 | 8.1 | 7.6 | 4.2 | 0.8 | 0.1 |
| 1,024 | 22.1 | 164,253 | 93.8 | 64.7 | 12.9 | 12.2 | 6.0 | 2.6 | 1.5 | 0.1 |

Top kernels, batch 1:

| kernel | class | total ms | share % | count | avg µs |
|---|---|---|---|---|---|
| `Kernel2` | gemm int8 | 9,028.1 | 72.8 | 163,098 | 55.4 |
| `ampere_bf16_s16816gemm_bf16_64x64_sliced1x2_ldg8_f2f_stages_64x5_tn` | gemm bf16 | 1,093.7 | 8.8 | 1,456 | 751.1 |
| `flash_fwd_splitkv_combine_kernel` | attention | 641.0 | 5.2 | 40,215 | 15.9 |
| `dynamic_scaled_int8_quant_kernel` | activation quantization | 508.3 | 4.1 | 163,099 | 3.1 |
| `flash_fwd_splitkv_kernel` | attention | 340.3 | 2.7 | 40,775 | 8.3 |
| `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_2` | activation quantization | 148.8 | 1.2 | 39,318 | 3.8 |
| `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_0` | activation quantization | 114.5 | 0.9 | 40,775 | 2.8 |
| `reshape_and_cache_flash_kernel` | attention | 113.8 | 0.9 | 40,775 | 2.8 |

Top kernels, batch 64:

| kernel | class | total ms | share % | count | avg µs |
|---|---|---|---|---|---|
| `Kernel2` | gemm int8 | 8,178.9 | 70.3 | 118,993 | 68.7 |
| `flash_fwd_splitkv_kernel` | attention | 927.4 | 8.0 | 29,749 | 31.2 |
| `ampere_bf16_s16816gemm_bf16_256x64_ldg8_f2f_stages_64x3_tn` | gemm bf16 | 851.9 | 7.3 | 1,026 | 830.3 |
| `dynamic_scaled_int8_quant_kernel` | activation quantization | 462.8 | 4.0 | 118,994 | 3.9 |
| `elementwise_kernel` | norms/elementwise | 278.3 | 2.4 | 85,624 | 3.3 |
| `triton_poi_fused_dynamic_scaled_int8_quant_mul_silu_slice_1` | activation quantization | 242.9 | 2.1 | 29,748 | 8.2 |
| `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_2` | activation quantization | 128.9 | 1.1 | 28,686 | 4.5 |
| `reshape_and_cache_flash_kernel` | attention | 101.4 | 0.9 | 29,749 | 3.4 |

Top kernels, batch 1,024:

| kernel | class | total ms | share % | count | avg µs |
|---|---|---|---|---|---|
| `Kernel2` | gemm int8 | 13,364.0 | 64.7 | 35,423 | 377.3 |
| `flash_fwd_splitkv_kernel` | attention | 2,537.9 | 12.3 | 8,856 | 286.6 |
| `ampere_bf16_s16816gemm_bf16_128x256_ldg8_f2f_stages_64x3_tn` | gemm bf16 | 1,207.3 | 5.8 | 290 | 4,162.9 |
| `dynamic_scaled_int8_quant_kernel` | activation quantization | 1,093.3 | 5.3 | 35,423 | 30.9 |
| `triton_poi_fused_dynamic_scaled_int8_quant_mul_silu_slice_1` | activation quantization | 962.0 | 4.7 | 8,856 | 108.6 |
| `elementwise_kernel` | norms/elementwise | 333.4 | 1.6 | 24,752 | 13.5 |
| `_gumbel_sample_kernel` | sampling | 293.5 | 1.4 | 317 | 925.8 |
| `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_2` | activation quantization | 278.2 | 1.3 | 8,539 | 32.6 |

### int8: GPU busy and hardware counters (graphs traced as one item)

Kernels inside a replayed graph are not listed one by one in this mode, so no kernel-class split is given here (see the node trace); GPU busy counts graph replays plus the kernels outside them.

| batch | window s | GPU busy % | graph replays | replay ms p50 | DRAM read bandwidth % | DRAM write bandwidth % | GR active % | SM issue % | SMs active % | Tensor active % |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 12.7 | 96.7 | 2,008 | 7.59 | 56.6 | 5.0 | 96.9 | 5.7 | 63.1 | 6.7 |
| 64 | 12.6 | 91.2 | 1,466 | 8.98 | 46.1 | 6.7 | 91.3 | 10.3 | 59.2 | 19.1 |
| 1,024 | 22.5 | 92.8 | 413 | 48.82 | 25.7 | 14.3 | 91.9 | 25.5 | 83.8 | 52.2 |

GEMM kernels are split by operand type from the kernel name; `gemm other` are GEMM kernels whose name states neither. The LM head and anything left in bf16 run bf16 GEMMs in both precisions. The py-spy and torch-profiler stages were not repeated.

## Session stages

| # | stage | status | seconds |
|---|---|---|---|
| 0 | env | ok | 34 |
| 1 | prep | ok | 0 |
| 2 | checks_bf16 | ok | 209 |
| 3 | checks_int8 | ok | 330 |
| 4 | checks_ar | ok | 100 |
| 5 | sweep_bf16 | ok | 2587 |
| 6 | budget_bf16 | ok | 172 |
| 7 | sweep_int8 | ok | 1895 |
| 8 | quality | ok | 358 |
| 9 | traces | ok | 1064 |
| 10 | package | ok | 445 |

## Deviations from the plan

- Baseline cells marked † in the comparison table are copied from the baseline's `summary.md`, not recomputed (stage split, time to first token, time per output token).
- Cached prompt tokens are [64], not the 96 the plan expected: this vLLM uses 64-token cache blocks (KV cache tokens / blocks in the start-up log), not 16, and the injected vector sits at prompt position 111, so only the first block is shared. A new request therefore prefills 61 tokens, not 29, and the admission-step estimates of the plan's token-budget table do not apply (measured steps are in the Checks table).
- Check 2 failed as written for bf16: greedy text after priming is not identical to greedy text after a bare cache reset (two bare-reset runs are identical; int8 passes as written). Check 2b was added to tell rounding from a wrong cache: an uncached run of the same vector inside a different batch shape diverges in the same way, first-token logprobs agree within 0.2500 nats, and each divergence happens where the top two tokens are nearly tied. On that evidence the bf16 stages were run; the vLLM bf16 against SGLang row of the quality table is the end-to-end check.
- Token-budget run: `gpu_memory_utilization` was set to 0.95 for this run only. With the default memory sizing and budget 2,048, vLLM sized the KV cache at 395,264 tokens (its start-up profile sees a smaller activation peak with the smaller budget) and batch 1,024 ran out of GPU memory in the LM head; batches 256 and 512 completed. That attempt is kept in `budget_bf16_default_mem_oom/`.
- `VLLM_STRICT_QUANT_SCHEME=1` was set for every int8 run as planned, but the flag does not occur anywhere in the installed vLLM 0.34.0 package, so it enforces nothing. That int8 ran for weights and activations is instead shown by the checkpoint's scheme (dynamic per-token int8 input activations, which vLLM maps to its W8A8 int8 scheme), the kernel selected in the engine log (`CutlassInt8ScaledMMLinearKernel`) and the kernel traces.
- The fixed prompt embedding is built once in `.venv` (`build_prompt_base.py`, released `NLAClient._build_embeds`) and loaded by the vLLM process, because the released client does not start under the vLLM environment's transformers 5.x (`apply_chat_template(tokenize=True)` returns a BatchEncoding there and the client's sidecar check fails). The vLLM process asserts that its per-vector prompts equal `_build_embeds` exactly on five vectors.
- `gpu_memory_utilization` was left at its default for the sweeps, quality runs and traces (not raised to 0.95): the start-up log reports the KV cache above the plan's minimum, and this vLLM's default already targets all free memory.
- Quality runs give each request its own seed (base seed x 1,000,000 + vector position) instead of one seed for all 200 requests, so vectors do not share a random stream; the same vector has the same seed in both precisions.
- The in-process submit time (start of the call to `queued_ts`) is reported in the transport column for vLLM rows; the plan listed transport as none in-process.
- Kernel traces use one capture per precision and mode covering batches 1, 64 and 1,024 in consecutive phases (split by wall-clock time), not one capture per batch size.
