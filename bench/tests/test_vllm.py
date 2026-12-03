"""vLLM session: pure helpers (vllm_lib), the summary script (analyze_vllm) and the
small pieces of the workload / int8 scripts. No GPU, no vLLM import."""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_vllm as V  # noqa: E402
import vllm_lib as L  # noqa: E402


# ── Workload order and batch plan ───────────────────────────────────────────

def _subset_order(n=1100, k=200, seed=0):
    rng = np.random.default_rng(seed)
    order = np.full(n, -1, dtype=np.int32)
    order[rng.choice(1000, k, replace=False)] = rng.permutation(k)
    return order


def test_fixed_order_replays_subset_first():
    so = _subset_order()
    timed, held = L.fixed_order(so)
    assert len(timed) == 1024 and len(held) == 76
    assert list(so[timed[:200]]) == list(range(200))       # baseline request p = position p
    assert (so[timed[200:]] == -1).all() and (np.diff(timed[200:]) > 0).all()
    assert not set(timed) & set(held) and len(set(timed) | set(held)) == 1100


def test_fixed_order_needs_held_out_rows():
    with pytest.raises(AssertionError):
        L.fixed_order(_subset_order(n=1024))


def test_batch_plan():
    assert [L.n_batches(b) for b in L.BATCH_SIZES] == [200, 100, 50, 25, 13, 7, 4, 3, 3, 3, 3]
    assert L.batch_positions(1, 199) == [199]
    assert L.batch_positions(64, 3)[:2] == [192, 193]
    p = L.batch_positions(512, 2)                          # wraps at 1,024
    assert p[0] == 0 and len(set(p)) == 512
    assert L.batch_positions(1024, 2) == list(range(1024))


def test_expected_cached():
    assert L.expected_cached(125, 111, 16) == 96           # the plan's assumption
    assert L.expected_cached(125, 111, 64) == 64           # vLLM 0.34.0 block size
    assert L.expected_cached(125, 5, 16) == 0
    assert L.expected_cached(128, 127, 16) == 112          # never the whole prompt


def test_build_prompts_overwrites_one_row():
    torch = pytest.importorskip("torch")
    base = torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4)
    vecs = np.array([[3, 0, 0, 0], [0, 0, 4, 0]], dtype=np.float32)
    norm = lambda v, s: v / v.norm(dim=-1, keepdim=True) * s  # noqa: E731
    out = L.build_prompts(base, 2, vecs, 10.0, norm, dtype=torch.bfloat16)
    assert len(out) == 2 and out[0].dtype == torch.bfloat16
    assert out[0][2].tolist() == [10, 0, 0, 0] and out[1][2].tolist() == [0, 0, 10, 0]
    assert torch.equal(out[0][[0, 1, 3, 4]].float(), base[[0, 1, 3, 4]])
    out[0][0, 0] = 99                                      # each prompt owns its memory
    assert out[1][0, 0] == 0 and base[0, 0] == 0


# ── Batch validity and per-request times ────────────────────────────────────

def test_max_in_flight():
    assert L.max_in_flight([(0, 10), (1, 9), (2, 8)]) == 3
    assert L.max_in_flight([(0, 1), (1, 2), (2, 3)]) == 2  # touching ends count as overlapping
    assert L.max_in_flight([(0, 1), (1.5, 2)]) == 1
    assert L.max_in_flight([]) == 0


def _req(sched, last, cached=64, pre=0, **kw):
    return {"scheduled_ts": sched, "last_token_ts": last, "cached_tokens": cached,
            "num_preemptions": pre, **kw}


def test_validate_batch():
    ok = L.validate_batch([_req(0.0, 5), _req(0.1, 6), _req(0.1, 4)], 3)
    assert ok["valid"] and ok["max_in_flight"] == 3 and ok["cached_tokens"] == [64]
    late = L.validate_batch([_req(0, 1), _req(2, 3)], 2)   # second admitted after the first ended
    assert not late["valid"] and "1 of 2 in flight" in late["invalid_reason"]
    assert not L.validate_batch([_req(0, 5), _req(0, 5, pre=1)], 2)["valid"]
    mixed = L.validate_batch([_req(0, 5, cached=0), _req(0, 5)], 2)
    assert not mixed["valid"] and "cached tokens differ" in mixed["invalid_reason"]
    assert not L.validate_batch([_req(0, 5)], 2)["valid"]


def test_request_times():
    r = {"queued_ts": 100.010, "scheduled_ts": 100.012, "first_token_ts": 100.050,
         "last_token_ts": 101.050, "output_tokens": 101}
    t = L.request_times(r, mono_start=100.0, mono_end=101.2)
    assert t["submit_ms"] == pytest.approx(10) and t["queue_ms"] == pytest.approx(2)
    assert t["prefill_ms"] == pytest.approx(38) and t["decode_ms"] == pytest.approx(1000)
    assert t["after_ms"] == pytest.approx(150) and t["tpot_ms"] == pytest.approx(10)
    assert t["latency_s"] == pytest.approx(1.05)
    assert sum(t[k] for k in ("submit_ms", "queue_ms", "prefill_ms", "decode_ms", "after_ms")) \
        == pytest.approx(1200)                              # the stages close on the batch time


def test_compare_greedy():
    lp = lambda *pairs: [dict(p) for p in pairs]  # noqa: E731
    a = {"token_ids": [1, 2, 3], "cached": 0,
         "logprobs": lp([(1, -0.1), (9, -2.5)], [(2, -0.70), (7, -0.75)], [(3, -0.2), (4, -3.0)])}
    same = {"token_ids": [1, 2, 3], "cached": 64,
            "logprobs": lp([(1, -0.11), (9, -2.48)], [(2, -0.71), (7, -0.74)], [(3, -0.2), (4, -3.0)])}
    flip = {"token_ids": [1, 7, 5], "cached": 0,       # diverges at step 1, where a's top two are 0.05 apart
            "logprobs": lp([(1, -0.12), (9, -2.5)], [(7, -0.71), (2, -0.73)], [(5, -0.1), (6, -4.0)])}
    r = L.compare_greedy(a, same, flip)
    assert r["cached_tokens"] == [0, 64, 0]
    assert r["first_divergence_cached"] is None and r["divergence_is_near_tie_cached"]
    assert r["first_token_dlogprob_cached"] == pytest.approx(0.02)
    assert r["max_dlogprob_cached"] == pytest.approx(0.02)
    assert r["first_divergence_uncached_batch"] == 1
    assert r["top2_gap_at_divergence_uncached_batch"] == pytest.approx(0.05)
    assert r["divergence_is_near_tie_uncached_batch"]
    assert r["max_dlogprob_uncached_batch"] == pytest.approx(0.04)   # steps 0 and 1 only
    wrong = {"token_ids": [9, 9, 9], "cached": 64,     # different first token against a 2.4-nat gap
             "logprobs": lp([(9, -0.1), (1, -2.5)], [(9, -0.1)], [(9, -0.1)])}
    r = L.compare_greedy(a, wrong, flip)
    assert r["first_divergence_cached"] == 0 and not r["divergence_is_near_tie_cached"]
    assert r["first_token_dlogprob_cached"] == pytest.approx(2.4)


def test_extract():
    assert L.extract("<explanation>\n a b \n</explanation>") == ("a b", True)
    assert L.extract("no tags here") == (None, False)


# ── dmon and engine log ─────────────────────────────────────────────────────

DMON = """#Date        Time         gpu    pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk     fb   bar1   ccpm
#YYYYMMDD    HH:MM:SS     Idx      W      C      C      %      %      %      %      %      %    MHz    MHz     MB     MB     MB
 20261203    08:00:00       0     75     35     33      0      0      0      0      0      0   1215   1095  35920  35921      0
 20261203    08:00:01       0    200     35     33     50     40      0      0      0      0   1215   1095  35920  35921      0
 20261203    08:00:02       0    300     35     33    100     80      0      0      0      0   1215   1095  35920  35921      0
 20261203    08:00:03       0    300     35     33    100     80      0      0      0      0   1215   1095  35920  35921      0
 20261203    08:00:04       0     80     35     33      0      0      0      0      0      0   1215   1095  35920  35921      0
"""


def test_dmon_windows(tmp_path):
    p = tmp_path / "dmon.txt"
    p.write_text(DMON)
    s = L.parse_dmon_ts(p)
    assert len(s) == 5 and s[2]["sm"] == 100 and s[1]["pwr"] == 200
    t0 = time.mktime(time.strptime("2026120308:00:00", "%Y%m%d%H:%M:%S"))
    assert s[0]["t"] == t0
    g = L.dmon_in_windows(s, [(t0 + 1.0, t0 + 3.5)])       # samples stamped :02 and :03
    assert g["n"] == 2 and g["sm"] == 100 and g["mem"] == 80 and g["pwr"] == 300
    assert L.dmon_in_windows(s, [(t0 + 0.2, t0 + 0.9)])["n"] == 0


ENGINE_LOG = """
(EngineCore pid=1) INFO [core.py:153] Initializing a V1 LLM engine (v0.34.0) with config: model='x', dtype=torch.bfloat16, compilation_config={'cudagraph_capture_sizes': [1, 2, 4, 8, 1024], 'decoder_replay_cudagraph_capture_sizes': [], 'decode_cudagraph_capture_request_sizes': [1, 2, 1024]}
(MainProcess pid=0) WARNING [vllm.py:2588] cudagraph_capture_sizes and max_cudagraph_capture_size are deprecated.
(EngineCore pid=1) INFO [__init__.py:872] Selected CutlassInt8ScaledMMLinearKernel for CompressedTensorsW8A8Int8
(EngineCore pid=1) INFO [model_runner.py:441] Model loading took 14.29 GiB memory and 126.5 seconds
(EngineCore pid=1) INFO [gpu_worker.py:795] Available KV cache memory: 22.38 GiB
(EngineCore pid=1) INFO [model_runner.py:1216] Graph capturing finished in 12 secs, took 0.93 GiB
(EngineCore pid=1) INFO [gpu_worker.py:1175] Actual usage is 15.12 GiB for consumed memory, 2.0 GiB for peak activation, and 0.93 GiB for CUDAGraph memory.
(EngineCore pid=1) INFO [kv_cache_utils.py:1168] GPU KV cache size: 349,184 tokens, Maximum concurrency
(EngineCore pid=1) INFO [extensible_kv_cache.py:536] Extended KV cache to 5456 blocks (18.65 GiB).
"""


def test_parse_engine_log():
    d = L.parse_engine_log(ENGINE_LOG)
    assert d["kv_cache_tokens"] == 349_184 and d["kv_blocks"] == 5456 and d["block_size"] == 64
    assert d["dtype"] == "bfloat16" and d["model_gib"] == 14.29 and d["graph_gib"] == 0.93
    assert d["peak_activation_gib"] == 2.0 and d["kv_cache_gib"] == 22.38
    assert d["cudagraph_capture_sizes"] == [1, 2, 4, 8, 1024]
    assert d["decode_cudagraph_request_sizes"] == [1, 2, 1024]
    assert d["int8_kernel"] == "CutlassInt8ScaledMMLinearKernel"
    assert d["cudagraph_setting_deprecated_warning"]
    assert L.parse_engine_log("nothing") == {"cudagraph_setting_deprecated_warning": False}


# ── Sweep statistics ────────────────────────────────────────────────────────

def _fake_sweep(B=4, passes=3, nb=2, step_ms=10.0, toks=101, cached=64, t0=1000.0, bad=()):
    """Requests/batches as vllm_bench writes them: every request decodes `toks`
    tokens at `step_ms` per step, after 20 ms submit+queue and 30 ms prefill."""
    reqs, batches, t = [], [], t0
    for p in range(1, passes + 1):
        for k in range(nb):
            dur = 0.05 + (toks - 1) * step_ms / 1e3 + 0.01
            rows = []
            for i in range(B):
                rows.append({"pass": p, "batch_idx": k, "batch_size": B, "row": k * B + i,
                             "queued_ts": t + 0.018, "scheduled_ts": t + 0.020,
                             "first_token_ts": t + 0.050, "last_token_ts": t + dur - 0.01,
                             "first_token_latency": 0.045, "num_preemptions": 0,
                             "output_tokens": toks, "last_token_id": 151645, "prompt_tokens": 125,
                             "cached_tokens": cached, "finish_reason": "stop", "has_tags": True})
            b = {"pass": p, "batch_idx": k, "batch_size": B, "wall_start": t, "wall_end": t + dur,
                 "mono_start": t, "mono_end": t + dur, "generate_s": dur, "build_ms": 2.0 * B,
                 **L.validate_batch(rows, B)}
            if (p, k) in bad:
                b.update(valid=False, invalid_reason="only 3 of 4 in flight together")
            reqs += rows
            batches.append(b)
            t += dur + 0.1
    return reqs, batches


def test_point_stats():
    reqs, batches = _fake_sweep()
    s = V.point_stats(reqs, batches, dmon=[])
    dur = 0.05 + 1.0 + 0.01
    assert s["valid"] and s["n_requests"] == 24 and s["n_invalid"] == 0
    assert s["expl_s"] == pytest.approx(4 / dur)
    assert s["expl_s_incl_build"] == pytest.approx(4 / (dur + 0.008))
    assert s["tok_s"] == pytest.approx(4 * 101 / dur)
    assert s["gpu_hours"] == pytest.approx(80_000 / (4 / (dur + 0.008)) / 3600)
    assert s["tpot_p50"] == pytest.approx(10.0) and s["decode_ms"] == pytest.approx(1000)
    assert s["queue_ms"] == pytest.approx(2) and s["submit_ms"] == pytest.approx(18)
    assert s["prefill_ms"] == pytest.approx(30) and s["after_ms"] == pytest.approx(10)
    assert s["build_ms"] == pytest.approx(2.0) and s["ttft_mean"] == pytest.approx(45)
    assert s["lat_mean"] == pytest.approx(dur - 0.01) and s["batch_s"] == pytest.approx(dur)
    assert s["cached_tokens"] == 64 and s["prompt_tokens"] == 125 and s["ends_eos"] == 1
    assert s["positions_s"] == pytest.approx(4 * (125 - 64 + 101) / dur)
    assert s["bf16_share"] == pytest.approx(s["positions_s"] * 14.14 / 312e3)
    assert s["int8_share"] == pytest.approx(s["bf16_share"] / 2)
    assert s["in_flight"] == 4 and s["preemptions"] == 0 and s["admit_steps"] == 1
    assert s["spread"] == pytest.approx(0) and s["n_passes"] == 3


def test_point_stats_drops_invalid_batches():
    reqs, batches = _fake_sweep(bad={(1, 0)})
    s = V.point_stats(reqs, batches, dmon=[])
    assert s["valid"] and s["n_invalid"] == 1 and s["n_requests"] == 20
    assert s["invalid_reasons"] == ["only 3 of 4 in flight together"]
    reqs, batches = _fake_sweep(passes=1, nb=1, bad={(1, 0)})
    assert not V.point_stats(reqs, batches, dmon=[])["valid"]


def test_point_stats_gpu_columns(tmp_path):
    p = tmp_path / "dmon.txt"
    p.write_text(DMON)
    t0 = time.mktime(time.strptime("2026120308:00:00", "%Y%m%d%H:%M:%S"))
    reqs, batches = _fake_sweep(B=2, passes=1, nb=1, toks=201, t0=t0 + 1.0)   # 2.06 s batch
    s = V.point_stats(reqs, batches, L.parse_dmon_ts(p))
    assert s["dmon_n"] == 2 and s["sm"] == 100 and s["pwr"] == 300


# ── Baseline row ────────────────────────────────────────────────────────────

BASE_MD = """# NLA inference profile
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

| TTFT, client (embed start → prefill done), mean / p95 (ms) | 618.1 / 629.1 |
| TPOT = decode step period, nsys, p50 / p95 (ms) | 12.50 / 12.55 |
"""


def _baseline(tmp_path, n=4):
    base = tmp_path / "base"
    (base / "clean").mkdir(parents=True)
    (base / "summary.md").write_text(BASE_MD)
    t = 5000.0
    with open(base / "clean" / "pass1.jsonl", "w") as f:
        for i in range(n):
            f.write(json.dumps({"embed_ms": 30.0, "serialize_ms": 20.0, "http_ms": 1950.0,
                                "parse_ms": 0.0, "extract_ms": 0.0, "total_ms": 2000.0,
                                "wall_send": t + 0.05, "wall_recv": t + 2.0, "has_tags": True,
                                "meta_info": {"completion_tokens": 140, "prompt_tokens": 125,
                                              "cached_tokens": 0}}) + "\n")
            t += 2.0
    return base


def test_baseline_stats(tmp_path):
    b = V.baseline_stats(_baseline(tmp_path))
    assert b["lat_mean"] == pytest.approx(2.0) and b["tok_mean"] == 140 and b["tags"] == 1
    span = 4 * 2.0 - 0.05
    assert b["expl_s_incl_build"] == pytest.approx(4 / span)
    assert b["expl_s"] == pytest.approx(4 / (4 * 1.97))
    assert b["positions_s"] == pytest.approx(4 * (140 + 125) / span)
    assert b["build_ms"] == 30.0 and b["cached_tokens"] == 0
    # copied cells
    assert b["transport_ms"] == pytest.approx(19.1 + 473.8 + 10.1)
    assert b["queue_ms"] == 69.6 and b["prefill_ms"] == 18.8 and b["decode_ms"] == 1780.7
    assert b["after_ms"] == pytest.approx(17.2 + 1.979 + 0.106)
    assert (b["ttft_mean"], b["ttft_p95"], b["tpot_p50"], b["tpot_p95"]) == (618.1, 629.1, 12.5, 12.55)
    assert {"transport_ms", "decode_ms", "ttft", "tpot"} <= set(b["copied"])
    assert V.baseline_stats(tmp_path / "missing") is None


def test_comparison_tables_same_columns(tmp_path):
    reqs, batches = _fake_sweep()
    base = V.baseline_stats(_baseline(tmp_path))
    bad = {"batch_size": 8, "valid": False, "n_invalid": 3, "n_batches": 3}
    md = V.comparison_tables(base, {"bf16": [V.point_stats(reqs, batches, [])], "int8": [bad]})
    for block in md.split("###")[1:]:
        lines = [l for l in block.splitlines() if l.startswith("|")]
        assert len(lines) == 2 + 3                         # header, rule, 3 configurations
        assert len({l.count("|") for l in lines}) == 1     # same columns in every row
    assert "1,780.7†" in md and "| invalid |" in md and "3 of 3" in md
    assert "SGLang 0.5.6" in md and "vLLM bf16, batch 4" in md and "vLLM int8, batch 8" in md


# ── Quality ─────────────────────────────────────────────────────────────────

def test_fve_matches_released_formula():
    rng = np.random.default_rng(0)
    gold = rng.normal(size=(50, 16)) + 3.0                 # non-zero mean, as real activations
    pred = gold + rng.normal(scale=0.5, size=gold.shape)
    s = 4.0
    gn = gold / np.linalg.norm(gold, axis=-1, keepdims=True) * s
    pn = pred / np.linalg.norm(pred, axis=-1, keepdims=True) * s
    want = 1 - ((pn - gn) ** 2).mean() / ((gn - gn.mean(0)) ** 2).mean()
    assert V.fve(pred, gold, s) == pytest.approx(want)
    assert V.fve(gold * 7.0, gold, s) == pytest.approx(1.0)        # scale-free
    assert V.fve(np.tile(gn.mean(0), (50, 1)), gold, s) < 0.05     # predicting the mean explains ~nothing
    cos, mse = V.cos_mse(pred, gold, s)
    assert mse == pytest.approx(2 * (1 - cos) * s * s / 16)        # = 2(1-cos) when s = sqrt(d)


def test_paired_bootstrap():
    rng = np.random.default_rng(1)
    gold = rng.normal(size=(200, 32)) + 1.0
    a1, a2 = (gold + rng.normal(scale=0.3, size=gold.shape) for _ in range(2))
    worse = gold + rng.normal(scale=0.9, size=gold.shape)
    s = float(np.sqrt(32))
    same = V.paired_bootstrap([a1], [a2], gold, s, n_boot=300)
    assert same["cos_ci"][0] < 0 < same["cos_ci"][1] and abs(same["fve"]) < 0.02
    d = V.paired_bootstrap([a1, a2], [worse], gold, s, n_boot=300)
    assert d["cos"] < 0 and d["cos_ci"][1] < 0             # clearly worse: interval excludes 0
    assert d["mse"] > 0 and d["fve"] < 0 and d["fve_ci"][1] < 0
    assert d["fve"] == pytest.approx(V.fve(worse, gold, s) - np.mean([V.fve(a1, gold, s), V.fve(a2, gold, s)]))


# ── Kernel classes and trace phases ─────────────────────────────────────────

def test_classify_kernel():
    assert V.classify_kernel("ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_32x6_tn") == "gemm bf16"
    assert V.classify_kernel(
        "void cutlass::Kernel2<cutlass_80_tensorop_i8816gemm_s8_256x128_64x3_tn_align8>(Params)") == "gemm int8"
    assert V.classify_kernel(
        "void cutlass::Kernel2<enable_sm80_to_sm89<cutlass::gemm::kernel::DefaultGemmWithVisitor<signed char, "
        "cutlass::layout::RowMajor, (int)16, signed char, cutlass::layout::ColumnMajor, float>>>") == "gemm int8"
    assert V.classify_kernel("void vllm::dynamic_scaled_int8_quant_kernel<c10::BFloat16, float>(const T1 *, "
                             "signed char *, T2 *, int)") == "activation quantization"
    assert V.classify_kernel("triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_2") \
        == "activation quantization"
    assert V.classify_kernel("void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<(int)128, "
                             "cutlass::bfloat16_t>>(flash::Flash_fwd_params)") == "attention"
    assert V.classify_kernel("flash_fwd_splitkv_kernel") == "attention"
    assert V.classify_kernel("triton_poi_fused_add_mul_rsqrt_0") == "norms/elementwise"
    assert V.classify_kernel("cunn_SoftMaxForward") == "sampling"
    assert V.classify_kernel("sm80_xmma_gemm_f32f32_f32f32") == "gemm other"
    assert V.classify_kernel("something_unknown") == "other"


def _trace_sqlite(path: Path, epoch_ns: int):
    con = sqlite3.connect(path)
    con.executescript("""
      create table StringIds (id integer, value text);
      create table CUPTI_ACTIVITY_KIND_KERNEL (start integer, end integer, shortName integer,
        demangledName integer, registersPerThread integer, gridX integer, gridY integer,
        gridZ integer, blockX integer, blockY integer, blockZ integer, graphId integer);
      create table TARGET_INFO_SESSION_START_TIME (utcEpochNs integer, utcTime text);
    """)
    con.execute("insert into TARGET_INFO_SESSION_START_TIME values (?, '')", (epoch_ns,))
    con.executemany("insert into StringIds values (?, ?)",
                    [(1, "ampere_bf16_s16816gemm_bf16_64x64_tn"),
                     (2, "cutlass_80_tensorop_i8816gemm_s8_256x128_tn"), (3, "flash_fwd_kernel")])
    s = 10 ** 9
    rows = []
    for i in range(30):      # phase 1 (0-4 s): int8 GEMM 75%, attention 25%; phase 2 (5-9 s): bf16 GEMM
        t = i * s // 10
        rows.append((t, t + 30_000, 2, 2, 100, 1, 1, 1, 1, 1, 1, 7))
        rows.append((t + 40_000, t + 50_000, 3, 3, 100, 1, 1, 1, 1, 1, 1, 7))
        rows.append((5 * s + t, 5 * s + t + 20_000, 1, 1, 100, 1, 1, 1, 1, 1, 1, None))
    con.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def test_trace_tables_split_by_phase(tmp_path):
    d = tmp_path / "trace_int8_node"
    d.mkdir()
    epoch = 1_796_000_000 * 10 ** 9
    _trace_sqlite(d / "t.sqlite", epoch)
    with open(d / "phases.jsonl", "w") as f:
        f.write(json.dumps({"batch_size": 1, "wall_start": epoch / 1e9, "wall_end": epoch / 1e9 + 4}) + "\n")
        f.write(json.dumps({"batch_size": 64, "wall_start": epoch / 1e9 + 5, "wall_end": epoch / 1e9 + 30}) + "\n")
        f.write(json.dumps({"batch_size": 1024, "wall_start": epoch / 1e9 + 60, "wall_end": epoch / 1e9 + 70}) + "\n")
    md, res = V.trace_tables(d)
    assert res[1]["classes"]["gemm int8"] == pytest.approx(0.75)
    assert res[1]["classes"]["attention"] == pytest.approx(0.25) and res[1]["n"] == 60
    assert res[64]["classes"] == {"gemm bf16": 1.0} and res[64]["clipped"]
    assert 1024 not in res and "batch 1,024: phase outside the capture window" in md
    assert "gemm int8 %" in md and "Top kernels, batch 64" in md
    assert V.kernel_check(d) == 0                           # int8 GEMM dominates overall
    assert V.kernel_check(tmp_path) == 1                    # no export


# ── Report end to end on a synthetic run folder ─────────────────────────────

def test_analyze_end_to_end(tmp_path):
    run = tmp_path / "20261203_0800_A100-SXM4-40GB_vllm0.34.0"
    run.mkdir()
    (run / "run_info.tsv").write_text("gpu_name\tNVIDIA A100-SXM4-40GB\nvllm\t0.34.0\nrun_id\tr\n")
    (run / "stages.tsv").write_text(
        "stage\tname\tstatus\tstart_unix\tend_unix\tseconds\n"
        "5\tsweep_bf16\tfailed\t1\t2\t9\n5\tsweep_bf16\tok\t3\t4\t60\n"
        "7\tsweep_int8\tskipped (checks_int8 failed)\t\t\t\n")
    for prec, step in (("bf16", 12.0), ("int8", 8.0)):
        d = run / f"sweep_{prec}"
        d.mkdir()
        allb = []
        for B in (1, 4):
            reqs, batches = _fake_sweep(B=B, step_ms=step)
            for p in (1, 2, 3):
                with open(d / f"pass{p}.jsonl", "a") as f:
                    for r in reqs:
                        if r["pass"] == p:
                            f.write(json.dumps(r) + "\n")
            allb += batches
        (d / "batches.jsonl").write_text("\n".join(json.dumps(b) for b in allb) + "\n")
        (d / "engine_settings.json").write_text(json.dumps(
            {"dtype": "bfloat16", "max_num_batched_tokens": 16384, "block_size": 64,
             "cudagraph_setting": "max_cudagraph_capture_size", "kv_cache_tokens": 349184,
             "decode_cudagraph_request_sizes": [1, 2, 1024], "engine_start_s": 100}))
    q = run / "quality"
    q.mkdir()
    rng = np.random.default_rng(0)
    gold = (rng.normal(size=(200, 8)) + 1).astype(np.float32)
    arrays = {"mse_scale": np.float64(np.sqrt(8)), "gold": gold}
    with open(q / "scores.jsonl", "w") as f:
        for name in ("bf16_seed1", "bf16_seed2", "int8_seed1", "int8_seed2", "sglang"):
            pred = gold + rng.normal(scale=0.4, size=gold.shape)
            arrays[f"pred__{name}"], arrays[f"rows__{name}"] = pred, np.arange(200)
            cos, mse = V.cos_mse(pred, gold, np.sqrt(8))
            for i in range(200):
                f.write(json.dumps({"set": name, "row": i, "cos": float(cos[i]),
                                    "mse": float(mse[i]), "has_tags": True}) + "\n")
    np.savez(q / "preds.npz", **arrays)

    md = V.analyze(run, _baseline(tmp_path))
    assert "## Comparison (same columns for every row)" in md
    assert "vLLM bf16, batch 4" in md and "vLLM int8, batch 1 " in md
    assert "int8 − bf16 (both seeds averaged)" in md and "sampling noise: bf16 seed 2 − seed 1" in md
    assert "## Deviations from the plan" in md
    assert "batch sizes not measured: [2, 8, 16, 32, 64, 128, 256, 512, 1024]" in md
    assert "Stage 7 `sweep_int8`: skipped" in md and "Stage 5" not in md.split("Deviations")[1]
    assert (run / "figures" / "fig_expl_per_s_vs_batch.png").stat().st_size > 5000
    assert (run / "figures" / "fig_tpot_vs_batch.png").exists()
    V.main.__globals__["sys"].argv = ["analyze_vllm.py", str(run)]
    assert V.main() == 0 and (run / "summary.md").exists()


# ── Workload extension and int8 report ──────────────────────────────────────

def test_pick_new_questions_excludes_used():
    import extend_workload as E
    used = set(range(0, 100, 2))
    a = E.pick_new_questions(100, used, 2, seed=1000)
    assert a == E.pick_new_questions(100, used, 2, seed=1000) and len(a) == 2
    assert not set(a) & used and a == sorted(a)
    assert a != E.pick_new_questions(100, used, 2, seed=1001)


def _safetensors(path: Path, tensors: dict):
    hdr, off = {}, 0
    for k, (dtype, shape) in tensors.items():
        n = int(np.prod(shape)) * (1 if dtype == "I8" else 2 if dtype == "BF16" else 4)
        hdr[k] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    raw = json.dumps(hdr).encode()
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + b"\0" * off)


def test_int8_report(tmp_path):
    import build_int8 as B8
    t = {"model.embed_tokens.weight": ("BF16", [10, 4]), "lm_head.weight": ("BF16", [10, 4]),
         "model.norm.weight": ("BF16", [4])}
    for i in range(28):
        for k in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            t[f"model.layers.{i}.{k}.weight"] = ("I8", [4, 4])
            t[f"model.layers.{i}.{k}.weight_scale"] = ("F32", [4, 1])
        t[f"model.layers.{i}.self_attn.q_proj.bias"] = ("BF16", [4])
        t[f"model.layers.{i}.input_layernorm.weight"] = ("BF16", [4])
    _safetensors(tmp_path / "model.safetensors", t)
    r = B8.report(tmp_path)
    assert r["as_expected"] and r["n_int8_tensors"] == 196 and r["layers_quantized"] == 28
    assert r["two_dim_weights_left_float"] == ["lm_head.weight", "model.embed_tokens.weight"]
    assert r["auxiliary_tensors"] == {"weight_scale": 196}
    t["model.layers.3.mlp.up_proj.weight"] = ("BF16", [4, 4])       # one layer left in bf16
    _safetensors(tmp_path / "model.safetensors", t)
    r = B8.report(tmp_path)
    assert not r["as_expected"] and r["block_linears_left_float"] == ["model.layers.3.mlp.up_proj.weight"]


def test_export_write_csv_and_scalar(tmp_path):
    import csv
    import gzip

    import export_graph_data as E
    assert E.scalar({"a": 1.23456789, "b": [1], "c": {"x": 1}, "d": "s", "e": None}) == \
        {"a": 1.234568, "d": "s", "e": None}
    rows = [{"a": 1, "b": 2}, {"a": 3, "c": 4}]
    assert E.write_csv(tmp_path / "x.csv.gz", rows) == 2
    with gzip.open(tmp_path / "x.csv.gz", "rt") as f:
        got = list(csv.DictReader(f))
    assert got == [{"a": "1", "b": "2", "c": ""}, {"a": "3", "b": "", "c": "4"}]
    assert E.write_csv(tmp_path / "empty.csv", []) == 0 and not (tmp_path / "empty.csv").exists()
