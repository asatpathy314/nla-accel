"""Parsers in analyze.py against small fixtures in SGLang 0.5.6 / nsys / py-spy /
torch-profiler formats."""
from __future__ import annotations

import gzip
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze as A  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


def test_server_log():
    L = A.parse_server_log((FIX / "server_log.txt").read_text())
    assert L["decode_lines"] == 3
    assert L["running_req"] == {1: 3}
    assert L["gen_tps"] == [88.31, 90.02, 41.50]
    assert L["cuda_graph"] == {"True": 2, "False": 1}
    assert L["prefill_lines"] == 2 and L["prefill_new_tokens"] == [125, 125]
    assert L["cached_tokens"] == [0, 0]
    assert L["attention_backend"] == "flashinfer"


def _row():
    resp = json.loads((FIX / "generate_response.json").read_text())
    m = resp["meta_info"]
    return {"embed_ms": 3.0, "serialize_ms": 2.0, "parse_ms": 0.1, "extract_ms": 0.01,
            "wall_send": m["request_received_ts"] - 0.150,
            "wall_recv": m["decode_finished_ts"] + 0.002,
            "total_ms": 5.0 + 150 + 512 + 2 + 0.11, "meta_info": m}


def test_request_breakdown_with_step_period():
    # fixture: received .200, sent .204, token-50 stamp .236, finished .712; 27 tokens
    b = A.request_breakdown(_row(), step_ms=12.5)
    assert b["http_parse"] == pytest.approx(150, abs=0.01)
    assert b["tokenizer_ipc"] == pytest.approx(4, abs=0.01)
    assert b["sched_build"] == pytest.approx(0.41 + 1.02, abs=0.01)   # queue_time + launch delay
    assert b["prefill"] == pytest.approx(21.4)
    assert b["decode"] == pytest.approx(26 * 12.5)                     # (n-1) steps
    after = 508 - 1.43 - 21.4                                          # sent -> finished, minus the above
    assert b["sched_other"] == pytest.approx(after - 325, abs=0.01)
    assert b["_ttft_ms"] == pytest.approx(4 + 1.43 + 21.4, abs=0.01)
    assert "_tok50_ms" not in b                                        # only 27 tokens < 50
    assert b["_sum_ms"] == pytest.approx(b["_total_ms"], rel=0.01)


def test_request_breakdown_without_step_period():
    b = A.request_breakdown(_row())
    assert b["sched_other"] == 0.0
    assert b["decode"] == pytest.approx(508 - 1.43 - 21.4, abs=0.01)


def test_request_breakdown_tok50_stamp():
    r = _row()
    r["meta_info"] = {**r["meta_info"], "completion_tokens": 150}
    b = A.request_breakdown(r, step_ms=12.5)
    assert b["_tok50_ms"] == pytest.approx(36, abs=0.01)
    assert b["_tpot_tsderived_ms"] == pytest.approx(476 / 100, abs=0.01)


def test_request_breakdown_missing_ts():
    r = _row()
    r["meta_info"] = {"prompt_tokens": 125}
    assert A.request_breakdown(r) is None


def test_speedscope(tmp_path):
    frames = [
        {"name": 'process 100:"python -m sglang.launch_server"', "file": ""},
        {"name": "generate_request", "file": "tokenizer_manager.py"},
        {"name": "_tokenize_one_request", "file": "tokenizer_manager.py"},
        {"name": "validate_python", "file": "pydantic/main.py"},
        {"name": 'process 200:"sglang::scheduler"', "file": ""},
        {"name": "event_loop_normal", "file": "scheduler.py"},
        {"name": "run_batch", "file": "scheduler.py"},
        {"name": "forward_batch_generation", "file": "tp_worker.py"},
        {"name": "recv_requests", "file": "scheduler.py"},
        {"name": "_run_once", "file": "asyncio/base_events.py"},
    ]
    # Real py-spy 0.4 layout: one profile per thread named by PID, weights in
    # seconds, and a root frame that carries the *first* PID for every process.
    w = 0.005
    ss = {"$schema": "https://www.speedscope.app/file-format-schema.json",
          "shared": {"frames": frames},
          "profiles": [
              {"type": "sampled", "name": 'Process 100 Thread 100 "MainThread"', "unit": "seconds",
               "startValue": 0, "endValue": 1,
               "samples": [[0, 1, 2], [0, 1], [0, 3], [0, 9]], "weights": [w] * 4},
              {"type": "sampled", "name": 'Process 200 Thread 200 "MainThread"', "unit": "seconds",
               "startValue": 0, "endValue": 1,
               "samples": [[0, 5, 6, 7], [0, 5, 6, 7], [0, 5, 8]], "weights": [w] * 3}]}
    p = tmp_path / "x.speedscope.json"
    p.write_text(json.dumps(ss))
    prof = A.parse_speedscope(p, {100: "main (http + tokenizer manager)", 200: "sglang::scheduler"})
    main = prof["main (http + tokenizer manager)"]
    assert main["tokenize_one_request"] == pytest.approx(w)
    assert main["generate_request"] == pytest.approx(w)
    assert main["http: pydantic validation"] == pytest.approx(w)
    assert main["other"] == pytest.approx(w)
    sch = prof["sglang::scheduler"]
    assert sch["forward_batch_generation"] == pytest.approx(2 * w)
    assert sch["recv_requests"] == pytest.approx(w)


def test_speedscope_sample_units(tmp_path):
    frames = [{"name": 'process 300:"sglang::detokenizer"', "file": ""},
              {"name": "event_loop", "file": "detokenizer_manager.py"}]
    ss = {"shared": {"frames": frames},
          "profiles": [{"type": "sampled", "name": "py-spy", "unit": "none",
                        "samples": [[0, 1]] * 4, "weights": [1] * 4}]}
    p = tmp_path / "y.speedscope.json"
    p.write_text(json.dumps(ss))
    prof = A.parse_speedscope(p, {}, rate_hz=200)
    assert prof["sglang::detokenizer"]["detokenize"] == pytest.approx(4 / 200)


def test_process_titles(tmp_path):
    p = tmp_path / "processes.txt"
    p.write_text("  PID  PPID COMMAND\n 100 1 /x/.venv/bin/python -m sglang.launch_server --model-path m\n"
                 "200 sglang::scheduler\n300 sglang::detokenizer\n")
    t = A.read_process_titles(p)
    assert t == {100: "main (http + tokenizer manager)", 200: "sglang::scheduler", 300: "sglang::detokenizer"}


def _make_nsys_sqlite(path: Path):
    """Minimal subset of the nsys SQLite export schema that analyze.py reads."""
    con = sqlite3.connect(path)
    con.executescript("""
    create table StringIds (id integer primary key, value text);
    create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, deviceId int, streamId int,
        correlationId int, registersPerThread int, gridX int, gridY int, gridZ int,
        blockX int, blockY int, blockZ int, shortName int, demangledName int, graphId int);
    create table CUPTI_ACTIVITY_KIND_MEMCPY (start int, end int);
    create table CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start int, end int, graphId int, graphExecId int);
    create table TARGET_INFO_GPU_METRICS (typeId int, metricId int, metricName text);
    create table GPU_METRICS (typeId int, timestamp int, metricId int, value int);
    """)
    con.executemany("insert into StringIds values (?,?)", [
        (1, "ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn"),
        (2, "void flashinfer::BatchDecodeWithPagedKVCacheKernel<...>"),
        (3, "BatchDecodeWithPagedKVCacheKernel"),
        (4, "void FusedAddRMSNormKernel<...>"), (5, "FusedAddRMSNormKernel"),
        (6, "void flashinfer::sampling::TopKTopPSamplingFromProbKernel<...>"),
        (7, "TopKTopPSamplingFromProbKernel"),
    ])
    K = [  # start, end, regs, short, demangled, graphId
        (0, 100, 128, 1, 1, None),          # prefill gemm (non-graph)
        (100, 120, 64, 5, 4, None),
        (200, 260, 96, 3, 2, 7),            # decode (graph node)
        (260, 380, 128, 1, 1, 7),
        (380, 390, 40, 7, 6, 7),
    ]
    con.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL (start,end,registersPerThread,gridX,gridY,"
                    "gridZ,blockX,blockY,blockZ,shortName,demangledName,graphId) values (?,?,?,1,1,1,128,1,1,?,?,?)", K)
    con.execute("insert into CUPTI_ACTIVITY_KIND_MEMCPY values (150, 160)")
    con.execute("insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values (200, 390, 7, 1)")
    con.executemany("insert into TARGET_INFO_GPU_METRICS values (?,?,?)", [
        (10, 1, "DRAM Read Bandwidth [Throughput %]"), (10, 2, "SMs Active [Throughput %]"),
        (10, 3, "Tensor Active [Throughput %]")])
    con.executemany("insert into GPU_METRICS values (10,?,?,?)", [
        (50, 1, 20), (250, 1, 80), (300, 1, 90), (450, 1, 0),
        (250, 2, 60), (450, 2, 0), (250, 3, 10)])
    con.commit()
    con.close()


def test_nsys_timeline(tmp_path):
    db = tmp_path / "t.sqlite"
    _make_nsys_sqlite(db)
    tl = A.timeline_analysis(db)
    assert tl["window_s"] == pytest.approx(390e-9)
    # busy: [0,120] + [150,160] + [200,390] = 320
    assert tl["busy_frac"] == pytest.approx(320 / 390)
    assert tl["decode_frac"] == pytest.approx(190 / 390)
    assert tl["nongraph_frac"] == pytest.approx(130 / 390)
    assert tl["metrics_decode"]["DRAM read bandwidth %"] == pytest.approx(85)
    assert tl["metrics_decode"]["SMs active %"] == pytest.approx(60)
    assert tl["metrics_all"]["DRAM read bandwidth %"] == pytest.approx(47.5)


def test_decode_step_stats():
    ms = 1_000_000
    g = [(0, 12 * ms), (13 * ms, 25 * ms), (26 * ms, 38 * ms),      # request 1: period 13, replay 12
         (700 * ms, 712 * ms), (713 * ms, 725 * ms)]                 # request 2 after a 662 ms gap
    s = A.decode_step_stats(g)
    assert s["step_replay_ms"] == pytest.approx(12)
    assert s["step_period_ms"] == pytest.approx(13)
    assert s["step_host_gap_ms"] == pytest.approx(1)
    assert s["between_request_gap_ms"] == pytest.approx(674)
    assert s["n_request_gaps"] == 1


def test_nsys_kernel_table(tmp_path):
    db = tmp_path / "t.sqlite"
    _make_nsys_sqlite(db)
    kt = A.kernel_table(A.nsys_kernels(sqlite3.connect(db)))
    top = kt[0]
    assert top["name"].startswith("ampere_bf16") and top["decode"] and top["total_ns"] == 120
    classes = {(a["name"], a["decode"]): a["cls"] for a in kt}
    assert classes[("BatchDecodeWithPagedKVCacheKernel", True)] == "attention"
    assert classes[("FusedAddRMSNormKernel", False)] == "norms/elementwise"
    assert classes[("TopKTopPSamplingFromProbKernel", True)] == "sampling"
    assert sum(a["count"] for a in kt) == 5


@pytest.mark.parametrize("dims,cls", [
    ([18944 * 2, 3584], "mlp"), ([3584, 18944], "mlp"), ([4608, 3584], "attn_proj"),
    ([3584, 3584], "attn_proj"), ([152064, 3584], "lm_head"), ([7, 3], None)])
def test_classify_linear(dims, cls):
    assert A.classify_linear(dims) == cls


def test_torch_trace(tmp_path):
    ev = []
    def op(name, ts, dur, dims=None, tid=1):
        ev.append({"ph": "X", "cat": "cpu_op", "name": name, "pid": 1, "tid": tid, "ts": ts, "dur": dur,
                   "args": {"Input Dims": dims or []}})
    def launch(ts, corr, tid=1):
        ev.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": tid,
                   "ts": ts, "dur": 1, "args": {"correlation": corr}})
    def kern(name, corr, dur):
        ev.append({"ph": "X", "cat": "kernel", "name": name, "pid": 0, "tid": 7, "ts": 1000 + corr,
                   "dur": dur, "args": {"correlation": corr}})
    op("aten::linear", 0, 10, [[1, 3584], [37888, 3584], []]); op("aten::mm", 1, 8, [[1, 3584], [3584, 37888]])
    launch(2, 1); kern("ampere_bf16_gemm", 1, 50)
    op("aten::linear", 20, 10, [[1, 3584], [4608, 3584], [4608]]); launch(22, 2); kern("ampere_bf16_gemm", 2, 10)
    op("aten::linear", 40, 10, [[1, 3584], [152064, 3584], []]); launch(42, 3); kern("gemv_kernel", 3, 30)
    op("sglang::rmsnorm", 60, 5); launch(61, 4); kern("FusedAddRMSNormKernel", 4, 3)
    launch(70, 5); kern("BatchDecodeWithPagedKVCacheKernel", 5, 7)
    kern("mystery", 99, 1)  # no launch event
    p = tmp_path / "x-TP-0-DECODE.trace.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump({"traceEvents": ev}, f)
    r = A.torch_trace_layers(p)
    assert r["by_class_us"] == {"mlp": 50, "attn_proj": 10, "lm_head": 30, "norms/elementwise": 3,
                                "attention": 7, "other": 1}
    assert r["unlinked"] == 1


def test_weight_bytes_analytic():
    b, src = A.weight_bytes_per_step(None)
    assert src.startswith("analytic")
    assert 13.5e9 < b < 15e9    # ~7.07B non-embedding params in bf16


def test_weight_bytes_safetensors(tmp_path):
    hdr = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [10, 4], "data_offsets": [0, 80]},
           "lm_head.weight": {"dtype": "BF16", "shape": [10, 4], "data_offsets": [80, 160]},
           "__metadata__": {"format": "pt"}}
    h = json.dumps(hdr).encode()
    (tmp_path / "model.safetensors").write_bytes(len(h).to_bytes(8, "little") + h + b"\0" * 160)
    b, src = A.weight_bytes_per_step(tmp_path)
    assert b == 80 and src == "safetensors headers"


def test_dmon(tmp_path):
    p = tmp_path / "d.txt"
    p.write_text("#Date       Time        gpu    pwr  gtemp  mtemp     sm    mem    enc    dec   mclk   pclk     fb   bar1\n"
                 "#YYYYMMDD   HH:MM:SS    Idx      W      C      C      %      %      %      %    MHz    MHz     MB     MB\n"
                 " 20261202   02:00:01      0    250     50     45     95     60      0      0   1215   1410  35000      5\n"
                 " 20261202   02:00:02      0    260     51     46     85     70      0      0   1215   1410  35000      5\n")
    d = A.parse_dmon(p)
    assert d["sm"] == [95, 85] and d["mem"] == [60, 70] and d["pwr"] == [250, 260]


def test_spec_bw():
    assert A.spec_bw("NVIDIA A100-SXM4-40GB") == 1555
    assert A.spec_bw("NVIDIA A100-SXM4-80GB") == 2039
    assert A.spec_bw("NVIDIA H100 80GB HBM3") == 3350


def test_analyze_end_to_end(tmp_path):
    run = tmp_path / "run"
    (run / "clean").mkdir(parents=True)
    (run / "timestamps").mkdir()
    (run / "run_info.tsv").write_text("gpu_name\tNVIDIA A100-SXM4-40GB\nsglang\t0.5.6\nrun_id\tx\n")
    (run / "server_timestamps.log").write_text((FIX / "server_log.txt").read_text())
    rows = []
    for i in range(10):
        r = _row()
        r = {**r, "parse_ms": 0.1, "extract_ms": 0.01, "http_ms": 600, "body_bytes": 5_000_000,
             "has_tags": True, "wall_send": r["wall_send"] + i, "wall_recv": r["wall_recv"] + i}
        rows.append(r)
    for n in (1, 2, 3):
        (run / "clean" / f"pass{n}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "timestamps" / "pass.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = A.analyze(run)
    assert "s per explanation" in out and "Table 2" in out
    assert (run / "figures" / "fig1_stage_breakdown.png").exists()
    assert (run / "summary.md").exists()


@pytest.mark.parametrize("frames,expected", [
    ([{"name": "process_batch_result_decode", "file": "x.py"},
      {"name": "synchronize", "file": "torch/cuda/streams.py"}], "gpu_wait (stream synchronize)"),
    ([{"name": "generate_request", "file": "http_server.py"},
      {"name": "raw_decode", "file": "/usr/lib/python3.10/json/decoder.py"}], "http: JSON decode"),
    ([{"name": "request_body_to_args", "file": "fastapi/dependencies/utils.py"},
      {"name": "validate_python", "file": "pydantic/type_adapter.py"}], "http: pydantic validation"),
    ([{"name": "serve", "file": "uvicorn/server.py"},
      {"name": "__instancecheck__", "file": "abc.py"}], "http_parse_validate"),
    ([{"name": "recv_requests", "file": "scheduler.py"},
      {"name": "recv_pyobj", "file": "zmq/sugar/socket.py"}], "recv_requests"),
])
def test_classify_stack(frames, expected):
    assert A.classify_stack(frames) == expected
