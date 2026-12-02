#!/usr/bin/env python3
"""Turn a run_session.sh results folder into tables, figures and summary.md.

    python bench/analyze.py bench/results/<run_id>
    python bench/analyze.py --probe-gpu-metrics smoke/nsys_probe.sqlite

Every section is optional: a stage that was skipped or failed just drops its
section and is listed under "Missing" in summary.md.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sqlite3
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ── Constants ───────────────────────────────────────────────────────────────
DOC_PRE_HANDLER_MS = 155.0   # docs/inference.md: FastAPI validation of input_embeds
EXPLANATIONS_FOR_PROJECTION = 80_000
MAX_NEW_TOKENS = 200
# Spec DRAM bandwidth, GB/s (vendor datasheets). Labelled "spec" wherever used.
SPEC_BW_GBPS = [
    ("A100-SXM4-80GB", 2039), ("A100 80GB PCIe", 1935), ("A100-PCIE-80GB", 1935),
    ("A100-SXM4-40GB", 1555), ("A100-PCIE-40GB", 1555), ("A100", 1555),
    ("H100 80GB HBM3", 3350), ("H100 SXM", 3350), ("H100 PCIe", 2000), ("H100", 3350),
]
QWEN7B = dict(hidden=3584, inter=18944, q_out=3584, kv_out=512, vocab=152064)

# ── Small helpers ───────────────────────────────────────────────────────────

def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return [r for r in rows if "error" not in r]   # failed requests are logged, not timed


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def md_table(headers: list[str], rows: list[list]) -> str:
    def fmt(v):
        if isinstance(v, float):
            return f"{v:,.3f}" if abs(v) < 10 else f"{v:,.1f}"
        return str(v)
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def spec_bw(gpu_name: str) -> float | None:
    for key, bw in SPEC_BW_GBPS:
        if key.lower() in gpu_name.lower():
            return bw
    return None


# ── Server log parsing (SGLang 0.5.6 format strings) ───────────────────────
DECODE_RE = re.compile(
    r"Decode batch(?: \[\d+\])?, #running-req: (?P<running>\d+), "
    r"(?:#token: (?P<tokens>\d+), )?token usage: (?P<usage>[\d.]+), "
    r"(?:cuda graph: (?P<graph>True|False), )?"
    r"gen throughput \(token/s\): (?P<gen_tps>[\d.]+), #queue-req: (?P<queue>\d+)")
PREFILL_RE = re.compile(
    r"Prefill batch(?: \[\d+\])?, #new-seq: (?P<new_seq>\d+), #new-token: (?P<new_token>\d+), "
    r"#cached-token: (?P<cached>\d+), token usage: (?P<usage>[\d.]+), "
    r"#running-req: (?P<running>\d+), #queue-req: (?P<queue>\d+)")
BACKEND_RE = re.compile(r"[ (]attention_backend='(?P<b>[\w-]+)'")


def parse_server_log(text: str) -> dict:
    dec = [m.groupdict() for m in DECODE_RE.finditer(text)]
    pre = [m.groupdict() for m in PREFILL_RE.finditer(text)]
    backends = BACKEND_RE.findall(text)
    return {
        "decode_lines": len(dec),
        "running_req": Counter(int(d["running"]) for d in dec),
        "gen_tps": [float(d["gen_tps"]) for d in dec if float(d["gen_tps"]) > 0],
        "cuda_graph": Counter(d["graph"] for d in dec if d["graph"]),
        "prefill_lines": len(pre),
        "prefill_new_tokens": [int(p["new_token"]) for p in pre],
        "cached_tokens": [int(p["cached"]) for p in pre],
        "attention_backend": backends[0] if backends else None,
    }


# ── Per-request stage breakdown from client timers + server timestamps ─────
# SGLang 0.5.6 sends a non-streaming request's output to the tokenizer manager
# only every DEFAULT_FORCE_STREAM_INTERVAL = 50 tokens
# (scheduler_output_processor_mixin.py:825), so meta_info "prefill_finished_ts"
# is the arrival of token 50, NOT the first token. It is not used as a stage
# boundary. Decode comes from the nsys step period instead; the scheduler's own
# durations (queue_time, prefill_launch_delay, prefill_launch_latency) cover the
# time before decode, and whatever is left is shown as an explicit residual.
FORCE_STREAM_INTERVAL = 50
STAGE_ORDER = [
    ("client_embed", "Client: embed build"),
    ("client_serialize", "Client: JSON serialization"),
    ("http_parse", "HTTP transfer + FastAPI parse/validation"),
    ("tokenizer_ipc", "Tokenizer manager + IPC send"),
    ("sched_build", "Scheduler: queue + batch/tensor build"),
    ("prefill", "Prefill"),
    ("decode", "Decode"),
    ("sched_other", "Scheduler: unattributed residual"),
    ("response", "Detokenize + response return"),
    ("client_parse", "Client: JSON parse + extract"),
]


def request_breakdown(r: dict, step_ms: float | None = None) -> dict | None:
    """ms per stage for one request; None if server timestamps are missing.

    step_ms: decode step period (start-to-start of consecutive CUDA-graph replays
    from nsys). Decode = (completion_tokens - 1) * step_ms, because the first
    token comes out of prefill. Without it, decode absorbs the residual."""
    m = r.get("meta_info", {})
    need = ("request_received_ts", "request_sent_to_scheduler_ts", "decode_finished_ts")
    if not all(k in m for k in need):
        return None
    ms = lambda a, b: (b - a) * 1e3  # noqa: E731
    n = m.get("completion_tokens", 0)
    b = {
        "client_embed": r["embed_ms"],
        "client_serialize": r["serialize_ms"],
        "http_parse": ms(r["wall_send"], m["request_received_ts"]),
        "tokenizer_ipc": ms(m["request_received_ts"], m["request_sent_to_scheduler_ts"]),
        "sched_build": ((m.get("queue_time") or 0) + (m.get("prefill_launch_delay") or 0)) * 1e3,
        "prefill": (m.get("prefill_launch_latency") or 0) * 1e3,
        "response": ms(m["decode_finished_ts"], r["wall_recv"]),
        "client_parse": r["parse_ms"] + r["extract_ms"],
    }
    after = ms(m["request_sent_to_scheduler_ts"], m["decode_finished_ts"]) - b["sched_build"] - b["prefill"]
    if step_ms:
        b["decode"] = max(n - 1, 0) * step_ms
        b["sched_other"] = after - b["decode"]
    else:
        b["decode"], b["sched_other"] = after, 0.0
    b["_queue_time_ms"] = (m.get("queue_time") or 0) * 1e3
    b["_prefill_launch_delay_ms"] = (m.get("prefill_launch_delay") or 0) * 1e3
    # TTFT (server view): received -> prefill done (residual not included).
    b["_ttft_ms"] = b["tokenizer_ipc"] + b["sched_build"] + b["prefill"]
    b["_ttft_client_ms"] = b["client_embed"] + b["client_serialize"] + b["http_parse"] + b["_ttft_ms"]
    # What the server timestamp really marks: token FORCE_STREAM_INTERVAL.
    if "prefill_finished_ts" in m and n > FORCE_STREAM_INTERVAL:
        b["_tok50_ms"] = ms(m["request_received_ts"], m["prefill_finished_ts"])
        b["_tpot_tsderived_ms"] = (ms(m["prefill_finished_ts"], m["decode_finished_ts"])
                                   / (n - FORCE_STREAM_INTERVAL))
    b["_e2e_server_ms"] = (m.get("e2e_latency") or 0) * 1e3
    b["_total_ms"] = r["total_ms"]
    b["_sum_ms"] = sum(b[k] for k, _ in STAGE_ORDER)
    return b


# ── py-spy speedscope → stages ─────────────────────────────────────────────
# Ordered: first match walking from the leaf toward the root decides.
PYSPY_STAGES = [
    ("process_batch_result", re.compile(r"^process_batch_result")),
    ("forward_batch_generation", re.compile(r"^forward_batch_generation$")),
    ("prepare_for_extend", re.compile(r"^prepare_for_(extend|decode)$")),
    ("handle_generate_request", re.compile(r"^handle_generate_request$")),
    ("recv_requests", re.compile(r"^recv_requests$")),
    ("send_one_request", re.compile(r"^_send_(one|batch)_request$")),
    ("tokenize_one_request", re.compile(r"^_tokenize_one_request$")),
    ("generate_request", re.compile(r"^generate_request$")),
    ("http_parse_validate", re.compile(
        r"(validate|validator|_prepare_request|request_body_to_args|serialize_response|"
        r"jsonable_encoder|^json$|^body$|loads|parse_obj|model_validate|__init__\b.*pydantic)")),
    ("detokenize", re.compile(r"^(handle_batch_token_id_out|_decode_batch_token_id_output|event_loop)$")),
]
HTTP_FILE_RE = re.compile(r"(pydantic|fastapi|starlette|uvicorn|orjson|json/)")


def classify_leaf(f: dict) -> str | None:
    """Leaf-level categories that say what the CPU is actually doing."""
    name, file = f.get("name", ""), f.get("file", "") or ""
    if name == "synchronize" and file.endswith("streams.py"):
        return "gpu_wait (stream synchronize)"     # scheduler blocked on the GPU, not CPU work
    if "json" in file and name in ("raw_decode", "decode", "loads"):
        return "http: JSON decode"
    if "pydantic" in file or name in ("validate_python", "validate_json"):
        return "http: pydantic validation"
    return None


def classify_stack(frames: list[dict]) -> str:
    """frames: root..leaf list of {'name','file'}. Leaf category first, then the
    innermost known SGLang stage function, then HTTP-stack files."""
    if frames:
        c = classify_leaf(frames[-1])
        if c:
            return c
    for f in reversed(frames):
        for stage, rx in PYSPY_STAGES:
            if rx.search(f.get("name", "")):
                return stage
    for f in reversed(frames):
        if HTTP_FILE_RE.search(f.get("file", "") or ""):
            return "http_parse_validate"
    return "other"


PROC_RE = re.compile(r"[Pp]rocess (\d+)")


def parse_speedscope(path: Path, titles: dict[int, str], rate_hz: float = 200.0,
                     default_title: str | None = None) -> dict:
    """Returns {process_title: Counter(stage -> CPU seconds)}.

    py-spy names each profile 'Process <pid> Thread <tid> "<name>"' and, with
    --subprocesses, prepends a 'process <pid>:"<cmdline>"' root frame. The root
    frame is deduplicated across processes (py-spy 0.4 labels every process with
    the first PID), so the profile name is the authority for the PID. Weights are
    seconds when unit == 'seconds', else sample counts (converted with rate_hz)."""
    d = json.loads(path.read_text())
    frames = d["shared"]["frames"]
    out: dict[str, Counter] = defaultdict(Counter)
    for prof in d["profiles"]:
        pid = None
        m = PROC_RE.search(prof.get("name", ""))
        if m:
            pid = int(m.group(1))
        samples = prof.get("samples", [])
        weights = prof.get("weights") or [1] * len(samples)
        scale = 1.0 if prof.get("unit") == "seconds" else 1.0 / rate_hz
        for s, w in zip(samples, weights):
            fr = [frames[i] for i in s]
            p = pid
            if fr and fr[0].get("name", "").startswith("process "):
                if p is None:
                    rm = PROC_RE.search(fr[0]["name"])
                    p = int(rm.group(1)) if rm else None
                    tm = re.search(r"sglang::\w+", fr[0]["name"])
                    if tm and p is not None:
                        titles.setdefault(p, tm.group(0))
                fr = fr[1:]
            title = titles.get(p) or default_title or (f"pid {p}" if p else "unknown")
            out[title][classify_stack(fr)] += w * scale
    return out


def read_process_titles(path: Path) -> dict[int, str]:
    titles = {}
    if not path.exists():
        return titles
    for line in path.read_text().splitlines():
        parts = line.split(None, 2)
        if not parts or not parts[0].isdigit():
            continue
        pid, rest = int(parts[0]), " ".join(parts[1:])
        m = re.search(r"sglang::\w+", rest)
        if m:
            titles[pid] = m.group(0)
        elif "sglang.launch_server" in rest:
            titles.setdefault(pid, "main (http + tokenizer manager)")
    return titles


# ── Nsight Systems SQLite ───────────────────────────────────────────────────

def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("select name from sqlite_master where type='table'")}


def _union_len(iv: list[tuple[int, int]]) -> int:
    tot, cur_s, cur_e = 0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def _merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def nsys_kernels(con) -> list[dict]:
    t = _tables(con)
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in t:
        return []
    cols = {r[1] for r in con.execute("pragma table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    name_col = "demangledName" if "demangledName" in cols else "shortName"
    gid = "k.graphId" if "graphId" in cols else "NULL"
    q = f"""select k.start, k.end, s.value, k.registersPerThread, k.gridX, k.gridY, k.gridZ,
                   k.blockX, k.blockY, k.blockZ, {gid}
            from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.{name_col}"""
    short = {}
    if name_col != "shortName":
        short = dict(con.execute(
            "select k.start, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName"))
    rows = []
    for st_, en, name, regs, gx, gy, gz, bx, by, bz, g in con.execute(q):
        rows.append(dict(start=st_, end=en, name=short.get(st_, name), full=name, regs=regs,
                         grid=f"{gx}x{gy}x{gz}", block=f"{bx}x{by}x{bz}", graph=g))
    return rows


def nsys_other_activity(con) -> list[tuple[int, int]]:
    iv = []
    for tb in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        if tb in _tables(con):
            iv += list(con.execute(f"select start, end from {tb}"))
    return iv


def nsys_graph_trace(con) -> list[tuple[int, int]]:
    for tb in ("CUPTI_ACTIVITY_KIND_GRAPH_TRACE", "CUDA_GRAPH_TRACE"):
        if tb in _tables(con):
            return list(con.execute(f"select start, end from {tb}"))
    return []


def nsys_gpu_metrics(con) -> dict[str, list[tuple[int, float]]]:
    t = _tables(con)
    if "GPU_METRICS" not in t or "TARGET_INFO_GPU_METRICS" not in t:
        return {}
    names = dict(con.execute("select distinct metricId, metricName from TARGET_INFO_GPU_METRICS"))
    out: dict[str, list] = defaultdict(list)
    for ts, mid, v in con.execute("select timestamp, metricId, value from GPU_METRICS"):
        out[names.get(mid, str(mid))].append((ts, v))
    return out


METRIC_PICK = [  # (label, substrings any-of) — names differ across nsys versions
    ("DRAM read bandwidth %", ["DRAM Read Bandwidth"]),
    ("DRAM write bandwidth %", ["DRAM Write Bandwidth"]),
    ("SMs active %", ["SMs Active", "SM Active"]),
    ("Tensor active %", ["Tensor Active", "Tensor Activity", "Tensor Pipe"]),
    ("SM issue %", ["SM Issue"]),
    ("GR active %", ["GR Active"]),
]


def pick_metrics(names) -> dict[str, str]:
    out = {}
    for label, subs in METRIC_PICK:
        for n in sorted(names):
            if any(s.lower() in n.lower() for s in subs):
                out[label] = n
                break
    return out


STEP_GAP_MS = 50.0   # a gap longer than this between graph replays = next request


def decode_step_stats(graphs: list[tuple[int, int]]) -> dict:
    """Decode step timing from consecutive CUDA-graph replays (one replay = one
    decode step at batch size 1). Period = start-to-start within a request."""
    if len(graphs) < 3:
        return {}
    dur = [(e - s) / 1e6 for s, e in graphs]
    per = [(graphs[i + 1][0] - graphs[i][0]) / 1e6 for i in range(len(graphs) - 1)]
    inreq = [p for p in per if p < STEP_GAP_MS]
    gaps = [p for p in per if p >= STEP_GAP_MS]
    return {"step_replay_ms": st.median(dur), "step_replay_p95_ms": pct(dur, .95),
            "step_period_ms": st.median(inreq) if inreq else float("nan"),
            "step_period_p95_ms": pct(inreq, .95),
            "step_host_gap_ms": (st.median(inreq) - st.median(dur)) if inreq else float("nan"),
            "between_request_gap_ms": st.median(gaps) if gaps else float("nan"),
            "n_request_gaps": len(gaps)}


def timeline_analysis(sqlite: Path) -> dict:
    con = sqlite3.connect(sqlite)
    ks = nsys_kernels(con)
    other = nsys_other_activity(con)
    graphs = nsys_graph_trace(con)
    all_iv = [(k["start"], k["end"]) for k in ks] + other + graphs
    if not all_iv:
        return {}
    w0, w1 = min(s for s, _ in all_iv), max(e for _, e in all_iv)
    window = w1 - w0
    busy = _union_len(all_iv)
    decode_iv = graphs + [(k["start"], k["end"]) for k in ks if k["graph"] is not None]
    decode = _union_len(decode_iv)
    nongraph = _union_len([(k["start"], k["end"]) for k in ks if k["graph"] is None] + other)
    res = {"window_s": window / 1e9, "busy_frac": busy / window, "idle_frac": 1 - busy / window,
           "decode_frac": decode / window, "nongraph_frac": nongraph / window,
           "n_graph_launches": len(graphs), "n_kernels": len(ks)}
    res.update(decode_step_stats(sorted(graphs)))
    mets = nsys_gpu_metrics(con)
    res["metric_names"] = sorted(mets)
    pick = pick_metrics(mets)
    merged = _merge(decode_iv)
    starts = [s for s, _ in merged]
    import bisect

    def in_decode(ts):
        i = bisect.bisect_right(starts, ts) - 1
        return i >= 0 and ts <= merged[i][1]
    res["metrics_decode"] = {}
    res["metrics_all"] = {}
    for label, name in pick.items():
        vals = mets[name]
        res["metrics_all"][label] = mean([v for _, v in vals])
        res["metrics_decode"][label] = mean([v for ts, v in vals if in_decode(ts)])
    return res


# ── Kernel → layer-type classification ──────────────────────────────────────
KERNEL_CLASSES = [
    ("attention", re.compile(r"(BatchPrefill|BatchDecode|SinglePrefill|SingleDecode|MergeState|attention|fmha|flash_fwd)", re.I)),
    ("norms/elementwise", re.compile(r"(RMSNorm|LayerNorm|norm_kernel|silu|gelu|act_and_mul|Rotary|rope|elementwise|vectorized|unrolled|copy|cat_|fill|index|scatter|gather|embedding|reduce_kernel|add_kernel)", re.I)),
    ("sampling", re.compile(r"(sampl|topk|top_k|top_p|argmax|softmax|multinomial|exponential|gumbel|renorm)", re.I)),
    ("gemm (unattributed)", re.compile(r"(gemm|cutlass|sm80_xmma|sm90_xmma|ampere_.*gemm|cublas|splitK|matmul|nvjet)", re.I)),
]


def classify_kernel(name: str) -> str:
    # Priority: sampling (flashinfer::sampling::* would otherwise read as attention),
    # attention, gemm, then the broad elementwise patterns.
    rx = dict(KERNEL_CLASSES)
    for c in ("sampling", "attention", "gemm (unattributed)", "norms/elementwise"):
        if rx[c].search(name):
            return c
    return "other"


def classify_linear(weight_dims: list[int]) -> str | None:
    """weight_dims = [out, in] of the linear weight."""
    if len(weight_dims) != 2:
        return None
    out_f, in_f = weight_dims
    h, i, v = QWEN7B["hidden"], QWEN7B["inter"], QWEN7B["vocab"]
    if in_f == h and out_f >= 100_000:
        return "lm_head"
    if (in_f == h and out_f in (i, 2 * i)) or (in_f == i and out_f == h):
        return "mlp"
    if in_f == h and out_f in (h, QWEN7B["kv_out"], h + 2 * QWEN7B["kv_out"], 2 * QWEN7B["kv_out"]):
        return "attn_proj"
    return None


def kernel_table(ks: list[dict]) -> list[dict]:
    agg: dict[tuple, dict] = {}
    for k in ks:
        key = (k["name"], k["graph"] is not None)
        a = agg.setdefault(key, dict(name=k["name"], decode=k["graph"] is not None, total_ns=0,
                                     count=0, regs=k["regs"], grid=k["grid"], block=k["block"],
                                     cls=classify_kernel(k["full"] or k["name"])))
        a["total_ns"] += k["end"] - k["start"]
        a["count"] += 1
    return sorted(agg.values(), key=lambda a: -a["total_ns"])


# ── torch profiler trace (profile_by_stage, record_shapes) ─────────────────
LINEAR_OPS = {"aten::linear", "aten::mm", "aten::addmm", "aten::matmul", "aten::bmm"}


def torch_trace_layers(path: Path) -> dict:
    """GPU time by layer type. Kernels are linked to their launching CPU op through
    the correlation id; linear layers are classified by the recorded weight shape."""
    with gzip.open(path, "rt") if path.suffix == ".gz" else open(path) as f:
        tr = json.load(f)
    ev = tr["traceEvents"] if isinstance(tr, dict) else tr
    kernels, runtime, ops = [], {}, defaultdict(list)
    for e in ev:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat == "kernel":
            kernels.append(e)
        elif cat in ("cuda_runtime", "cuda_driver"):
            c = e.get("args", {}).get("correlation")
            if c is not None:
                runtime[c] = e
        elif cat == "cpu_op":
            ops[(e.get("pid"), e.get("tid"))].append(e)
    for v in ops.values():
        v.sort(key=lambda e: e["ts"])

    import bisect
    starts = {k: [e["ts"] for e in v] for k, v in ops.items()}

    def enclosing_ops(rt):
        key = (rt.get("pid"), rt.get("tid"))
        lst, ss = ops.get(key, []), starts.get(key, [])
        i = bisect.bisect_right(ss, rt["ts"])
        found = []
        # scan back a bounded window for ops containing the launch timestamp
        for j in range(i - 1, max(-1, i - 400), -1):
            o = lst[j]
            if o["ts"] <= rt["ts"] <= o["ts"] + o.get("dur", 0):
                found.append(o)
        return found  # innermost first (latest start first)

    by_cls: Counter = Counter()
    by_name: Counter = Counter()
    unlinked = 0
    for k in kernels:
        dur = k.get("dur", 0)
        name = k.get("name", "")
        by_name[name] += dur
        rt = runtime.get(k.get("args", {}).get("correlation"))
        cls = None
        if rt is not None:
            for o in enclosing_ops(rt):
                if o["name"] in LINEAR_OPS:
                    dims = o.get("args", {}).get("Input Dims") or []
                    w = None
                    if o["name"] in ("aten::linear",) and len(dims) >= 2:
                        w = dims[1]
                    elif o["name"] in ("aten::mm", "aten::matmul") and len(dims) >= 2 and len(dims[1]) == 2:
                        w = dims[1][::-1]           # x @ W^T appears as mm(x, W^T [in,out])
                    elif o["name"] == "aten::addmm" and len(dims) >= 3 and len(dims[2]) == 2:
                        w = dims[2][::-1]
                    cls = classify_linear(list(w)) if w else None
                    if cls:
                        break
        else:
            unlinked += 1
        if cls is None:
            kc = classify_kernel(name)
            cls = "other gemm" if kc == "gemm (unattributed)" else kc
        by_cls[cls] += dur
    return {"by_class_us": dict(by_cls), "by_name_us": dict(by_name.most_common(30)),
            "n_kernels": len(kernels), "unlinked": unlinked,
            "total_us": sum(by_cls.values())}


# ── Weight bytes for the analytic decode floor ─────────────────────────────

def weight_bytes_per_step(model_dir: Path | None) -> tuple[float, str]:
    """Bytes of weights read per decode step: every tensor except the input
    embedding table (only one row per token is gathered)."""
    if model_dir and model_dir.exists():
        tot = 0
        for sf in model_dir.glob("*.safetensors"):
            with open(sf, "rb") as f:
                n = int.from_bytes(f.read(8), "little")
                hdr = json.loads(f.read(n))
            for k, v in hdr.items():
                if k == "__metadata__" or k.endswith("embed_tokens.weight"):
                    continue
                s0, s1 = v["data_offsets"]
                tot += s1 - s0
        if tot:
            return float(tot), "safetensors headers"
    q = QWEN7B
    per_layer = (q["hidden"] * (q["q_out"] + 2 * q["kv_out"]) + q["hidden"] * q["q_out"]
                 + 3 * q["hidden"] * q["inter"])
    return float((28 * per_layer + q["hidden"] * q["vocab"]) * 2), "analytic (Qwen2.5-7B shapes)"


def find_model_dir(name="kitft/nla-qwen2.5-7b-L20-av") -> Path | None:
    import os
    hf = Path(os.environ.get("HF_HOME", Path(__file__).resolve().parents[1] / "hf_cache"))
    snaps = hf / "hub" / f"models--{name.replace('/', '--')}" / "snapshots"
    if snaps.exists():
        for d in sorted(snaps.iterdir()):
            return d
    return None


# ── dmon ────────────────────────────────────────────────────────────────────

def parse_dmon(path: Path) -> dict[str, list[float]]:
    cols, data = None, defaultdict(list)
    for line in path.read_text().splitlines():
        if line.startswith("#"):
            if cols is None and "gpu" in line:
                cols = line.lstrip("#").split()
            continue
        if cols is None:
            continue
        parts = line.split()
        if len(parts) != len(cols):
            continue
        for c, v in zip(cols, parts):
            try:
                data[c].append(float(v))
            except ValueError:
                pass
    return data


# ── Figures ────────────────────────────────────────────────────────────────
INK, INK2, GRID, SERIES1 = "#191919", "#666666", "#e6e6e6", "#257de0"


def hbar(path: Path, labels: list[str], values: list[float], title: str, xlabel: str,
         value_fmt="{:,.1f}"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(labels) + 1.3), dpi=150)
    y = list(range(len(labels)))[::-1]
    ax.barh(y, values, height=0.6, color=SERIES1, edgecolor="white", linewidth=2)
    vmax = max(values) if values else 1
    for yi, v in zip(y, values):
        ax.text(v + vmax * 0.01, yi, value_fmt.format(v), va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    import textwrap
    ax.set_title(textwrap.fill(title, 60), fontsize=10, color=INK, loc="left")
    ax.set_xlim(0, vmax * 1.15)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK2, labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ── Main report ────────────────────────────────────────────────────────────

def stats_of(rows: list[dict]) -> dict:
    tot = [r["total_ms"] / 1e3 for r in rows]
    toks = [r["meta_info"].get("completion_tokens", 0) for r in rows]
    span = (rows[-1]["wall_recv"] - rows[0]["wall_send"]) if rows else float("nan")
    return dict(n=len(rows), mean_s=mean(tot), p50_s=pct(tot, .5), p95_s=pct(tot, .95),
                expl_per_s=len(rows) / span if span else float("nan"),
                tok_mean=mean(toks), tok_p95=pct(toks, .95),
                cap_share=sum(t >= MAX_NEW_TOKENS for t in toks) / max(len(toks), 1),
                tags=sum(r["has_tags"] for r in rows) / max(len(rows), 1),
                body_mb=mean([r["body_bytes"] for r in rows]) / 1e6,
                prompt_tokens=Counter(r["meta_info"].get("prompt_tokens") for r in rows),
                cached=Counter(r["meta_info"].get("cached_tokens") for r in rows))


def analyze(run: Path) -> str:
    info = {}
    if (run / "run_info.tsv").exists():
        info = dict(l.split("\t", 1) for l in (run / "run_info.tsv").read_text().splitlines() if "\t" in l)
    gpu = info.get("gpu_name", "unknown GPU")
    figs = run / "figures"
    figs.mkdir(exist_ok=True)
    md = [f"# NLA inference profile: {info.get('run_id', run.name)}", "",
          f"GPU: **{gpu}**; SGLang {info.get('sglang', '?')}; released client "
          f"(`nla_inference.py`, sequential, JSON embeds); model `kitft/nla-qwen2.5-7b-L20-av`.", ""]
    missing = []
    tables = {}

    # Stages
    if (run / "stages.tsv").exists():
        latest = {}
        for l in (run / "stages.tsv").read_text().splitlines()[1:]:
            latest[l.split("\t")[0]] = l.split("\t")
        lines = [latest[k] for k in sorted(latest, key=int)]
        md += ["## Session stages", "", md_table(["#", "stage", "status", "seconds"],
               [[l[0], l[1], l[2], l[5] if len(l) > 5 else ""] for l in lines]), ""]
    if (run / "server_startup.tsv").exists():
        su = [l.split("\t") for l in (run / "server_startup.tsv").read_text().splitlines()]
        md += ["Server start-up (s): " + ", ".join(f"{a} {b}" for a, b in su), ""]

    # ── Headline: clean passes
    passes = sorted((run / "clean").glob("pass*.jsonl")) if (run / "clean").exists() else []
    clean_rows = []
    if passes:
        rows_tbl = []
        per = []
        for p in passes:
            rs = read_jsonl(p)
            if not rs:
                continue
            s = stats_of(rs)
            per.append(s)
            clean_rows += rs
            rows_tbl.append([p.stem, s["n"], s["mean_s"], s["p50_s"], s["p95_s"], s["expl_per_s"],
                             s["tok_mean"], s["tok_p95"], f"{100*s['cap_share']:.1f}%", f"{100*s['tags']:.0f}%"])
        S = stats_of(clean_rows)
        spread = (max(p["mean_s"] for p in per) / min(p["mean_s"] for p in per) - 1) if per else 0
        gpu_h = EXPLANATIONS_FOR_PROJECTION * S["mean_s"] / 3600
        S["expl_per_s"] = mean([p["expl_per_s"] for p in per])
        tables["clean"] = S
        md += ["## Headline (clean passes, no instrumentation)", "",
               f"- **{S['mean_s']:.3f} s per explanation** (p50 {S['p50_s']:.3f}, p95 {S['p95_s']:.3f}); "
               f"**{S['expl_per_s']:.3f} explanations/s**",
               f"- Tokens per explanation: mean {S['tok_mean']:.1f}, p95 {S['tok_p95']:.0f}, "
               f"{100*S['cap_share']:.1f}% hit the {MAX_NEW_TOKENS}-token cap; "
               f"{100*S['tags']:.0f}% have `<explanation>` tags",
               f"- Request body: {S['body_mb']:.2f} MB; prompt_tokens {dict(S['prompt_tokens'])}",
               f"- Projected for {EXPLANATIONS_FOR_PROJECTION:,} explanations (sequential, this setup): "
               f"**{gpu_h:,.1f} GPU-hours**",
               f"- Pass-to-pass spread of mean s/explanation: {100*spread:.1f}% "
               f"({'OK' if spread <= 0.05 else 'above the 5% target'})", "",
               md_table(["pass", "n", "mean s", "p50 s", "p95 s", "expl/s", "tok mean", "tok p95",
                         "at cap", "tags"], rows_tbl), ""]
        cl = run / "clean"
        if (run / "dmon_clean.txt").exists():
            dm = parse_dmon(run / "dmon_clean.txt")
            if dm.get("sm"):
                md += [f"`nvidia-smi dmon` over the clean passes: SM util mean {mean(dm['sm']):.0f}%, "
                       f"memory-activity mean {mean(dm.get('mem', [])):.0f}%, "
                       f"power mean {mean(dm.get('pwr', [])):.0f} W (1 s samples, n={len(dm['sm'])}).", ""]
        # Client-only stage table (available even without server timestamps)
        md += ["Client-side timers (clean passes, ms per explanation, mean): " +
               ", ".join(f"{k} {mean([r[k] for r in clean_rows]):.2f}"
                         for k in ("embed_ms", "serialize_ms", "http_ms", "parse_ms", "extract_ms")), ""]
        # Output length distribution
        toks = [r["meta_info"].get("completion_tokens", 0) for r in clean_rows]
        hist = Counter(min(t // 25 * 25, MAX_NEW_TOKENS) for t in toks)
        md += ["Output length distribution (tokens, 25-wide bins): " +
               ", ".join(f"{k}: {hist[k]}" for k in sorted(hist)), ""]
        (cl / "clean_all.jsonl").write_text("".join(json.dumps(r) + "\n" for r in clean_rows))
    else:
        missing.append("clean passes (stage 3)")

    # ── Server logs: batch size, prefix reuse, backend, gen throughput
    logs = {p.stem.replace("server_", ""): parse_server_log(p.read_text(errors="replace"))
            for p in sorted(run.glob("server_*.log"))}
    if logs:
        rows = []
        for name, L in logs.items():
            rows.append([name, L["attention_backend"] or "?", L["decode_lines"],
                         dict(L["running_req"]), dict(L["cuda_graph"]),
                         f"{mean(L['gen_tps']):.1f}" if L["gen_tps"] else "-",
                         f"{sum(L['cached_tokens'])}/{sum(L['prefill_new_tokens'])}"])
        md += ["## Server log evidence", "",
               md_table(["server", "attn backend", "decode log lines", "#running-req", "cuda graph",
                         "gen tok/s (mean)", "cached/new prefill tokens"], rows), ""]
        tables["logs"] = logs

    # ── GPU timeline first: its decode step period feeds view 1 and Table 2.
    tl_db = run / "nsys_timeline" / "nsys_timeline.sqlite"
    tl = timeline_analysis(tl_db) if tl_db.exists() else {}
    step_ms = tl.get("step_period_ms") if tl else None
    if step_ms != step_ms:  # NaN
        step_ms = None

    # ── Stage breakdown from client timers + server timestamps (stage 5)
    ts_rows = read_jsonl(run / "timestamps" / "pass.jsonl")
    bd = [b for b in (request_breakdown(r, step_ms) for r in ts_rows) if b]
    model_dir = find_model_dir()
    wbytes, wsrc = weight_bytes_per_step(model_dir)
    bw = spec_bw(gpu)
    floor_ms = wbytes / (bw * 1e9) * 1e3 if bw else float("nan")
    if bd:
        means = {k: mean([b[k] for b in bd]) for k, _ in STAGE_ORDER}
        tot = mean([b["_total_ms"] for b in bd])
        sm = mean([b["_sum_ms"] for b in bd])
        dec_src = (f"decode = (output tokens − 1) × {step_ms:.2f} ms step period from the nsys timeline"
                   if step_ms else "decode = remainder after the scheduler's own durations (no nsys step period)")
        md += ["## View 1: wall-clock per explanation by stage", "",
               f"Client timers + server timestamps (`--enable-metrics`, {len(bd)} requests; `time.time()` on the "
               f"same host); scheduler stages from the server's `queue_time`, `prefill_launch_delay`, "
               f"`prefill_launch_latency`; {dec_src}. The server's `prefill_finished_ts` is NOT the first token: "
               f"SGLang 0.5.6 forwards a non-streaming request's output only every {FORCE_STREAM_INTERVAL} tokens, "
               "so that stamp marks token 50 and is not used as a boundary.", "",
               md_table(["stage", "ms / explanation", "share"],
                        [[lbl, means[k], f"{100*means[k]/tot:.1f}%"] for k, lbl in STAGE_ORDER]
                        + [["**sum of stages**", sm, f"{100*sm/tot:.1f}%"], ["**client end-to-end**", tot, "100%"]]),
               "", f"Stage sum vs end-to-end: {100*(sm/tot-1):+.2f}% (the residual row closes the sum; "
               f"its size is the check: {100*abs(means['sched_other'])/tot:.1f}% of end-to-end is unattributed). "
               f"Server queue_time {mean([b['_queue_time_ms'] for b in bd]):.2f} ms, "
               f"prefill_launch_delay {mean([b['_prefill_launch_delay_ms'] for b in bd]):.2f} ms.",
               f"Pre-handler time (send → `request_received_ts`, i.e. HTTP + FastAPI parse/validation): "
               f"**{means['http_parse']:.1f} ms** vs {DOC_PRE_HANDLER_MS:.0f} ms documented in docs/inference.md (H100 host).", ""]
        if tl.get("between_request_gap_ms"):
            nondec = tot - means["decode"]
            md += [f"Cross-check: GPU idle gap between consecutive requests' decode phases (nsys) = "
                   f"{tl['between_request_gap_ms']:.0f} ms; end-to-end minus decode from this table = {nondec:.0f} ms.", ""]
        hbar(figs / "fig1_stage_breakdown.png", [lbl for _, lbl in STAGE_ORDER],
             [max(means[k], 0) for k, _ in STAGE_ORDER],
             f"Wall-clock per explanation by stage ({gpu}, sequential client)", "ms per explanation")
        nd = [(lbl, max(means[k], 0)) for k, lbl in STAGE_ORDER if k != "decode"]
        hbar(figs / "fig1b_stage_breakdown_excl_decode.png", [a for a, _ in nd], [b for _, b in nd],
             "Same, decode omitted (non-decode stages)", "ms per explanation", "{:,.2f}")
        md += ["![fig1](figures/fig1_stage_breakdown.png)", "",
               "![fig1b](figures/fig1b_stage_breakdown_excl_decode.png)", ""]
        ttft = [b["_ttft_ms"] for b in bd]
        ttft_c = [b["_ttft_client_ms"] for b in bd]
        tok50 = [b["_tok50_ms"] for b in bd if "_tok50_ms" in b]
        tpot_ts = [b["_tpot_tsderived_ms"] for b in bd if "_tpot_tsderived_ms" in b]
        gen = logs.get("timestamps", {}).get("gen_tps") or []
        rows = [
            ["TTFT, server (received → prefill done), mean / p95 (ms)", f"{mean(ttft):.1f} / {pct(ttft,.95):.1f}"],
            ["TTFT, client (embed start → prefill done), mean / p95 (ms)", f"{mean(ttft_c):.1f} / {pct(ttft_c,.95):.1f}"],
            [f"(server `prefill_finished_ts` − received = token {FORCE_STREAM_INTERVAL} arrival, mean ms)",
             f"{mean(tok50):.1f}" if tok50 else "-"],
        ]
        if step_ms:
            rows += [
                ["TPOT = decode step period, nsys, p50 / p95 (ms)", f"{tl['step_period_ms']:.2f} / {tl['step_period_p95_ms']:.2f}"],
                ["  of which GPU (CUDA-graph replay), p50 (ms)", f"{tl['step_replay_ms']:.2f}"],
                ["  of which host gap between steps, p50 (ms)", f"{tl['step_host_gap_ms']:.2f}"],
            ]
        rows += [
            ["TPOT from server stamps, tokens 50→end, mean (ms)", f"{mean(tpot_ts):.2f}" if tpot_ts else "-"],
            ["Server log gen throughput (tok/s, mean; includes inter-request idle)", f"{mean(gen):.1f}" if gen else "-"],
            [f"Weight bytes read per decode step ({wsrc}; embedding table excluded)", f"{wbytes/1e9:.2f} GB"],
            ["Spec DRAM bandwidth (spec)", f"{bw} GB/s" if bw else "unknown GPU"],
            ["Analytic floor = bytes ÷ spec bandwidth (ms/step)", f"{floor_ms:.2f}"],
        ]
        if step_ms and bw:
            rows += [["GPU step time ÷ floor", f"{tl['step_replay_ms']/floor_ms:.2f}x"],
                     ["Effective weight-read bandwidth = bytes ÷ GPU step time",
                      f"{wbytes/1e9/(tl['step_replay_ms']/1e3):,.0f} GB/s ({100*floor_ms/tl['step_replay_ms']:.0f}% of spec)"]]
        md += ["## Table 2: TTFT, TPOT, decode floor", "", md_table(["metric", "value"], rows), ""]
        tables["floor_ms"] = floor_ms
    else:
        missing.append("server timestamps (stage 5)")

    # ── py-spy
    # One file per process (pyspy_<proc>.speedscope.json); legacy single file too.
    ss_files = [p for p in sorted((run / "pyspy").glob("pyspy*.speedscope.json"))
                if "_native" not in p.name] if (run / "pyspy").exists() else []
    if ss_files:
        titles = read_process_titles(run / "pyspy" / "processes.txt")
        prof: dict[str, Counter] = defaultdict(Counter)
        file_title = {"pyspy_main": "main (http + tokenizer manager)",
                      "pyspy_scheduler": "sglang::scheduler", "pyspy_detokenizer": "sglang::detokenizer"}
        for f in ss_files:
            # Single-process files (no --subprocesses) name profiles 'Thread <tid> ...' only.
            dt = file_title.get(f.name.replace(".speedscope.json", ""))
            for proc, c in parse_speedscope(f, titles, default_title=dt).items():
                prof[proc].update(c)
        during = read_jsonl(run / "pyspy" / "client_during_pyspy.jsonl")
        n_expl_90s = None
        if during:
            span = during[-1]["wall_recv"] - during[0]["wall_send"]
            n_expl_90s = len(during) * 90.0 / span if span else None
        rows = []
        for proc, c in sorted(prof.items(), key=lambda kv: -sum(kv[1].values())):
            total = sum(c.values())
            for stage, sec in c.most_common():
                ms_per = sec * 1e3 / n_expl_90s if n_expl_90s else float("nan")
                rows.append([proc, stage, sec, f"{100*sec/total:.1f}%", ms_per])
        md += ["## CPU flame graph shares (py-spy, 90 s, 200 Hz, idle samples excluded)", "",
               "One py-spy per process (py-spy 0.4.4 segfaults with `--subprocesses` on this server). "
               "Rows are classified by leaf first (what the CPU is doing), then by the innermost SGLang "
               "stage function. ms/expl = active seconds ÷ explanations completed in the window. Caveats: "
               "py-spy pauses the process for every sample, which slowed requests (Table 5), so ms/expl "
               "overstates CPU-bound stages; use the shares and view 1 for magnitudes. "
               "`gpu_wait (stream synchronize)` is the scheduler blocked on the GPU, not CPU work; "
               "`recv_requests` at batch size 1 is mostly an idle busy-poll of the ZMQ socket. "
               "Threads of one process are summed.", "",
               md_table(["process", "stage (by function name)", "CPU s", "share in process", "ms / expl"], rows), ""]
        nat = sorted((run / "pyspy").glob("*_native.speedscope.json"))
        if nat:
            md += ["60 s `--native` captures (open at speedscope.app): "
                   + ", ".join(f"`pyspy/{p.name}`" for p in nat)
                   + ". If they were taken in blocking mode (no `--nonblocking` in session.log), the "
                   "scheduler capture stalled the server and is not representative.", ""]
    else:
        missing.append("py-spy flame graphs (stage 4)")

    # ── nsys timeline (stage 6)
    if tl:
        md += ["## View 2 / Figure 3: GPU timeline (nsys, CUDA graphs traced as one item)", "",
               md_table(["quantity", "value"], [
                   ["capture window (s)", tl["window_s"]],
                   ["GPU busy", f"{100*tl['busy_frac']:.1f}%"], ["GPU idle", f"{100*tl['idle_frac']:.1f}%"],
                   ["decode (CUDA-graph replays)", f"{100*tl['decode_frac']:.1f}%"],
                   ["prefill + other non-graph work", f"{100*tl['nongraph_frac']:.1f}%"],
                   ["graph launches (= decode steps)", tl["n_graph_launches"]],
                   ["decode step: GPU replay / period / host gap, p50 (ms)",
                    f"{tl.get('step_replay_ms', float('nan')):.2f} / {tl.get('step_period_ms', float('nan')):.2f} / "
                    f"{tl.get('step_host_gap_ms', float('nan')):.2f}"],
                   ["GPU idle between requests, p50 (ms)", f"{tl.get('between_request_gap_ms', float('nan')):.0f}"],
               ] + [[f"{k} during decode (all)", f"{v:.1f} ({tl['metrics_all'][k]:.1f})"]
                    for k, v in tl["metrics_decode"].items()]), ""]
        if not tl["metrics_decode"]:
            md += [f"No GPU metrics matched. Metric names present: {tl['metric_names'][:20]}", ""]
        labels = ["GPU busy %", "decode %", "prefill + other %"] + [f"{k} (decode)" for k in tl["metrics_decode"]]
        vals = [100 * tl["busy_frac"], 100 * tl["decode_frac"], 100 * tl["nongraph_frac"]] + list(tl["metrics_decode"].values())
        hbar(figs / "fig3_gpu_timeline.png", labels, vals,
             f"GPU timeline and device counters ({gpu})", "percent of capture window / of peak")
        md += ["![fig3](figures/fig3_gpu_timeline.png)", ""]
        tables["timeline"] = tl
    else:
        missing.append("nsys timeline (stage 6)")

    # ── nsys kernels (stage 7)
    kn_db = run / "nsys_kernels" / "nsys_kernels.sqlite"
    if kn_db.exists():
        con = sqlite3.connect(kn_db)
        ks = nsys_kernels(con)
        if ks:
            kt = kernel_table(ks)
            tot = sum(a["total_ns"] for a in kt)
            w = max(k["end"] for k in ks) - min(k["start"] for k in ks)
            md += ["## Table 4a: kernels by name (nsys, CUDA-graph nodes traced)", "",
                   f"{len(ks):,} kernels, {tot/1e9:.2f} s summed kernel time over a {w/1e9:.1f} s window "
                   f"({100*tot/w:.1f}% — compare GPU busy {100*tl['busy_frac']:.1f}% from stage 6)." if tl else
                   f"{len(ks):,} kernels, {tot/1e9:.2f} s summed kernel time over a {w/1e9:.1f} s window.", "",
                   md_table(["kernel", "phase", "class", "total ms", "share", "count", "avg µs", "regs/thread", "grid", "block"],
                            [[a["name"][:60], "decode" if a["decode"] else "non-graph", a["cls"], a["total_ns"] / 1e6,
                              f"{100*a['total_ns']/tot:.1f}%", a["count"], a["total_ns"] / a["count"] / 1e3,
                              a["regs"], a["grid"], a["block"]] for a in kt[:25]]), ""]
            cls = Counter()
            for a in kt:
                cls[a["cls"]] += a["total_ns"]
            md += ["Kernel-name classes (nsys): " + ", ".join(f"{c} {100*v/tot:.1f}%" for c, v in cls.most_common()), ""]
            tables["kernels"] = kt
    else:
        missing.append("nsys kernel table (stage 7)")

    # ── torch profiler layer attribution (stage 8)
    tdir = run / "torch_profiler" / "traces"
    traces = sorted(tdir.rglob("*.trace.json*")) if tdir.exists() else []
    if traces:
        rows = []
        for t in traces:
            phase = "DECODE" if "DECODE" in t.name else "EXTEND" if "EXTEND" in t.name else "all"
            r = torch_trace_layers(t)
            for c, us in sorted(r["by_class_us"].items(), key=lambda kv: -kv[1]):
                rows.append([phase, c, us / 1e3, f"{100*us/max(r['total_us'],1):.1f}%"])
            md_unl = f"{phase}: {r['n_kernels']} kernels, {r['unlinked']} not linked to a CPU op"
            missing.append(md_unl) if r["unlinked"] > 0.2 * max(r["n_kernels"], 1) else None
        md += ["## Table 4b: GPU time by layer type (torch profiler, CUDA graphs off)", "",
               "Linear layers classified by recorded weight shape (MLP 3584↔18944, attention projections "
               "3584→3584/512/4608, LM head 3584→vocab).", "",
               md_table(["phase", "layer type", "GPU ms", "share"], rows), ""]
    else:
        missing.append("torch profiler layer attribution (stage 8)")

    # ── Table 5: profiler overhead
    clean_s = tables.get("clean", {}).get("mean_s")
    ov = [("clean (reference)", run / "clean" / "clean_all.jsonl"),
          ("py-spy attached", run / "pyspy" / "client_during_pyspy.jsonl"),
          ("--enable-metrics", run / "timestamps" / "pass.jsonl"),
          ("nsys, graph-level", run / "nsys_timeline" / "pass.jsonl"),
          ("nsys, node-level", run / "nsys_kernels" / "pass.jsonl"),
          ("torch profiler active (no graphs)", run / "torch_profiler" / "during_profile.jsonl"),
          ("CUDA graphs off (no profiler)", run / "torch_profiler" / "nograph_pass.jsonl")]
    rows = []
    for lbl, p in ov:
        rs = read_jsonl(p)
        if rs:
            s = stats_of(rs)
            per_tok = mean([r["total_ms"] / max(r["meta_info"].get("completion_tokens", 1), 1) for r in rs])
            rows.append([lbl, s["n"], s["mean_s"], per_tok,
                         f"{100*(s['mean_s']/clean_s-1):+.1f}%" if clean_s else "-"])
    if rows:
        md += ["## Table 5: profiler overhead (vs clean passes)", "",
               "Note: nsys rows include requests outside the capture window; per-token ms normalises "
               "for output length.", "",
               md_table(["condition", "n", "mean s / expl", "ms / output token", "vs clean"], rows), ""]

    # ── Ranked cost list
    if bd:
        means = {k: mean([b[k] for b in bd]) for k, _ in STAGE_ORDER}
        tot = sum(means.values())
        md += ["## What costs time (ranked)", ""]
        for i, (k, v) in enumerate(sorted(means.items(), key=lambda kv: -kv[1]), 1):
            md.append(f"{i}. {dict(STAGE_ORDER)[k]}: {v:.1f} ms ({100*v/tot:.1f}%)")
        md.append("")

    if missing:
        md += ["## Missing / notes", ""] + [f"- {m}" for m in missing] + [""]
    out = "\n".join(md)
    (run / "summary.md").write_text(out)
    return out


def probe_gpu_metrics(sqlite: Path) -> None:
    con = sqlite3.connect(sqlite)
    mets = nsys_gpu_metrics(con)
    if not mets:
        print("GPU METRICS: none recorded (counters restricted, or unsupported on this GPU/nsys)")
        return
    pick = pick_metrics(mets)
    print(f"GPU METRICS: {len(mets)} metrics; picked {pick}")
    print("DRAM bandwidth available:", any("DRAM" in k for k in pick))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--probe-gpu-metrics")
    a = ap.parse_args()
    if a.probe_gpu_metrics:
        probe_gpu_metrics(Path(a.probe_gpu_metrics))
        return
    if not a.run:
        ap.error("give a results folder")
    print(analyze(Path(a.run)))


if __name__ == "__main__":
    sys.exit(main())
