"""Pure helpers for the vLLM batch benchmark (no GPU, no vLLM import).

Used by vllm_bench.py (in the vLLM environment) and analyze_vllm.py / the tests
(any environment with numpy).
"""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path

import numpy as np

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
N_TIMED = 1024              # vectors used by timed batches; the rest are held out
SMALL_BATCH_REQUESTS = 200  # batches up to 64 run enough batches for this many requests
LARGE_BATCHES = 3           # batches of 128 and above
BLOCK = 16                  # vLLM KV-cache block size (tokens)
MAX_TOKENS = 200
EXPLANATION_RE = re.compile(r"<explanation>\s*(.*?)\s*</explanation>", re.DOTALL)


# ── Workload order ──────────────────────────────────────────────────────────

def fixed_order(subset_order: np.ndarray, n_timed: int = N_TIMED) -> tuple[np.ndarray, np.ndarray]:
    """(timed, held_out) parquet row indices.

    Timed order: the seeded subset in `subset_order` (so position p < 200 is the
    baseline's request p), then the remaining rows in file order, `n_timed` in
    total. Rows beyond that are held out (cache priming only).
    """
    subset_order = np.asarray(subset_order)
    sub = np.flatnonzero(subset_order >= 0)
    sub = sub[np.argsort(subset_order[sub], kind="stable")]
    rest = np.flatnonzero(subset_order < 0)
    order = np.concatenate([sub, rest])
    assert len(order) > n_timed, f"need more than {n_timed} rows, have {len(order)}"
    return order[:n_timed], order[n_timed:]


def n_batches(batch_size: int) -> int:
    if batch_size <= 64:
        return math.ceil(SMALL_BATCH_REQUESTS / batch_size)
    return LARGE_BATCHES


def batch_positions(batch_size: int, batch_idx: int, n_timed: int = N_TIMED) -> list[int]:
    """Positions in the timed order for one batch; the cursor starts at 0 for every
    (batch size, pass) point and wraps at n_timed."""
    start = batch_idx * batch_size
    return [(start + i) % n_timed for i in range(batch_size)]


def expected_cached(prompt_len: int, inject_pos: int, block: int = BLOCK) -> int:
    """Prompt tokens a primed prefix cache can serve: the full blocks before the one
    holding the injected vector (and never the whole prompt)."""
    return min(inject_pos // block, (prompt_len - 1) // block) * block


# ── Per-request / per-batch records ─────────────────────────────────────────

def max_in_flight(intervals: list[tuple[float, float]]) -> int:
    """Largest number of overlapping [scheduled, last token] intervals."""
    ev = []
    for s, e in intervals:
        ev.append((s, 1))
        ev.append((e, -1))
    ev.sort(key=lambda x: (x[0], -x[1]))    # starts before ends at equal times
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def extract(text: str) -> tuple[str | None, bool]:
    m = EXPLANATION_RE.search(text)
    return (m.group(1).strip() if m else None), m is not None


def request_times(r: dict, mono_start: float, mono_end: float) -> dict:
    """Stage times (ms) of one request inside its batch.

    submit  = generate() call -> queued in the engine (input processing; in-process,
              takes the place of HTTP transport)
    queue   = queued -> scheduled
    prefill = scheduled -> first token
    decode  = first token -> last token
    after   = last token -> generate() returns (waiting for the rest of the batch,
              detokenization, output assembly)
    latency = generate() call -> last token
    """
    q, s, f, l = r["queued_ts"], r["scheduled_ts"], r["first_token_ts"], r["last_token_ts"]
    n = r["output_tokens"]
    return {
        "submit_ms": (q - mono_start) * 1e3,
        "queue_ms": (s - q) * 1e3,
        "prefill_ms": (f - s) * 1e3,
        "decode_ms": (l - f) * 1e3,
        "after_ms": (mono_end - l) * 1e3,
        "latency_s": l - mono_start,
        "ttft_ms": (f - mono_start) * 1e3,
        "tpot_ms": (l - f) * 1e3 / (n - 1) if n > 1 else float("nan"),
    }


def validate_batch(rows: list[dict], batch_size: int) -> dict:
    """The conditions every timed batch must satisfy (plan section 7)."""
    inflight = max_in_flight([(r["scheduled_ts"], r["last_token_ts"]) for r in rows])
    preempt = sum(r.get("num_preemptions") or 0 for r in rows)
    cached = sorted({r.get("cached_tokens") for r in rows}, key=lambda x: (x is None, x))
    reasons = []
    if len(rows) != batch_size:
        reasons.append(f"{len(rows)} outputs for batch {batch_size}")
    if inflight != batch_size:
        reasons.append(f"only {inflight} of {batch_size} in flight together")
    if preempt:
        reasons.append(f"{preempt} preemptions")
    if len(cached) != 1:
        reasons.append(f"cached tokens differ: {cached}")
    return {"max_in_flight": inflight, "preemptions": preempt, "cached_tokens": cached,
            "valid": not reasons, "invalid_reason": "; ".join(reasons)}


# ── Small I/O helpers ───────────────────────────────────────────────────────

def read_jsonl(p: Path) -> list[dict]:
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def parse_dmon_ts(path: Path) -> list[dict]:
    """`nvidia-smi dmon -o DT` rows as dicts with `t` (unix time, local tz) and
    float columns (sm, mem, pwr, fb, ...)."""
    cols, out = None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith("#"):
            if cols is None and "gpu" in line:
                cols = line.lstrip("#").split()
            continue
        parts = line.split()
        if cols is None or len(parts) != len(cols):
            continue
        try:
            t = time.mktime(time.strptime(parts[0] + parts[1], "%Y%m%d%H:%M:%S"))
        except ValueError:
            continue
        row = {"t": t}
        for c, v in zip(cols[2:], parts[2:]):
            try:
                row[c] = float(v)
            except ValueError:
                pass
        out.append(row)
    return out


def dmon_in_windows(samples: list[dict], windows: list[tuple[float, float]],
                    cols=("sm", "mem", "pwr")) -> dict:
    """Mean of dmon columns over samples inside any [start, end] window. A 1 s
    sample stamped t covers roughly (t-1, t], so it counts when that whole second
    lies inside a window; windows shorter than that get the nearest inner sample."""
    picked = [s for s in samples
              if any(a <= s["t"] - 1.0 and s["t"] <= b for a, b in windows)]
    out = {"n": len(picked)}
    for c in cols:
        v = [s[c] for s in picked if c in s]
        out[c] = sum(v) / len(v) if v else float("nan")
    return out


# ── Engine log ──────────────────────────────────────────────────────────────

KV_TOKENS_RE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")
KV_MEM_RE = re.compile(r"Available KV cache memory: ([\d.]+) GiB")
MODEL_MEM_RE = re.compile(r"Model loading took ([\d.]+) GiB")
GRAPH_RE = re.compile(r"Graph capturing finished in ([\d.]+) secs, took ([\d.]+) GiB")
DTYPE_RE = re.compile(r"dtype=torch\.(\w+)")
CAPTURE_SIZES_RE = re.compile(r"'cudagraph_capture_sizes': \[([\d, ]*)\]")
DECODE_SIZES_RE = re.compile(r"'decode_cudagraph_capture_request_sizes': \[([\d, ]*)\]")
KV_BLOCKS_RE = re.compile(r"Extended KV cache to (\d+) blocks")
PEAK_ACT_RE = re.compile(r"([\d.]+) GiB for peak activation")
INT8_KERNEL_RE = re.compile(r"Selected (\w+) for (\w*Int8\w*)")


def parse_engine_log(text: str) -> dict:
    """What the plan asks to read from the start-up log."""
    out: dict = {}
    if m := KV_TOKENS_RE.search(text):
        out["kv_cache_tokens"] = int(m.group(1).replace(",", ""))
    if m := KV_MEM_RE.search(text):
        out["kv_cache_gib"] = float(m.group(1))
    if m := MODEL_MEM_RE.search(text):
        out["model_gib"] = float(m.group(1))
    if m := GRAPH_RE.search(text):
        out["graph_capture_s"], out["graph_gib"] = float(m.group(1)), float(m.group(2))
    if m := DTYPE_RE.search(text):
        out["dtype"] = m.group(1)
    for key, rx in (("cudagraph_capture_sizes", CAPTURE_SIZES_RE),
                    ("decode_cudagraph_request_sizes", DECODE_SIZES_RE)):
        if m := rx.search(text):
            out[key] = [int(x) for x in m.group(1).replace(" ", "").split(",") if x]
    if m := KV_BLOCKS_RE.search(text):
        out["kv_blocks"] = int(m.group(1))
        if out.get("kv_cache_tokens"):
            out["block_size"] = out["kv_cache_tokens"] // out["kv_blocks"]
    if m := PEAK_ACT_RE.search(text):
        out["peak_activation_gib"] = float(m.group(1))
    if m := INT8_KERNEL_RE.search(text):
        out["int8_kernel"] = m.group(1)
    out["cudagraph_setting_deprecated_warning"] = "max_cudagraph_capture_size are deprecated" in text
    return out


# ── Vectors and prompt embeddings ───────────────────────────────────────────

def load_vectors(parquet: str | Path) -> tuple[np.ndarray, dict]:
    """All rows: ([n, d] float32, {column: numpy array / list})."""
    import pyarrow.parquet as pq
    t = pq.read_table(parquet)
    vecs = (t.column("activation_vector").combine_chunks().flatten()
            .to_numpy(zero_copy_only=False).astype(np.float32).reshape(t.num_rows, -1))
    meta = {"subset_order": t.column("subset_order").to_numpy(),
            "doc_id": t.column("doc_id").to_pylist(),
            "position": t.column("position").to_pylist(),
            "token_text": t.column("token_text").to_pylist()}
    return vecs, meta


def build_prompts(base, inject_pos: int, vectors: np.ndarray, scale: float, normalize,
                  dtype=None) -> list:
    """One [T, d] prompt-embedding tensor per vector: a copy of `base` with row
    `inject_pos` overwritten by normalize(vector, scale). `normalize` is the
    released nla_inference.normalize_activation. Each prompt owns its memory."""
    import torch
    v = normalize(torch.as_tensor(np.ascontiguousarray(vectors)).float(), scale)
    assert torch.isfinite(v).all(), "activation has NaN/Inf"
    if dtype is not None:
        base, v = base.to(dtype), v.to(dtype)
    out = []
    for i in range(v.shape[0]):
        e = base.clone()
        e[inject_pos] = v[i]
        out.append(e)
    return out


# ── Greedy comparison (check 2) ─────────────────────────────────────────────

def _dlogprob(x: dict, y: dict) -> float:
    """Largest |logprob difference| over the tokens both top-k lists contain."""
    common = set(x) & set(y)
    return max((abs(x[t] - y[t]) for t in common), default=float("inf"))


def _first_divergence(x: list[int], y: list[int]) -> int | None:
    for i, (p, q) in enumerate(zip(x, y)):
        if p != q:
            return i
    return None if len(x) == len(y) else min(len(x), len(y))


def compare_greedy(a: dict, b: dict, c: dict, near_tie: float = 0.25) -> dict:
    """a: uncached, alone; b: cached prefix, alone; c: uncached, other batch shape.
    Each has token_ids, cached, logprobs (per step: {token id: logprob}, top-k).

    Until two greedy runs diverge they are conditioned on the same tokens, so their
    logprobs are comparable step by step; `max_dlogprob_*` is the largest difference
    over those steps. A divergence is a near tie if, at that step, run a's top two
    logprobs are within `near_tie` nats."""
    out = {"cached_tokens": [a["cached"], b["cached"], c["cached"]]}
    for name, o in (("cached", b), ("uncached_batch", c)):
        div = _first_divergence(a["token_ids"], o["token_ids"])
        n = div if div is not None else min(len(a["logprobs"]), len(o["logprobs"]))
        steps = [_dlogprob(a["logprobs"][i], o["logprobs"][i])
                 for i in range(min(n + 1, len(a["logprobs"]), len(o["logprobs"])))]
        gap = None
        if div is not None and div < len(a["logprobs"]):
            top = sorted(a["logprobs"][div].values(), reverse=True)
            gap = top[0] - top[1] if len(top) > 1 else float("inf")
        out[f"first_divergence_{name}"] = div
        out[f"first_token_dlogprob_{name}"] = steps[0] if steps else float("inf")
        out[f"max_dlogprob_{name}"] = max(steps) if steps else float("inf")
        out[f"top2_gap_at_divergence_{name}"] = gap
        out[f"divergence_is_near_tie_{name}"] = div is None or (gap is not None and gap <= near_tie)
    return out
