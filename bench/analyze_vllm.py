#!/usr/bin/env python3
"""Summary for a vLLM session (bench/run_vllm_session.sh): summary.md + figures.

  .venv/bin/python bench/analyze_vllm.py bench/results/<run> [--baseline bench/results/<sglang run>]
  .venv/bin/python bench/analyze_vllm.py --kernel-check <trace dir>     # int8 GEMM check

summary.md leads with the comparison table (same columns for the SGLang baseline
and every vLLM batch size and precision), then reconstruction quality, kernel
tables, and the list of deviations from the plan.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402
import vllm_lib as L  # noqa: E402

GFLOP_PER_POSITION = 14.14      # estimate: 2 x the weights outside the embedding table
BF16_PEAK_TFLOPS = 312.0        # A100 Tensor Core peak, bf16/fp16
INT8_PEAK_TOPS = 624.0          # A100 Tensor Core peak, int8
N_PROJ = A.EXPLANATIONS_FOR_PROJECTION
NA = "n/a"
PLANNED_CACHED = 96


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def fmt(v, nd=None) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if v != v:
        return ""
    if nd is not None:
        return f"{v:,.{nd}f}"
    a = abs(v)
    return f"{v:,.3f}" if a < 10 else f"{v:,.2f}" if a < 100 else f"{v:,.1f}" if a < 1000 else f"{v:,.0f}"


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


# ── Sweep points ────────────────────────────────────────────────────────────

def load_sweep(d: Path) -> tuple[list[dict], list[dict]]:
    """(requests, batches) of one sweep folder (pass*.jsonl + batches.jsonl)."""
    reqs = []
    for p in sorted(d.glob("pass*.jsonl")):
        reqs += L.read_jsonl(p)
    return reqs, L.read_jsonl(d / "batches.jsonl")


def point_stats(reqs: list[dict], batches: list[dict], dmon: list[dict]) -> dict:
    """All section-9 metrics for one (precision, batch size) point over its passes.
    Batches that fail the validity conditions are left out and counted."""
    B = batches[0]["batch_size"]
    key = lambda x: (x["pass"], x["batch_idx"])  # noqa: E731
    good = {key(b): b for b in batches if b.get("valid")}
    bad = [b for b in batches if not b.get("valid")]
    rq = [r for r in reqs if key(r) in good]
    out = {"batch_size": B, "n_batches": len(batches), "n_invalid": len(bad),
           "invalid_reasons": sorted({b.get("invalid_reason", "") for b in bad}),
           "n_requests": len(rq)}
    if not rq:
        out["valid"] = False
        return out
    out["valid"] = True
    gb = list(good.values())
    gen = sum(b["generate_s"] for b in gb)
    build = sum(b["build_ms"] for b in gb) / 1e3
    n = len(rq)
    toks = [r["output_tokens"] for r in rq]
    times = [L.request_times(r, good[key(r)]["mono_start"], good[key(r)]["mono_end"]) for r in rq]
    col = lambda k: [t[k] for t in times]  # noqa: E731
    prompt = [r["prompt_tokens"] for r in rq if r.get("prompt_tokens") is not None]
    cached = [r["cached_tokens"] or 0 for r in rq]
    uncached = sum((r.get("prompt_tokens") or 0) - (r["cached_tokens"] or 0) for r in rq)
    positions_s = (uncached + sum(toks)) / gen
    per_pass = defaultdict(lambda: [0, 0.0])
    for b in gb:
        per_pass[b["pass"]][0] += b["batch_size"]
        per_pass[b["pass"]][1] += b["generate_s"]
    pp = [c / s for c, s in per_pass.values()]
    steps = defaultdict(set)
    for r in rq:
        steps[key(r)].add(r["scheduled_ts"])
    g = L.dmon_in_windows(dmon, [(b["wall_start"], b["wall_end"]) for b in gb]) if dmon else {"n": 0}
    out.update(
        expl_s=n / gen, expl_s_incl_build=n / (gen + build), tok_s=sum(toks) / gen,
        gpu_hours=N_PROJ / (n / (gen + build)) / 3600,
        lat_mean=mean(col("latency_s")), lat_p50=A.pct(col("latency_s"), .5),
        lat_p95=A.pct(col("latency_s"), .95), batch_s=mean([b["generate_s"] for b in gb]),
        ttft_mean=mean([r["first_token_latency"] * 1e3 for r in rq]),
        ttft_p95=A.pct([r["first_token_latency"] * 1e3 for r in rq], .95),
        ttft_call_mean=mean(col("ttft_ms")),
        tpot_p50=A.pct([t for t in col("tpot_ms") if t == t], .5),
        tpot_p95=A.pct([t for t in col("tpot_ms") if t == t], .95),
        tok_mean=mean(toks), tok_p95=A.pct(toks, .95),
        cap_share=sum(r["finish_reason"] == "length" for r in rq) / n,
        tags=sum(r["has_tags"] for r in rq) / n,
        ends_eos=sum(r.get("last_token_id") == 151645 for r in rq) / n,
        prompt_tokens=mean(prompt), cached_tokens=mean(cached),
        cached_set=sorted(set(cached)),
        build_ms=build * 1e3 / n, submit_ms=mean(col("submit_ms")), queue_ms=mean(col("queue_ms")),
        prefill_ms=mean(col("prefill_ms")), decode_ms=mean(col("decode_ms")),
        after_ms=mean(col("after_ms")),
        sm=g.get("sm"), mem=g.get("mem"), pwr=g.get("pwr"), dmon_n=g["n"],
        positions_s=positions_s,
        bf16_share=positions_s * GFLOP_PER_POSITION / (BF16_PEAK_TFLOPS * 1e3),
        int8_share=positions_s * GFLOP_PER_POSITION / (INT8_PEAK_TOPS * 1e3),
        in_flight=min(b["max_in_flight"] for b in gb),
        preemptions=sum(b["preemptions"] for b in gb),
        spread=(max(pp) - min(pp)) / mean(pp) if len(pp) > 1 else float("nan"),
        n_passes=len(pp), admit_steps=mean([len(s) for s in steps.values()]),
    )
    return out


def sweep_points(d: Path, dmon: list[dict]) -> list[dict]:
    reqs, batches = load_sweep(d)
    by_b = defaultdict(lambda: ([], []))
    for r in reqs:
        by_b[r["batch_size"]][0].append(r)
    for b in batches:
        by_b[b["batch_size"]][1].append(b)
    return [point_stats(rq, bt, dmon) for _, (rq, bt) in sorted(by_b.items()) if bt]


# ── SGLang baseline, same columns ───────────────────────────────────────────

def _md_cell(text: str, label: str) -> float | None:
    """Number in the first value cell of the summary.md table row starting with `label`."""
    m = re.search(r"^\|\s*" + re.escape(label) + r"[^|]*\|\s*([\d.,]+)", text, re.M)
    return float(m.group(1).replace(",", "")) if m else None


def baseline_stats(base: Path) -> dict | None:
    """Baseline row. Recomputed from clean/pass*.jsonl and dmon_clean.txt where the
    raw files exist; cells listed in `copied` come from the baseline's summary.md."""
    if not base or not base.exists():
        return None
    md = (base / "summary.md").read_text() if (base / "summary.md").exists() else ""
    rows, wins = [], []
    for p in sorted((base / "clean").glob("pass[0-9]*.jsonl")):
        r = A.read_jsonl(p)
        rows += r
        if r:
            wins.append((r[0]["wall_send"], r[-1]["wall_recv"]))
    out: dict = {"batch_size": 1, "copied": [], "valid": True, "label": "SGLang 0.5.6 baseline"}
    cp = out["copied"]
    if rows:
        n = len(rows)
        span = sum(b - a for a, b in wins)
        tot = [r["total_ms"] / 1e3 for r in rows]
        toks = [r["meta_info"].get("completion_tokens", 0) for r in rows]
        gen = sum(r["http_ms"] + r["serialize_ms"] + r["parse_ms"] + r["extract_ms"] for r in rows) / 1e3
        pp = [len(A.read_jsonl(p)) / (w[1] - w[0])
              for p, w in zip(sorted((base / "clean").glob("pass[0-9]*.jsonl")), wins)]
        prompt = mean([r["meta_info"].get("prompt_tokens") for r in rows])
        cached = mean([r["meta_info"].get("cached_tokens") or 0 for r in rows])
        positions_s = (sum(toks) + (prompt - cached) * n) / span
        out.update(
            n_requests=n, expl_s=n / gen, expl_s_incl_build=n / span, tok_s=sum(toks) / span,
            gpu_hours=N_PROJ / (n / span) / 3600,
            lat_mean=mean(tot), lat_p50=A.pct(tot, .5), lat_p95=A.pct(tot, .95), batch_s=mean(tot),
            tok_mean=mean(toks), tok_p95=A.pct(toks, .95),
            cap_share=sum(t >= A.MAX_NEW_TOKENS for t in toks) / n,
            tags=sum(r["has_tags"] for r in rows) / n, prompt_tokens=prompt, cached_tokens=cached,
            build_ms=mean([r["embed_ms"] for r in rows]), positions_s=positions_s,
            bf16_share=positions_s * GFLOP_PER_POSITION / (BF16_PEAK_TFLOPS * 1e3),
            int8_share=positions_s * GFLOP_PER_POSITION / (INT8_PEAK_TOPS * 1e3),
            spread=(max(pp) - min(pp)) / mean(pp), n_passes=len(pp), preemptions=None,
            n_batches=n, n_invalid=0)
        if (base / "dmon_clean.txt").exists():
            g = L.dmon_in_windows(L.parse_dmon_ts(base / "dmon_clean.txt"), wins)
            out.update(sm=g["sm"], mem=g["mem"], pwr=g["pwr"], dmon_n=g["n"])
    else:   # raw files gone: everything from summary.md
        m = re.search(r"\*\*([\d.]+) s per explanation\*\* \(p50 ([\d.]+), p95 ([\d.]+)\); \*\*([\d.]+) explanations/s", md)
        if not m:
            return None
        lat, p50, p95, eps = map(float, m.groups())
        tm = re.search(r"mean ([\d.]+), p95 ([\d.]+), ([\d.]+)% hit", md)
        out.update(expl_s_incl_build=eps, lat_mean=lat, lat_p50=p50, lat_p95=p95, batch_s=lat,
                   gpu_hours=N_PROJ * lat / 3600, tok_mean=float(tm.group(1)) if tm else None,
                   tok_p95=float(tm.group(2)) if tm else None)
        cp += ["throughput", "latency", "output"]
    # Stage split and per-token times need the server-timestamp and nsys stages.
    g = lambda label: _md_cell(md, label)  # noqa: E731
    parts = {
        "transport_ms": ["Client: JSON serialization", "HTTP transfer + FastAPI parse/validation",
                         "Tokenizer manager + IPC send"],
        "queue_ms": ["Scheduler: queue + batch/tensor build"],
        "prefill_ms": ["Prefill"], "decode_ms": ["Decode"],
        "after_ms": ["Scheduler: unattributed residual", "Detokenize + response return",
                     "Client: JSON parse + extract"],
    }
    for k, labels in parts.items():
        vals = [g(lb) for lb in labels]
        if all(v is not None for v in vals):
            out[k] = sum(vals)
            cp.append(k)
    m = re.search(r"TTFT, client[^|]*\|\s*([\d.]+) / ([\d.]+)", md)
    if m:
        out["ttft_mean"], out["ttft_p95"] = float(m.group(1)), float(m.group(2))
        cp.append("ttft")
    m = re.search(r"TPOT = decode step period[^|]*\|\s*([\d.]+) / ([\d.]+)", md)
    if m:
        out["tpot_p50"], out["tpot_p95"] = float(m.group(1)), float(m.group(2))
        cp.append("tpot")
    out["in_flight"] = 1
    return out


# ── Comparison tables (one row per configuration, same columns) ─────────────

def comparison_tables(base: dict | None, sweeps: dict[str, list[dict]]) -> str:
    rows = []
    if base:
        rows.append(("SGLang 0.5.6, HTTP, sequential", base))
    for prec, pts in sweeps.items():
        for p in pts:
            rows.append((f"vLLM {prec}, batch {p['batch_size']:,}", p))
    c = set(base.get("copied", [])) if base else set()

    def cell(p, k, nd=None, scale=1.0, mark=None):
        if not p.get("valid", True):
            return "invalid"
        v = p.get(k)
        if v is None or (isinstance(v, float) and v != v):
            return ""
        s = fmt(v if scale == 1.0 else v * scale, nd)
        return s + "†" if (p is base and mark and mark in c) else s

    def pctc(p, k):
        return cell(p, k, 1, 100.0)

    def transport(p):
        if p is base:
            return cell(p, "transport_ms", 1, mark="transport_ms")
        return cell(p, "submit_ms", 2)

    md = []
    md.append("### Throughput\n")
    md.append(table(
        ["configuration", "explanations/s (engine call)", "explanations/s (incl. prompt building)",
         "output tokens/s", f"GPU-hours per {N_PROJ:,} explanations"],
        [[n, cell(p, "expl_s"), cell(p, "expl_s_incl_build"), cell(p, "tok_s"), cell(p, "gpu_hours")]
         for n, p in rows]))
    md.append("\n### Latency\n")
    md.append(table(
        ["configuration", "s / explanation mean", "p50", "p95", "s / batch",
         "time to first token ms, mean", "p95", "time per output token ms, p50", "p95"],
        [[n, cell(p, "lat_mean"), cell(p, "lat_p50"), cell(p, "lat_p95"), cell(p, "batch_s"),
          cell(p, "ttft_mean", 1, mark="ttft"), cell(p, "ttft_p95", 1, mark="ttft"),
          cell(p, "tpot_p50", 2, mark="tpot"), cell(p, "tpot_p95", 2, mark="tpot")] for n, p in rows]))
    md.append("\n### Output\n")
    md.append(table(
        ["configuration", "tokens / explanation mean", "p95", "at 200-token cap %", "with tags %",
         "prompt tokens", "prompt tokens from cache"],
        [[n, cell(p, "tok_mean", 1), cell(p, "tok_p95", 0), pctc(p, "cap_share"), pctc(p, "tags"),
          cell(p, "prompt_tokens", 0), cell(p, "cached_tokens", 0)] for n, p in rows]))
    md.append("\n### Where time goes (ms per explanation, mean over requests)\n")
    md.append(table(
        ["configuration", "prompt building", "transport", "queue", "prefill", "decode",
         "after last token"],
        [[n, cell(p, "build_ms", 2), transport(p), cell(p, "queue_ms", 2, mark="queue_ms"),
          cell(p, "prefill_ms", 1, mark="prefill_ms"), cell(p, "decode_ms", 1, mark="decode_ms"),
          cell(p, "after_ms", 1, mark="after_ms")] for n, p in rows]))
    md.append("\n### GPU (`nvidia-smi dmon`, 1 s samples inside the batch windows)\n")
    md.append(table(
        ["configuration", "SM utilization %", "memory activity %", "power W", "samples"],
        [[n, cell(p, "sm", 1), cell(p, "mem", 1), cell(p, "pwr", 0), cell(p, "dmon_n")]
         for n, p in rows]))
    md.append("\n### Arithmetic use\n")
    md.append(table(
        ["configuration", "positions/s", "TFLOP/s (x 14.14 GFLOP)", "% of 312 TFLOPS (bf16 peak)",
         "% of 624 TOPS (int8 peak)"],
        [[n, cell(p, "positions_s", 0), cell(p, "positions_s", 2, GFLOP_PER_POSITION / 1e3),
          cell(p, "bf16_share", 2, 100.0), cell(p, "int8_share", 2, 100.0)] for n, p in rows]))
    md.append("\n### Checks\n")
    md.append(table(
        ["configuration", "requests timed", "requests in flight (min over batches)", "preemptions",
         "steps to admit a batch", "pass-to-pass spread %", "invalid batches"],
        [[n, cell(p, "n_requests"), cell(p, "in_flight"), cell(p, "preemptions"),
          cell(p, "admit_steps", 1), pctc(p, "spread"),
          f"{p.get('n_invalid', 0)} of {p.get('n_batches', 0)}"] for n, p in rows]))
    return "\n".join(md)


# ── Reconstruction quality ──────────────────────────────────────────────────

def fve(pred: np.ndarray, gold: np.ndarray, scale: float) -> float:
    """Released formula (docs/inference.md): both normalized to mse_scale, the mean
    of the normalized golds left un-normalized."""
    gold_n = gold / np.linalg.norm(gold, axis=-1, keepdims=True) * scale
    pred_n = pred / np.linalg.norm(pred, axis=-1, keepdims=True) * scale
    mu = gold_n.mean(axis=0)
    return float(1 - ((pred_n - gold_n) ** 2).mean() / ((gold_n - mu) ** 2).mean())


def cos_mse(pred: np.ndarray, gold: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    gold_n = gold / np.linalg.norm(gold, axis=-1, keepdims=True) * scale
    pred_n = pred / np.linalg.norm(pred, axis=-1, keepdims=True) * scale
    cos = (pred_n * gold_n).sum(-1) / (np.linalg.norm(pred_n, axis=-1) * np.linalg.norm(gold_n, axis=-1))
    return cos, ((pred_n - gold_n) ** 2).mean(-1)


def paired_bootstrap(a: list[np.ndarray], b: list[np.ndarray], gold: np.ndarray, scale: float,
                     n_boot: int = 2000, seed: int = 0) -> dict:
    """b minus a for mean cosine, mean MSE and FVE, with a 95% percentile interval
    from resampling the vectors (rows) with replacement. a and b are lists of
    prediction arrays [n, d] (one per sampling seed) aligned with gold [n, d]."""
    rng = np.random.default_rng(seed)
    n = gold.shape[0]
    ca = np.mean([cos_mse(p, gold, scale)[0] for p in a], axis=0)
    cb = np.mean([cos_mse(p, gold, scale)[0] for p in b], axis=0)
    ma = np.mean([cos_mse(p, gold, scale)[1] for p in a], axis=0)
    mb = np.mean([cos_mse(p, gold, scale)[1] for p in b], axis=0)
    # FVE pieces per vector, so a resample is a sum over rows.
    gold_n = gold / np.linalg.norm(gold, axis=-1, keepdims=True) * scale

    def fve_idx(idx):
        g = gold_n[idx]
        den = ((g - g.mean(0)) ** 2).mean()
        return 1 - ma[idx].mean() / den, 1 - mb[idx].mean() / den

    fa, fb = fve_idx(np.arange(n))
    d_cos, d_mse, d_fve = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d_cos.append(cb[idx].mean() - ca[idx].mean())
        d_mse.append(mb[idx].mean() - ma[idx].mean())
        x, y = fve_idx(idx)
        d_fve.append(y - x)
    ci = lambda xs: (float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5)))  # noqa: E731
    return {"cos": float(cb.mean() - ca.mean()), "cos_ci": ci(d_cos),
            "mse": float(mb.mean() - ma.mean()), "mse_ci": ci(d_mse),
            "fve": float(fb - fa), "fve_ci": ci(d_fve), "n": n}


def quality_section(run: Path) -> tuple[str, dict]:
    q = run / "quality"
    if not (q / "preds.npz").exists():
        return "Not available: the AR scoring stage did not produce `quality/preds.npz`.\n", {}
    z = np.load(q / "preds.npz")
    scale, gold = float(z["mse_scale"]), z["gold"]
    scores = L.read_jsonl(q / "scores.jsonl")
    sets = sorted(k[6:] for k in z.files if k.startswith("pred__"))
    info, rows = {}, []
    for s in sets:
        pred, pos = z[f"pred__{s}"], z[f"rows__{s}"]
        sc = [x for x in scores if x["set"] == s]
        info[s] = {"pred": pred, "rows": pos}
        rows.append([s, len(pos), mean([x["cos"] for x in sc]), mean([x["mse"] for x in sc]),
                     fve(pred, gold[pos], scale),
                     f"{100 * mean([x['has_tags'] for x in sc]):.1f}"])
    md = [table(["explanations", "n", "mean cosine", "mean direction MSE", "FVE", "with tags %"], rows), ""]
    md.append("Cosine and MSE come from the released `NLACritic.score`; FVE uses the released formula "
              "(both vectors normalized to `mse_scale`, mean of the normalized golds left "
              "un-normalized) over the 200-vector subset. The released FVE of 0.752 was measured "
              "on the authors' data and is context, not a target.\n")

    def full(s):   # predictions in subset order, only if all 200 are there
        if s not in info or len(info[s]["rows"]) != 200:
            return None
        o = np.argsort(info[s]["rows"])
        return info[s]["pred"][o] if (info[s]["rows"][o] == np.arange(200)).all() else None

    P = {s: full(s) for s in sets}
    comps = []

    def add(name, a, b):
        if all(P.get(x) is not None for x in a + b):
            r = paired_bootstrap([P[x] for x in a], [P[x] for x in b], gold, scale)
            comps.append((name, r))

    add("int8 − bf16 (both seeds averaged)", ["bf16_seed1", "bf16_seed2"], ["int8_seed1", "int8_seed2"])
    add("sampling noise: bf16 seed 2 − seed 1", ["bf16_seed1"], ["bf16_seed2"])
    add("sampling noise: int8 seed 2 − seed 1", ["int8_seed1"], ["int8_seed2"])
    add("vLLM bf16 (both seeds) − SGLang", ["sglang"], ["bf16_seed1", "bf16_seed2"])
    if comps:
        iv = lambda r, k: f"{r[k]:+.4f} [{r[k + '_ci'][0]:+.4f}, {r[k + '_ci'][1]:+.4f}]"  # noqa: E731
        md.append(table(["difference", "mean cosine", "mean direction MSE", "FVE"],
                        [[n, iv(r, "cos"), iv(r, "mse"), iv(r, "fve")] for n, r in comps]))
        md.append("\nIntervals: 95% paired bootstrap over the 200 vectors (2,000 resamples). "
                  "A difference whose interval includes 0, or that is no larger than the "
                  "seed-to-seed rows, is within sampling noise.\n")
    return "\n".join(md), dict(comps)


# ── Kernel traces ───────────────────────────────────────────────────────────
INT8_GEMM_RE = re.compile(r"(cutlass.*gemm.*signed char|i8816gemm|gemm.*_s8_|int8.*gemm|gemm.*int8)", re.I | re.S)
BF16_GEMM_RE = re.compile(r"(bf16.*gemm|gemm.*bf16|ampere_bf16|cutlass.*gemm.*bfloat16)", re.I | re.S)
VLLM_KERNELS = [   # vLLM / FlashAttention / Triton names, checked before analyze.classify_kernel
    # Activation quantization (bf16 -> int8 per token), alone or fused by torch.compile
    # with the preceding norm / activation.
    ("activation quantization", re.compile(r"(scaled_int8_quant|int8_quant|quant_kernel)", re.I)),
    ("attention", re.compile(r"(flash_attn|flash_fwd|unified_attention|paged_attention|reshape_and_cache|fmha)", re.I)),
    ("gemm int8", INT8_GEMM_RE),
    ("gemm bf16", BF16_GEMM_RE),
    ("sampling", re.compile(r"(sampl|topk|top_k|top_p|argmax|softmax|multinomial|exponential|gumbel|sort|cumsum)", re.I)),
    ("norms/elementwise", re.compile(r"(triton|rms_norm|silu|act_and_mul|rotary|_apply_prompt_embeds)", re.I)),
]


def classify_kernel(name: str) -> str:
    """analyze.classify_kernel extended for the kernels vLLM runs. GEMM kernels are
    split by operand type so an int8 checkpoint that silently ran bf16 GEMMs shows."""
    for cls, rx in VLLM_KERNELS:
        if rx.search(name):
            return cls
    c = A.classify_kernel(name)
    return "gemm other" if c == "gemm (unattributed)" else c


def session_epoch_ns(con) -> int | None:
    if "TARGET_INFO_SESSION_START_TIME" not in A._tables(con):
        return None
    r = con.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()
    return int(r[0]) if r else None


def phase_windows(con, phases: list[dict]) -> list[tuple[int, int, int]]:
    """(batch size, start ns, end ns) of each benchmark phase on the trace's clock."""
    e0 = session_epoch_ns(con)
    if e0 is None:
        return []
    return [(p["batch_size"], int(p["wall_start"] * 1e9) - e0, int(p["wall_end"] * 1e9) - e0)
            for p in phases]


def kernels_in(ks: list[dict], t0: int, t1: int) -> list[dict]:
    return [k for k in ks if k["start"] >= t0 and k["end"] <= t1]


def phase_kernel_stats(ks: list[dict]) -> dict:
    tot = sum(k["end"] - k["start"] for k in ks)
    by_cls: dict[str, int] = defaultdict(int)
    by_name: dict[str, list] = {}
    for k in ks:
        full = k["full"] or k["name"]
        c = classify_kernel(full)
        by_cls[c] += k["end"] - k["start"]
        a = by_name.setdefault(k["name"], [0, 0, c, full])
        a[0] += k["end"] - k["start"]
        a[1] += 1
    top = sorted(by_name.items(), key=lambda kv: -kv[1][0])
    return {"n": len(ks), "total_ms": tot / 1e6,
            "classes": {c: v / tot for c, v in sorted(by_cls.items(), key=lambda kv: -kv[1])} if tot else {},
            "top": [dict(name=n, ms=v[0] / 1e6, share=v[0] / tot, count=v[1], cls=v[2], full=v[3])
                    for n, v in top[:12]]}


def trace_tables(d: Path) -> tuple[str, dict]:
    """Per-phase kernel classes (node trace) or GPU-busy / counters (graph trace)."""
    sq = next(iter(sorted(d.glob("*.sqlite"))), None)
    phases = L.read_jsonl(d / "phases.jsonl")
    if sq is None or not phases:
        return f"`{d.name}`: no trace ({'no sqlite export' if sq is None else 'no phases'}).\n", {}
    con = sqlite3.connect(sq)
    ks = A.nsys_kernels(con)
    graphs = sorted(A.nsys_graph_trace(con))
    other = A.nsys_other_activity(con)
    mets = A.nsys_gpu_metrics(con)
    pick = A.pick_metrics(mets)
    cap0 = min([k["start"] for k in ks] + [g[0] for g in graphs] + [0])
    cap1 = max([k["end"] for k in ks] + [g[1] for g in graphs] + [0])
    md, res = [], {}
    for B, t0, t1 in phase_windows(con, phases):
        a, b = max(t0, cap0), min(t1, cap1)
        if b - a < 2e9:
            md.append(f"- batch {B:,}: phase outside the capture window "
                      f"({max(0, b - a) / 1e9:.1f} s overlap); skipped")
            continue
        kk = kernels_in(ks, a, b)
        gg = [g for g in graphs if g[0] >= a and g[1] <= b]
        oo = [o for o in other if o[0] >= a and o[1] <= b]
        st = phase_kernel_stats(kk)
        busy = A._union_len([(k["start"], k["end"]) for k in kk] + gg + oo) / (b - a)
        st.update(batch_size=B, window_s=(b - a) / 1e9, clipped=(b - a) < 0.9 * (t1 - t0), busy=busy,
                  n_graphs=len(gg),
                  graph_ms_p50=float(np.median([(e - s) / 1e6 for s, e in gg])) if gg else None,
                  metrics={lb: mean([v for ts, v in mets[nm] if a <= ts <= b]) for lb, nm in pick.items()})
        res[B] = st
    graph_mode = any(st["n_graphs"] for st in res.values())
    if graph_mode:
        md.append("Kernels inside a replayed graph are not listed one by one in this mode, so no "
                  "kernel-class split is given here (see the node trace); GPU busy counts graph "
                  "replays plus the kernels outside them.\n")
    elif any(st["n"] for st in res.values()):   # node trace: kernel classes and names
        classes = sorted({c for st in res.values() for c in st["classes"]},
                         key=lambda c: -max(st["classes"].get(c, 0) for st in res.values()))
        md.append(table(["batch", "window s", "kernels", "GPU busy %"] + [f"{c} %" for c in classes],
                        [[f"{B:,}", fmt(st["window_s"], 1), st["n"], fmt(100 * st["busy"], 1)]
                         + [fmt(100 * st["classes"].get(c, 0), 1) for c in classes]
                         for B, st in res.items()]))
        for B, st in res.items():
            md.append(f"\nTop kernels, batch {B:,}:\n")
            md.append(table(["kernel", "class", "total ms", "share %", "count", "avg µs"],
                            [[f"`{t['name'][:70]}`", t["cls"], fmt(t["ms"], 1), fmt(100 * t["share"], 1),
                              t["count"], fmt(t["ms"] * 1e3 / t["count"], 1)] for t in st["top"][:8]]))
    if any(st["metrics"] for st in res.values()) or not any(st["n"] for st in res.values()):
        labels = sorted({lb for st in res.values() for lb in st["metrics"]})
        md.append(table(["batch", "window s", "GPU busy %", "graph replays", "replay ms p50"] + labels,
                        [[f"{B:,}", fmt(st["window_s"], 1), fmt(100 * st["busy"], 1), st["n_graphs"],
                          fmt(st["graph_ms_p50"], 2) if st["graph_ms_p50"] is not None else ""]
                         + [fmt(st["metrics"].get(lb), 1) for lb in labels] for B, st in res.items()]))
    if any(st.get("clipped") for st in res.values()):
        md.append("\nSome phases ran past the capture window; only the part inside it is counted.")
    return "\n".join(md) + "\n", res


def kernel_check(d: Path) -> int:
    """Check 4: the int8 checkpoint's linear layers run int8 GEMM kernels."""
    sq = next(iter(sorted(d.glob("*.sqlite"))), None)
    if sq is None:
        print("INT8 GEMM: FAIL (no sqlite export)")
        return 1
    ks = A.nsys_kernels(sqlite3.connect(sq))
    st = phase_kernel_stats(ks)
    for t in st["top"][:12]:
        print(f"  {100 * t['share']:5.1f}%  {t['cls']:<20} {t['name'][:90]}")
    i8, bf = st["classes"].get("gemm int8", 0), st["classes"].get("gemm bf16", 0)
    print(f"kernels {st['n']}; class shares: " + ", ".join(f"{c} {100 * v:.1f}%" for c, v in st["classes"].items()))
    ok = i8 > 0.2 and i8 > bf
    print(f"INT8 GEMM: {'PASS' if ok else 'FAIL'} (int8 GEMM {100 * i8:.1f}% of kernel time, bf16 GEMM {100 * bf:.1f}%)")
    return 0 if ok else 1


# ── Figures ─────────────────────────────────────────────────────────────────
SERIES = {"bf16": ("#257de0", "o"), "int8": ("#f47230", "s")}   # categorical slots 1, 2


def line_figure(path: Path, sweeps: dict[str, list[dict]], key: str, title: str, ylabel: str,
                base: dict | None = None, base_key: str | None = None, logy: bool = True) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    ends: dict = {}   # x -> [(y, precision)] so the higher series is labelled above its point
    for prec, pts in sweeps.items():
        for p in (q for q in pts if q.get("valid") and q.get(key) == q.get(key)):
            ends.setdefault(p["batch_size"], []).append(p[key])
    for prec, pts in sweeps.items():
        pts = [p for p in pts if p.get("valid") and p.get(key) == p.get(key)]
        if not pts:
            continue
        color, marker = SERIES.get(prec, ("#666666", "^"))
        xs, ys = [p["batch_size"] for p in pts], [p[key] for p in pts]
        ax.plot(xs, ys, color=color, marker=marker, markersize=6, linewidth=2, label=f"vLLM {prec}",
                markeredgecolor="white", markeredgewidth=1)
        for x, y in ((xs[0], ys[0]), (xs[-1], ys[-1])):
            ax.annotate(fmt(y), (x, y), textcoords="offset points",
                        xytext=(0, 8 if y >= max(ends[x]) else -14), ha="center", fontsize=8,
                        color=A.INK)
    if base and base_key and base.get(base_key):
        ax.axhline(base[base_key], color=A.INK2, linewidth=1, linestyle=(0, (4, 3)),
                   label="SGLang 0.5.6 baseline (batch 1, HTTP)")
    ax.set_xscale("log", base=2)
    if logy:
        ax.set_yscale("log")
    if logy:   # plain 1-2-5 ticks: a log axis spanning under a decade otherwise shows one label
        from matplotlib.ticker import FuncFormatter, LogLocator
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks(L.BATCH_SIZES, [f"{b:,}" for b in L.BATCH_SIZES], fontsize=8)
    ax.minorticks_off()
    ax.margins(y=0.09)
    ax.set_xlabel("requests per batch", fontsize=9, color=A.INK2)
    ax.set_ylabel(ylabel, fontsize=9, color=A.INK2)
    ax.set_title(title, fontsize=10, color=A.INK, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(A.GRID)
    ax.tick_params(colors=A.INK2, labelsize=8)
    ax.grid(color=A.GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, labelcolor=A.INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ── Report ──────────────────────────────────────────────────────────────────

def read_stages(run: Path) -> list[list[str]]:
    p = run / "stages.tsv"
    if not p.exists():
        return []
    last: dict[str, list[str]] = {}
    for line in p.read_text().splitlines()[1:]:
        c = line.split("\t")
        if len(c) >= 3:
            last[c[1]] = c     # later rows supersede earlier ones
    return sorted(last.values(), key=lambda c: int(c[0]))


def load_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def analyze(run: Path, baseline: Path | None) -> str:
    info = dict(l.split("\t", 1) for l in (run / "run_info.tsv").read_text().splitlines()
                if "\t" in l) if (run / "run_info.tsv").exists() else {}
    figs = run / "figures"
    figs.mkdir(exist_ok=True)
    dmon = []
    for p in sorted(run.glob("dmon_*.txt")):
        dmon += L.parse_dmon_ts(p)
    sweeps = {prec: sweep_points(run / f"sweep_{prec}", dmon) for prec in ("bf16", "int8")
              if (run / f"sweep_{prec}" / "batches.jsonl").exists()}
    base = baseline_stats(baseline) if baseline else None
    stages = read_stages(run)
    dev: list[str] = []      # deviations from the plan, collected as they are found

    md = [f"# vLLM migration, batch sweep and int8: {info.get('run_id', run.name)}", "",
          f"GPU: **{info.get('gpu_name', 'unknown')}**; vLLM {info.get('vllm', '?')} in-process "
          f"(`vllm.LLM`), prefix caching on (default); AV `kitft/nla-qwen2.5-7b-L20-av`; "
          f"baseline: `{Path(info.get('baseline', str(baseline or ''))).name or 'none'}`.", ""]

    # Headline
    hl = []
    b1 = next((p for p in sweeps.get("bf16", []) if p["batch_size"] == 1 and p["valid"]), None)
    if base and b1:
        hl.append(f"- One request at a time: **{b1['lat_mean']:.3f} s per explanation** on vLLM bf16 "
                  f"against {base['lat_mean']:.3f} s on the SGLang baseline "
                  f"({base['lat_mean'] / b1['lat_mean']:.2f}x); decode step "
                  f"{b1['tpot_p50']:.2f} ms against {base.get('tpot_p50', float('nan')):.2f} ms.")
    for prec, pts in sweeps.items():
        ok = [p for p in pts if p["valid"]]
        if ok:
            best = max(ok, key=lambda p: p["expl_s_incl_build"])
            vs = f", {best['expl_s_incl_build'] / base['expl_s_incl_build']:,.0f}x the baseline" if base else ""
            hl.append(f"- vLLM {prec}: best **{best['expl_s_incl_build']:.1f} explanations/s** at batch "
                      f"{best['batch_size']:,} ({best['gpu_hours']:.2f} GPU-hours per {N_PROJ:,}{vs}).")
    bi = {p["batch_size"]: p for p in sweeps.get("int8", []) if p["valid"]}
    bb = {p["batch_size"]: p for p in sweeps.get("bf16", []) if p["valid"]}
    common = sorted(set(bi) & set(bb))
    if common:
        r = [bi[B]["expl_s"] / bb[B]["expl_s"] for B in common]
        hl.append(f"- int8 against bf16, explanations/s at the same batch size: "
                  f"{min(r):.2f}x to {max(r):.2f}x (batch 1: {r[0]:.2f}x, batch {common[-1]:,}: {r[-1]:.2f}x).")
    qmd, qcomp = quality_section(run)
    q = qcomp.get("int8 − bf16 (both seeds averaged)")
    if q:
        hl.append(f"- Reconstruction quality, int8 minus bf16: FVE {q['fve']:+.4f} "
                  f"[{q['fve_ci'][0]:+.4f}, {q['fve_ci'][1]:+.4f}], mean cosine {q['cos']:+.4f} "
                  f"[{q['cos_ci'][0]:+.4f}, {q['cos_ci'][1]:+.4f}] (95% paired bootstrap).")
    if hl:
        md += ["## Headline", ""] + hl + [""]

    # Comparison table
    md += ["## Comparison (same columns for every row)", ""]
    if sweeps or base:
        md += [comparison_tables(base, sweeps), ""]
        notes = [
            "Each vLLM row pools all passes of one batch size; a batch is one `llm.generate` call "
            "of B requests after a prefix-cache reset and a one-token priming request with a "
            "held-out vector (reset and priming are not timed).",
            "explanations/s (engine call) divides by the time inside `llm.generate`; the second "
            "column adds prompt building. GPU-hours use the second column.",
            "s / explanation is each request's latency from the start of the call to its last "
            "token; in a batch all requests wait together, so it is close to s / batch.",
            "Time to first token is vLLM's `first_token_latency` (from request arrival in the "
            "engine front end); time per output token is decode time / (output tokens − 1).",
            "Where time goes: per-request means of queue = `scheduled_ts − queued_ts`, prefill = "
            "`first_token_ts − scheduled_ts`, decode = `last_token_ts − first_token_ts`, after = end "
            "of the call − `last_token_ts`. For vLLM the transport column is the in-process submit "
            "time (start of the call to `queued_ts`: input processing and hand-over to the engine "
            "process); there is no HTTP. These intervals overlap across the requests of a batch, "
            "so they add up to the batch time, not to 1/throughput.",
            "Arithmetic use: positions/s = (prompt tokens not served from cache + output tokens) / s "
            f"of engine time; x {GFLOP_PER_POSITION} GFLOP per position (our estimate: 2 x the weights "
            "outside the embedding table) against the A100's Tensor Core peaks. Both shares are "
            "shown for every row; the bf16 peak applies to bf16 rows and the int8 peak to int8 rows.",
            "Steps to admit a batch = distinct `scheduled_ts` values among its requests.",
        ]
        if base:
            if base.get("copied"):
                notes.append("Baseline cells marked † are copied from the baseline's `summary.md` "
                             "(its stage split needs the server-timestamp stage and its per-token "
                             "time the nsys timeline); the other baseline cells are recomputed from "
                             "`clean/pass*.jsonl` and `dmon_clean.txt`. Baseline transport = JSON "
                             "serialization + HTTP and request validation + tokenizer-manager IPC; "
                             "baseline time to first token is the client-side one (embed start to "
                             "prefill done).")
                dev.append("Baseline cells marked † in the comparison table are copied from the "
                           "baseline's `summary.md`, not recomputed (stage split, time to first "
                           "token, time per output token).")
            notes.append("The baseline's explanations/s (engine call) excludes its client-side "
                         "embed build; the second column is its end-to-end rate (the 0.412 reported before).")
        md += ["Notes:", ""] + [f"- {n}" for n in notes] + [""]
        if sweeps:
            line_figure(figs / "fig_expl_per_s_vs_batch.png", sweeps, "expl_s_incl_build",
                        "Explanations per second against batch size (incl. prompt building)",
                        "explanations / s", base, "expl_s_incl_build")
            line_figure(figs / "fig_tpot_vs_batch.png", sweeps, "tpot_p50",
                        "Time per output token (p50) against batch size", "ms per output token",
                        base, "tpot_p50")
            md += ["![explanations/s](figures/fig_expl_per_s_vs_batch.png)", "",
                   "![time per output token](figures/fig_tpot_vs_batch.png)", ""]
    else:
        md += ["No sweep results.", ""]

    # Token counting
    eos = [p for pts in sweeps.values() for p in pts if p.get("valid")]
    if eos:
        e = mean([p["ends_eos"] for p in eos])
        md += [f"Token counting: vLLM's output token count includes the end-of-turn token "
               f"(`<|im_end|>`, id 151645, is the last token id of {100 * e:.1f}% of outputs), the way "
               f"SGLang's `completion_tokens` does, so tokens per explanation are comparable. "
               f"vLLM leaves the end-of-turn token out of the returned text.", ""]

    # Engine start-up facts and settings
    md += ["## Engine settings and start-up", ""]
    rows = []
    for prec in ("bf16", "int8"):
        s = load_json(run / f"sweep_{prec}" / "engine_settings.json") or \
            load_json(run / f"checks_{prec}" / "engine_settings.json")
        if not s:
            continue
        sizes = s.get("decode_cudagraph_request_sizes") or s.get("cudagraph_capture_sizes") or []
        rows.append([prec, s.get("dtype", ""), s.get("max_num_batched_tokens"),
                     s.get("cudagraph_setting"), f"{len(sizes)} sizes, max {max(sizes) if sizes else NA}",
                     s.get("model_gib"), s.get("peak_activation_gib"), s.get("graph_gib"),
                     s.get("kv_cache_tokens"), s.get("block_size"), s.get("engine_start_s")])
        if s.get("cudagraph_setting") != "max_cudagraph_capture_size":
            dev.append(f"{prec}: CUDA-graph setting fell back to `{s.get('cudagraph_setting')}`.")
        if sizes and max(sizes) < 1024:
            dev.append(f"{prec}: CUDA graphs stop at {max(sizes)}; batch 1,024 ran without a decode graph.")
    if rows:
        md += [table(["precision", "engine dtype in log", "token budget", "CUDA-graph setting", "decode graphs",
                      "weights GiB", "peak activation GiB", "graphs GiB", "KV cache tokens",
                      "cache block (tokens)", "engine start s"], rows), ""]

    # Checks
    md += ["## Checks (plan section 11.B)", ""]
    cb, ci8 = load_json(run / "checks_bf16" / "checks.json"), load_json(run / "checks_int8" / "checks.json")
    crow = []
    if cb.get("check1"):
        c = cb["check1"]
        got = sorted({r["cached_tokens"] for r in c["requests"]})
        crow.append(["1 embedding inputs (bf16)", "pass" if c["pass"] else "FAIL",
                     f"{sum(r['has_tags'] for r in c['requests'])}/3 tagged, prompt "
                     f"{c['requests'][0]['prompt_tokens']}, cached {got} (plan expected {PLANNED_CACHED})"])
        if got != [PLANNED_CACHED]:
            dev.append(f"Cached prompt tokens are {got}, not the {PLANNED_CACHED} the plan expected: "
                       f"this vLLM uses {c.get('block_size')}-token cache blocks (KV cache tokens / "
                       f"blocks in the start-up log), not 16, and the injected vector sits at prompt "
                       f"position 111, so only the first block is shared. A new request therefore "
                       f"prefills {c['requests'][0]['prompt_tokens'] - got[0]} tokens, not 29, and "
                       f"the admission-step estimates of the plan's token-budget table do not apply "
                       f"(measured steps are in the Checks table).")
    if cb.get("check2"):
        c = cb["check2"]
        crow.append(["2 prefix reuse is correct", "pass" if c["pass"] else "FAIL",
                     f"greedy text after reset == after priming: {c['same_text_reset_vs_primed']}; "
                     f"reset == reset again: {c['same_text_reset_vs_reset']}; cached {c['cached_tokens']}"])
    if cb.get("check2_numeric"):
        c, strict = cb["check2_numeric"], cb.get("check2", {})
        divs = [(d["first_divergence_cached"], d["first_divergence_uncached_batch"]) for d in c["vectors"]]
        gaps = [d["top2_gap_at_divergence_cached"] for d in c["vectors"]
                if d["top2_gap_at_divergence_cached"] is not None]
        crow.append(["2b prefix reuse, numerically", "pass" if c["pass"] else "FAIL",
                     f"{len(c['vectors'])} vectors, greedy with top-5 logprobs. First-token logprobs "
                     f"with the cached prefix differ from the uncached run by at most "
                     f"{c['max_dlogprob_cached']:.4f} nats; an uncached run in a different batch "
                     f"shape differs by at most {c['max_dlogprob_uncached_batch']:.4f}. First "
                     f"differing output token (cached, uncached other batch) per vector: {divs}; "
                     f"top-2 logprob gap where the cached run diverges: "
                     f"{', '.join(f'{g:.3f}' for g in gaps) or 'no divergence'} nats"])
        if not strict.get("pass", True):
            dev.append("Check 2 failed as written for bf16: greedy text after priming is not "
                       "identical to greedy text after a bare cache reset (two bare-reset runs are "
                       "identical; int8 passes as written). Check 2b was added to tell rounding from "
                       "a wrong cache: an uncached run of the same vector inside a different batch "
                       "shape diverges in the same way, first-token logprobs agree within "
                       f"{c['max_dlogprob_cached']:.4f} nats, and each divergence happens where the "
                       "top two tokens are nearly tied. "
                       + ("On that evidence the bf16 stages were run; the vLLM bf16 against SGLang "
                          "row of the quality table is the end-to-end check."
                          if c["pass"] else "Check 2b also failed, so the bf16 stages were not run."))
    if cb.get("check3"):
        c = cb["check3"]
        crow.append(["3 engine settings", "pass" if c["pass"] else "FAIL",
                     f"KV cache {c['kv_cache_tokens']:,} tokens (plan minimum {c['kv_cache_min_plan']:,}; "
                     f"worst case with real block size {c['kv_cache_worst_case_need']:,}); graphs up to "
                     f"{c['cudagraph_max']}; batch 1,024: {c['batch1024']['max_in_flight']} in flight, "
                     f"{c['batch1024']['preemptions']} preemptions"])
    rep = load_json(run / "checks_int8" / "int8_build_report.json")
    kc = (run / "checks_int8" / "kernel_check.txt")
    if ci8.get("check1") or rep:
        c = ci8.get("check1", {})
        kline = [l for l in kc.read_text().splitlines() if l.startswith("INT8 GEMM")] if kc.exists() else []
        st4 = next((s[2] for s in stages if s[1] == "checks_int8"), "?")
        crow.append(["4 int8 checkpoint", "pass" if st4 == "ok" else "FAIL",
                     f"build as expected: {rep.get('as_expected')}; "
                     f"{sum(r['has_tags'] for r in c.get('requests', []))}/3 tagged; "
                     f"{kline[0] if kline else 'no kernel check'}"])
    car = L.read_jsonl(run / "checks_ar" / "scores.jsonl")
    if car:
        crow.append(["5 AR scores", "pass" if all(np.isfinite(x["cos"]) for x in car) else "FAIL",
                     "cosines " + ", ".join(f"{x['cos']:.3f}" for x in car)])
    md += [table(["check", "result", "detail"], crow) if crow else "No check results.", ""]
    if rep:
        md += [f"int8 checkpoint: {rep['n_int8_tensors']} int8 weight tensors "
               f"({', '.join(f'{k} x{v}' for k, v in sorted(rep['int8_linear_by_kind'].items()))}) in "
               f"{rep['layers_quantized']} blocks; int8 tensors elsewhere: "
               f"{len(rep['int8_tensors_outside_block_linears'])}; left in bf16: "
               f"{', '.join(rep['two_dim_weights_left_float'])} and the norms; folder "
               f"{rep['folder_bytes'] / 2**30:.2f} GiB; llm-compressor {rep.get('llmcompressor')}, "
               f"compressed-tensors {rep.get('compressed_tensors')}; built in {rep.get('build_seconds')} s "
               f"without calibration data (scheme W8A8: static per-channel int8 weights, per-token "
               f"dynamic int8 activations).", ""]

    # Budget sensitivity
    bd = run / "budget_bf16"
    if (bd / "batches.jsonl").exists():
        pts = {p["batch_size"]: p for p in sweep_points(bd, dmon)}
        rows = []
        for B, p in pts.items():
            ref = bb.get(B)
            if not p.get("valid"):
                rows.append([f"{B:,}", "invalid", "", "", "", ""])
                continue
            rows.append([f"{B:,}", p["expl_s"], ref["expl_s"] if ref else "",
                         f"{100 * (p['expl_s'] / ref['expl_s'] - 1):+.1f}%" if ref else "",
                         fmt(p["admit_steps"], 1), fmt(ref["admit_steps"], 1) if ref else ""])
        md += ["## Token-budget sensitivity (bf16, one pass)", "",
               table(["batch", "explanations/s, budget 2,048", "explanations/s, budget 16,384",
                      "2,048 against 16,384", "steps to admit, 2,048", "steps to admit, 16,384"], rows), "",
               "`max_num_batched_tokens` 2,048 is vLLM's default; 16,384 is what every other run uses. "
               "One pass of three batches per size at 2,048 against three passes at 16,384.", ""]
        gmu = load_json(bd / "engine_settings.json").get("gpu_memory_utilization")
        oom = run / "budget_bf16_default_mem_oom"
        if gmu or oom.exists():
            note = (f"Token-budget run: `gpu_memory_utilization` was set to {gmu} for this run only. "
                    if gmu else "Token-budget run: ")
            if oom.exists():
                note += ("With the default memory sizing and budget 2,048, vLLM sized the KV cache at "
                         "395,264 tokens (its start-up profile sees a smaller activation peak with the "
                         "smaller budget) and batch 1,024 ran out of GPU memory in the LM head; batches "
                         "256 and 512 completed. That attempt is kept in `budget_bf16_default_mem_oom/`.")
            md += [note, ""]
            dev.append(note)

    # Quality
    md += ["## Reconstruction quality (AR)", "", qmd]
    for prec in ("bf16", "int8"):
        qb = L.read_jsonl(run / f"quality_{prec}" / "batches.jsonl")
        bad = [b for b in qb if not b.get("valid")]
        if bad:
            dev.append(f"Quality generation {prec}: {len(bad)} batch(es) failed the in-flight/cache "
                       f"checks ({bad[0].get('invalid_reason')}); explanations were still scored.")

    # Kernel traces
    md += ["## Kernel traces (Nsight Systems)", ""]
    any_trace = False
    for prec in ("bf16", "int8"):
        for mode, what in (("node", "kernel names and classes (CUDA-graph nodes traced)"),
                           ("graph", "GPU busy and hardware counters (graphs traced as one item)")):
            d = run / f"trace_{prec}_{mode}"
            if not d.exists():
                continue
            any_trace = True
            t, res = trace_tables(d)
            md += [f"### {prec}: {what}", "", t]
            if mode == "node" and prec == "int8" and res:
                for B, st in res.items():
                    if st["classes"].get("gemm bf16", 0) > st["classes"].get("gemm int8", 0):
                        dev.append(f"int8 trace at batch {B:,}: bf16 GEMM time exceeds int8 GEMM time.")
            if any(st.get("clipped") for st in res.values()):
                dev.append(f"`{d.name}`: a phase ran past the capture window and was clipped to it.")
    if not any_trace:
        md += ["No traces.", ""]
    else:
        md += ["GEMM kernels are split by operand type from the kernel name; `gemm other` are GEMM "
               "kernels whose name states neither. The LM head and anything left in bf16 run bf16 "
               "GEMMs in both precisions. The py-spy and torch-profiler stages were not repeated.", ""]

    # Session stages
    md += ["## Session stages", "",
           table(["#", "stage", "status", "seconds"], [[s[0], s[1], s[2], s[5] if len(s) > 5 else ""]
                                                       for s in stages]), ""]

    # Deviations
    for s in stages:
        if s[2] != "ok":
            dev.append(f"Stage {s[0]} `{s[1]}`: {s[2]} (see `session.log` and the stage folder).")
    for prec, pts in sweeps.items():
        for p in pts:
            if p["n_invalid"]:
                dev.append(f"{prec} batch {p['batch_size']:,}: {p['n_invalid']} of {p['n_batches']} "
                           f"batches invalid ({'; '.join(p['invalid_reasons'])})"
                           + (" and left out." if p["valid"] else ": point not reported."))
            if p.get("valid") and p["n_passes"] < 3:
                dev.append(f"{prec} batch {p['batch_size']:,}: only {p['n_passes']} pass(es).")
        missing = sorted(set(L.BATCH_SIZES) - {p["batch_size"] for p in pts})
        if missing:
            dev.append(f"{prec}: batch sizes not measured: {missing}.")
    for prec in ("bf16", "int8"):
        if prec not in sweeps:
            dev.append(f"No {prec} sweep results.")
    s8 = load_json(run / "checks_int8" / "engine_settings.json")
    dev.append("`VLLM_STRICT_QUANT_SCHEME=1` was set for every int8 run as planned, but the flag "
               "does not occur anywhere in the installed vLLM 0.34.0 package, so it enforces nothing. "
               "That int8 ran for weights and activations is instead shown by the checkpoint's "
               "scheme (dynamic per-token int8 input activations, which vLLM maps to its W8A8 int8 "
               "scheme), the kernel selected in the engine log"
               + (f" (`{s8['int8_kernel']}`)" if s8.get("int8_kernel") else "")
               + " and the kernel traces.")
    dev.append("The fixed prompt embedding is built once in `.venv` (`build_prompt_base.py`, released "
               "`NLAClient._build_embeds`) and loaded by the vLLM process, because the released "
               "client does not start under the vLLM environment's transformers 5.x "
               "(`apply_chat_template(tokenize=True)` returns a BatchEncoding there and the client's "
               "sidecar check fails). The vLLM process asserts that its per-vector prompts equal "
               "`_build_embeds` exactly on five vectors.")
    dev.append("`gpu_memory_utilization` was left at its default for the sweeps, quality runs and traces (not raised to 0.95): the "
               "start-up log reports the KV cache above the plan's minimum, and this vLLM's default "
               "already targets all free memory.")
    dev.append("Quality runs give each request its own seed (base seed x 1,000,000 + vector "
               "position) instead of one seed for all 200 requests, so vectors do not share a "
               "random stream; the same vector has the same seed in both precisions.")
    dev.append("The in-process submit time (start of the call to `queued_ts`) is reported in the "
               "transport column for vLLM rows; the plan listed transport as none in-process.")
    dev.append("Kernel traces use one capture per precision and mode covering batches 1, 64 and "
               "1,024 in consecutive phases (split by wall-clock time), not one capture per batch size.")
    md += ["## Deviations from the plan", ""] + [f"- {d}" for d in dev] + [""]
    return "\n".join(md)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--kernel-check", default=None, metavar="TRACE_DIR")
    args = ap.parse_args()
    if args.kernel_check:
        return kernel_check(Path(args.kernel_check))
    run = Path(args.run)
    md = analyze(run, Path(args.baseline) if args.baseline else None)
    (run / "summary.md").write_text(md)
    print(f"wrote {run / 'summary.md'} ({len(md.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
