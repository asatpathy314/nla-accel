#!/usr/bin/env python3
"""In-process vLLM benchmark for the NLA activation verbalizer (one engine start).

Runs in `.venv-vllm`. One request = one activation vector injected as a single
row of a fixed prompt embedding (bench/work/prompt_base.npz, built by the released
client in build_prompt_base.py). Engine settings are the same in every mode.

  vllm_bench.py checks  --model <AV dir> --precision bf16 --out <dir> --engine-log <file>
  vllm_bench.py sweep   --model ... --batches 1,2,4,...,1024 --passes 3
  vllm_bench.py quality --model ... --seeds 1,2
  vllm_bench.py trace   --model ... --batches 1,64,1024 --start-at <unix> --phase-seconds 12

How one timed batch runs (run_batch): reset the prefix cache, prime it with one
held-out vector (max_tokens=1, not timed), build the B prompts, time llm.generate,
write one JSONL row per request and one per batch.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
NLA_DIR = Path(os.environ.get(
    "NLA_REPO_DIR", HERE.parent / "external" / "natural_language_autoencoders"))
for p in (str(HERE), str(NLA_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import vllm_lib as L  # noqa: E402

# Order in which the CUDA-graph settings are tried (plan section 6).
CUDAGRAPH_OPTIONS = {
    "max_cudagraph_capture_size": {"max_cudagraph_capture_size": 1024},
    "max_decode_cudagraph_capture_requests": {"max_decode_cudagraph_capture_requests": 1024},
    "default": {},
}
SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                max_tokens=L.MAX_TOKENS, skip_special_tokens=False)   # as the SGLang baseline


def log(msg: str) -> None:
    print(f"[vllm_bench {time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Bench:
    def __init__(self, args):
        import nla_inference as nla   # released client; only normalize_activation is used here
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.vecs, self.meta = L.load_vectors(args.parquet)
        self.timed, self.held = L.fixed_order(self.meta["subset_order"])
        pb = np.load(args.prompt_base)
        self.inject_pos = int(pb["inject_pos"])
        self.prompt_len = int(pb["prompt_len"])
        self.scale = float(pb["injection_scale"])
        self.normalize = nla.normalize_activation
        self.dtype = torch.bfloat16
        self.base = torch.as_tensor(pb["base"])
        # The fast path must reproduce NLAClient._build_embeds exactly.
        rows = [int(r) for r in pb["check_rows"]]
        fast = L.build_prompts(self.base, self.inject_pos, self.vecs[rows], self.scale,
                               self.normalize, dtype=torch.float32)
        for k, r in enumerate(rows):
            assert torch.equal(fast[k], torch.as_tensor(pb["check_embeds"][k])), \
                f"prompt for row {r} differs from NLAClient._build_embeds"
        log(f"prompt check ok on rows {rows}; prompt_len={self.prompt_len} "
            f"inject_pos={self.inject_pos}; {len(self.timed)} timed + {len(self.held)} held-out vectors")
        self.base = self.base.to(self.dtype)
        self.n_prime = 0
        self.settings = self._start_engine()

    # ── Engine ──────────────────────────────────────────────────────────────
    def _start_engine(self) -> dict:
        from vllm import LLM
        a = self.args
        names = [a.cudagraph] if a.cudagraph else list(CUDAGRAPH_OPTIONS)
        last = None
        for name in names:
            kw = dict(model=a.model, dtype="bfloat16", enable_prompt_embeds=True,
                      max_num_seqs=1024, max_num_batched_tokens=a.max_num_batched_tokens,
                      disable_log_stats=False, compilation_config=dict(CUDAGRAPH_OPTIONS[name]),
                      seed=0)
            if a.gpu_memory_utilization is not None:
                kw["gpu_memory_utilization"] = a.gpu_memory_utilization
            try:
                t0 = time.time()
                self.llm = LLM(**kw)
            except Exception as e:  # rejected setting: try the next one
                last = e
                log(f"engine start with cudagraph setting '{name}' failed: {type(e).__name__}: {e}")
                continue
            settings = {k: v for k, v in kw.items() if k != "model"}
            settings.update(cudagraph_setting=name, model=a.model, precision=a.precision,
                            engine_start_s=round(time.time() - t0, 1),
                            sampling=SAMPLING,
                            strict_quant_env=os.environ.get("VLLM_STRICT_QUANT_SCHEME"))
            settings.update(self._read_engine_log())
            (self.out / "engine_settings.json").write_text(json.dumps(settings, indent=1))
            log(f"engine up in {settings['engine_start_s']} s with cudagraph setting '{name}'; "
                f"KV cache {settings.get('kv_cache_tokens')} tokens, "
                f"block {settings.get('block_size')}")
            return settings
        raise RuntimeError(f"no engine start succeeded: {last}")

    def _read_engine_log(self) -> dict:
        p = self.args.engine_log
        if not p or not Path(p).exists():
            return {}
        sys.stdout.flush()
        sys.stderr.flush()
        return L.parse_engine_log(Path(p).read_text(errors="replace"))

    def sampling(self, **over):
        from vllm import SamplingParams
        return SamplingParams(**{**SAMPLING, **over})

    def prompts(self, parquet_rows) -> list[dict]:
        embeds = L.build_prompts(self.base, self.inject_pos, self.vecs[list(parquet_rows)],
                                 self.scale, self.normalize)
        return [{"prompt_embeds": e} for e in embeds]

    def prime(self) -> dict:
        """Reset the prefix cache, then run one held-out vector for one token so the
        shared prompt prefix is cached and no timed vector has been seen since."""
        t0 = time.perf_counter()
        ok = bool(self.llm.reset_prefix_cache())
        row = int(self.held[self.n_prime % len(self.held)])
        self.n_prime += 1
        out = self.llm.generate(self.prompts([row]), self.sampling(max_tokens=1), use_tqdm=False)
        return {"reset_ok": ok, "prime_row": row, "prime_cached": out[0].num_cached_tokens,
                "prime_ms": (time.perf_counter() - t0) * 1e3}

    # ── One batch ───────────────────────────────────────────────────────────
    def run_batch(self, positions: list[int], *, label: str, batch_idx: int = 0,
                  pass_idx: int = 0, sampling=None, prime: bool = True,
                  seeds: list[int] | None = None, idx0: int = 0) -> tuple[list[dict], dict]:
        B = len(positions)
        rows_pq = [int(self.timed[p]) for p in positions]
        pinfo = self.prime() if prime else {"reset_ok": True}
        t0 = time.perf_counter()
        prompts = self.prompts(rows_pq)
        build_ms = (time.perf_counter() - t0) * 1e3
        if seeds is not None:
            sp = [self.sampling(seed=s) for s in seeds]
        else:
            sp = sampling or self.sampling()
        wall0, mono0 = time.time(), time.monotonic()
        outs = self.llm.generate(prompts, sp, use_tqdm=False)
        mono1, wall1 = time.monotonic(), time.time()
        del prompts
        rows = []
        for i, (o, pos, pq_row) in enumerate(zip(outs, positions, rows_pq)):
            c, m = o.outputs[0], o.metrics
            expl, tags = L.extract(c.text)
            ids = list(c.token_ids)
            r = {"idx": idx0 + i, "row": pos, "parquet_row": pq_row, "label": label,
                 "precision": self.args.precision, "pass": pass_idx, "batch_size": B,
                 "batch_idx": batch_idx, "text": c.text, "explanation": expl, "has_tags": tags,
                 "doc_id": self.meta["doc_id"][pq_row], "position": self.meta["position"][pq_row],
                 "token_text": self.meta["token_text"][pq_row],
                 "prompt_tokens": len(o.prompt_token_ids) if o.prompt_token_ids is not None else None,
                 "cached_tokens": o.num_cached_tokens,
                 "output_tokens": len(ids), "last_token_id": ids[-1] if ids else None,
                 "finish_reason": c.finish_reason, "stop_reason": c.stop_reason,
                 "seed": seeds[i] if seeds is not None else None}
            if m is not None:
                r.update(arrival_time=m.arrival_time, queued_ts=m.queued_ts,
                         scheduled_ts=m.scheduled_ts, first_token_ts=m.first_token_ts,
                         last_token_ts=m.last_token_ts,
                         first_token_latency=m.first_token_latency,
                         num_generation_tokens=m.num_generation_tokens,
                         num_preemptions=m.num_preemptions)
            rows.append(r)
        batch = {"label": label, "precision": self.args.precision, "pass": pass_idx,
                 "batch_size": B, "batch_idx": batch_idx, "wall_start": wall0, "wall_end": wall1,
                 "mono_start": mono0, "mono_end": mono1, "generate_s": mono1 - mono0,
                 "build_ms": build_ms, "first_row": positions[0], **pinfo}
        if all("scheduled_ts" in r for r in rows):
            batch.update(L.validate_batch(rows, B))
        else:
            batch.update(valid=False, invalid_reason="no per-request metrics")
        if not pinfo.get("reset_ok", True):
            batch["valid"] = False
            batch["invalid_reason"] = (batch["invalid_reason"] + "; prefix cache reset failed").strip("; ")
        batch["output_tokens"] = sum(r["output_tokens"] for r in rows)
        return rows, batch

    def greedy_probe(self, positions: list[int], *, prime: bool, salts: list[str] | None = None,
                     top: int = 5) -> list[dict]:
        """Greedy decode with top-k logprobs. prime=False: bare cache reset first.
        `salts` gives each request its own cache salt, so nothing is shared in the batch."""
        if prime:
            self.prime()
        else:
            assert self.llm.reset_prefix_cache()
        prompts = self.prompts([int(self.timed[p]) for p in positions])
        if salts:
            for pr, s in zip(prompts, salts):
                pr["cache_salt"] = s
        outs = self.llm.generate(prompts, self.sampling(temperature=0.0, logprobs=top), use_tqdm=False)
        res = []
        for o in outs:
            c = o.outputs[0]
            lps = [{int(t): float(lp.logprob) for t, lp in step.items()} for step in (c.logprobs or [])]
            res.append({"text": c.text, "token_ids": list(c.token_ids), "cached": o.num_cached_tokens,
                        "logprobs": lps})
        return res

    def close(self) -> None:
        # Let the engine shut down before the process exits.
        try:
            del self.llm
        except Exception:
            pass


def write_rows(f, rows) -> None:
    for r in rows:
        f.write(json.dumps(r) + "\n")
    f.flush()


# ── Modes ───────────────────────────────────────────────────────────────────

def mode_sweep(b: Bench, args) -> int:
    batches = [int(x) for x in args.batches.split(",")]
    n_bad = 0
    with open(b.out / "batches.jsonl", "a") as fb:
        for p in range(1, args.passes + 1):
            with open(b.out / f"pass{p}.jsonl", "w") as fr:
                for B in batches:
                    nb = args.n_batches or L.n_batches(B)
                    t0 = time.time()
                    gen_s = n_req = 0
                    for k in range(nb):
                        rows, batch = b.run_batch(L.batch_positions(B, k), label=f"{args.label}_pass{p}",
                                                  batch_idx=k, pass_idx=p, idx0=k * B)
                        write_rows(fr, rows)
                        write_rows(fb, [batch])
                        gen_s += batch["generate_s"]
                        n_req += B
                        if not batch["valid"]:
                            n_bad += 1
                            log(f"  INVALID batch B={B} k={k}: {batch['invalid_reason']}")
                    log(f"pass {p} B={B}: {nb} batches, {n_req / gen_s:.2f} expl/s "
                        f"(engine call), cached {batch['cached_tokens']}, "
                        f"{time.time() - t0:.0f} s")
    log(f"sweep done; invalid batches: {n_bad}")
    return 0


def mode_quality(b: Bench, args) -> int:
    seeds = [int(s) for s in args.seeds.split(",")]
    positions = list(range(200))
    with open(b.out / "batches.jsonl", "a") as fb:
        for s in seeds:
            # One seed per request (base seed, vector position): the same vector gets
            # the same seed in both precisions, different vectors get different streams.
            per_req = [s * 1_000_000 + p for p in positions]
            rows, batch = b.run_batch(positions, label=f"quality_seed{s}", seeds=per_req)
            for r in rows:
                r["base_seed"] = s
            with open(b.out / f"seed{s}.jsonl", "w") as fr:
                write_rows(fr, rows)
            write_rows(fb, [batch])
            log(f"quality seed {s}: {sum(r['has_tags'] for r in rows)}/200 tagged, "
                f"valid={batch['valid']} {batch.get('invalid_reason', '')}")
    return 0


def mode_trace(b: Bench, args) -> int:
    """Batches of each size in turn, for a profiler capture window that starts at
    --start-at (unix time). Phase boundaries go to phases.jsonl."""
    batches = [int(x) for x in args.batches.split(",")]
    for B in batches:   # warm-up, outside the window
        b.run_batch(L.batch_positions(B, 0), label="trace_warmup")
    wait = args.start_at - time.time()
    log(f"warm-up done; capture window starts in {wait:.1f} s")
    if wait > 0:
        time.sleep(wait)
    with open(b.out / "phases.jsonl", "w") as fp, open(b.out / "requests.jsonl", "w") as fr, \
            open(b.out / "batches.jsonl", "w") as fb:
        for B in batches:
            t0, k = time.time(), 0
            while k == 0 or time.time() - t0 < args.phase_seconds:
                rows, batch = b.run_batch(L.batch_positions(B, k), label=f"trace_B{B}", batch_idx=k)
                write_rows(fr, rows)
                write_rows(fb, [batch])
                k += 1
            write_rows(fp, [{"batch_size": B, "wall_start": t0, "wall_end": time.time(),
                             "n_batches": k}])
            log(f"trace phase B={B}: {k} batches in {time.time() - t0:.1f} s")
    # Stay alive until the profiler has closed its window: an engine process that exits
    # first takes its unflushed trace buffers with it.
    hold = args.hold_until - time.time()
    if hold > 0:
        log(f"holding {hold:.0f} s for the capture window to close")
        time.sleep(hold)
    return 0


def mode_checks(b: Bench, args) -> int:
    """Plan section 11.B checks 1-3 (bf16) or the engine part of check 4 (int8)."""
    res: dict = {"precision": args.precision, "settings": b.settings}
    block = b.settings.get("block_size") or L.BLOCK
    want_cached = L.expected_cached(b.prompt_len, b.inject_pos, block)

    # 1. Embedding inputs work: 3 tagged, mostly-ASCII explanations, prompt 125, cache as expected.
    rows, batch = b.run_batch([0, 1, 2], label="check1")
    c1 = []
    for r in rows:
        t = r["text"]
        ascii_frac = sum(ch.isascii() for ch in t) / max(len(t), 1)
        c1.append({"has_tags": r["has_tags"], "ascii": round(ascii_frac, 3),
                   "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"],
                   "output_tokens": r["output_tokens"], "last_token_id": r["last_token_id"],
                   "finish_reason": r["finish_reason"], "text": t[:160]})
    res["check1"] = {
        "requests": c1, "expected_cached": want_cached, "block_size": block,
        "expected_cached_plan": L.expected_cached(b.prompt_len, b.inject_pos, 16),
        "pass": all(c["has_tags"] and c["ascii"] > 0.9 and c["prompt_tokens"] == b.prompt_len
                    for c in c1) and batch["valid"],
        "cached_as_expected": all(c["cached_tokens"] == want_cached for c in c1),
        "cached_as_planned": all(c["cached_tokens"] == 96 for c in c1)}
    with open(b.out / "check1.jsonl", "w") as f:
        write_rows(f, rows)
    log(f"check 1: pass={res['check1']['pass']} cached={[c['cached_tokens'] for c in c1]} "
        f"(expected {want_cached} with {block}-token blocks; plan assumed 96)")

    if args.precision == "bf16" or args.full_checks:
        # 2. Prefix reuse is correct: greedy text after a bare reset == after priming
        #    with a different vector. A second bare-reset run tells run-to-run noise apart.
        greedy = b.sampling(temperature=0.0)
        texts, cached = [], []
        for primed in (False, True, False):
            if not primed:
                assert b.llm.reset_prefix_cache()
            rows, _ = b.run_batch([5], label="check2", sampling=greedy, prime=primed)
            texts.append(rows[0]["text"])
            cached.append(rows[0]["cached_tokens"])
        res["check2"] = {"cached_tokens": {"after_reset": cached[0], "after_prime": cached[1],
                                           "after_reset_again": cached[2]},
                         "same_text_reset_vs_primed": texts[0] == texts[1],
                         "same_text_reset_vs_reset": texts[0] == texts[2],
                         "pass": texts[0] == texts[1] and cached[0] == 0 and cached[1] > 0,
                         "text_after_reset": texts[0], "text_after_prime": texts[1]}
        log(f"check 2: pass={res['check2']['pass']} cached={cached} "
            f"reset==primed {texts[0] == texts[1]}, reset==reset {texts[0] == texts[2]}")

        # 2b. Same question with a tolerance, for arithmetic that is not bit-stable across
        #     batch shapes (bf16): per vector, greedy decode (A) alone after a bare reset,
        #     (B) alone after priming, (C) after a bare reset inside a batch of 8 whose
        #     requests have distinct cache salts (nothing cached, different batch shape).
        #     A vs C is the run-to-run rounding of uncached arithmetic; the cached prefix is
        #     numerically equivalent if A vs B differs no more than that.
        probe = [5, 17, 42, 133]
        others = [200, 201, 202, 203, 204, 205, 206]
        detail = []
        for v in probe:
            a = b.greedy_probe([v], prime=False)[0]
            bb = b.greedy_probe([v], prime=True)[0]
            c = b.greedy_probe([v] + others, prime=False,
                               salts=[f"s{v}_{i}" for i in range(8)])[0]
            detail.append(L.compare_greedy(a, bb, c) | {"position": v})
        tol = max(0.1, 3 * max(d["first_token_dlogprob_uncached_batch"] for d in detail))
        res["check2_numeric"] = {
            "vectors": detail, "tolerance": tol,
            "max_dlogprob_cached": max(d["first_token_dlogprob_cached"] for d in detail),
            "max_dlogprob_uncached_batch": max(d["first_token_dlogprob_uncached_batch"] for d in detail),
            "pass": all(d["cached_tokens"] == [0, d["cached_tokens"][1], 0]
                        and d["cached_tokens"][1] > 0
                        and d["first_token_dlogprob_cached"] <= tol
                        and d["divergence_is_near_tie_cached"] for d in detail)}
        log(f"check 2 (numeric): pass={res['check2_numeric']['pass']} first-token max |dlogprob| "
            f"cached {res['check2_numeric']['max_dlogprob_cached']:.4f} vs uncached-other-batch "
            f"{res['check2_numeric']['max_dlogprob_uncached_batch']:.4f}; divergence token (cached / "
            f"uncached batch): {[(d['first_divergence_cached'], d['first_divergence_uncached_batch']) for d in detail]}")

        # 3. Settings: KV cache size, CUDA-graph sizes, one batch of 1,024 all in flight.
        rows, batch = b.run_batch(L.batch_positions(1024, 0), label="check3")
        s = b._read_engine_log()
        sizes = s.get("cudagraph_capture_sizes") or []
        kv = s.get("kv_cache_tokens")
        worst = 1024 * (-(-(b.prompt_len + L.MAX_TOKENS) // block) - want_cached // block) * block + want_cached
        res["check3"] = {
            "kv_cache_tokens": kv, "kv_cache_min_plan": 245_856, "kv_cache_worst_case_need": worst,
            "kv_ok": kv is not None and kv >= 245_856,
            "cudagraph_setting": b.settings["cudagraph_setting"],
            "cudagraph_sizes_n": len(sizes), "cudagraph_max": max(sizes) if sizes else None,
            "graph_covers_1024": bool(sizes) and max(sizes) >= 1024,
            "batch1024": {k: batch[k] for k in ("generate_s", "max_in_flight", "preemptions",
                                                "cached_tokens", "valid", "invalid_reason")},
            "batch1024_expl_per_s": 1024 / batch["generate_s"],
            "batch1024_tagged": sum(r["has_tags"] for r in rows),
            "log": {k: s.get(k) for k in ("dtype", "model_gib", "kv_cache_gib", "graph_gib",
                                          "graph_capture_s", "peak_activation_gib", "kv_blocks")},
            "pass": batch["valid"] and kv is not None and kv >= 245_856}
        log(f"check 3: pass={res['check3']['pass']} KV {kv} tokens, graphs up to "
            f"{res['check3']['cudagraph_max']}, batch 1,024: in flight {batch['max_in_flight']}, "
            f"{res['check3']['batch1024_expl_per_s']:.1f} expl/s")

    (b.out / "checks.json").write_text(json.dumps(res, indent=1))
    # Check 2 holds if the text is identical, or (2b) the cached prefix is numerically
    # equivalent within the rounding seen between uncached runs of different batch shape.
    c2 = res.get("check2", {}).get("pass", True) or res.get("check2_numeric", {}).get("pass", False)
    ok = c2 and all(v.get("pass", True) for k, v in res.items()
                    if k.startswith("check") and not k.startswith("check2"))
    log(f"checks {'PASS' if ok else 'FAIL'} -> {b.out / 'checks.json'}")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["checks", "sweep", "quality", "trace"])
    ap.add_argument("--model", required=True, help="AV snapshot dir, or the int8 dir")
    ap.add_argument("--precision", required=True, choices=["bf16", "int8"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--parquet", default=str(HERE / "work" / "activations.parquet"))
    ap.add_argument("--prompt-base", default=str(HERE / "work" / "prompt_base.npz"))
    ap.add_argument("--engine-log", default=None,
                    help="file this process's output is redirected to (parsed for start-up facts)")
    ap.add_argument("--max-num-batched-tokens", type=int, default=16384)
    ap.add_argument("--gpu-memory-utilization", type=float, default=None)
    ap.add_argument("--cudagraph", choices=list(CUDAGRAPH_OPTIONS), default=None,
                    help="use this CUDA-graph setting only (default: try them in order)")
    ap.add_argument("--label", default="sweep")
    ap.add_argument("--batches", default=",".join(map(str, L.BATCH_SIZES)))
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--n-batches", type=int, default=None, help="override batches per point")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--start-at", type=float, default=0.0)
    ap.add_argument("--phase-seconds", type=float, default=12.0)
    ap.add_argument("--hold-until", type=float, default=0.0,
                    help="trace: do not exit before this unix time")
    ap.add_argument("--full-checks", action="store_true")
    args = ap.parse_args()

    b = Bench(args)
    try:
        return {"checks": mode_checks, "sweep": mode_sweep, "quality": mode_quality,
                "trace": mode_trace}[args.mode](b, args)
    finally:
        b.close()


if __name__ == "__main__":
    sys.exit(main())
