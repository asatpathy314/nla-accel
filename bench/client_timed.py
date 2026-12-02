#!/usr/bin/env python3
"""Sequential NLA client with per-stage timers. One JSONL row per request.

Reuses the released client unmodified (external/natural_language_autoencoders/
nla_inference.py): NLAClient.__init__ for tokenizer/sidecar/embedding table,
NLAClient._build_embeds for tokenize+embed+inject, and the same request body as
NLAClient._sglang_generate (orjson + OPT_SERIALIZE_NUMPY, same sampling dict),
sent over the same httpx.Client. Only timers are added between the steps.

Stages timed on the client (ns, monotonic):
  embed_ms      activation -> tensor, _build_embeds (tokenize, embed, inject)
  serialize_ms  orjson.dumps of {"input_embeds", "sampling_params"}
  http_ms       POST /generate until the full response body is read
  parse_ms      resp.json() + list unwrap
  extract_ms    <explanation> regex
Wall-clock (time.time) is recorded at send and receive so rows can be aligned
with server-side timestamps, whichever clock those use.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
NLA_DIR = Path(os.environ.get(
    "NLA_REPO_DIR", HERE.parent / "external" / "natural_language_autoencoders"))
if str(NLA_DIR) not in sys.path:
    sys.path.insert(0, str(NLA_DIR))

import numpy as np  # noqa: E402
import orjson  # noqa: E402
import torch  # noqa: E402

import nla_inference as nla  # noqa: E402  (released client, unmodified)

DEFAULT_SAMPLING = {"temperature": 1.0, "max_new_tokens": 200,
                    "skip_special_tokens": False}


def build_body(embeds_np: np.ndarray, **sampling: object) -> bytes:
    """Byte-identical to the body NLAClient._sglang_generate posts."""
    sp = {"temperature": 1.0, "max_new_tokens": 200, "skip_special_tokens": False}
    sp.update(sampling)
    return orjson.dumps({"input_embeds": embeds_np, "sampling_params": sp},
                        option=orjson.OPT_SERIALIZE_NUMPY)


def timed_generate(client: "nla.NLAClient", activation: Any,
                   **sampling: object) -> dict[str, Any]:
    """Same steps as NLAClient.generate, with a timer between each."""
    ns = time.perf_counter_ns
    t0 = ns()
    v = torch.as_tensor(np.asarray(activation, dtype=np.float32))
    assert v.numel() == client.cfg.d_model
    embeds_np, prompt_len = client._build_embeds(v, None)
    t1 = ns()
    body = build_body(embeds_np, **sampling)
    t2 = ns()
    wall_send = time.time()
    resp = client._http.post(f"{client.sglang_url}/generate", content=body,
                             headers={"Content-Type": "application/json"})
    resp.raise_for_status()
    t3 = ns()
    wall_recv = time.time()
    out = resp.json()
    out = out[0] if isinstance(out, list) else out
    t4 = ns()
    text = out["text"]
    m = nla.EXPLANATION_RE.search(text)
    explanation = m.group(1).strip() if m else None
    t5 = ns()
    ms = lambda a, b: (b - a) / 1e6  # noqa: E731
    return {
        "embed_ms": ms(t0, t1), "serialize_ms": ms(t1, t2), "http_ms": ms(t2, t3),
        "parse_ms": ms(t3, t4), "extract_ms": ms(t4, t5), "total_ms": ms(t0, t5),
        "wall_send": wall_send, "wall_recv": wall_recv,
        "mono_start_ns": t0, "mono_send_ns": t2, "mono_recv_ns": t3,
        "body_bytes": len(body), "client_prompt_len": prompt_len,
        "embeds_shape": list(embeds_np.shape),
        "text": text, "explanation": explanation, "has_tags": m is not None,
        "meta_info": out.get("meta_info", {}),
    }


def resolve_checkpoint(path_or_repo: str) -> str:
    if Path(path_or_repo).exists():
        return path_or_repo
    from huggingface_hub import snapshot_download
    return snapshot_download(path_or_repo, local_files_only=True)


def load_rows(parquet: str, subset_only: bool):
    import pyarrow.parquet as pq
    t = pq.read_table(parquet)
    if subset_only and "subset_order" in t.column_names:
        order = t.column("subset_order").to_numpy()
        idx = np.argsort(np.where(order >= 0, order, np.iinfo(np.int32).max))
        idx = idx[: int((order >= 0).sum())]
        t = t.take(idx)
    vecs = (t.column("activation_vector").combine_chunks().flatten()
            .to_numpy(zero_copy_only=False).astype(np.float32)
            .reshape(t.num_rows, -1))
    meta = {c: t.column(c).to_pylist() for c in ("doc_id", "position", "token_text")
            if c in t.column_names}
    return vecs, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="kitft/nla-qwen2.5-7b-L20-av")
    ap.add_argument("--sglang-url", default="http://127.0.0.1:30000")
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True, help="JSONL, one row per request")
    ap.add_argument("--n", type=int, default=200, help="requests (cycles the subset)")
    ap.add_argument("--duration", type=float, default=None,
                    help="instead of --n: keep sending until this many seconds pass")
    ap.add_argument("--warmup", type=int, default=0,
                    help="untimed requests first (not written)")
    ap.add_argument("--all-rows", action="store_true", help="use all rows, not the subset")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    vecs, meta = load_rows(args.parquet, subset_only=not args.all_rows)
    client = nla.NLAClient(resolve_checkpoint(args.checkpoint), sglang_url=args.sglang_url)
    for i in range(args.warmup):
        timed_generate(client, vecs[i % len(vecs)])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    t_begin = time.perf_counter()
    n_done = n_tags = n_err = 0
    with open(args.out, "w") as f:
        i = 0
        while True:
            if args.duration is not None:
                if time.perf_counter() - t_begin >= args.duration:
                    break
            elif i >= args.n:
                break
            r = i % len(vecs)
            try:
                row = timed_generate(client, vecs[r])
            except Exception as e:  # e.g. a profiler stalls the server past the timeout
                f.write(json.dumps({"idx": i, "row": r, "label": args.label,
                                    "error": f"{type(e).__name__}: {e}",
                                    "wall_error": time.time()}) + "\n")
                f.flush()
                n_err += 1
                i += 1
                continue
            row.update({"idx": i, "row": r, "label": args.label,
                        **{k: v[r] for k, v in meta.items()}})
            f.write(json.dumps(row) + "\n")
            f.flush()
            n_done += 1
            n_tags += row["has_tags"]
            i += 1
    el = time.perf_counter() - t_begin
    print(f"[client_timed] {args.label}: {n_done} requests in {el:.1f}s = "
          f"{el / max(n_done, 1):.3f} s/expl, {n_done / el:.3f} expl/s, "
          f"tags {n_tags}/{n_done}, errors {n_err}", flush=True)


if __name__ == "__main__":
    main()
