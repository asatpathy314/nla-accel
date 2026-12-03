#!/usr/bin/env python3
"""Build the fixed 125 x 3,584 prompt embedding once with the released client.

Runs in `.venv` (the environment the released client supports: under the vLLM
environment's transformers 5.x, `apply_chat_template(tokenize=True)` returns a
BatchEncoding and the client's own sidecar check fails). The vLLM process then
only copies this base and overwrites the injected row (vllm_lib.build_prompts).

Writes bench/work/prompt_base.npz:
  base           [T, d] float32, NLAClient._build_embeds(vector at timed position 0)
  inject_pos     row index of the injected vector
  injection_scale, prompt_len
  check_rows     parquet rows used for the equality check
  check_embeds   [k, T, d] float32, NLAClient._build_embeds for those rows

and asserts that the fast path equals _build_embeds exactly on the check rows.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from client_timed import nla, resolve_checkpoint  # noqa: E402  (adds the NLA repo to sys.path)
from vllm_lib import build_prompts, fixed_order, load_vectors  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="kitft/nla-qwen2.5-7b-L20-av")
    ap.add_argument("--parquet", default="bench/work/activations.parquet")
    ap.add_argument("--out", default="bench/work/prompt_base.npz")
    args = ap.parse_args()

    vecs, meta = load_vectors(args.parquet)
    timed, held = fixed_order(meta["subset_order"])
    client = nla.NLAClient(resolve_checkpoint(args.checkpoint))

    check_rows = [int(timed[0]), int(timed[1]), int(timed[len(timed) // 2]),
                  int(timed[-1]), int(held[0])]
    full = [client._build_embeds(torch.as_tensor(vecs[r]), None) for r in check_rows]
    prompt_len = full[0][1]
    check = np.stack([e for e, _ in full])
    differs = np.flatnonzero((check[0] != check[1]).any(axis=1))
    assert len(differs) == 1, f"expected one injected row, got {differs}"
    p = int(differs[0])
    base = check[0]
    assert base.shape == (prompt_len, client.cfg.d_model)

    fast = build_prompts(torch.as_tensor(base), p, vecs[check_rows],
                         client.cfg.injection_scale, nla.normalize_activation,
                         dtype=torch.float32)
    for k, r in enumerate(check_rows):
        assert torch.equal(fast[k], torch.as_tensor(check[k])), f"fast path differs on row {r}"

    np.savez(args.out, base=base, inject_pos=p, prompt_len=prompt_len,
             injection_scale=client.cfg.injection_scale,
             check_rows=np.array(check_rows), check_embeds=check)
    print(f"[prompt_base] {args.out}: prompt_len={prompt_len} inject_pos={p} "
          f"scale={client.cfg.injection_scale}; fast path == _build_embeds on rows {check_rows}")


if __name__ == "__main__":
    main()
