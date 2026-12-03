#!/usr/bin/env python3
"""Score explanations with the released activation reconstructor (NLACritic).

Runs in `.venv` (the environment the released client supports), in its own
process after the vLLM engines are shut down.

  .venv/bin/python bench/score_ar.py --out <dir> \
      --set bf16_seed1=<run>/quality_bf16/seed1.jsonl \
      --set sglang=<baseline>/clean/pass1.jsonl [--limit 3]

Each JSONL row needs `row` (position in the benchmark order; < 200 = the seeded
subset, which is also the baseline client's `row`) and `explanation` (or `text`
when the tags are missing, as the released client returns). The gold vector is
the workload row at that position.

Writes <out>/scores.jsonl (one row per explanation: set, row, parquet_row, mse,
cos, has_tags) and <out>/preds.npz (per set: raw predicted vectors [n, d] and
rows; plus the gold vectors and mse_scale) for the FVE computation in
analyze_vllm.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from client_timed import nla, resolve_checkpoint  # noqa: E402
import vllm_lib as L  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="kitft/nla-qwen2.5-7b-L20-ar")
    ap.add_argument("--parquet", default=str(HERE / "work" / "activations.parquet"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=JSONL")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N rows per set")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vecs, meta = L.load_vectors(args.parquet)
    timed, _ = L.fixed_order(meta["subset_order"])
    critic = nla.NLACritic(resolve_checkpoint(args.checkpoint), device=args.device)

    arrays: dict = {"mse_scale": np.float64(critic.mse_scale)}
    n_bad = 0
    with open(out / "scores.jsonl", "w") as f:
        for spec in args.set:
            name, path = spec.split("=", 1)
            rows = L.read_jsonl(Path(path))
            rows = [r for r in rows if "error" not in r and r.get("row") is not None and r["row"] < 200]
            if args.limit:
                rows = rows[: args.limit]
            if not rows:
                print(f"[score_ar] {name}: no rows in {path}; skipped")
                continue
            t0 = time.time()
            preds, pos = [], []
            for r in rows:
                text = r.get("explanation") or r["text"]
                gold = vecs[int(timed[r["row"]])]
                mse, cos = critic.score(text, gold)
                preds.append(critic.reconstruct(text).numpy())
                pos.append(r["row"])
                ok = math.isfinite(mse) and math.isfinite(cos)
                n_bad += not ok
                f.write(json.dumps({"set": name, "row": r["row"], "parquet_row": int(timed[r["row"]]),
                                    "mse": mse, "cos": cos, "has_tags": bool(r.get("has_tags")),
                                    "seed": r.get("seed")}) + "\n")
            arrays[f"pred__{name}"] = np.stack(preds).astype(np.float32)
            arrays[f"rows__{name}"] = np.array(pos)
            f.flush()
            print(f"[score_ar] {name}: {len(rows)} explanations, {time.time() - t0:.0f} s")
    arrays["gold"] = vecs[timed[:200]]
    np.savez_compressed(out / "preds.npz", **arrays)
    scores = L.read_jsonl(out / "scores.jsonl")
    for name in sorted({s["set"] for s in scores}):
        c = [s["cos"] for s in scores if s["set"] == name]
        print(f"[score_ar] {name}: n={len(c)} mean cos {sum(c) / len(c):.4f}")
    print(f"[score_ar] non-finite scores: {n_bad}")
    return 1 if n_bad or not scores else 0


if __name__ == "__main__":
    sys.exit(main())
