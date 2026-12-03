#!/usr/bin/env python3
"""Export everything needed to redraw the figures of a vLLM run without the GPU box.

  .venv/bin/python bench/export_graph_data.py <run dir> [--baseline <sglang run dir>]

Writes small CSV files to <run>/data/ (the only raw-ish data of a run that is kept in
git; per-request JSONL, engine logs and traces stay in the tarball):

  points.csv             one row per configuration: every metric of the comparison
                         tables (set = baseline | sweep | budget2048)
  batches.csv            one row per timed batch (set, precision, pass, batch size)
  requests.csv.gz        one row per timed request: tokens and stage times
  baseline_requests.csv  the SGLang baseline's clean-pass requests (client timings)
  quality_scores.csv     AR cosine / MSE per explanation
  quality_sets.csv       mean cosine, MSE, FVE per explanation set
  quality_diffs.csv      paired-bootstrap differences with 95% intervals
  trace_phases.csv       per trace and batch size: GPU busy, graph replays, counters
  kernel_classes.csv     kernel-time share per class (node traces)
  kernels_top.csv        top kernels per trace and batch size
  dmon.csv.gz            nvidia-smi dmon samples (1 s) for the whole session
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_vllm as V  # noqa: E402
import vllm_lib as L  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> int:
    if not rows:
        return 0
    cols: list[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def scalar(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, (list, dict, tuple)):
            continue
        out[k] = round(v, 6) if isinstance(v, float) else v
    return out


def request_rows(d: Path, set_name: str) -> tuple[list[dict], list[dict]]:
    reqs, batches = V.load_sweep(d)
    bk = {(b["pass"], b["batch_idx"]): b for b in batches}
    rr = []
    for r in reqs:
        b = bk.get((r["pass"], r["batch_idx"]))
        if b is None:
            continue
        t = L.request_times(r, b["mono_start"], b["mono_end"])
        rr.append({"set": set_name, "precision": r["precision"], "pass": r["pass"],
                   "batch_size": r["batch_size"], "batch_idx": r["batch_idx"], "row": r["row"],
                   "parquet_row": r["parquet_row"], "batch_valid": int(bool(b.get("valid"))),
                   "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"],
                   "output_tokens": r["output_tokens"], "has_tags": int(bool(r["has_tags"])),
                   "finish_reason": r["finish_reason"], "preemptions": r["num_preemptions"],
                   **{k: round(v, 4) for k, v in t.items()}})
    bb = [{"set": set_name, **{k: (json.dumps(v) if isinstance(v, list) else v)
                               for k, v in b.items() if k != "label"}} for b in batches]
    return rr, bb


def export(run: Path, baseline: Path | None) -> dict:
    out = run / "data"
    out.mkdir(exist_ok=True)
    n = {}
    dmon = []
    for p in sorted(run.glob("dmon_*.txt")):
        dmon += L.parse_dmon_ts(p)
    n["dmon.csv.gz"] = write_csv(out / "dmon.csv.gz", dmon)

    points, reqs, batches = [], [], []
    base = V.baseline_stats(baseline) if baseline else None
    if base:
        points.append({"set": "baseline", "precision": "bf16", "engine": "sglang0.5.6",
                       "copied_cells": ";".join(base.get("copied", [])), **scalar(base)})
    for name, set_name in (("sweep_bf16", "sweep"), ("sweep_int8", "sweep"), ("budget_bf16", "budget2048")):
        d = run / name
        if not (d / "batches.jsonl").exists():
            continue
        prec = name.split("_")[1]
        for p in V.sweep_points(d, dmon):
            points.append({"set": set_name, "precision": prec, "engine": "vllm0.34.0", **scalar(p)})
        rr, bb = request_rows(d, set_name)
        reqs += rr
        batches += bb
    n["points.csv"] = write_csv(out / "points.csv", points)
    n["requests.csv.gz"] = write_csv(out / "requests.csv.gz", reqs)
    n["batches.csv"] = write_csv(out / "batches.csv", batches)

    if baseline:
        rows = []
        for p in sorted((baseline / "clean").glob("pass*.jsonl")):
            for r in L.read_jsonl(p):
                if "error" in r:
                    continue
                mi = r.get("meta_info") or {}
                rows.append({"pass": p.stem[4:], "row": r.get("row"),
                             **{k: r.get(k) for k in ("embed_ms", "serialize_ms", "http_ms", "parse_ms",
                                                      "extract_ms", "total_ms")},
                             "output_tokens": mi.get("completion_tokens"),
                             "prompt_tokens": mi.get("prompt_tokens"),
                             "has_tags": int(bool(r.get("has_tags")))})
        n["baseline_requests.csv"] = write_csv(out / "baseline_requests.csv", rows)

    q = run / "quality"
    if (q / "preds.npz").exists():
        n["quality_scores.csv"] = write_csv(out / "quality_scores.csv", L.read_jsonl(q / "scores.jsonl"))
        z = np.load(q / "preds.npz")
        scale, gold = float(z["mse_scale"]), z["gold"]
        sets = []
        for s in sorted(k[6:] for k in z.files if k.startswith("pred__")):
            pred, pos = z[f"pred__{s}"], z[f"rows__{s}"]
            cos, mse = V.cos_mse(pred, gold[pos], scale)
            sets.append({"set": s, "n": len(pos), "mean_cos": float(cos.mean()),
                         "mean_mse": float(mse.mean()), "fve": V.fve(pred, gold[pos], scale)})
        n["quality_sets.csv"] = write_csv(out / "quality_sets.csv", sets)
        _, comps = V.quality_section(run)
        diffs = []
        for name, c in comps.items():
            row = {"difference": name}
            for k, v in c.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    row[f"{k}_lo"], row[f"{k}_hi"] = float(v[0]), float(v[1])
                elif not isinstance(v, (list, tuple, dict)):
                    row[k] = v
            diffs.append(row)
        n["quality_diffs.csv"] = write_csv(out / "quality_diffs.csv", diffs)

    phases, classes, tops = [], [], []
    for d in sorted(run.glob("trace_*")):
        parts = d.name.split("_")
        if len(parts) != 3:
            continue
        _, res = V.trace_tables(d)
        for B, st in res.items():
            key = {"trace": d.name, "precision": parts[1], "mode": parts[2], "batch_size": B}
            phases.append({**key, "window_s": st["window_s"], "gpu_busy": st["busy"],
                           "kernels": st["n"], "kernel_total_ms": st["total_ms"],
                           "graph_replays": st["n_graphs"], "graph_replay_ms_p50": st["graph_ms_p50"],
                           **{f"metric: {k}": v for k, v in st["metrics"].items()}})
            if parts[2] != "node":
                continue
            classes += [{**key, "class": c, "share": v} for c, v in st["classes"].items()]
            tops += [{**key, "kernel": t["name"], "class": t["cls"], "total_ms": t["ms"],
                      "share": t["share"], "count": t["count"], "full_name": t["full"]} for t in st["top"]]
    n["trace_phases.csv"] = write_csv(out / "trace_phases.csv", phases)
    n["kernel_classes.csv"] = write_csv(out / "kernel_classes.csv", classes)
    n["kernels_top.csv"] = write_csv(out / "kernels_top.csv", tops)
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--baseline", default=None)
    a = ap.parse_args()
    n = export(Path(a.run), Path(a.baseline) if a.baseline else None)
    for k, v in n.items():
        print(f"{k}: {v} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
