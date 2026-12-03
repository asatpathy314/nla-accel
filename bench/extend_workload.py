#!/usr/bin/env python3
"""Append real activation vectors from more MMLU questions to activations.parquet.

Same recipe as make_workload.py (same model, prompt, greedy generation, layer 20,
50 seeded positions per response); the questions are drawn with a new seed and
exclude those already used (`mmlu_index` in transcripts.jsonl). Existing rows and
their `subset_order` are kept as they are; new rows get subset_order = -1 and
doc_id continuing after the existing ones.

  .venv/bin/python bench/extend_workload.py            # 1,000 -> 1,100 rows

The original files are kept next to the new ones as *.orig (first run only).
Idempotent: does nothing if the parquet already has the extra questions.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_workload import D_MODEL, LAYER, format_question, pick_positions  # noqa: E402


def pick_new_questions(n_total: int, used: set[int], k: int, seed: int) -> list[int]:
    """k question indices not in `used`, seeded, sorted."""
    rng = random.Random(seed)
    cand = [i for i in range(n_total) if i not in used]
    return sorted(rng.sample(cand, k))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default="bench/work/activations.parquet")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n-questions", type=int, default=2)
    ap.add_argument("--positions-per-doc", type=int, default=50)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(args.parquet)
    tpath = path.with_name("transcripts.jsonl")
    old = pq.read_table(path)
    transcripts = [json.loads(l) for l in tpath.read_text().splitlines() if l.strip()]
    if any(t.get("extension_seed") == args.seed for t in transcripts):
        print(f"[extend] already extended with seed {args.seed}: {old.num_rows} rows; nothing to do")
        return

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    ds = load_dataset("cais/mmlu", "all", split="test")
    used = {t["mmlu_index"] for t in transcripts}
    qidx = pick_new_questions(len(ds), used, args.n_questions, args.seed)
    assert not set(qidx) & used
    questions = [ds[i] for i in qidx]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    model.to("cuda").eval()
    special = set(tok.all_special_ids)
    prompts = [tok.apply_chat_template([{"role": "user", "content": format_question(q)}],
                                       tokenize=False, add_generation_prompt=True)
               for q in questions]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        gen = model.generate(**enc, do_sample=False, max_new_tokens=args.max_new_tokens,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id)

    first_doc = max(t["doc_id"] for t in transcripts) + 1
    rows = {"activation_vector": [], "doc_id": [], "position": [], "token_text": []}
    new_tr = []
    pos_rng = random.Random(args.seed + 1)
    for j, (q, p) in enumerate(zip(questions, prompts)):
        d = first_doc + j
        prompt_ids = tok(p, add_special_tokens=False)["input_ids"]
        resp_ids = gen[j, enc["input_ids"].shape[1]:].tolist()
        while resp_ids and resp_ids[-1] == tok.pad_token_id:
            resp_ids.pop()
        ids = prompt_ids + resp_ids
        with torch.no_grad():
            hs = model(torch.tensor([ids], device="cuda"),
                       output_hidden_states=True).hidden_states[LAYER + 1][0]
        positions = pick_positions(len(prompt_ids), ids, special,
                                   args.positions_per_doc, pos_rng)
        acts = hs[positions].float().cpu().numpy()
        assert acts.shape[1] == D_MODEL
        for p_, a in zip(positions, acts):
            rows["activation_vector"].append(a.astype(np.float32))
            rows["doc_id"].append(d)
            rows["position"].append(p_)
            rows["token_text"].append(tok.decode([ids[p_]]))
        new_tr.append({
            "doc_id": d, "mmlu_index": qidx[j], "subject": q["subject"],
            "answer": "ABCD"[q["answer"]], "prompt_tokens": len(prompt_ids),
            "response_tokens": len(resp_ids), "n_positions": len(positions),
            "response": tok.decode(resp_ids, skip_special_tokens=True),
            "extension_seed": args.seed,
        })
        print(f"[extend] doc {d} (mmlu {qidx[j]}): {len(resp_ids)} response tokens, "
              f"{len(positions)} positions")

    n_new = len(rows["doc_id"])
    flat = np.concatenate(rows["activation_vector"]).astype(np.float32)
    assert np.isfinite(flat).all()
    new = pa.table({
        "activation_vector": pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float32()), D_MODEL),
        "doc_id": pa.array(rows["doc_id"], pa.int32()),
        "position": pa.array(rows["position"], pa.int32()),
        "token_text": pa.array(rows["token_text"], pa.string()),
        "subset_order": pa.array(np.full(n_new, -1, dtype=np.int32), pa.int32()),
    }).cast(old.schema)
    both = pa.concat_tables([old, new])

    for f in (path, tpath):
        bak = f.with_name(f.name + ".orig")
        if not bak.exists():
            shutil.copy2(f, bak)
    pq.write_table(both, path)
    with open(tpath, "a") as f:
        for t in new_tr:
            f.write(json.dumps(t) + "\n")

    # The old rows must be unchanged.
    chk = pq.read_table(path)
    assert chk.slice(0, old.num_rows).equals(old), "existing rows changed"
    norms = np.linalg.norm(flat.reshape(n_new, D_MODEL), axis=1)
    print(f"[extend] {old.num_rows} + {n_new} = {chk.num_rows} rows in {path}; new rows L2 norm "
          f"median {np.median(norms):.1f}, max {norms.max():.1f}; {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
