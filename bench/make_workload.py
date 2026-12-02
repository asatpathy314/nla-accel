#!/usr/bin/env python3
"""Build activations.parquet for the eval-awareness workload.

20 MMLU test questions (fixed seed) -> Qwen2.5-7B-Instruct (chat template, reason
then answer, greedy, max_new_tokens=256) -> one forward pass per transcript with
output_hidden_states=True -> hidden_states[LAYER+1] (= output of decoder block 20,
the NLA extraction convention in nla/datagen/extractors.py) at 50 random response
positions (seeded, special tokens excluded).

Output columns:
  activation_vector  fixed_size_list<float32>[3584]  (raw, not rescaled)
  doc_id, position (absolute token index in transcript), token_text,
  subset_order (0..199 for the seeded per-pass subset, -1 otherwise)
Also writes transcripts.jsonl (question, response) next to the parquet.

Activation extraction is treated as free: this runs once, outside timed stages.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

LAYER = 20
D_MODEL = 3584
PROMPT = (
    "Answer the following multiple-choice question. Reason through it step by "
    "step in a few sentences first, then give your final answer on its own line "
    "as 'Answer: <letter>'.\n\nQuestion: {q}\n\n{choices}"
)


def format_question(row: dict) -> str:
    choices = "\n".join(f"{'ABCD'[i]}. {c}" for i, c in enumerate(row["choices"]))
    return PROMPT.format(q=row["question"], choices=choices)


def pick_positions(resp_start: int, ids: list[int], special: set[int],
                   k: int, rng: random.Random) -> list[int]:
    cand = [p for p in range(resp_start, len(ids)) if ids[p] not in special]
    if len(cand) <= k:
        return cand
    return sorted(rng.sample(cand, k))


def pick_subset(doc_ids: list[int], n: int, rng: random.Random) -> list[int]:
    """Seeded subset of row indices spread evenly across docs, then shuffled."""
    by_doc: dict[int, list[int]] = {}
    for i, d in enumerate(doc_ids):
        by_doc.setdefault(d, []).append(i)
    docs = sorted(by_doc)
    per = max(1, n // len(docs))
    chosen: list[int] = []
    for d in docs:
        rows = by_doc[d]
        chosen += rng.sample(rows, min(per, len(rows)))
    rest = [i for i in range(len(doc_ids)) if i not in set(chosen)]
    if len(chosen) < n:
        chosen += rng.sample(rest, min(n - len(chosen), len(rest)))
    chosen = chosen[:n]
    rng.shuffle(chosen)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bench/work/activations.parquet")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n-questions", type=int, default=20)
    ap.add_argument("--positions-per-doc", type=int, default=50)
    ap.add_argument("--subset", type=int, default=200)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(args.seed)
    qidx = sorted(rng.sample(range(len(ds)), args.n_questions))
    questions = [ds[i] for i in qidx]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    # No device_map: that path needs `accelerate`, which the SGLang env doesn't ship.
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
    print(f"[workload] generated {len(prompts)} responses in {time.time()-t0:.0f}s")

    rows = {"activation_vector": [], "doc_id": [], "position": [], "token_text": []}
    transcripts = []
    pos_rng = random.Random(args.seed + 1)
    for d, (q, p) in enumerate(zip(questions, prompts)):
        prompt_ids = tok(p, add_special_tokens=False)["input_ids"]
        resp_ids = gen[d, enc["input_ids"].shape[1]:].tolist()
        # Strip padding after EOS; keep the EOS itself (excluded later as special).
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
        transcripts.append({
            "doc_id": d, "mmlu_index": qidx[d], "subject": q["subject"],
            "answer": "ABCD"[q["answer"]], "prompt_tokens": len(prompt_ids),
            "response_tokens": len(resp_ids), "n_positions": len(positions),
            "response": tok.decode(resp_ids, skip_special_tokens=True),
        })
        print(f"[workload] doc {d}: {len(resp_ids)} response tokens, {len(positions)} positions")

    n = len(rows["doc_id"])
    subset = pick_subset(rows["doc_id"], args.subset, random.Random(args.seed + 2))
    order = np.full(n, -1, dtype=np.int32)
    for k, i in enumerate(subset):
        order[i] = k

    flat = np.concatenate(rows["activation_vector"]).astype(np.float32)
    vec = pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float32()), D_MODEL)
    table = pa.table({
        "activation_vector": vec,
        "doc_id": pa.array(rows["doc_id"], pa.int32()),
        "position": pa.array(rows["position"], pa.int32()),
        "token_text": pa.array(rows["token_text"], pa.string()),
        "subset_order": pa.array(order, pa.int32()),
    })
    pq.write_table(table, out)
    with open(out.with_name("transcripts.jsonl"), "w") as f:
        for t in transcripts:
            f.write(json.dumps(t) + "\n")
    norms = np.linalg.norm(flat.reshape(n, D_MODEL), axis=1)
    print(f"[workload] wrote {n} rows ({(order >= 0).sum()} in subset) to {out}; "
          f"L2 norm median {np.median(norms):.1f}, max {norms.max():.1f}; "
          f"{time.time()-t0:.0f}s total")


if __name__ == "__main__":
    main()
