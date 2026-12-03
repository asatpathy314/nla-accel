#!/usr/bin/env python3
"""Build the int8 (W8A8) copy of the AV without calibration data.

Runs in `.venv-llmc`. The W8A8 preset is static per-channel int8 weights plus
per-token dynamic int8 activations, so no activation ranges are stored and no
data is needed. Pattern from llm-compressor's examples/model_free_ptq.

  .venv-llmc/bin/python bench/build_int8.py --src <AV snapshot dir> \
      --out bench/work/av_int8_w8a8

Writes <out>/int8_build_report.json: which tensors were quantized (should be the
attention and MLP linear layers of all 28 blocks and nothing else), dtypes kept,
folder size, package versions. Idempotent (skips the build if the report exists).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from collections import Counter
from pathlib import Path

IGNORE = ["lm_head", "re:.*norm.*", "re:.*embed_tokens.*"]
COPY = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
        "added_tokens.json", "special_tokens_map.json", "chat_template.jinja",
        "generation_config.json", "nla_meta.yaml"]
LINEAR_RE = re.compile(
    r"^model\.layers\.(\d+)\.(self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight$")


def inspect(folder: Path) -> dict:
    """Tensor inventory of a checkpoint folder from the safetensors headers."""
    tensors = {}
    for sf in sorted(folder.glob("*.safetensors")):
        with open(sf, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                tensors[k] = (v["dtype"], v["shape"], v["data_offsets"][1] - v["data_offsets"][0])
    return tensors


def report(folder: Path) -> dict:
    t = inspect(folder)
    int8 = sorted(k for k, (d, _, _) in t.items() if d == "I8")
    quant_linear = [k for k in int8 if LINEAR_RE.match(k)]
    other_int8 = [k for k in int8 if not LINEAR_RE.match(k)]
    layers = sorted({int(LINEAR_RE.match(k).group(1)) for k in quant_linear})
    kinds = Counter(LINEAR_RE.match(k).group(2) for k in quant_linear)
    float_linear = sorted(k for k, (d, _, _) in t.items() if LINEAR_RE.match(k) and d != "I8")
    aux = Counter(k.rsplit(".", 1)[-1] for k in t if not k.endswith((".weight", ".bias")))
    not_quant = sorted(k for k, (d, s, _) in t.items()
                       if d != "I8" and len(s) == 2 and k.endswith(".weight"))
    return {
        "n_tensors": len(t),
        "n_int8_tensors": len(int8),
        "int8_linear_by_kind": dict(kinds),
        "layers_quantized": len(layers),
        "int8_tensors_outside_block_linears": other_int8,
        "block_linears_left_float": float_linear,
        "two_dim_weights_left_float": not_quant,
        "auxiliary_tensors": dict(aux),
        "dtype_bytes": {d: sum(b for dd, _, b in t.values() if dd == d)
                        for d in sorted({d for d, _, _ in t.values()})},
        "folder_bytes": sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()),
        "as_expected": (len(layers) == 28 and len(quant_linear) == 28 * 7
                        and not other_int8 and not float_linear),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="AV snapshot directory")
    ap.add_argument("--out", default="bench/work/av_int8_w8a8")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    rep_path = out / "int8_build_report.json"
    if rep_path.exists():
        print(f"[int8] {out} already built; report: {rep_path}")
        print(json.dumps(json.loads(rep_path.read_text()), indent=1)[:1500])
        return

    from importlib.metadata import version

    from llmcompressor import model_free_ptq

    t0 = time.time()
    model_free_ptq(model_stub=str(src), save_directory=str(out), scheme="W8A8",
                   ignore=IGNORE, device=args.device)
    copied = []
    for name in COPY:
        if (src / name).exists() and not (out / name).exists():
            shutil.copy2(src / name, out / name)
            copied.append(name)
    rep = report(out)
    rep.update({"build_seconds": round(time.time() - t0, 1), "scheme": "W8A8", "ignore": IGNORE,
                "copied_files": copied, "source": str(src),
                "llmcompressor": version("llmcompressor"),
                "compressed_tensors": version("compressed-tensors"),
                "quantization_config": json.loads((out / "config.json").read_text())
                .get("quantization_config")})
    rep_path.write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "quantization_config"}, indent=1))
    print(f"[int8] built {out} in {rep['build_seconds']} s, "
          f"{rep['folder_bytes'] / 2**30:.2f} GiB, as_expected={rep['as_expected']}")


if __name__ == "__main__":
    main()
