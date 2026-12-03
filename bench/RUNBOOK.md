# Runbook: profile the released NLA inference setup

One GPU VM with root (A100 40 GB for the baseline). Everything heavy lives in the
project folder so it survives the VM if the folder is on persistent storage
(on Lambda: `/lambda/nfs/<fs>`).

## 0. Before renting (any machine, no GPU)

```bash
.venv/bin/python -m pytest bench/tests -q      # parsers + client (mock server)
bash -n bench/setup_vm.sh bench/run_session.sh
bash bench/run_session.sh --dry-run             # stage list and budget
```

## 1. On the VM

```bash
cd /path/to/comp-arch-proj
echo "HF_TOKEN=hf_..." > .env && chmod 600 .env  # only needed if not already there
tmux new -s nla                                  # survives ssh drops

bash bench/setup_vm.sh 2>&1 | tee bench/logs/setup.log     # 15-25 min first time, idempotent
bash bench/run_session.sh 2>&1 | tee bench/logs/session.log # ~75-100 min, unattended
```

Options: `--budget-minutes 90`, `--stages 0,1,2,3,9`, `--n 200 --passes 3`,
`--tag fp8` (appended to the results folder name), and
`--resume bench/results/<run> --stages 4,9` to redo some stages into an existing
results folder (later rows in `stages.tsv` supersede earlier ones).

The driver stops early if the smoke test (stage 2) fails: check
`bench/results/<run>/smoke/` and the `server_smoke.log`, fix, re-run.

## 2. Results

`bench/results/<date>_<GPU>_sglang<ver>[_tag]/`:

| Path | What |
|---|---|
| `summary.md` | Headline numbers, tables 2/4/5, ranked cost list |
| `figures/` | fig1 stage breakdown, fig3 GPU timeline |
| `stages.tsv` | per-stage status and duration |
| `env/` | nvidia-smi -q, pip freeze, versions, commits, checkpoint revisions |
| `clean/pass*.jsonl` | per-request client timers + `meta_info` (saved explanations for offline grading) |
| `pyspy/*.speedscope.json` | flame graphs (open at https://www.speedscope.app) |
| `timestamps/` | server timestamps pass + `/metrics` scrapes |
| `nsys_timeline/`, `nsys_kernels/` | `.nsys-rep` (open in Nsight Systems GUI) + SQLite export |
| `torch_profiler/traces/` | `*-EXTEND/DECODE.trace.json.gz` (open in Perfetto) |
| `server_*.log` | SGLang logs (batch size, `#cached-token`, backend) |

A tarball `bench/results/<run>.tar.gz` (without the large SQLite exports) is made at the end.

Re-run the analysis alone: `.venv/bin/python bench/analyze.py bench/results/<run>`.

## 3. Pulling results off the VM

If the project folder is not on persistent storage:

```bash
scp ubuntu@<vm-ip>:/path/to/comp-arch-proj/bench/results/<run>.tar.gz .
```

## Notes

- **Server timestamps.** SGLang 0.5.6 forwards a non-streaming request's output only every
  50 tokens, so `meta_info.prefill_finished_ts` marks token 50, not the first token.
  `analyze.py` takes decode time from the nsys step period instead (stage 6 is needed for
  a correct view 1).
- **py-spy** 0.4.4 segfaults with `--subprocesses` here; stage 4 attaches one py-spy per
  process. Blocking sampling slows requests ~24%; native capture uses `--nonblocking`.
- **GPU counters.** If `/proc/driver/nvidia/params` shows `RmProfilingAdminOnly: 1`,
  `run_session.sh` runs nsys under `sudo` (setup writes the modprobe option that lifts
  the restriction after a reboot).
- **Re-runs on another SGLang version:** for 1.0.0 change `--disable-cuda-graph` in
  stage 8 to `--disable-decode-cuda-graph --disable-prefill-cuda-graph` and the pin in
  `setup_vm.sh`.
- **Session 2 (Nsight Compute)** is not in this driver; it needs the kernel names from Table 4a.

## vLLM session (engine switch, batch sweep, int8)

After the baseline setup above:

```bash
bash bench/setup_vllm.sh 2>&1 | tee bench/logs/setup_vllm.log   # .venv-vllm, .venv-llmc, AR checkpoint (~15 min on NFS)
.venv/bin/python bench/extend_workload.py                        # once: 1,000 -> 1,100 real vectors
tmux new -s nla
bash bench/run_vllm_session.sh 2>&1 | tee bench/logs/vllm_session.log   # ~3 h, unattended
```

Stages: 0 env, 1 prep (workload, fixed prompt embedding), 2 checks bf16, 3 checks int8 (builds
`bench/work/av_int8_w8a8`, short kernel trace), 4 AR check, 5 bf16 sweep, 6 token-budget
sensitivity, 7 int8 sweep, 8 quality (two seeds per precision + AR scores), 9 kernel traces,
10 summary + tarball. `--stages`, `--resume <run>`, `--tag`, `--dry-run` as in `run_session.sh`.
A stage whose check stage failed is skipped; everything else still runs.

Results: `bench/results/<date>_<GPU>_vllm<ver>[_tag]/` with `summary.md` (comparison table
first), `figures/`, one folder per stage (`engine.log`, per-request `pass*.jsonl`,
`batches.jsonl`), `quality/`, `trace_*/`. Re-run the analysis alone:
`.venv/bin/python bench/analyze_vllm.py bench/results/<run> --baseline bench/results/<sglang run>`.

Pieces: `vllm_bench.py` (in-process engine: checks / sweep / quality / trace), `vllm_lib.py`
(pure helpers), `build_prompt_base.py` (released client builds the prompt embedding, in
`.venv`), `build_int8.py` (`.venv-llmc`), `score_ar.py` (released `NLACritic`, in `.venv`),
`analyze_vllm.py`.

Data for redrawing figures away from the GPU box is exported to `<run>/data/` (small CSVs,
kept in git) by stage 10, or by hand:
`.venv/bin/python bench/export_graph_data.py <run> --baseline <sglang run>`. Columns are
described in the script's docstring.
