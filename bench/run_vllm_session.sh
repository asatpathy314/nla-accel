#!/usr/bin/env bash
# Unattended session: vLLM migration, batch sweep and int8 on one GPU.
#
#   bash bench/run_vllm_session.sh                    # all stages
#   bash bench/run_vllm_session.sh --stages 0,1,2     # subset
#   bash bench/run_vllm_session.sh --dry-run          # print the plan only
#   bash bench/run_vllm_session.sh --tag rerun        # appended to the results folder name
#   bash bench/run_vllm_session.sh --resume bench/results/<run> --stages 9,10
#
# Stages run in order. A failing stage is logged and the session continues; a stage
# whose prerequisite check failed is skipped (e.g. no int8 stage runs if the int8
# checks failed, every bf16 stage still does). With --resume, later rows in
# stages.tsv supersede earlier ones.
#
# Needs: bench/setup_vm.sh, bench/setup_vllm.sh, bench/extend_workload.py (once).
set -uo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="$PROJ/bench"
cd "$PROJ"

STAGES="0,1,2,3,4,5,6,7,8,9,10"; DRY=0; TAG=""; RESUME=""; PASSES=3
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stages) STAGES="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    --tag) TAG="_$2"; shift 2;;
    --resume) RESUME="$2"; shift 2;;
    --passes) PASSES="$2"; shift 2;;
    -h|--help) sed -n 2,15p "$0"; exit 0;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

declare -A NAME=([0]=env [1]=prep [2]=checks_bf16 [3]=checks_int8 [4]=checks_ar
                 [5]=sweep_bf16 [6]=budget_bf16 [7]=sweep_int8 [8]=quality [9]=traces [10]=package)
declare -A EST=([0]=1 [1]=1 [2]=5 [3]=15 [4]=2 [5]=45 [6]=6 [7]=45 [8]=12 [9]=30 [10]=5)
# Stage -> the check stage it depends on ("" = none).
declare -A NEEDS=([5]=checks_bf16 [6]=checks_bf16 [7]=checks_int8)

if [[ $DRY -eq 1 ]]; then
  echo "Session plan (passes=$PASSES):"; tot=0
  for s in ${STAGES//,/ }; do
    printf "  %2s  %-12s ~%2s min  %s\n" "$s" "${NAME[$s]}" "${EST[$s]}" "${NEEDS[$s]:+needs ${NEEDS[$s]}}"
    tot=$((tot + EST[$s]))
  done
  echo "  estimated total: ${tot} min"; exit 0
fi

# ── Config ──────────────────────────────────────────────────────────────────
[[ -f .env ]] && { set -a; source .env; set +a; }
export HF_HOME="${HF_HOME:-$PROJ/hf_cache}"
export PYTHONUNBUFFERED=1
export PATH="$HOME/.local/bin:$PATH"
PY="$PROJ/.venv/bin/python"            # released client, AR, analysis
VPY="$PROJ/.venv-vllm/bin/python"      # vLLM
LPY="$PROJ/.venv-llmc/bin/python"      # llm-compressor
for p in "$PY" "$VPY" "$LPY"; do
  [[ -x "$p" ]] || { echo "missing $p; run bench/setup_vm.sh and bench/setup_vllm.sh"; exit 1; }
done
WORK="$BENCH/work"; PARQUET="$WORK/activations.parquet"
snap() { ls -d "$HF_HOME/hub/models--${1//\//--}/snapshots/"*/ 2>/dev/null | head -1 | sed 's#/$##'; }
AV_DIR="$(snap kitft/nla-qwen2.5-7b-L20-av)"
AR_DIR="$(snap kitft/nla-qwen2.5-7b-L20-ar)"
INT8_DIR="$WORK/av_int8_w8a8"
BASELINE="${BASELINE:-$(ls -d "$BENCH"/results/*_sglang0.5.6 2>/dev/null | sort | tail -1)}"
[[ -n "$AV_DIR" ]] || { echo "AV checkpoint not in $HF_HOME"; exit 1; }

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_SLUG=$(echo "$GPU_NAME" | sed 's/NVIDIA //; s/[^A-Za-z0-9]\+/-/g; s/-$//')
VLLM_VER=$("$VPY" -c "from importlib.metadata import version; print(version('vllm'))")
RUN_ID="$(date +%Y%m%d_%H%M)_${GPU_SLUG}_vllm${VLLM_VER}${TAG}"
OUT="$BENCH/results/$RUN_ID"
if [[ -n "$RESUME" ]]; then
  OUT="$(cd "$RESUME" && pwd)"; RUN_ID="$(basename "$OUT")"
  grep -q "$GPU_SLUG" <<< "$RUN_ID" || { echo "refusing: $RUN_ID is not from $GPU_NAME"; exit 1; }
fi
mkdir -p "$OUT"
exec > >(tee -a "$OUT/session.log") 2>&1
T0=$SECONDS
log() { printf '[%s +%dm] %s\n' "$(date +%H:%M:%S)" $(( (SECONDS - T0) / 60 )) "$*"; }
echo "run_id=$RUN_ID gpu='$GPU_NAME' stages=$STAGES"
if [[ -z "$RESUME" ]]; then
  printf "stage\tname\tstatus\tstart_unix\tend_unix\tseconds\n" > "$OUT/stages.tsv"
  printf "gpu_name\t%s\nvllm\t%s\nrun_id\t%s\nbaseline\t%s\nav_dir\t%s\nar_dir\t%s\n" \
    "$GPU_NAME" "$VLLM_VER" "$RUN_ID" "$BASELINE" "$AV_DIR" "$AR_DIR" > "$OUT/run_info.tsv"
else
  log "resuming into $OUT; later rows in stages.tsv supersede earlier ones"
fi

NSYS_SUDO=()
if grep -q "RmProfilingAdminOnly: 1" /proc/driver/nvidia/params 2>/dev/null; then
  NSYS_SUDO=(sudo -E env "PATH=$PATH" "HF_HOME=$HF_HOME" "HOME=$HOME" "PYTHONUNBUFFERED=1")
  log "GPU counters restricted to admin users: nsys runs under sudo"
fi

# ── Helpers ─────────────────────────────────────────────────────────────────
stage_ok() {  # last status of a named stage in stages.tsv
  [[ "$(awk -F'\t' -v n="$1" '$2==n{s=$3} END{print s}' "$OUT/stages.tsv")" == ok ]]
}

DMON_PID=""
start_dmon() {  # one file per driver invocation; batches are matched by wall-clock time
  nvidia-smi dmon -s pucm -d 1 -o DT > "$OUT/dmon_$(date +%s).txt" 2>&1 &
  DMON_PID=$!
}
stop_dmon() { [[ -n "$DMON_PID" ]] && kill "$DMON_PID" 2>/dev/null; DMON_PID=""; }

gpu_free() {  # wait for the GPU to be empty; kill leftover benchmark processes
  for _ in $(seq 1 60); do
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] && return 0
    sleep 2
  done
  log "GPU still busy; killing leftover benchmark processes"
  sudo -n pkill -KILL -f "[v]llm_bench.py" 2>/dev/null || pkill -KILL -f "[v]llm_bench.py" 2>/dev/null
  sleep 10
}

model_dir() { [[ "$1" == int8 ]] && echo "$INT8_DIR" || echo "$AV_DIR"; }
graph_arg() {  # reuse the CUDA-graph setting the bf16 checks settled on
  [[ -s "$OUT/cudagraph_setting.txt" ]] && echo "--cudagraph $(cat "$OUT/cudagraph_setting.txt")"
}

# engine <dir name> <mode> <precision> [vllm_bench args...]; log in <dir>/engine.log
engine() {
  local name="$1" mode="$2" prec="$3"; shift 3
  local d="$OUT/$name"; mkdir -p "$d"
  gpu_free
  log "engine '$name': $mode $prec $*"
  # The flag is absent from vLLM 0.34.0's source; set anyway as the plan asks. What
  # actually ran is checked from the engine log and the kernel traces.
  VLLM_STRICT_QUANT_SCHEME=$([[ "$prec" == int8 ]] && echo 1 || echo "") \
  "$VPY" "$BENCH/vllm_bench.py" "$mode" --model "$(model_dir "$prec")" --precision "$prec" \
    --out "$d" --parquet "$PARQUET" --engine-log "$d/engine.log" $(graph_arg) "$@" \
    > "$d/engine.log" 2>&1
  local rc=$?
  grep -a "\[vllm_bench" "$d/engine.log" | tail -40
  [[ $rc -ne 0 ]] && { log "engine '$name' exit $rc; tail of log:"; tail -15 "$d/engine.log"; }
  return $rc
}

engine_start_s() {  # last measured engine start for this precision (default 240 s)
  local f; f=$(ls -t "$OUT"/*"$1"*/engine_settings.json 2>/dev/null | head -1)
  [[ -n "$f" ]] && "$PY" -c "import json,sys; print(int(json.load(open(sys.argv[1])).get('engine_start_s', 240)))" "$f" || echo 240
}

# trace <dir name> <precision> <graph|node> <batches> <phase seconds> [extra nsys args]
# Same recipe as run_session.sh's nsys_stage: fixed delay, fixed window, --kill=none.
trace() {
  local name="$1" prec="$2" mode="$3" batches="$4" phase="$5"; shift 5
  local d="$OUT/$name"; mkdir -p "$d"
  gpu_free
  local nph; nph=$(awk -F, '{print NF}' <<< "$batches")
  local delay=$(( $(engine_start_s "$prec") * 3 / 2 + 60 ))
  local win=$(( nph * phase + 45 ))
  local start_at=$(( $(date +%s) + delay + 2 ))
  local cmd=("${NSYS_SUDO[@]}" nsys profile -o "$d/$name" --force-overwrite=true
             --trace=cuda,nvtx,osrt --trace-fork-before-exec=true "--cuda-graph-trace=$mode"
             "--delay=$delay" "--duration=$win" --kill=none "$@"
             env "VLLM_STRICT_QUANT_SCHEME=$([[ "$prec" == int8 ]] && echo 1 || echo "")"
             "$VPY" "$BENCH/vllm_bench.py" trace --model "$(model_dir "$prec")" --precision "$prec"
             --out "$d" --parquet "$PARQUET" --engine-log "$d/engine.log" $(graph_arg)
             --batches "$batches" --phase-seconds "$phase" --start-at "$start_at"
             --hold-until "$(( start_at + win + 8 ))")
  printf '%q ' "${cmd[@]}" > "$d/nsys_cmd.txt"
  log "nsys $mode trace '$name' ($prec, batches $batches): delay ${delay}s, window ${win}s"
  setsid "${cmd[@]}" > "$d/engine.log" 2>&1 &
  local pid=$!
  # nsys writes the report when the window closes; the benchmark exits on its own after.
  for _ in $(seq 1 $(( (delay + win + 300) / 2 ))); do
    [[ -s "$d/$name.nsys-rep" ]] && break
    kill -0 "$pid" 2>/dev/null || pgrep -f "[v]llm_bench.py trace" >/dev/null || break
    sleep 2
  done
  for _ in $(seq 1 150); do pgrep -f "[v]llm_bench.py trace" >/dev/null || break; sleep 2; done
  sudo -n pkill -INT -f "[v]llm_bench.py trace" 2>/dev/null; sleep 2
  sudo -n pkill -KILL -f "[v]llm_bench.py trace" 2>/dev/null
  for _ in $(seq 1 60); do pgrep -f "nsys profile" >/dev/null || break; sleep 2; done
  if [[ ${#NSYS_SUDO[@]} -gt 0 ]]; then
    sudo chown -R "$(id -u):$(id -g)" "$d" "$HOME/.cache/vllm" 2>/dev/null
  fi
  grep -a "\[vllm_bench" "$d/engine.log" | tail -8
  [[ -s "$d/$name.nsys-rep" ]] || { log "no nsys report for $name"; tail -5 "$d/engine.log"; return 1; }
  nsys export --type sqlite --force-overwrite=true -o "$d/$name.sqlite" "$d/$name.nsys-rep" \
    > "$d/export.log" 2>&1 || { log "nsys export failed for $name"; return 1; }
  [[ -s "$d/phases.jsonl" ]] || { log "no phases recorded for $name"; return 1; }
}

# ── Stages ──────────────────────────────────────────────────────────────────
stage_0() {
  local d="$OUT/env"; mkdir -p "$d"
  nvidia-smi -q > "$d/nvidia-smi-q.txt"; nvidia-smi > "$d/nvidia-smi.txt"
  lscpu > "$d/lscpu.txt"; free -g > "$d/free.txt"; uname -a > "$d/uname.txt"
  for v in .venv .venv-vllm .venv-llmc; do
    uv pip freeze --python "$PROJ/$v/bin/python" > "$d/pip-freeze${v#.venv}.txt" 2>/dev/null \
      || "$PROJ/$v/bin/python" -m pip freeze > "$d/pip-freeze${v#.venv}.txt" 2>/dev/null
  done
  {
    "$VPY" -c "import vllm, torch, transformers, sys; print('vllm-env: python', sys.version.split()[0], 'vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
    "$LPY" -c "import torch, sys; from importlib.metadata import version as v; print('llmc-env: python', sys.version.split()[0], 'llmcompressor', v('llmcompressor'), 'compressed-tensors', v('compressed-tensors'), 'torch', torch.__version__)"
    "$PY" -c "import torch, transformers, sys; print('base-env: python', sys.version.split()[0], 'torch', torch.__version__, 'transformers', transformers.__version__)"
    nvidia-smi --query-gpu=driver_version,name,memory.total,clocks.max.sm,clocks.max.mem --format=csv
  } > "$d/versions.txt" 2>&1
  (nsys --version; nsys status --environment) > "$d/nsys-status.txt" 2>&1 || true
  {
    echo "project_commit $(git -C "$PROJ" rev-parse HEAD 2>/dev/null) dirty=$(git -C "$PROJ" status --porcelain | wc -l)"
    echo "nla_commit $(git -C "$PROJ/external/natural_language_autoencoders" rev-parse HEAD)"
    echo "checkpoint av $(basename "$AV_DIR")"
    echo "checkpoint ar $(basename "${AR_DIR:-missing}")"
    echo "baseline $BASELINE"
  } > "$d/revisions.txt"
  grep -i profil /proc/driver/nvidia/params > "$d/kernel-knobs.txt" || true
  cat "$d/versions.txt"
}

stage_1() {   # workload (>= 1,024 real vectors + held-out) and the fixed prompt embedding
  [[ -f "$PARQUET" ]] || { log "no $PARQUET: run make_workload.py then extend_workload.py"; return 1; }
  "$PY" - "$PARQUET" <<'EOF' || return 1
import sys, pyarrow.parquet as pq
n = pq.read_metadata(sys.argv[1]).num_rows
print(f"workload rows: {n}"); sys.exit(0 if n > 1024 else 1)
EOF
  cp "$WORK/transcripts.jsonl" "$OUT/" 2>/dev/null || true
  if [[ -n "$BASELINE" && -f "$BASELINE/transcripts.jsonl" && -f "$WORK/transcripts.jsonl.orig" ]]; then
    cmp -s "$BASELINE/transcripts.jsonl" "$WORK/transcripts.jsonl.orig" \
      && echo "original 20 transcripts match the baseline run" > "$OUT/workload_check.txt" \
      || echo "WARNING: transcripts differ from the baseline run" > "$OUT/workload_check.txt"
    cat "$OUT/workload_check.txt"
  fi
  if [[ ! -f "$WORK/prompt_base.npz" || "$PARQUET" -nt "$WORK/prompt_base.npz" ]]; then
    "$PY" "$BENCH/build_prompt_base.py" --parquet "$PARQUET" --out "$WORK/prompt_base.npz" 2>&1 \
      | grep -v Warning || return 1
  fi
  [[ -f "$WORK/prompt_base.npz" ]]
}

stage_2() {   # checks 1-3
  engine checks_bf16 checks bf16 || return 1
  "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['cudagraph_setting'])" \
    "$OUT/checks_bf16/engine_settings.json" > "$OUT/cudagraph_setting.txt"
  log "CUDA-graph setting in use: $(cat "$OUT/cudagraph_setting.txt")"
}

stage_3() {   # check 4: int8 builds, loads, answers, and runs int8 GEMM kernels
  local d="$OUT/checks_int8"; mkdir -p "$d"
  gpu_free
  "$LPY" "$BENCH/build_int8.py" --src "$AV_DIR" --out "$INT8_DIR" > "$d/build.log" 2>&1 \
    || { log "int8 build failed"; tail -20 "$d/build.log"; return 1; }
  tail -3 "$d/build.log"
  cp "$INT8_DIR/int8_build_report.json" "$d/" 2>/dev/null
  engine checks_int8 checks int8 || return 1
  trace checks_int8_trace int8 node 8 8 || return 1
  "$PY" "$BENCH/analyze_vllm.py" --kernel-check "$OUT/checks_int8_trace" | tee "$d/kernel_check.txt"
  grep -q "INT8 GEMM: PASS" "$d/kernel_check.txt"
}

stage_4() {   # check 5: the AR scores 3 explanations
  local d="$OUT/checks_ar"; mkdir -p "$d"
  [[ -s "$OUT/checks_bf16/check1.jsonl" ]] || { log "no explanations from check 1"; return 1; }
  gpu_free
  "$PY" "$BENCH/score_ar.py" --checkpoint "$AR_DIR" --parquet "$PARQUET" --out "$d" \
    --set "check=$OUT/checks_bf16/check1.jsonl" --limit 3 > "$d/score.log" 2>&1
  local rc=$?
  grep "\[score_ar\]\|\[NLACritic\]" "$d/score.log"
  return $rc
}

stage_5() { engine sweep_bf16 sweep bf16 --passes "$PASSES"; }
stage_6() {   # token-budget sensitivity: default budget, large batches, one pass
  # 0.95: with the default memory sizing the smaller budget leaves the KV cache so large
  # that batch 1,024 runs out of memory in the LM head (seen 2026-12-03).
  engine budget_bf16 sweep bf16 --max-num-batched-tokens 2048 --batches 256,512,1024 \
    --passes 1 --label budget2048 --gpu-memory-utilization 0.95
}
stage_7() { engine sweep_int8 sweep int8 --passes "$PASSES"; }

stage_8() {   # two sampling seeds per precision on the 200-vector subset, then AR scores
  local rc=0 sets=() p s
  if stage_ok checks_bf16; then
    engine quality_bf16 quality bf16 --seeds 1,2 || rc=1
  else log "quality: bf16 skipped (checks_bf16 failed)"; rc=1; fi
  if stage_ok checks_int8; then
    engine quality_int8 quality int8 --seeds 1,2 || rc=1
  else log "quality: int8 skipped (checks_int8 failed)"; rc=1; fi
  for p in bf16 int8; do for s in 1 2; do
    [[ -s "$OUT/quality_$p/seed$s.jsonl" ]] && sets+=(--set "${p}_seed$s=$OUT/quality_$p/seed$s.jsonl")
  done; done
  [[ -n "$BASELINE" && -s "$BASELINE/clean/pass1.jsonl" ]] && sets+=(--set "sglang=$BASELINE/clean/pass1.jsonl")
  stage_ok checks_ar || { log "quality: AR scoring skipped (checks_ar failed)"; return 1; }
  [[ ${#sets[@]} -gt 0 ]] || { log "quality: nothing to score"; return 1; }
  gpu_free
  mkdir -p "$OUT/quality"
  "$PY" "$BENCH/score_ar.py" --checkpoint "$AR_DIR" --parquet "$PARQUET" --out "$OUT/quality" \
    "${sets[@]}" > "$OUT/quality/score.log" 2>&1 || rc=1
  grep "\[score_ar\]" "$OUT/quality/score.log"
  return $rc
}

stage_9() {   # kernel traces at batches 1, 64, 1,024 for each precision
  local rc=0 p
  for p in bf16 int8; do
    stage_ok "checks_$p" || { log "traces: $p skipped (checks_$p failed)"; rc=1; continue; }
    trace "trace_${p}_node" "$p" node 1,64,1024 12 || rc=1
    trace "trace_${p}_graph" "$p" graph 1,64,1024 12 \
      --gpu-metrics-devices=cuda-visible --gpu-metrics-frequency=10000 || rc=1
  done
  return $rc
}

stage_10() {
  stop_dmon
  "$PY" "$BENCH/analyze_vllm.py" "$OUT" ${BASELINE:+--baseline "$BASELINE"} \
    || log "WARN: analyze_vllm.py failed; raw results still packaged"
  "$PY" "$BENCH/export_graph_data.py" "$OUT" ${BASELINE:+--baseline "$BASELINE"} > "$OUT/data_export.log" 2>&1 \
    || log "WARN: export_graph_data.py failed (see data_export.log)"
  local tb="$BENCH/results/${RUN_ID}.tar.gz"
  tar -C "$BENCH/results" -czf "$tb" --exclude='*.sqlite' "$RUN_ID"
  log "packaged $tb ($(du -h "$tb" | cut -f1)); summary: $OUT/summary.md"
}

# ── Driver ──────────────────────────────────────────────────────────────────
trap 'stop_dmon' EXIT
start_dmon
for s in ${STAGES//,/ }; do
  name="${NAME[$s]}"
  need="${NEEDS[$s]:-}"
  if [[ -n "$need" ]] && ! stage_ok "$need"; then
    log "SKIP stage $s ($name): $need did not pass"
    printf "%s\t%s\tskipped (%s failed)\t\t\t\n" "$s" "$name" "$need" >> "$OUT/stages.tsv"; continue
  fi
  log "=== stage $s: $name (est ${EST[$s]} min) ==="
  st=$(date +%s.%N); t=$SECONDS
  if "stage_$s"; then status=ok; else status=failed; log "stage $s ($name) FAILED; continuing"; fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$s" "$name" "$status" "$st" "$(date +%s.%N)" $((SECONDS - t)) >> "$OUT/stages.tsv"
  if [[ "$s" == 1 && "$status" != ok ]]; then
    log "no workload: nothing can be measured"; exit 1
  fi
done
log "session done in $(( (SECONDS - T0) / 60 )) min. Results: $OUT"
