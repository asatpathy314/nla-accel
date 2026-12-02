#!/usr/bin/env bash
# Unattended profiling session for the released NLA inference setup.
#
#   bash bench/run_session.sh                       # all stages, 110-min budget
#   bash bench/run_session.sh --budget-minutes 90
#   bash bench/run_session.sh --stages 0,1,2,3      # subset
#   bash bench/run_session.sh --dry-run             # print plan only
#   bash bench/run_session.sh --n 200 --passes 3    # (defaults)
#   bash bench/run_session.sh --resume bench/results/<run> --stages 4,9   # redo stages in place
#
# Stages run in priority order. Before each optional stage the budget guard checks
# that its estimated minutes still fit; if not, it and all later optional stages are
# skipped and the session goes straight to packaging. A failing stage is logged,
# its server is stopped, and the session continues.
set -uo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH="$PROJ/bench"
cd "$PROJ"

# ── Arguments ───────────────────────────────────────────────────────────────
BUDGET_MIN=110; DRY=0; STAGES="0,1,2,3,4,5,6,7,8,9"; N=200; PASSES=3; TAG=""; RESUME=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --budget-minutes) BUDGET_MIN="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    --stages) STAGES="$2"; shift 2;;
    --n) N="$2"; shift 2;;
    --passes) PASSES="$2"; shift 2;;
    --tag) TAG="_$2"; shift 2;;
    --resume) RESUME="$2"; shift 2;;
    -h|--help) sed -n 2,14p "$0"; exit 0;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

# ── Config ──────────────────────────────────────────────────────────────────
[[ -f .env ]] && { set -a; source .env; set +a; }
export HF_HOME="${HF_HOME:-$PROJ/hf_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"      # as released: online (offline mode only adds retry noise)
export PYTHONUNBUFFERED=1
# FlashInfer JIT-builds kernels with `ninja`, which lives in the venv's bin.
export PATH="$PROJ/.venv/bin:$PATH"
PY="$PROJ/.venv/bin/python"
PYSPY="$PROJ/.venv/bin/py-spy"
MODEL="kitft/nla-qwen2.5-7b-L20-av"
PORT=30000
URL="http://127.0.0.1:$PORT"
# Launch line from docs/inference.md, unchanged.
SERVER_ARGS=(--model-path "$MODEL" --port "$PORT" --disable-radix-cache
             --mem-fraction-static 0.85 --trust-remote-code)
WORK="$BENCH/work"; PARQUET="$WORK/activations.parquet"
WARMUP=3

declare -A EST=([0]=1 [1]=5 [2]=5 [3]=20 [4]=5 [5]=7 [6]=5 [7]=5 [8]=10 [9]=2)
declare -A NAME=([0]=env [1]=workload [2]=smoke [3]=clean [4]=pyspy [5]=timestamps
                 [6]=nsys_timeline [7]=nsys_kernels [8]=torch_profiler [9]=package)
REQUIRED=" 0 1 2 3 9 "    # never skipped by the budget guard

if [[ $DRY -eq 1 ]]; then
  echo "Session plan (budget ${BUDGET_MIN} min, n=$N, passes=$PASSES):"
  tot=0
  for s in ${STAGES//,/ }; do
    req=$([[ "$REQUIRED" == *" $s "* ]] && echo required || echo optional)
    printf "  %s  %-15s ~%2s min  %s\n" "$s" "${NAME[$s]}" "${EST[$s]}" "$req"
    tot=$((tot + EST[$s]))
  done
  echo "  estimated total: ${tot} min (+ ~2 min per server start)"
  exit 0
fi

[[ -x "$PY" ]] || { echo "no venv at $PY; run bench/setup_vm.sh first"; exit 1; }
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_SLUG=$(echo "$GPU_NAME" | sed 's/NVIDIA //; s/[^A-Za-z0-9]\+/-/g; s/-$//')
SGL_VER=$("$PY" -c "import sglang; print(sglang.__version__)")
RUN_ID="$(date +%Y%m%d_%H%M)_${GPU_SLUG}_sglang${SGL_VER}${TAG}"
OUT="$BENCH/results/$RUN_ID"
if [[ -n "$RESUME" ]]; then   # re-run some stages into an existing results folder
  OUT="$(cd "$RESUME" && pwd)"; RUN_ID="$(basename "$OUT")"
  grep -q "$GPU_SLUG" <<< "$RUN_ID" || { echo "refusing: $RUN_ID is not from $GPU_NAME"; exit 1; }
fi
mkdir -p "$OUT" "$WORK"
LOG="$OUT/session.log"
exec > >(tee -a "$LOG") 2>&1
T0=$SECONDS
echo "run_id=$RUN_ID gpu='$GPU_NAME' budget=${BUDGET_MIN}min"
if [[ -z "$RESUME" ]]; then
  printf "stage\tname\tstatus\tstart_unix\tend_unix\tseconds\n" > "$OUT/stages.tsv"
  printf "gpu_name\t%s\nsglang\t%s\nrun_id\t%s\n" "$GPU_NAME" "$SGL_VER" "$RUN_ID" > "$OUT/run_info.tsv"
else
  echo "resuming into $OUT (stages $STAGES); later rows in stages.tsv supersede earlier ones"
fi

log() { printf '[%s +%dm] %s\n' "$(date +%H:%M:%S)" $(( (SECONDS - T0) / 60 )) "$*"; }
remaining_min() { echo $(( BUDGET_MIN - (SECONDS - T0) / 60 )); }

# Run nsys as root only if GPU counters are restricted to admins.
NSYS_SUDO=()
if grep -q "RmProfilingAdminOnly: 1" /proc/driver/nvidia/params 2>/dev/null; then
  NSYS_SUDO=(sudo -E env "PATH=$PATH" "HF_HOME=$HF_HOME" "HF_HUB_OFFLINE=$HF_HUB_OFFLINE"
             "HOME=$HOME" "PYTHONUNBUFFERED=1")
  log "GPU counters restricted to admin users: nsys stages run under sudo"
fi

# ── Server helpers ──────────────────────────────────────────────────────────
SERVER_PID=""
# start_server <name> [--wrap "cmd ..."] [extra server args...]
start_server() {
  local name="$1"; shift
  local wrap=()
  if [[ "${1:-}" == "--wrap" ]]; then read -r -a wrap <<< "$2"; shift 2; fi
  local slog="$OUT/server_${name}.log"
  stop_server
  log "starting server '$name' ${wrap[*]:+(wrapped: ${wrap[0]})} extra: $*"
  local t=$SECONDS
  # setsid -> own process group, so stop_server can kill the whole tree.
  setsid "${wrap[@]}" "$PY" -m sglang.launch_server "${SERVER_ARGS[@]}" "$@" > "$slog" 2>&1 &
  SERVER_PID=$!
  echo "$SERVER_PID" > "$OUT/server_${name}.pid"
  for _ in $(seq 1 600); do
    if curl -sf "$URL/health" >/dev/null 2>&1; then
      local st=$((SECONDS - t))
      log "server '$name' up in ${st}s (pid $SERVER_PID)"
      printf "%s\t%s\n" "$name" "$st" >> "$OUT/server_startup.tsv"
      return 0
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      log "server '$name' died during start-up; tail of log:"; tail -30 "$slog"; return 1
    fi
    sleep 1
  done
  log "server '$name' did not come up in 600 s"; return 1
}

stop_server() {
  [[ -z "$SERVER_PID" ]] && return 0
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    log "stopping server pid $SERVER_PID"
    # SIGINT first: lets nsys finalise its report if it is the wrapper.
    ${NSYS_SUDO_KILL:-} kill -INT -- -"$SERVER_PID" 2>/dev/null || kill -INT "$SERVER_PID" 2>/dev/null
    for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    ${NSYS_SUDO_KILL:-} kill -KILL -- -"$SERVER_PID" 2>/dev/null || true
  fi
  # Leftover sglang processes would hold the GPU. Under nsys --kill=none the server
  # outlives nsys (and the PID above) and is root-owned, hence sudo.
  # "[s]glang" so pkill/pgrep never match their own (or sudo's) command line.
  for pat in "[s]glang.launch_server" "[s]glang::"; do
    sudo -n pkill -INT -f "$pat" 2>/dev/null || pkill -INT -f "$pat" 2>/dev/null
  done
  for _ in $(seq 1 30); do pgrep -f "[s]glang::|[s]glang.launch_server" >/dev/null || break; sleep 1; done
  for pat in "[s]glang.launch_server" "[s]glang::"; do
    sudo -n pkill -KILL -f "$pat" 2>/dev/null || pkill -KILL -f "$pat" 2>/dev/null
  done
  for _ in $(seq 1 30); do
    [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] && break; sleep 1
  done
  SERVER_PID=""
}

main_server_pid() {  # the python launch_server process (child of nsys/sudo if wrapped)
  pgrep -f "sglang.launch_server" | while read -r p; do
    [[ "$(ps -o comm= -p "$p")" == python* ]] && { echo "$p"; break; }
  done
}

client() {  # client <label> <out.jsonl> [client args...]
  local label="$1" out="$2"; shift 2
  "$PY" "$BENCH/client_timed.py" --checkpoint "$MODEL" --sglang-url "$URL" \
    --parquet "$PARQUET" --out "$out" --label "$label" "$@"
}

startup_seconds() {  # start-up of the unwrapped 'clean' server (the smoke start includes one-time JIT)
  local s=""
  [[ -f "$OUT/server_startup.tsv" ]] && s=$(awk -F'\t' '$1=="clean"{print $2}' "$OUT/server_startup.tsv" | tail -1)
  [[ -z "$s" && -f "$OUT/server_startup.tsv" ]] && s=$(sort -t$'\t' -k2 -n "$OUT/server_startup.tsv" | tail -1 | cut -f2)
  echo "${s:-120}"
}

DMON_PID=""
start_dmon() {
  nvidia-smi dmon -s pucm -d 1 -o DT > "$OUT/dmon_$1.txt" 2>&1 &
  DMON_PID=$!
}
stop_dmon() { [[ -n "$DMON_PID" ]] && kill "$DMON_PID" 2>/dev/null; DMON_PID=""; }

# ── Stages ──────────────────────────────────────────────────────────────────
stage_0() {
  local d="$OUT/env"; mkdir -p "$d"
  nvidia-smi -q > "$d/nvidia-smi-q.txt"
  nvidia-smi > "$d/nvidia-smi.txt"
  lscpu > "$d/lscpu.txt"; free -g > "$d/free.txt"; uname -a > "$d/uname.txt"
  "$PY" -m pip freeze > "$d/pip-freeze.txt" 2>/dev/null || uv pip freeze --python "$PY" > "$d/pip-freeze.txt"
  "$PY" -c "import sglang, torch, transformers, flashinfer as fi; print('sglang', sglang.__version__); print('torch', torch.__version__, 'cuda', torch.version.cuda); print('transformers', transformers.__version__); print('flashinfer', fi.__version__)" > "$d/versions.txt" 2>&1 || true
  nvidia-smi --query-gpu=driver_version,name,memory.total,clocks.max.sm,clocks.max.mem --format=csv >> "$d/versions.txt"
  (nsys --version; nsys status --environment) > "$d/nsys-status.txt" 2>&1 || true
  ncu --version > "$d/ncu-version.txt" 2>&1 || true
  {
    echo "project_commit $(git -C "$PROJ" rev-parse HEAD 2>/dev/null) dirty=$(git -C "$PROJ" status --porcelain | wc -l)"
    echo "nla_commit $(git -C "$PROJ/external/natural_language_autoencoders" rev-parse HEAD)"
    for m in "$MODEL" Qwen/Qwen2.5-7B-Instruct; do
      echo "checkpoint $m $(ls "$HF_HOME/hub/models--${m//\//--}/snapshots/" 2>/dev/null | head -1)"
    done
  } > "$d/revisions.txt"
  cat /proc/sys/kernel/perf_event_paranoid /proc/sys/kernel/yama/ptrace_scope > "$d/kernel-knobs.txt"
  grep -i profil /proc/driver/nvidia/params >> "$d/kernel-knobs.txt" || true
}

stage_1() {
  if [[ -f "$PARQUET" ]]; then log "workload exists, skipping ($PARQUET)"; else
    # Online: MMLU is fetched from the Hub on first use.
    HF_HUB_OFFLINE=0 "$PY" "$BENCH/make_workload.py" --out "$PARQUET" || return 1
  fi
  cp "$WORK/transcripts.jsonl" "$OUT/" 2>/dev/null || true
}

stage_2() {
  local d="$OUT/smoke"; mkdir -p "$d"
  start_server smoke || return 1
  client smoke "$d/smoke.jsonl" --n 3 || return 1
  "$PY" - "$d/smoke.jsonl" <<'EOF' || return 1
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = True
for r in rows:
    t = r["text"]; ascii_frac = sum(c.isascii() for c in t) / max(len(t), 1)
    pt = r["meta_info"].get("prompt_tokens")
    print(f"  tags={r['has_tags']} ascii={ascii_frac:.2f} prompt_tokens={pt} "
          f"completion={r['meta_info'].get('completion_tokens')} | {t[:120]!r}")
    ok &= r["has_tags"] and ascii_frac > 0.9 and pt == 125
print("SMOKE", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
EOF
  # Each profiler once, so a broken one shows up here and not an hour in.
  local pid; pid=$(main_server_pid)
  "$PYSPY" dump --pid "$pid" > "$d/pyspy_dump.txt" 2>&1 && log "py-spy dump ok" || log "WARN: py-spy dump failed"
  curl -sf -X POST "$URL/start_profile" -H 'Content-Type: application/json' \
    -d "{\"output_dir\": \"$d/torch\", \"num_steps\": 5, \"activities\": [\"CPU\", \"GPU\"]}" \
    > "$d/start_profile.txt" 2>&1 && log "/start_profile accepted (no admin key needed)" \
    || log "WARN: /start_profile refused: $(cat "$d/start_profile.txt")"
  client smoke_prof "$d/smoke_prof.jsonl" --n 1 >/dev/null 2>&1
  sleep 5; ls "$d/torch" > "$d/torch_files.txt" 2>&1 || true
  [[ -s "$d/torch_files.txt" ]] && log "torch profiler trace written" || log "WARN: no torch trace"
  curl -s "$URL/metrics" | head -5 > "$d/metrics_probe.txt"   # 404 expected without --enable-metrics
  curl -s -o /dev/null -w "%{http_code}\n" "$URL/health_generate" > "$d/health_generate.txt"
  stop_server
  # nsys GPU metrics on this GPU: tiny CUDA workload, check DRAM bandwidth rows.
  "${NSYS_SUDO[@]}" nsys profile -o "$d/nsys_probe" --force-overwrite=true --trace=cuda \
    --gpu-metrics-devices=cuda-visible "$PY" -c "import torch; a=torch.randn(8192,8192,device='cuda'); [a@a for _ in range(50)]; torch.cuda.synchronize()" \
    > "$d/nsys_probe.log" 2>&1 && log "nsys probe ok" || log "WARN: nsys probe failed (see smoke/nsys_probe.log)"
  "${NSYS_SUDO[@]}" nsys export --type sqlite --force-overwrite=true -o "$d/nsys_probe.sqlite" "$d/nsys_probe.nsys-rep" >/dev/null 2>&1 || true
  "$PY" "$BENCH/analyze.py" --probe-gpu-metrics "$d/nsys_probe.sqlite" > "$d/gpu_metrics_probe.txt" 2>&1 || true
  cat "$d/gpu_metrics_probe.txt"
  [[ ${#NSYS_SUDO[@]} -gt 0 ]] && sudo chown -R "$(id -u):$(id -g)" "$d"
  return 0
}

stage_3() {
  local d="$OUT/clean"; mkdir -p "$d"
  start_server clean || return 1
  start_dmon clean
  client warmup "$d/warmup.jsonl" --n "$WARMUP" >/dev/null
  for p in $(seq 1 "$PASSES"); do
    log "clean pass $p/$PASSES ($N requests)"
    date +%s.%N > "$d/pass${p}.start"
    client "clean_pass$p" "$d/pass$p.jsonl" --n "$N" || return 1
    date +%s.%N > "$d/pass${p}.end"
  done
  stop_dmon
  # Server left running for stage 4 (same server).
}

stage_4() {
  local d="$OUT/pyspy"; mkdir -p "$d"
  # Reuse the clean server from stage 3 if it is still up; otherwise start one under
  # its own name so server_clean.log (the clean passes' log) is never overwritten.
  if [[ -z "$SERVER_PID" ]] || ! curl -sf "$URL/health" >/dev/null; then start_server pyspy || return 1; fi
  local pid; pid=$(main_server_pid)
  ps -o pid,ppid,args --ppid "$pid" -p "$pid" > "$d/processes.txt"
  ps -eo pid,args | grep "sglang::" | grep -v grep >> "$d/processes.txt"
  client pyspy "$d/client_during_pyspy.jsonl" --duration 170 &
  local cpid=$!
  sleep 5
  # py-spy 0.4.4 segfaults with --subprocesses on this server, so attach one py-spy
  # per process (main = HTTP + tokenizer manager, scheduler, detokenizer), in parallel.
  local procs=("main:$pid")
  local p proc   # local: the driver loop's globals (s, t, name) must not be clobbered
  for proc in scheduler detokenizer; do
    p=$(pgrep -f "^sglang::$proc" | head -1); [[ -n "$p" ]] && procs+=("$proc:$p")
  done
  record_all() {  # record_all <duration> <suffix> [extra py-spy args]
    local dur="$1" sfx="$2"; shift 2
    local pids=() e
    for e in "${procs[@]}"; do
      "$PYSPY" record --pid "${e#*:}" --rate 200 --duration "$dur" --format speedscope "$@" \
        -o "$d/pyspy_${e%%:*}${sfx}.speedscope.json" > "$d/pyspy_${e%%:*}${sfx}.log" 2>&1 &
      pids+=($!)
    done
    local ok=0
    for p in "${pids[@]}"; do wait "$p" || ok=1; done
    return $ok
  }
  log "py-spy record 90 s, python frames: ${procs[*]}"
  record_all 90 "" || log "WARN: a py-spy python capture failed"
  # --nonblocking: blocking native unwinding stalled the scheduler for the whole
  # window on the first run (no request completed), so don't pause the process.
  log "py-spy record 60 s, --native --nonblocking"
  record_all 60 "_native" --native --nonblocking || log "WARN: a py-spy native capture failed"
  wait "$cpid"
  stop_server
  ls "$d"/pyspy_main.speedscope.json "$d"/pyspy_scheduler.speedscope.json >/dev/null 2>&1
}

stage_5() {
  local d="$OUT/timestamps"; mkdir -p "$d"
  start_server timestamps --enable-metrics || return 1
  curl -s "$URL/metrics" > "$d/metrics_before.txt"
  client warmup "$d/warmup.jsonl" --n "$WARMUP" >/dev/null
  client timestamps "$d/pass.jsonl" --n "$N" || return 1
  curl -s "$URL/metrics" > "$d/metrics_after.txt"
  stop_server
}

nsys_stage() {  # nsys_stage <name> <graph|node> <window_s> [extra nsys args]
  local name="$1" mode="$2" win="$3"; shift 3
  local d="$OUT/$name"; mkdir -p "$d"
  local delay=$(( $(startup_seconds) * 13 / 10 + 40 ))
  local wrap="${NSYS_SUDO[*]} nsys profile -o $d/$name --force-overwrite=true \
--trace=cuda,nvtx,osrt --trace-fork-before-exec=true --cuda-graph-trace=$mode \
--delay=$delay --duration=$win --kill=none $*"
  echo "$wrap" > "$d/nsys_cmd.txt"
  local t=$SECONDS
  start_server "$name" --wrap "$wrap" || return 1
  client warmup "$d/warmup.jsonl" --n "$WARMUP" >/dev/null
  # Keep requests flowing through the whole capture window (+ margin).
  local left=$(( delay + win + 15 - (SECONDS - t) ))
  (( left < 30 )) && left=30
  log "nsys $mode window: delay ${delay}s, ${win}s; client runs ${left}s"
  client "$name" "$d/pass.jsonl" --duration "$left" || return 1
  # Wait for nsys to write the report (collection ended; app keeps running).
  for _ in $(seq 1 180); do [[ -s "$d/$name.nsys-rep" ]] && break; sleep 2; done
  sleep 5
  NSYS_SUDO_KILL="${NSYS_SUDO[*]:+sudo}" stop_server
  for _ in $(seq 1 60); do pgrep -f "nsys profile" >/dev/null || break; sleep 2; done
  [[ ${#NSYS_SUDO[@]} -gt 0 ]] && sudo chown -R "$(id -u):$(id -g)" "$d"
  [[ -s "$d/$name.nsys-rep" ]] || { log "no nsys report"; return 1; }
  nsys export --type sqlite --force-overwrite=true -o "$d/$name.sqlite" "$d/$name.nsys-rep" > "$d/export.log" 2>&1 || return 1
  nsys stats --report cuda_gpu_kern_sum --format csv -o "$d/stats" "$d/$name.sqlite" > /dev/null 2>&1 || true
}

stage_6() { nsys_stage nsys_timeline graph 45 --gpu-metrics-devices=cuda-visible --gpu-metrics-frequency=10000; }
stage_7() { nsys_stage nsys_kernels node 30; }

stage_8() {
  local d="$OUT/torch_profiler"; mkdir -p "$d/traces"
  start_server torch_profiler --disable-cuda-graph || return 1
  client warmup "$d/warmup.jsonl" --n "$WARMUP" >/dev/null
  client torch_bg "$d/during_profile.jsonl" --duration 60 &
  local cpid=$!
  sleep 3
  curl -sf -X POST "$URL/start_profile" -H 'Content-Type: application/json' -d "{
      \"output_dir\": \"$d/traces\", \"num_steps\": 30, \"activities\": [\"CPU\", \"GPU\"],
      \"profile_by_stage\": true, \"record_shapes\": true, \"with_stack\": false}" \
    || { log "start_profile failed"; kill $cpid; return 1; }
  wait "$cpid"
  for _ in $(seq 1 60); do ls "$d"/traces/*DECODE* >/dev/null 2>&1 && break; sleep 2; done
  log "timing pass without CUDA graphs (50 requests)"
  client nograph "$d/nograph_pass.jsonl" --n 50 || return 1
  stop_server
  ls "$d"/traces/*.trace.json.gz >/dev/null 2>&1
}

stage_9() {
  stop_server; stop_dmon
  "$PY" "$BENCH/analyze.py" "$OUT" || log "WARN: analyze.py failed; raw results still packaged"
  local tb="$BENCH/results/${RUN_ID}.tar.gz"
  tar -C "$BENCH/results" -czf "$tb" --exclude='*.sqlite' "$RUN_ID"
  log "packaged $tb ($(du -h "$tb" | cut -f1)); summary: $OUT/summary.md"
}

# ── Driver ──────────────────────────────────────────────────────────────────
trap 'stop_dmon; stop_server' EXIT
skip_rest=0
for s in ${STAGES//,/ }; do
  name="${NAME[$s]}"
  if [[ "$REQUIRED" != *" $s "* ]]; then
    if (( skip_rest )) || (( $(remaining_min) < EST[$s] + 2 )); then
      skip_rest=1
      log "SKIP stage $s ($name): $(remaining_min) min left, needs ~${EST[$s]}"
      printf "%s\t%s\tskipped\t\t\t\n" "$s" "$name" >> "$OUT/stages.tsv"; continue
    fi
  fi
  log "=== stage $s: $name (est ${EST[$s]} min, $(remaining_min) min left) ==="
  st=$(date +%s.%N); t=$SECONDS
  if "stage_$s"; then status=ok; else status=failed; log "stage $s ($name) FAILED; continuing"; stop_server; stop_dmon; fi
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$s" "$name" "$status" "$st" "$(date +%s.%N)" $((SECONDS - t)) >> "$OUT/stages.tsv"
  if [[ ( "$s" == 1 || "$s" == 2 ) && "$status" != ok ]]; then
    log "stage $s ($name) failed: nothing can be measured. Skipping to packaging."; skip_rest=1
    [[ ",$STAGES," == *",9,"* ]] && stage_9; exit 1
  fi
done
log "session done in $(( (SECONDS - T0) / 60 )) min. Results: $OUT"
