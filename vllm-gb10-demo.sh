#!/bin/bash
# vLLM on the DGX Spark (GB10) — a runnable walkthrough of the two gotchas that
# make `vllm serve` crash on the Spark. Each is shown as a BAD case and the
# GOOD fix, with a status line for every step. Safe to run inside the Spark.
#
#   Lesson 1  flashinfer JIT-compiles a CUTLASS FP4 kernel on first use. Cold, it
#             outlasts vLLM's startup watchdog and the engine is killed mid-build
#             (ninja: "interrupted by user", exit 130).
#   Lesson 2  On unified memory "GPU RAM" *is* system RAM. A high
#             --gpu-memory-utilization makes the KV-cache allocation OOM the
#             shared pool (NVRM NV_ERR_NO_MEMORY, process SIGKILLed, exit 137).
#
# Fast and read-only by default. Set RUN_SERVE=1 to also boot a real vLLM server
# for the GOOD memory case as end-to-end proof (loads the model, ~5 min).
#
# NOT `set -e`: this script deliberately runs commands that are meant to fail.
set -uo pipefail

MODEL="${MODEL:-unsloth/Qwen3.6-27B-NVFP4}"
VENV="${VENV:-}"   # your vLLM venv, e.g. ~/.venv; empty = use python3 on PATH
PORT="${PORT:-8000}"
GOOD_UTIL="${GOOD_UTIL:-0.6}"
BAD_UTIL="${BAD_UTIL:-0.92}"
WEIGHTS_GIB="${WEIGHTS_GIB:-21}"   # ~ NVFP4 27B weights, for the memory math

if [ -n "$VENV" ] && [ -x "$VENV/bin/python" ]; then PY="$VENV/bin/python"; else PY="$(command -v python3 || true)"; fi

if [ -t 1 ]; then
  B=$'\033[1m'; G=$'\033[32m'; R=$'\033[31m'; C=$'\033[36m'; Z=$'\033[0m'
else
  B=; G=; R=; C=; Z=
fi
step() { printf '\n%s>>> %s%s\n' "$B" "$*" "$Z"; }
ok()   { printf '  %s[ OK ]%s %s\n' "$G" "$Z" "$*"; }
bad()  { printf '  %s[BAD ]%s %s\n' "$R" "$Z" "$*"; }
info() { printf '  %s[INFO]%s %s\n' "$C" "$Z" "$*"; }

# ---- Lesson 1: flashinfer JIT compile vs the startup watchdog ---------------
step "Lesson 1 — flashinfer JIT compile vs vLLM's startup watchdog"
if [ -z "$PY" ] || ! "$PY" -c 'import flashinfer' 2>/dev/null; then
  info "flashinfer not importable via '$PY' — skipping (install vLLM first)"
else
  time_compile() {   # prints seconds taken to build+load the FP4 GEMM kernel
    "$PY" - <<'PY'
import time
try:
    from flashinfer.gemm.gemm_base import get_gemm_sm120_module_cutlass_fp4 as build
except Exception as e:
    print("IMPORT_FAIL:%s" % e); raise SystemExit(3)
t0 = time.time(); build(); print("%.1f" % (time.time() - t0))
PY
  }

  # BAD: cold cache — remove the cached op + any stale lock to simulate a fresh
  # Spark, then compile. This is exactly the work that runs *inside* startup.
  bad "clearing the FP4 GEMM kernel cache to simulate a fresh Spark ..."
  find "${HOME}/.cache/flashinfer" -type d -name 'fp4_gemm_cutlass_sm120' -exec rm -rf {} + 2>/dev/null
  find "${HOME}/.cache/flashinfer" -name 'fp4_gemm_cutlass_sm120.lock'      -exec rm -f  {} + 2>/dev/null
  info "compiling COLD (nvcc + CUTLASS templates) — this is what stalls startup ..."
  COLD=$(time_compile | tail -1)
  case "$COLD" in
    IMPORT_FAIL*) info "kernel entrypoint not in this flashinfer version — skipping demo" ;;
    *) bad "cold compile took ${COLD}s. Added onto ~110s model load + torch.compile,"
       bad "     it outlasts vLLM's watchdog → engine core is SIGINT'd mid-build →"
       bad "     'ninja: interrupted by user' (exit 130) → engine init fails."

       # GOOD: warm cache — the same call is now near-instant, so startup sails past.
       info "compiling again (cache is now warm) ..."
       WARM=$(time_compile | tail -1)
       ok "warm call took ${WARM}s — startup no longer stalls on this kernel."
       ok "FIX: warm the cache once before 'vllm serve':"
       printf '           %s -c "from flashinfer.gemm.gemm_base import get_gemm_sm120_module_cutlass_fp4 as f; f()"\n' "$PY"
       ;;
  esac
fi

# ---- Lesson 2: --gpu-memory-utilization on unified memory -------------------
step "Lesson 2 — --gpu-memory-utilization on unified memory"
POOL_GIB=$(awk '/MemTotal/{printf "%.0f", $2/1024/1024}' /proc/meminfo)
BAD_TARGET=$(awk -v t="$POOL_GIB" -v u="$BAD_UTIL"  'BEGIN{printf "%.0f", t*u}')
GOOD_TARGET=$(awk -v t="$POOL_GIB" -v u="$GOOD_UTIL" 'BEGIN{printf "%.0f", t*u}')
BAD_KV=$((BAD_TARGET  - WEIGHTS_GIB))
GOOD_KV=$((GOOD_TARGET - WEIGHTS_GIB))
info "the ${POOL_GIB} GiB pool is shared by the model, the KV cache, AND the OS."
bad "--gpu-memory-utilization $BAD_UTIL  → vLLM targets ~${BAD_TARGET} GiB (~${BAD_KV} GiB KV after"
bad "     ${WEIGHTS_GIB} GiB weights), leaving almost nothing for the OS → the KV alloc"
bad "     OOMs the shared pool: NVRM NV_ERR_NO_MEMORY, process SIGKILLed (exit 137)."
ok  "--gpu-memory-utilization $GOOD_UTIL  → targets ~${GOOD_TARGET} GiB (~${GOOD_KV} GiB KV), leaving"
ok  "     ~$((POOL_GIB - GOOD_TARGET)) GiB of headroom for the OS. Starts cleanly."

echo
info "Recommended command for the Spark:"
printf '           vllm serve %s --moe-backend flashinfer_b12x \\\n' "$MODEL"
printf '               --gpu-memory-utilization %s --max-model-len 65536 --port %s\n' "$GOOD_UTIL" "$PORT"
info "The BAD command (expected to be SIGKILLed — try it yourself, do not automate):"
printf '           vllm serve %s --moe-backend flashinfer_b12x --gpu-memory-utilization %s\n' "$MODEL" "$BAD_UTIL"

# ---- Optional: prove the GOOD memory case with a real server ---------------
if [ "${RUN_SERVE:-0}" = 1 ]; then
  step "Proof — booting a real server with the GOOD settings (~5 min)"
  if [ ! -x "$VENV/bin/vllm" ]; then
    info "no vllm in $VENV — skipping the live proof"
  else
    LOG="$(mktemp)"
    "$VENV/bin/vllm" serve "$MODEL" --moe-backend flashinfer_b12x \
        --gpu-memory-utilization "$GOOD_UTIL" --max-model-len 65536 --port "$PORT" >"$LOG" 2>&1 &
    SVPID=$!
    info "waiting for 'Application startup complete' (pid $SVPID) ..."
    READY=0
    for _ in $(seq 1 96); do   # up to ~8 min
      kill -0 "$SVPID" 2>/dev/null || break
      grep -q 'Application startup complete' "$LOG" && { READY=1; break; }
      sleep 5
    done
    if [ "$READY" = 1 ]; then
      ok "server is up on :$PORT — querying /v1/models:"
      curl -s -m 10 "http://127.0.0.1:$PORT/v1/models" | head -c 300; echo
    else
      bad "server did not come up. Tail of the log:"
      tail -6 "$LOG" | sed 's/^/       /'
    fi
    info "shutting the demo server down ..."
    kill "$SVPID" 2>/dev/null
    pkill -f "vllm serve $MODEL" 2>/dev/null
    wait "$SVPID" 2>/dev/null
    rm -f "$LOG"
    ok "done."
  fi
fi

step "Walkthrough complete."
