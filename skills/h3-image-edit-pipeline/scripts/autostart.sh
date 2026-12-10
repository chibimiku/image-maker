#!/usr/bin/env bash
# Idempotent launcher for the H3 ComfyUI service on this AutoDL box.
# Safe to call from /etc/autodl.sh (boot), ~/.bashrc (login) or by hand.
# Detaches the server with setsid so a dying SSH session never takes it down.
set -uo pipefail

R=/root/h3-runtime
D=/root/autodl-tmp/h3
STATE=$R/image-edit
LOG=$STATE/autostart.log
API=http://127.0.0.1:8188/system_stats
PATTERN='main\.py .*--port 8188'
WEIGHTS=$D/models/diffusion_models/minimax_h3_hybrid_fl2va_ref2va_b25-49-int8.safetensors

mkdir -p "$STATE"
log() { printf '%s [autostart] %s\n' "$(date -Is)" "$*" >>"$LOG"; }

# one launcher at a time; fd 9 is closed again for the detached server below
exec 9>"$STATE/autostart.lock"
if ! flock -n 9; then
  exit 0
fi

api_up() { curl -fsS -m 3 -o /dev/null "$API"; }

if api_up; then
  log "already serving on 8188, nothing to do"
  exit 0
fi

if pgrep -f "$PATTERN" >/dev/null 2>&1; then
  log "process present but API not answering; waiting up to 120s"
  for _ in $(seq 1 60); do
    if api_up; then log "API came up"; exit 0; fi
    sleep 2
  done
  log "process still not answering; restarting it"
  pkill -f "$PATTERN" || true
  for _ in $(seq 1 30); do pgrep -f "$PATTERN" >/dev/null || break; sleep 1; done
  pkill -9 -f "$PATTERN" 2>/dev/null || true
  sleep 2
fi

# wait for the data disk (weights live on /root/autodl-tmp) and the GPU
for _ in $(seq 1 90); do
  if [ -f "$WEIGHTS" ]; then break; fi
  sleep 2
done
if [ ! -f "$WEIGHTS" ]; then
  log "weights missing at $WEIGHTS; not starting"
  exit 0
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  for _ in $(seq 1 60); do
    if nvidia-smi -L >/dev/null 2>&1; then break; fi
    sleep 2
  done
fi

# keep a runaway log from eating the nearly-full disk
if [ -f "$STATE/comfy.log" ] && [ "$(stat -c %s "$STATE/comfy.log")" -gt 20971520 ]; then
  mv -f "$STATE/comfy.log" "$STATE/comfy.log.1"
fi

log "starting ComfyUI: bash $R/start.sh"
setsid nohup bash "$R/start.sh" >>"$STATE/comfy.log" 2>&1 </dev/null 9>&- &
launcher=$!

for _ in $(seq 1 90); do
  if api_up; then
    log "ComfyUI is up (launcher pid $launcher, server pid $(pgrep -f "$PATTERN" | head -1))"
    exit 0
  fi
  sleep 2
done

log "ComfyUI did not answer within 180s; read $STATE/comfy.log"
exit 0
