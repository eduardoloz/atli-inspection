#!/usr/bin/env bash
# GPU worker for the revision sweep. One worker per GPU; each claims the next job file
# (atomic mv) from its queue list and runs it with GPU exported.
#   usage: worker.sh GPU QUEUE [QUEUE2 ...]     (queues are tried in order)
# Etiquette on the shared box: a job is only started when no OTHER user's compute
# process is on that GPU; otherwise the worker sleeps and re-checks.
set -uo pipefail
GPU="$1"; shift; QUEUES=("$@")
REV=/var/tmp/LozanoE_atli_rev; LOGS="$REV/logs"; ST="$REV/status.txt"; ME=$(id -un)
mkdir -p "$LOGS"
uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU")
foreign() {  # prints the foreign owners on this GPU (empty = free). A pid that ps cannot
             # resolve is not ours either, so it counts as foreign.
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader 2>/dev/null |
  awk -F', ' -v u="$uuid" '$1==u && $3 !~ /mps-server/ {print $2}' |
  while read -r pid; do o=$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' '); [ "$o" != "$ME" ] && echo "${o:-unknown}"; done | sort -u | tr '\n' ' '
}
echo "[$(date -u +%FT%TZ)] worker gpu=$GPU queues=${QUEUES[*]} up" >> "$ST"
idle=0
while true; do
  [ -f "$REV/STOP" ] && { echo "[$(date -u +%FT%TZ)] worker gpu=$GPU STOP file, exiting" >> "$ST"; exit 0; }
  f=$(foreign)
  if [ -n "$f" ]; then sleep 600; continue; fi
  job=""; q=""
  for q in "${QUEUES[@]}"; do
    cand=$(ls "$REV/$q/pending" 2>/dev/null | sort | head -1)
    [ -z "$cand" ] && continue
    if mv "$REV/$q/pending/$cand" "$REV/$q/running/$cand" 2>/dev/null; then job="$cand"; break; fi
  done
  if [ -z "$job" ]; then idle=$((idle+1)); sleep 120; continue; fi
  idle=0; name="${job%.sh}"
  echo "[$(date -u +%FT%TZ)] START $name gpu=$GPU q=$q" >> "$ST"
  t0=$(date +%s)
  GPU="$GPU" bash "$REV/$q/running/$job" > "$LOGS/$name.log" 2>&1; rc=$?
  dt=$(( $(date +%s) - t0 ))
  if [ $rc -eq 0 ]; then mv "$REV/$q/running/$job" "$REV/$q/done/$job"; echo "[$(date -u +%FT%TZ)] DONE  $name gpu=$GPU ${dt}s foreign_at_end=[$(foreign)]" >> "$ST"
  else mv "$REV/$q/running/$job" "$REV/$q/failed/$job"; echo "[$(date -u +%FT%TZ)] FAIL  $name gpu=$GPU rc=$rc ${dt}s" >> "$ST"; fi
done
