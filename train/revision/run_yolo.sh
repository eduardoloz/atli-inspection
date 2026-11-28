#!/usr/bin/env bash
# Revision-sweep YOLO runner (2026-11-28). Same 2-stage transfer-learning recipe as
# run_config_ext.sh / run_config_obb.sh (150 ep @ lr0=0.01, then 100 ep @ lr0=0.00334,
# lrf=0.1535, SGD, batch 16), with four differences:
#   1. all outputs go under $REV (/var/tmp), because the home quota is full;
#   2. S1EXTRA (e.g. pretrained=...) is applied to STAGE 1 ONLY. The old runners passed
#      EXTRA to both stages, so `pretrained=` re-loaded the checkpoint over the stage-1
#      weights at stage 2 (graft/P2 runs restarted from mAP 0.0);
#   3. wall-clock per stage is written to ${NAME}_time.json;
#   4. test metrics come from a fresh process -> ${NAME}_test/metrics.json.
# args: NAME TASK(detect|obb) MODEL DATA IMGSZ
# env : GPU (required), EXTRA, S1EXTRA, BLUR=1, FNET=1, S1FROM=<existing stage-1 best.pt>,
#       DATA2=<yaml for stage 2 + test> (pretrain-on-A, fine-tune-on-B experiments),
#       EP1/EP2 (smoke tests only; default 150/100), PROJ_OVERRIDE (smoke tests only)
set -uo pipefail
NAME="$1"; TASK="$2"; MODEL="$3"; DATA="$4"; IMGSZ="$5"
: "${GPU:?GPU not set}"
REV=/var/tmp/LozanoE_atli_rev; ATLI="$HOME/atli"; PROJ="${PROJ_OVERRIDE:-$REV/runs}"
EXTRA="${EXTRA:-}"; S1EXTRA="${S1EXTRA:-}"; S1FROM="${S1FROM:-}"; DATA2="${DATA2:-$DATA}"
source /opt/miniconda3/etc/profile.d/conda.sh; conda activate "$ATLI/env"
cd "$REV/cwd"
# The server home moved (/mnt/sdb/home -> /home) and console-script shebangs are stale,
# so the CLI entry point is run through the env's python explicitly.
yolo() { python "$ATLI/env/bin/yolo" "$@"; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PP=""
[ "${BLUR:-0}" = "1" ] && [ "${FNET:-0}" = "1" ] && { export BLUR_AUG=1 FNET=1 NO_ALBUMENTATIONS_UPDATE=1; PP="$ATLI/pylibs_blur:$ATLI/fnetblur_patch"; }
[ "${BLUR:-0}" = "1" ] && [ "${FNET:-0}" != "1" ] && { export BLUR_AUG=1 NO_ALBUMENTATIONS_UPDATE=1; PP="$ATLI/pylibs_blur:$ATLI/blurpatch"; }
[ "${BLUR:-0}" != "1" ] && [ "${FNET:-0}" = "1" ] && { export FNET=1; PP="$ATLI/modpatch"; }
[ -n "$PP" ] && export PYTHONPATH="$PP"
echo "[$(date -u +%FT%TZ)] ### $NAME task=$TASK model=$MODEL imgsz=$IMGSZ gpu=$GPU extra=[$EXTRA] s1extra=[$S1EXTRA] blur=${BLUR:-0} fnet=${FNET:-0} s1from=[$S1FROM] data=$DATA"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i "$GPU"

T0=$(date +%s); S1SEC=0
if [ -n "$S1FROM" ]; then
  S1BEST="$S1FROM"; [ -f "$S1BEST" ] || { echo "FATAL: S1FROM missing: $S1BEST"; exit 3; }
else
  S1BEST="$PROJ/${NAME}_s1/weights/best.pt"
  if [ -f "$PROJ/${NAME}_s1/DONE" ] && [ -f "$S1BEST" ]; then
    echo "stage 1 already complete, skipping"
  else
    yolo "$TASK" train model="$MODEL" data="$DATA" imgsz="$IMGSZ" batch=16 epochs="${EP1:-150}" optimizer=SGD lr0=0.01 \
      $S1EXTRA $EXTRA device="$GPU" project="$PROJ" name="${NAME}_s1" exist_ok=True
    rc=$?; [ $rc -eq 0 ] && [ -f "$S1BEST" ] || { echo "FATAL: stage 1 failed rc=$rc"; exit 4; }
    S1SEC=$(( $(date +%s) - T0 )); echo "$S1SEC" > "$PROJ/${NAME}_s1/DONE"
  fi
fi
T1=$(date +%s)
yolo "$TASK" train model="$S1BEST" data="$DATA2" imgsz="$IMGSZ" batch=16 epochs="${EP2:-100}" workers=8 optimizer=SGD lr0=0.00334 lrf=0.1535 \
  $EXTRA device="$GPU" project="$PROJ" name="${NAME}_s2" exist_ok=True
rc=$?; S2BEST="$PROJ/${NAME}_s2/weights/best.pt"
[ $rc -eq 0 ] && [ -f "$S2BEST" ] || { echo "FATAL: stage 2 failed rc=$rc"; exit 5; }
S2SEC=$(( $(date +%s) - T1 ))
[ -f "$PROJ/${NAME}_s1/DONE" ] && S1SEC=$(cat "$PROJ/${NAME}_s1/DONE")
printf '{"name":"%s","gpu":%s,"stage1_sec":%s,"stage2_sec":%s,"s1from":"%s","finished_utc":"%s"}\n' \
  "$NAME" "$GPU" "$S1SEC" "$S2SEC" "$S1FROM" "$(date -u +%FT%TZ)" > "$PROJ/${NAME}_time.json"

mkdir -p "$PROJ/${NAME}_test"
python "$REV/bin/eval_one.py" "$S2BEST" "$DATA2" "$IMGSZ" "$PROJ/${NAME}_test/metrics.json" "$GPU"
rc=$?; [ $rc -eq 0 ] && [ -f "$PROJ/${NAME}_test/metrics.json" ] || { echo "FATAL: test eval failed rc=$rc"; exit 6; }
echo "[$(date -u +%FT%TZ)] ### $NAME DONE s1=${S1SEC}s s2=${S2SEC}s"
