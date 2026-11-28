#!/usr/bin/env bash
# Job definitions for the PI-revision sweep (2026-11-28). Idempotent: a job that is already
# pending/running/done/failed is not re-created. Run on the server.
#   queue_time : fold 0 of every timed configuration, run ONE AT A TIME on one dedicated GPU
#                (training-time records must come from the same GPU with nothing else on it)
#   queue      : everything else, priority = numeric prefix
set -uo pipefail
REV=/var/tmp/LozanoE_atli_rev; ATLI=$HOME/atli; DET=$ATLI/CV_eduardo_det; OBB=$ATLI/CV_eduardo_obb
R="bash $REV/bin/run_yolo.sh"; MM="PYTHONPATH=$REV/pylibs_cv $ATLI/env_mmdet/bin/python $REV/bin/train_sota_rev.py"
G=$ATLI/models_graft; W=$REV/cwd; n=0
job() { local q=$1 p=$2 name=$3; shift 3
  for d in pending running done failed; do [ -e "$REV/$q/$d/${p}_${name}.sh" ] && return 0; done
  printf '%s\n' "$*" > "$REV/$q/pending/${p}_${name}.sh"; n=$((n+1)); }
OS="scale=0.9"; R15="scale=0.9 degrees=15"; M15="scale=0.9 degrees=15 mixup=0.15"; FIN="scale=0.9 degrees=30 mixup=0.15"

# ---------------- timing lane (fold 0, sequential, dedicated GPU) ----------------
job queue_time 01 REV_SOTA_rtmdet_f0        "$MM rtmdet 0 \$GPU"
job queue_time 02 REV_SOTA_dynamic_rcnn_f0  "$MM dynamic_rcnn 0 \$GPU"
job queue_time 03 REV_SOTA_dino_f0          "$MM dino 0 \$GPU"
# YOLO11n configuration grid, 640 then 1280
job queue_time 10 TIME_v11_base640_f0       "$R TIME_v11_base640_f0 detect yolo11n.pt $DET/fold0/base.yaml 640"
job queue_time 11 REV_osaabb640_v11_f0      "EXTRA='$OS' $R REV_osaabb640_v11_f0 detect yolo11n.pt $DET/fold0/osall.yaml 640"
job queue_time 12 REV_osobb640_v11_f0       "EXTRA='$OS' $R REV_osobb640_v11_f0 obb yolo11n-obb.pt $OBB/fold0/osall.yaml 640"
job queue_time 13 TIME_v11_osrobb640_f0     "EXTRA='$R15' $R TIME_v11_osrobb640_f0 obb yolo11n-obb.pt $OBB/fold0/osall.yaml 640"
job queue_time 14 TIME_v11_osrmobb640_f0    "EXTRA='$M15' $R TIME_v11_osrmobb640_f0 obb yolo11n-obb.pt $OBB/fold0/osall.yaml 640"
job queue_time 15 TIME_v11_final640_f0      "BLUR=1 EXTRA='$FIN' $R TIME_v11_final640_f0 obb yolo11n-obb.pt $OBB/fold0/osall.yaml 640"
job queue_time 20 REV_base1280_v11_f0       "$R REV_base1280_v11_f0 detect yolo11n.pt $DET/fold0/base.yaml 1280"
job queue_time 21 TIME_v11_osaabb1280_f0    "EXTRA='$OS' $R TIME_v11_osaabb1280_f0 detect yolo11n.pt $DET/fold0/osall.yaml 1280"
job queue_time 22 TIME_v11_osobb1280_f0     "EXTRA='$OS' $R TIME_v11_osobb1280_f0 obb yolo11n-obb.pt $OBB/fold0/osall.yaml 1280"
job queue_time 23 TIME_v11_osrobb1280_f0    "EXTRA='$R15' $R TIME_v11_osrobb1280_f0 obb yolo11n-obb.pt $OBB/fold0/osall.yaml 1280"
job queue_time 24 TIME_v11_osrmobb1280_f0   "EXTRA='$M15' $R TIME_v11_osrmobb1280_f0 obb yolo11n-obb.pt $OBB/fold0/osall.yaml 1280"
job queue_time 25 TIME_v11_final1280_f0     "BLUR=1 EXTRA='$FIN' $R TIME_v11_final1280_f0 obb yolo11n-obb.pt $OBB/fold0/osall.yaml 1280"
job queue_time 26 REV_aabbmixblur_1280_v11_f0 "BLUR=1 EXTRA='scale=0.9 mixup=0.15' $R REV_aabbmixblur_1280_v11_f0 detect yolo11n.pt $DET/fold0/osall.yaml 1280"
# other YOLO versions: baseline and final configuration
job queue_time 30 TIME_v8_base640_f0        "$R TIME_v8_base640_f0 detect yolov8n.pt $DET/fold0/base.yaml 640"
job queue_time 31 REV_v8final_1280_f0       "BLUR=1 EXTRA='$FIN' $R REV_v8final_1280_f0 obb yolov8n-obb.pt $OBB/fold0/osall.yaml 1280"
job queue_time 32 TIME_v5_base640_f0        "$R TIME_v5_base640_f0 detect yolov5nu.pt $DET/fold0/base.yaml 640"
job queue_time 33 REV_v5final_1280_f0       "BLUR=1 EXTRA='$FIN' S1EXTRA='pretrained=$W/yolov5nu.pt' $R REV_v5final_1280_f0 obb $REV/models/yolov5n-obb.yaml $OBB/fold0/osall.yaml 1280"

# ---------------- general queue ----------------
job queue 100 EVAL_s1_grafts "bash $REV/bin/eval_s1_grafts.sh"
# (A) configuration grid cells that were never run: 640-px OS steps, 1280-px baseline
for k in 1 2 3 4; do job queue 11$k REV_osaabb640_v11_f$k "EXTRA='$OS' $R REV_osaabb640_v11_f$k detect yolo11n.pt $DET/fold$k/osall.yaml 640"; done
for k in 1 2 3 4; do job queue 12$k REV_osobb640_v11_f$k  "EXTRA='$OS' $R REV_osobb640_v11_f$k obb yolo11n-obb.pt $OBB/fold$k/osall.yaml 640"; done
for k in 1 2 3 4; do job queue 13$k REV_base1280_v11_f$k  "$R REV_base1280_v11_f$k detect yolo11n.pt $DET/fold$k/base.yaml 1280"; done
# (A2) rotation under AABB on the same benchmark (the "rotation helps only with OBB" claim was
#      previously supported only by a different, single-split dataset)
for k in 0 1 2 3 4; do job queue 14$k REV_osraabb_1280_v11_f$k "EXTRA='$R15' $R REV_osraabb_1280_v11_f$k detect yolo11n.pt $DET/fold$k/osall.yaml 1280"; done
# (E) SOTA detectors on the ATLI-updated benchmark (split 0 is in the timing lane)
for k in 1 2 3 4; do job queue 20$k REV_SOTA_rtmdet_f$k       "$MM rtmdet $k \$GPU"; done
for k in 1 2 3 4; do job queue 21$k REV_SOTA_dynamic_rcnn_f$k "$MM dynamic_rcnn $k \$GPU"; done
for k in 1 2 3 4; do job queue 22$k REV_SOTA_dino_f$k         "$MM dino $k \$GPU"; done
# (F) backbone-graft / P2 stage-2 reruns from the existing stage-1 weights, WITHOUT pretrained=
fix() { local p=$1 cond=$2 yaml=$3 imz=$4 extra=$5 envs=$6
  for k in 0 1 2 3 4; do job queue ${p}$k REV_fix_${cond}_f$k "$envs S1FROM=$ATLI/runs/EDU_${cond}_f${k}_s1/weights/best.pt EXTRA='$extra' $R REV_fix_${cond}_f$k obb $yaml $OBB/fold$k/osall.yaml $imz"; done; }
fix 30 ghost_deg15 $G/yolo11n-ghost-obb.yaml 1280 "$R15" ""
fix 31 dws_deg15   $G/yolo11n-dws-obb.yaml   1280 "$R15" ""
fix 32 fnet_deg15  $G/yolo11n-fnet-obb.yaml  1280 "$R15" "FNET=1"
fix 33 p2_640      $G/yolo11n-p2-obb.yaml    640  "$R15" ""
fix 34 ghost_640   $G/yolo11n-ghost-obb.yaml 640  "$R15" ""
fix 35 dws_640     $G/yolo11n-dws-obb.yaml   640  "$R15" ""
fix 36 fnet_640    $G/yolo11n-fnet-obb.yaml  640  "$R15" "FNET=1"
# (C) YOLOv8n final configuration, (D) YOLOv5n OBB configurations (Ultralytics OBB head on YOLOv5nu)
for k in 1 2 3 4; do job queue 40$k REV_v8final_1280_f$k "BLUR=1 EXTRA='$FIN' $R REV_v8final_1280_f$k obb yolov8n-obb.pt $OBB/fold$k/osall.yaml 1280"; done
V5="S1EXTRA='pretrained=$W/yolov5nu.pt'"; V5Y=$REV/models/yolov5n-obb.yaml
for k in 0 1 2 3 4; do job queue 50$k REV_v5osobb_1280_f$k   "EXTRA='$OS' $V5 $R REV_v5osobb_1280_f$k obb $V5Y $OBB/fold$k/osall.yaml 1280"; done
for k in 0 1 2 3 4; do job queue 51$k REV_v5osrobb_1280_f$k  "EXTRA='$R15' $V5 $R REV_v5osrobb_1280_f$k obb $V5Y $OBB/fold$k/osall.yaml 1280"; done
for k in 0 1 2 3 4; do job queue 52$k REV_v5osrmobb_1280_f$k "EXTRA='$M15' $V5 $R REV_v5osrmobb_1280_f$k obb $V5Y $OBB/fold$k/osall.yaml 1280"; done
for k in 1 2 3 4;   do job queue 53$k REV_v5final_1280_f$k   "BLUR=1 EXTRA='$FIN' $V5 $R REV_v5final_1280_f$k obb $V5Y $OBB/fold$k/osall.yaml 1280"; done
# (B) pretraining-source control: OBB configurations initialised from the COCO detection checkpoint
C11="S1EXTRA='pretrained=$W/yolo11n.pt'"
for k in 0 1 2 3 4; do job queue 60$k REV_cocoinit_osobb_1280_v11_f$k "EXTRA='$OS' $C11 $R REV_cocoinit_osobb_1280_v11_f$k obb yolo11n-obb.yaml $OBB/fold$k/osall.yaml 1280"; done
for k in 0 1 2 3 4; do job queue 61$k REV_cocoinit_final_1280_v11_f$k "BLUR=1 EXTRA='$FIN' $C11 $R REV_cocoinit_final_1280_v11_f$k obb yolo11n-obb.yaml $OBB/fold$k/osall.yaml 1280"; done
# (I) strongest AABB configuration (no rotation: it hurts AABB), for a like-for-like SOTA comparison
for k in 1 2 3 4; do job queue 70$k REV_aabbmixblur_1280_v11_f$k "BLUR=1 EXTRA='scale=0.9 mixup=0.15' $R REV_aabbmixblur_1280_v11_f$k detect yolo11n.pt $DET/fold$k/osall.yaml 1280"; done
# (G) backbone-initialisation control: stock YOLO11n-OBB, neck/head pretrained, backbone random
for k in 0 1 2 3 4; do job queue 71$k REV_bbfresh_deg15_v11_f$k "EXTRA='$R15' $R REV_bbfresh_deg15_v11_f$k obb $REV/models/yolo11n-obb_bbfresh.pt $OBB/fold$k/osall.yaml 1280"; done
# (F2) remaining graft stage-2 reruns
fix 80 v8ghost_deg15 $G/yolov8n-ghost-obb.yaml 1280 "$R15" ""
fix 81 v8dws_deg15   $G/yolov8n-dws-obb.yaml   1280 "$R15" ""
fix 82 v8fnet_deg15  $G/yolov8n-fnet-obb.yaml  1280 "$R15" "FNET=1"
fix 83 v8ghost_640   $G/yolov8n-ghost-obb.yaml 640  "$R15" ""
fix 84 v8dws_640     $G/yolov8n-dws-obb.yaml   640  "$R15" ""
fix 85 v8fnet_640    $G/yolov8n-fnet-obb.yaml  640  "$R15" "FNET=1"
fix 86 ghost_blurmix640   $G/yolo11n-ghost-obb.yaml 640 "$M15" "BLUR=1"
fix 87 dws_blurmix640     $G/yolo11n-dws-obb.yaml   640 "$M15" "BLUR=1"
fix 88 fnet_blurmix640    $G/yolo11n-fnet-obb.yaml  640 "$M15" "BLUR=1 FNET=1"
fix 89 v8ghost_blurmix640 $G/yolov8n-ghost-obb.yaml 640 "$M15" "BLUR=1"
fix 90 v8dws_blurmix640   $G/yolov8n-dws-obb.yaml   640 "$M15" "BLUR=1"
fix 91 v8fnet_blurmix640  $G/yolov8n-fnet-obb.yaml  640 "$M15" "BLUR=1 FNET=1"
# (H) external-data experiment on the ATLI-updated benchmark (Baseline-AABB, 640 px). Datasets are
#     built by build_ext_rev.py (EDS re-gated against all 974 benchmark images).
X=$REV/datasets/ext
if [ -f "$X/BUILD_DONE" ]; then
  for k in 0 1 2 3 4; do job queue 91$k REV_ext_mix1_f$k   "$R REV_ext_mix1_f$k detect yolo11n.pt $X/mix1_fold$k.yaml 640"; done
  for k in 0 1 2 3 4; do job queue 92$k REV_ext_sm_f$k     "$R REV_ext_sm_f$k detect yolo11n.pt $X/sm_fold$k.yaml 640"; done
  for k in 0 1 2 3 4; do job queue 93$k REV_ext_pf_f$k     "DATA2=$DET/fold$k/base.yaml $R REV_ext_pf_f$k detect yolo11n.pt $X/mixall_fold$k.yaml 640"; done
  for k in 0 1 2 3 4; do job queue 94$k REV_ext_mixall_f$k "$R REV_ext_mixall_f$k detect yolo11n.pt $X/mixall_fold$k.yaml 640"; done
fi
echo "created $n new job files; pending: time=$(ls $REV/queue_time/pending | wc -l) general=$(ls $REV/queue/pending | wc -l)"
