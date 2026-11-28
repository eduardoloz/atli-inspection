#!/usr/bin/env bash
# Eval-only: score the STAGE-1 best.pt of every backbone-graft / P2 run on its test split.
# Their stage 2 was corrupted (pretrained= reloaded over the stage-1 weights), so stage 1 is
# the last valid checkpoint. Stock stage-1 checkpoints are scored as the matched reference.
# One fresh process per checkpoint. Output: $REV/evals_s1/<cond>_f<k>.json
set -uo pipefail
: "${GPU:?}"
REV=/var/tmp/LozanoE_atli_rev; ATLI=$HOME/atli; OBB=$ATLI/CV_eduardo_obb; OUT=$REV/evals_s1; mkdir -p "$OUT"
source /opt/miniconda3/etc/profile.d/conda.sh; conda activate "$ATLI/env"; cd "$REV/cwd"
# cond | run prefix | imgsz | fnet
CONDS="
ref_deg15|EDU_deg15_v11|1280|0
ghost_deg15|EDU_ghost_deg15|1280|0
dws_deg15|EDU_dws_deg15|1280|0
fnet_deg15|EDU_fnet_deg15|1280|1
ref_v8deg15|EDU_v8deg15|1280|0
v8ghost_deg15|EDU_v8ghost_deg15|1280|0
v8dws_deg15|EDU_v8dws_deg15|1280|0
v8fnet_deg15|EDU_v8fnet_deg15|1280|1
ref_deg15_640|EDU_deg15_640_v11|640|0
p2_640|EDU_p2_640|640|0
ghost_640|EDU_ghost_640|640|0
dws_640|EDU_dws_640|640|0
fnet_640|EDU_fnet_640|640|1
ref_v8deg15_640|EDU_v8deg15_640|640|0
v8ghost_640|EDU_v8ghost_640|640|0
v8dws_640|EDU_v8dws_640|640|0
v8fnet_640|EDU_v8fnet_640|640|1
"
fail=0
for line in $CONDS; do
  IFS='|' read -r cond pre imz fnet <<<"$line"
  for k in 0 1 2 3 4; do
    w="$ATLI/runs/${pre}_f${k}_s1/weights/best.pt"; o="$OUT/${cond}_f${k}.json"
    [ -f "$o" ] && continue
    [ -f "$w" ] || { echo "MISSING $w"; fail=1; continue; }
    if [ "$fnet" = "1" ]; then FNET=1 PYTHONPATH="$ATLI/modpatch" python "$REV/bin/eval_one.py" "$w" "$OBB/fold$k/osall.yaml" "$imz" "$o" "$GPU" 2>&1 | grep -a -E "EVAL_ONE|Error|Traceback"
    else python "$REV/bin/eval_one.py" "$w" "$OBB/fold$k/osall.yaml" "$imz" "$o" "$GPU" 2>&1 | grep -a -E "EVAL_ONE|Error|Traceback"; fi
    [ -f "$o" ] || { echo "FAILED $cond f$k"; fail=1; }
  done
done
echo "EVAL_S1_DONE fail=$fail"; exit $fail
