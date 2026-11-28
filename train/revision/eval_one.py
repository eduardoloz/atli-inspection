#!/usr/bin/env python3
"""Evaluate ONE checkpoint on ONE split in a fresh process and dump per-class metrics.

One process per checkpoint on purpose: a long-lived multi-checkpoint eval process once
returned garbage for some folds (phase 22). Batch 8 matches eval_cv_eduardo.py, the
script of record for every number already in the paper.

usage: eval_one.py WEIGHTS DATA_YAML IMGSZ OUT_JSON GPU [SPLIT]
"""
import json, os, sys
from ultralytics import YOLO

w, data, imgsz, out, dev = sys.argv[1:6]
split = sys.argv[6] if len(sys.argv) > 6 else "test"
m = YOLO(w)
r = m.val(data=data, split=split, imgsz=int(imgsz), device=int(dev), batch=8, verbose=False,
          save_json=False, plots=False, project=os.path.dirname(os.path.abspath(out)),
          name="_val_tmp", exist_ok=True)
met = r.box  # DetMetrics and OBBMetrics both expose per-class results under .box
res = {"weights": w, "data": data, "imgsz": int(imgsz), "split": split, "task": m.task,
       "mAP50": float(met.map50), "mAP50_95": float(met.map), "P": float(met.mp), "R": float(met.mr),
       "per_class": {}}
for i, c in enumerate(met.ap_class_index):
    res["per_class"][r.names[int(c)]] = {"AP50": float(met.ap50[i]), "P": float(met.p[i]), "R": float(met.r[i])}
json.dump(res, open(out, "w"), indent=1)
print(f"EVAL_ONE {os.path.basename(os.path.dirname(os.path.dirname(w)))} {split}@{imgsz}: "
      f"mAP50={res['mAP50']:.4f} R={res['R']:.4f} "
      f"DD_AP={res['per_class'].get('Defective_Damper', {}).get('AP50', float('nan')):.4f}")
