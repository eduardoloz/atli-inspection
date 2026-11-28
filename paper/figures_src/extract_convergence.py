#!/usr/bin/env python3
"""Dump per-epoch validation mAP@0.5 curves for the convergence figure (run on the server).

usage: extract_convergence.py {old|rev} OUT_JSON
  old = earlier 1,343-image pool (runs_mmdet/SOTA_*, runs/CVP_champ_v11_*)
  rev = ATLI-updated benchmark (/var/tmp/LozanoE_atli_rev/runs_mmdet/REV_SOTA_*, final-config YOLO runs)
"""
import csv, glob, json, os, sys
from pathlib import Path

mode, out = sys.argv[1], sys.argv[2]
ATLI = Path.home() / "atli"; REV = Path("/var/tmp/LozanoE_atli_rev")

def mm_curve(workdir):
    pts = {}
    for sj in glob.glob(str(Path(workdir) / "*" / "vis_data" / "scalars.json")):
        for ln in open(sj):
            try:
                d = json.loads(ln)
            except Exception:
                continue
            if "coco/bbox_mAP_50" in d and "step" in d:
                pts[int(d["step"])] = float(d["coco/bbox_mAP_50"])
    return [[e, pts[e]] for e in sorted(pts)]

def yolo_curve(s1, s2):
    pts = []; off = 0
    for d in (s1, s2):
        f = Path(d) / "results.csv"
        if not f.exists():
            return []
        rows = list(csv.reader(open(f))); h = [c.strip() for c in rows[0]]
        i = [k for k, c in enumerate(h) if "mAP50(B)" in c][0]
        for r in rows[1:]:
            pts.append([off + int(float(r[0])), float(r[i])])
        off = pts[-1][0]
    return pts

res = {"mode": mode, "curves": {}}
if mode == "old":
    mm = {m: [str(ATLI / "runs_mmdet" / f"SOTA_{m}_f{k}") for k in range(5)] for m in ("dino", "rtmdet", "dynamic_rcnn")}
    cand = sorted(glob.glob(str(ATLI / "runs" / "*champ*v11*f0_s1")))
    res["yolo_candidates"] = [os.path.basename(c) for c in cand][:20]
    pre = os.environ.get("YOLO_PREFIX", "CVP_champ_v11")
    yo = [(str(ATLI / "runs" / f"{pre}_f{k}_s1"), str(ATLI / "runs" / f"{pre}_f{k}_s2")) for k in range(5)]
else:
    mm = {m: [str(REV / "runs_mmdet" / f"REV_SOTA_{m}_f{k}") for k in range(5)] for m in ("dino", "rtmdet", "dynamic_rcnn")}
    pre = os.environ.get("YOLO_PREFIX", "EDU_blurmix30_1280")
    yo = [(str(ATLI / "runs" / f"{pre}_f{k}_s1"), str(ATLI / "runs" / f"{pre}_f{k}_s2")) for k in range(5)]
for m, dirs in mm.items():
    res["curves"][m] = [mm_curve(d) for d in dirs]
res["curves"]["yolo11n"] = [yolo_curve(a, b) for a, b in yo]
res["yolo_prefix"] = pre
json.dump(res, open(out, "w"))
for m, cs in res["curves"].items():
    print(m, [len(c) for c in cs], "final", [round(c[-1][1], 3) if c else None for c in cs])
