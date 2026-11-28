#!/usr/bin/env python3
"""Print ready-to-paste LaTeX rows for the pending tables of after_revisions.tex.

usage: latex_cells.py REV_RESULTS_JSON [EVAL_EDUARDO_JSON]
  REV_RESULTS_JSON   = rev_results.json written by collect_rev.py on the server
  EVAL_EDUARDO_JSON  = results/eval_eduardo_results.json (conditions that already existed)
A cell prints as \\pend{} until all five splits (or the timed split-0 run) are finished, so the
output can be pasted at any time. Only complete 5-split conditions are ever reported.
"""
import json, sys
from pathlib import Path
import numpy as np

rev = json.load(open(sys.argv[1]))
old_path = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[2] / "results" / "eval_eduardo_results.json")
old = json.load(open(old_path))
P = "\\pend{}"

def ms_old(key, field):
    v = [f[field] for f in old[key]["folds"]]
    return 100 * np.mean(v), 100 * np.std(v)

def cell(src, key, what, bold=False):
    """what: 'map' | 'ddap' | 'ddr'."""
    if src == "old":
        m, s = ms_old(key, {"map": "mAP50", "ddap": "Defective_Damper_AP", "ddr": "Defective_Damper_R"}[what])
    else:
        r = rev["yolo"].get(key)
        if not r or r["n"] < 5:
            return P
        m, s = {"map": r["mAP50"], "ddap": r["per_class"]["Defective_Damper"]["AP50"], "ddr": r["per_class"]["Defective_Damper"]["R"]}[what]
    t = f"{m:.1f} \\pm {s:.1f}"
    return f"$\\mathbf{{{t}}}$" if bold else f"${t}$"

def tm(name):
    t = rev["time_h"].get(name)
    return f"{t:.1f}" if t is not None else P

def three(src, key):
    return " & ".join(cell(src, key, w) for w in ("map", "ddap", "ddr"))

print("% ---- Table VIII (tab:ladderres): 640 block | time | 1280 block | time  (re-apply bold per column by hand)")
rows = [("\\cBase{}", ("old", "baseline"), "TIME_v11_base640_f0", ("rev", "REV_base1280_v11"), "REV_base1280_v11_f0"),
        ("\\cOS{}", ("rev", "REV_osaabb640_v11"), "REV_osaabb640_v11_f0", ("old", "champosall"), "TIME_v11_osaabb1280_f0"),
        ("\\cOBB{}", ("rev", "REV_osobb640_v11"), "REV_osobb640_v11_f0", ("old", "obbref"), "TIME_v11_osobb1280_f0"),
        ("\\cR{}", ("old", "deg15_640"), "TIME_v11_osrobb640_f0", ("old", "deg15"), "TIME_v11_osrobb1280_f0"),
        ("\\cM{}", ("old", "mixup640"), "TIME_v11_osrmobb640_f0", ("old", "mix15_1280"), "TIME_v11_osrmobb1280_f0"),
        ("\\cFin{} (final)", ("old", "blurmix30_640"), "TIME_v11_final640_f0", ("old", "blurmix30_1280"), "TIME_v11_final1280_f0")]
for name, a, ta, b, tb in rows:
    print(f"{name} & {three(*a)} & {tm(ta)} & {three(*b)} & {tm(tb)} \\\\")

print("\n% ---- Table X (tab:family)")
fam = [("YOLOv5n", [("old", "v5base"), ("old", "v5champ"), ("rev", "REV_v5osobb_1280"), ("rev", "REV_v5osrobb_1280"), ("rev", "REV_v5osrmobb_1280"), ("rev", "REV_v5final_1280")], "TIME_v5_base640_f0", "REV_v5final_1280_f0"),
       ("YOLOv8n", [("old", "v8base"), ("old", "v8champ"), ("old", "v8obbchamp"), ("old", "v8deg15"), ("old", "v8mix15_1280"), ("rev", "REV_v8final_1280")], "TIME_v8_base640_f0", "REV_v8final_1280_f0"),
       ("YOLO11n", [("old", "baseline"), ("old", "champosall"), ("old", "obbref"), ("old", "deg15"), ("old", "mix15_1280"), ("old", "blurmix30_1280")], "TIME_v11_base640_f0", "TIME_v11_final1280_f0")]
for name, cs, t1, t2 in fam:
    print(f"{name} & " + " & ".join(cell(s, k, "map") for s, k in cs) + f" & {tm(t1)} & {tm(t2)} \\\\")

print("\n% ---- Table XI (tab:sota)")
for label, key, par, ep in (("DINO-4scale \\cite{zhang2023dino}", "dino", "47", "36"), ("RTMDet-Tiny \\cite{lyu2022rtmdet}", "rtmdet", "4.8", "150"),
                            ("Dynamic R-CNN \\cite{zhang2020dynamicrcnn}", "dynamic_rcnn", "41", "75")):
    s = rev["sota"].get(key)
    a = f"${s['mAP50'][0]:.1f} \\pm {s['mAP50'][1]:.1f}$ & ${s['DD_AP50'][0]:.1f} \\pm {s['DD_AP50'][1]:.1f}$" if s and s["n"] == 5 else f"{P} & {P}"
    print(f"{label} & {par} & {ep} & {a} & {tm('REV_SOTA_' + key + '_f0')} \\\\")
for label, src, key, t in (("\\quad \\cBase{}-640", "old", "baseline", "TIME_v11_base640_f0"), ("\\quad \\cOS{}-1280", "old", "champosall", "TIME_v11_osaabb1280_f0"),
                           ("\\quad \\cOS{}-1280 + M, B", "rev", "REV_aabbmixblur_1280_v11", "REV_aabbmixblur_1280_v11_f0"),
                           ("\\quad \\cFin{}-1280", "old", "blurmix30_1280", "TIME_v11_final1280_f0")):
    print(f"{label} & {'2.7' if 'cFin' in label else '2.6'} & 250 & {cell(src, key, 'map')} & {cell(src, key, 'ddap')} & {tm(t)} \\\\")

print("\n% ---- Table XII (tab:backboneres): 'Both' columns (1280 | 640)")
for label, k1280, k640 in (("YOLO11n GhostNet", "REV_fix_ghost_deg15", "REV_fix_ghost_640"), ("YOLO11n DWS", "REV_fix_dws_deg15", "REV_fix_dws_640"),
                           ("YOLO11n FasterNet", "REV_fix_fnet_deg15", "REV_fix_fnet_640"), ("YOLO11n Original + P2", None, "REV_fix_p2_640"),
                           ("YOLOv8n GhostNet", "REV_fix_v8ghost_deg15", "REV_fix_v8ghost_640"), ("YOLOv8n DWS", "REV_fix_v8dws_deg15", "REV_fix_v8dws_640"),
                           ("YOLOv8n FasterNet", "REV_fix_v8fnet_deg15", "REV_fix_v8fnet_640")):
    print(f"% {label}: both@1280 = {cell('rev', k1280, 'map') if k1280 else '---'} | both@640 = {cell('rev', k640, 'map')}")

print("\n% ---- Table XIII (tab:external)")
for label, ratio, key in (("+ EDS, direct mixing", "1:1", "REV_ext_mix1"), ("+ EDS, scale-matched", "4:1", "REV_ext_sm"),
                          ("+ EDS, direct mixing", "15:1", "REV_ext_mixall"), ("+ EDS in stage one only", "15:1", "REV_ext_pf")):
    print(f"{label} & {ratio} & {three('rev', key)} \\\\")

print("\n% ---- numbers quoted in running text / red notes")
for label, key in (("AABB + rotation 15 @1280 (vs OS-AABB-1280 74.9 / DD 61.7)", "REV_osraabb_1280_v11"),
                   ("OS-OBB-1280 from COCO checkpoint (vs DOTA 75.9 / DD 67.2)", "REV_cocoinit_osobb_1280_v11"),
                   ("final-1280 from COCO checkpoint (vs DOTA 82.0 / DD 79.8)", "REV_cocoinit_final_1280_v11"),
                   ("original YOLO11n, backbone random init, OSR-OBB-1280 (vs 79.3; grafts above)", "REV_bbfresh_deg15_v11"),
                   ("640-px graft reruns, blur+mixup recipe", "REV_fix_ghost_blurmix640"), ("", "REV_fix_dws_blurmix640"), ("", "REV_fix_fnet_blurmix640"),
                   ("", "REV_fix_v8ghost_blurmix640"), ("", "REV_fix_v8dws_blurmix640"), ("", "REV_fix_v8fnet_blurmix640")):
    print(f"% {key:32s} mAP {cell('rev', key, 'map')}  DD AP {cell('rev', key, 'ddap')}  DD R {cell('rev', key, 'ddr')}   {label}")
