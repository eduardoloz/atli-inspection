#!/usr/bin/env python3
"""Aggregate the revision sweep (run on the server; prints a summary, writes rev_results.json).

YOLO runs : $REV/runs/<COND>_f<k>_test/metrics.json (written by eval_one.py in a fresh process)
            $REV/runs/<COND>_f<k>_time.json         (stage wall-clock)
SOTA runs : $REV/logs/*REV_SOTA_<model>_f<k>.log    (per-class AP50 table printed by CocoMetric)
            $REV/runs_mmdet/REV_SOTA_<model>_f<k>/time.json
Means use the population standard deviation (ddof=0), like every table in the paper.
"""
import glob, json, os, re, statistics as st
from collections import defaultdict
from pathlib import Path

REV = Path("/var/tmp/LozanoE_atli_rev")
CLASSES = ["Birdnest", "Broken_Insulator", "Defective_Damper", "Flashover_Insulator", "Normal_Damper",
           "Normal_Insulators", "Self-Exploded_Insulator"]
ms = lambda v: (100 * st.mean(v), 100 * st.pstdev(v)) if v else (float("nan"), 0.0)
out = {"yolo": {}, "sota": {}, "time_h": {}}

runs = defaultdict(dict)
for f in glob.glob(str(REV / "runs" / "*_test" / "metrics.json")):
    name = os.path.basename(os.path.dirname(f))[:-5]
    m = re.match(r"(.+)_f(\d)$", name)
    if m:
        runs[m.group(1)][int(m.group(2))] = json.load(open(f))
for f in glob.glob(str(REV / "runs" / "*_time.json")):
    d = json.load(open(f)); out["time_h"][d["name"]] = round((d["stage1_sec"] + d["stage2_sec"]) / 3600, 2)
for f in glob.glob(str(REV / "runs_mmdet" / "REV_SOTA_*" / "time.json")):
    d = json.load(open(f)); out["time_h"][d["name"]] = round(d["train_sec"] / 3600, 2)

print(f"{'condition':34s} n  {'mAP50':>11s} {'DD AP':>11s} {'DD R':>11s} {'R':>11s}")
for cond in sorted(runs):
    r = runs[cond]; ks = sorted(r)
    g = lambda fn: [fn(r[k]) for k in ks]
    row = {"n": len(ks), "splits": ks,
           "mAP50": ms(g(lambda d: d["mAP50"])), "R": ms(g(lambda d: d["R"])), "P": ms(g(lambda d: d["P"])),
           "per_split_mAP50": g(lambda d: round(d["mAP50"], 4)), "per_class": {}}
    for c in CLASSES:
        row["per_class"][c] = {q: ms([r[k]["per_class"][c][q] for k in ks if c in r[k]["per_class"]]) for q in ("AP50", "R", "P")}
    out["yolo"][cond] = row
    dd = row["per_class"]["Defective_Damper"]
    flag = "" if len(ks) == 5 else "  (partial)"
    print(f"{cond:34s} {len(ks)}  {row['mAP50'][0]:5.1f}±{row['mAP50'][1]:4.1f}  {dd['AP50'][0]:5.1f}±{dd['AP50'][1]:4.1f}  "
          f"{dd['R'][0]:5.1f}±{dd['R'][1]:4.1f}  {row['R'][0]:5.1f}±{row['R'][1]:4.1f}{flag}")

def parse_sota(path):
    txt = Path(path).read_text(errors="ignore"); i = txt.rfind("[sota_rev] TEST with")
    if i < 0:
        return None
    tail = txt[i:]
    rows = re.findall(r"\|\s*([\w\-]+)\s*\|\s*([\d.]+|nan)\s*\|\s*([\d.]+|nan)\s*\|", tail)
    pc = {a: float(c) for a, b, c in rows if a in CLASSES}
    cp = re.findall(r"bbox_mAP_copypaste:\s*([\d.]+)\s+([\d.]+)", tail)
    return {"mAP50": float(cp[-1][1]), "per_class_AP50": pc} if cp and len(pc) == 7 else None

for model in ("dino", "rtmdet", "dynamic_rcnn"):
    per = {}
    for k in range(5):
        fs = glob.glob(str(REV / "logs" / f"*REV_SOTA_{model}_f{k}.log"))
        r = parse_sota(fs[0]) if fs else None
        if r:
            per[k] = r
    if per:
        ks = sorted(per)
        out["sota"][model] = {"n": len(ks), "mAP50": ms([per[k]["mAP50"] for k in ks]),
                              "DD_AP50": ms([per[k]["per_class_AP50"]["Defective_Damper"] for k in ks]),
                              "per_split_mAP50": [per[k]["mAP50"] for k in ks],
                              "per_class_AP50": {c: ms([per[k]["per_class_AP50"][c] for k in ks]) for c in CLASSES}}
        s = out["sota"][model]
        print(f"SOTA {model:29s} {len(ks)}  {s['mAP50'][0]:5.1f}±{s['mAP50'][1]:4.1f}  {s['DD_AP50'][0]:5.1f}±{s['DD_AP50'][1]:4.1f}")
print("\ntraining time (h):")
for k in sorted(out["time_h"]):
    print(f"  {k:34s} {out['time_h'][k]:.2f}")
q = {d: len(os.listdir(REV / qn / d)) for qn in ("queue", "queue_time") for d in ("pending", "running", "done", "failed")}
print("\nqueue (general+time merged by key order):", {d: [len(os.listdir(REV / 'queue' / d)), len(os.listdir(REV / 'queue_time' / d))] for d in ("pending", "running", "done", "failed")})
json.dump(out, open(REV / "rev_results.json", "w"), indent=1)
