#!/usr/bin/env python3
"""External-data experiment datasets on the ATLI-updated benchmark (run on the server).

External Damper Set (EDS) = ~/atli/Universe_Pool (2,175 images from two Roboflow Universe
damper datasets; labels already in the benchmark's 7-class ids). Steps:
  1. LEAKAGE GATE: 64-bit pHash of every EDS image vs every one of the 974 benchmark images;
     an EDS image within 8 bits of any benchmark image is dropped. (EDS was previously gated
     only against the original ATLI images, not against the 178 added images.)
  2. Per split k, write dataset YAMLs whose train entry is [EDS subset, benchmark train]:
       mix1   : random EDS images until the added Defective_Damper instances equal the
                benchmark-train Defective_Damper instances of that split (1:1)
       mixall : every gated EDS image
       sm     : "scale-matched" = only EDS images whose largest Defective_Damper box covers
                <= 0.8 % of the image (the object sizes found in the benchmark)
     Validation and test entries are the untouched benchmark splits.
Nothing is copied: EDS subsets are symlink directories under /var/tmp.
"""
import json, os, random, shutil
from pathlib import Path
import numpy as np, yaml
from PIL import Image
import imagehash

ATLI = Path.home() / "atli"; EDS = ATLI / "Universe_Pool"; DET = ATLI / "CV_eduardo_det"
OUT = Path("/var/tmp/LozanoE_atli_rev/datasets/ext"); OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["Birdnest", "Broken_Insulator", "Defective_Damper", "Flashover_Insulator", "Normal_Damper",
         "Normal_Insulators", "Self-Exploded_Insulator"]
DD, THRESH_BITS, SM_AREA = 2, 8, 0.8

def ph(p):
    with Image.open(p) as im:
        return imagehash.phash(im).hash.flatten()

bench = {}
for k in range(5):
    for sp in ("train", "val", "test"):
        for p in (DET / f"fold{k}" / sp / "images").iterdir():
            bench.setdefault(p.name, p)
assert len(bench) == 974, len(bench)
BH = np.array([ph(p) for p in bench.values()], dtype=np.uint8)
eds = sorted((EDS / "images").iterdir())
EH = np.array([ph(p) for p in eds], dtype=np.uint8)
dmin = np.array([(BH != e).sum(1).min() for e in EH])
flag = dmin <= THRESH_BITS
bn = list(bench)
report = {"eds_images": len(eds), "benchmark_images": len(bench), "threshold_bits": THRESH_BITS,
          "rejected": int(flag.sum()),
          "rejected_pairs": [[eds[i].name, bn[int((BH != EH[i]).sum(1).argmin())], int(dmin[i])] for i in np.where(flag)[0]],
          "dmin_hist": {str(d): int((dmin == d).sum()) for d in range(0, 17)}}
keep = [p for p, f in zip(eds, flag) if not f]

def dd_areas(img):
    lp = EDS / "labels" / (img.stem + ".txt")
    out = []
    if lp.exists():
        for l in lp.read_text().splitlines():
            t = l.split()
            if len(t) >= 5 and int(t[0]) == DD:
                out.append(float(t[3]) * float(t[4]) * 100)
    return out

def link_set(name, imgs):
    d = OUT / name
    shutil.rmtree(d, ignore_errors=True); (d / "images").mkdir(parents=True); (d / "labels").mkdir()
    for p in imgs:
        os.symlink(p, d / "images" / p.name)
        lp = EDS / "labels" / (p.stem + ".txt")
        if lp.exists():
            os.symlink(lp, d / "labels" / lp.name)
    return d / "images"

def write_yaml(name, k, ext_dir):
    (OUT / f"{name}_fold{k}.yaml").write_text(yaml.safe_dump({
        "path": "/", "train": [str(ext_dir), str(DET / f"fold{k}" / "train" / "images")],
        "val": str(DET / f"fold{k}" / "val" / "images"), "test": str(DET / f"fold{k}" / "test" / "images"),
        "nc": 7, "names": NAMES}, sort_keys=False))

A = {p: dd_areas(p) for p in keep}
with_dd = [p for p in keep if A[p]]
sm = [p for p in with_dd if max(A[p]) <= SM_AREA]
all_dir = link_set("all", keep); sm_dir = link_set("sm", sm)
report.update({"kept": len(keep), "kept_with_dd": len(with_dd), "kept_dd_instances": sum(len(A[p]) for p in keep),
               "scale_matched_images": len(sm), "scale_matched_dd_instances": sum(len(A[p]) for p in sm), "splits": {}})
for k in range(5):
    native = 0
    for lp in (DET / f"fold{k}" / "train" / "labels").glob("*.txt"):
        native += sum(1 for l in lp.read_text().splitlines() if l.split() and int(l.split()[0]) == DD)
    order = with_dd[:]; random.Random(1000 + k).shuffle(order)
    pick, added = [], 0
    for p in order:
        if added >= native:
            break
        pick.append(p); added += len(A[p])
    m1 = link_set(f"mix1_fold{k}", pick)
    write_yaml("mix1", k, m1); write_yaml("mixall", k, all_dir); write_yaml("sm", k, sm_dir)
    report["splits"][k] = {"benchmark_train_dd": native, "mix1_images": len(pick), "mix1_dd": added,
                           "mixall_ratio": round(report["kept_dd_instances"] / native, 1),
                           "sm_ratio": round(report["scale_matched_dd_instances"] / native, 1)}
json.dump(report, open(OUT / "gate_report.json", "w"), indent=1)
(OUT / "BUILD_DONE").write_text("ok\n")
print(json.dumps({k: v for k, v in report.items() if k != "rejected_pairs"}, indent=1))
print("rejected pairs (first 10):", report["rejected_pairs"][:10])
