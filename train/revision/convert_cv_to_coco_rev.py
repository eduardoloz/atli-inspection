#!/usr/bin/env python3
"""YOLO -> COCO JSON for the five ATLI-updated-benchmark splits (CV_eduardo_det, AABB labels).
Same conversion as convert_cv_to_coco.py (earlier 1,343-image pool); only the paths differ.
Input : ~/atli/CV_eduardo_det/fold{k}/{train,val,test}/{images,labels}  (base train, no oversampling)
Output: /var/tmp/LozanoE_atli_rev/coco_cv_eduardo/fold{k}/{split}.json
"""
import json
from pathlib import Path
from PIL import Image

CV_ROOT = Path.home() / "atli" / "CV_eduardo_det"
OUT_ROOT = Path("/var/tmp/LozanoE_atli_rev/coco_cv_eduardo")
CLASSES = ["Birdnest", "Broken_Insulator", "Defective_Damper", "Flashover_Insulator",
           "Normal_Damper", "Normal_Insulators", "Self-Exploded_Insulator"]
CATEGORIES = [{"id": i + 1, "name": n, "supercategory": "transmission_line"} for i, n in enumerate(CLASSES)]

for k in range(5):
    for split in ("train", "val", "test"):
        img_dir = CV_ROOT / f"fold{k}" / split / "images"; lbl_dir = CV_ROOT / f"fold{k}" / split / "labels"
        images, anns, aid = [], [], 1
        for iid, p in enumerate(sorted(q for q in img_dir.iterdir() if q.suffix.lower() in {".jpg", ".jpeg", ".png"}), 1):
            with Image.open(p) as im:
                W, H = im.size
            images.append({"id": iid, "file_name": p.name, "width": W, "height": H})
            lp = lbl_dir / (p.stem + ".txt")
            if not lp.exists():
                continue
            for ln in lp.read_text().splitlines():
                t = ln.split()
                if len(t) < 5:
                    continue
                c = int(t[0]); cx, cy, w, h = (float(x) for x in t[1:5])
                bw, bh = w * W, h * H
                anns.append({"id": aid, "image_id": iid, "category_id": c + 1,
                             "bbox": [round(cx * W - bw / 2, 4), round(cy * H - bh / 2, 4), round(bw, 4), round(bh, 4)],
                             "area": round(bw * bh, 4), "iscrowd": 0})
                aid += 1
        out = OUT_ROOT / f"fold{k}" / f"{split}.json"; out.parent.mkdir(parents=True, exist_ok=True)
        json.dump({"info": {"description": f"ATLI-updated benchmark split {k} {split}"}, "licenses": [],
                   "categories": CATEGORIES, "images": images, "annotations": anns}, open(out, "w"))
        print(f"fold{k}/{split}: {len(images)} images, {len(anns)} boxes")
print("COCO_CONVERSION_DONE")
