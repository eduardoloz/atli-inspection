#!/usr/bin/env python3
"""Candidates for the AABB-vs-OBB illustration (run on the server; writes to /var/tmp).
Finds polygon-annotated, clearly rotated instances in the ATLI-updated benchmark and renders
the same image twice: axis-aligned label (CV_eduardo_det) and oriented label (CV_eduardo_obb).
"""
import sys
from pathlib import Path
import numpy as np, cv2

ATLI = Path.home() / "atli"; OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["Birdnest", "Broken Insulator", "Defective Damper", "Flashover Insulator", "Normal Damper", "Normal Insulator", "Self-Exploded Insulator"]
cands = []
for sp in ("train", "val", "test"):
    for lp in sorted((ATLI / "CV_eduardo_obb/fold0" / sp / "labels").glob("*.txt")):
        rows = [l.split() for l in lp.read_text().splitlines() if l.strip()]
        score = 0.0; nrot = 0
        for r in rows:
            p = np.array(r[1:9], float).reshape(4, 2)
            e1 = np.linalg.norm(p[1] - p[0]); e2 = np.linalg.norm(p[2] - p[1])
            ang = abs(np.degrees(np.arctan2(*(p[1] - p[0])[::-1]))) % 90
            ang = min(ang, 90 - ang)
            if ang < 12 or min(e1, e2) < 0.02:
                continue
            obb_a = e1 * e2; x0, y0 = p.min(0); x1, y1 = p.max(0); aabb_a = (x1 - x0) * (y1 - y0)
            if aabb_a / max(obb_a, 1e-9) > 1.8 and max(e1, e2) > 0.18:
                score += (aabb_a / obb_a) * max(e1, e2); nrot += 1
        if nrot >= 1:
            cands.append((score, sp, lp.stem, nrot, len(rows)))
cands.sort(reverse=True)
print("candidates:", len(cands))
COL = {4: (160, 0, 128), 5: (180, 132, 0), 2: (34, 139, 34)}
def draw(img, rows, obb):
    H, W = img.shape[:2]; im = img.copy()
    for r in rows:
        c = int(r[0]); col = COL.get(c, (40, 40, 220))
        if obb:
            p = (np.array(r[1:9], float).reshape(4, 2) * [W, H]).astype(np.int32)
            cv2.polylines(im, [p], True, col, 4, cv2.LINE_AA)
        else:
            cx, cy, w, h = (float(x) for x in r[1:5])
            cv2.rectangle(im, (int((cx - w / 2) * W), int((cy - h / 2) * H)), (int((cx + w / 2) * W), int((cy + h / 2) * H)), col, 4, cv2.LINE_AA)
    return im
for i, (score, sp, stem, nrot, n) in enumerate(cands[:10]):
    ip = next((ATLI / "CV_eduardo_obb/fold0" / sp / "images").glob(stem + ".*"))
    img = cv2.imread(str(ip)); img = cv2.resize(img, (960, 960), interpolation=cv2.INTER_CUBIC)
    ro = [l.split() for l in (ATLI / "CV_eduardo_obb/fold0" / sp / "labels" / (stem + ".txt")).read_text().splitlines() if l.strip()]
    rd = [l.split() for l in (ATLI / "CV_eduardo_det/fold0" / sp / "labels" / (stem + ".txt")).read_text().splitlines() if l.strip()]
    a = draw(img, rd, False); b = draw(img, ro, True)
    cv2.imwrite(str(OUT / f"cand{i}_aabb.jpg"), a, [cv2.IMWRITE_JPEG_QUALITY, 92]); cv2.imwrite(str(OUT / f"cand{i}_obb.jpg"), b, [cv2.IMWRITE_JPEG_QUALITY, 92])
    sheet = np.concatenate([cv2.resize(a, (480, 480)), cv2.resize(b, (480, 480))], 1)
    cv2.imwrite(str(OUT / f"sheet{i}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(i, sp, stem[:50], "rotated", nrot, "of", n, "score %.2f" % score)
