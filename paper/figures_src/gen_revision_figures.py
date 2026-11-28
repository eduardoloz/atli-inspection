#!/usr/bin/env python3
"""Figures added in the 2026-11 revision (after_revisions.tex).

  conv  CURVES_JSON   -> fig_convergence.pdf   (validation mAP@0.5 per epoch, 4 models, 5 splits)
  crops               -> fig_qual_aabb.jpg / fig_qual_obb.jpg (rows of the existing prediction
                         mosaic, so each row gets its own sub-caption in a two-column figure)
  boxtype AABB OBB    -> fig_boxtype_aabb.jpg / fig_boxtype_obb.jpg (same image, two label types)

CURVES_JSON comes from extract_convergence.py on the training server.
Style follows gen_paper_figures.py.
"""
import json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "draft_sections_2_3" / "figures"
cmd = sys.argv[1]

if cmd == "conv":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "figure.dpi": 200, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix", "pdf.fonttype": 42})
    d = json.load(open(sys.argv[2]))["curves"]
    panels = [("yolo11n", "YOLO11n", "#1a9850"), ("rtmdet", "RTMDet-Tiny", "#2166ac"),
              ("dino", "DINO-4scale", "#e08214"), ("dynamic_rcnn", "Dynamic R-CNN", "#666666")]
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 2.9), sharey=True)
    for ax, (key, title, col) in zip(axes.ravel(), panels):
        curves = [c for c in d[key] if c]
        ep = sorted(set(e for c in curves for e, _ in c))
        M = np.array([[dict(map(tuple, c)).get(e, np.nan) for e in ep] for c in curves]) * 100
        mean = np.nanmean(M, 0)
        ax.fill_between(ep, np.nanmin(M, 0), np.nanmax(M, 0), color=col, alpha=0.20, linewidth=0)
        ax.plot(ep, mean, color=col, linewidth=1.3)
        if key == "yolo11n":
            ax.axvline(150, color="#999999", linewidth=0.7, linestyle=(0, (3, 2)))
            ax.text(156, 45, "stage two", fontsize=6.5, color="#666666")
        ax.set_title(title, pad=3)
        ax.set_xlim(0, ep[-1]); ax.set_ylim(0, 90); ax.set_yticks([0, 30, 60, 90])
        ax.grid(axis="y", color="#dddddd", linewidth=0.5); ax.set_axisbelow(True)
        k = int(np.nanargmax(mean)); last = mean[-1]
        ax.text(0.97, 0.06, f"best {mean[k]:.1f} (ep. {ep[k]})\nlast {last:.1f} (ep. {ep[-1]})", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6.5, color="#333333")
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    for ax in axes[:, 0]:
        ax.set_ylabel("Val. mAP@0.5 (%)")
    fig.tight_layout(h_pad=0.9, w_pad=0.8)
    fig.savefig(OUT / "fig_convergence.pdf"); print("wrote", OUT / "fig_convergence.pdf")

elif cmd == "crops":
    from PIL import Image
    im = Image.open(OUT / "fig_obb_before_after.jpg"); W, H = im.size
    for name, box in (("fig_qual_aabb.jpg", (0, 0, W, H // 2)), ("fig_qual_obb.jpg", (0, H - H // 2, W, H))):
        r = im.crop(box); r = r.resize((3000, round(3000 * r.size[1] / r.size[0])), Image.LANCZOS)
        r.save(OUT / name, quality=88); print("wrote", name, r.size)

elif cmd == "boxtype":
    from PIL import Image
    for src, name in ((sys.argv[2], "fig_boxtype_aabb.jpg"), (sys.argv[3], "fig_boxtype_obb.jpg")):
        r = Image.open(src).convert("RGB").resize((720, 720), Image.LANCZOS)
        r.save(OUT / name, quality=88); print("wrote", name)
