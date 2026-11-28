#!/usr/bin/env python3
"""Train one MMDetection baseline on one split of the ATLI-updated benchmark and test it.

Model settings are IDENTICAL to the earlier-pool sweep (train_sota_cv.py for DINO-4scale and
Dynamic R-CNN, train_rtmdet_fix.py for RTMDet-Tiny): default MMDetection configs,
COCO-pretrained checkpoints, DINO 36 ep / batch 4, Dynamic R-CNN 75 ep / batch 8,
RTMDet-Tiny 150 ep / batch 16 with the simplified warm-up + cosine schedule.
Changes: (1) data = CV_eduardo_det (974-image benchmark, AABB labels, base train split);
(2) outputs under /var/tmp (home quota full); (3) RTMDet validates every epoch (was every
10) so a convergence curve can be drawn; (4) training wall-clock -> time.json.

usage: train_sota_rev.py {dino|rtmdet|dynamic_rcnn} FOLD GPU
"""
import copy, json, os, sys, time
from pathlib import Path

MODEL, FOLD, GPU = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
assert MODEL in ("dino", "rtmdet", "dynamic_rcnn") and 0 <= FOLD <= 4
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU)

from mmengine.config import Config
from mmengine.runner import Runner
from mmdet.utils import register_all_modules
register_all_modules()

ATLI = Path.home() / "atli"; REV = Path("/var/tmp/LozanoE_atli_rev")
ANN = REV / "coco_cv_eduardo" / f"fold{FOLD}"; IMGS = ATLI / "CV_eduardo_det" / f"fold{FOLD}"
WORK = REV / "runs_mmdet" / f"REV_SOTA_{MODEL}_f{FOLD}"; WORK.mkdir(parents=True, exist_ok=True)
CFG = ATLI / "env_mmdet/lib/python3.10/site-packages/mmdet/.mim/configs"
DL = "https://download.openmmlab.com/mmdetection/"
SPEC = {
    "rtmdet": ("rtmdet/rtmdet_tiny_8xb32-300e_coco.py", 150, 16,
               DL + "v3.0/rtmdet/rtmdet_tiny_8xb32-300e_coco/rtmdet_tiny_8xb32-300e_coco_20220902_112414-78e30dcc.pth"),
    "dynamic_rcnn": ("dynamic_rcnn/dynamic-rcnn_r50_fpn_1x_coco.py", 75, 8,
                     DL + "v2.0/dynamic_rcnn/dynamic_rcnn_r50_fpn_1x/dynamic_rcnn_r50_fpn_1x-62a3f276.pth"),
    "dino": ("dino/dino-4scale_r50_8xb2-12e_coco.py", 36, 4,
             DL + "v3.0/dino/dino-4scale_r50_8xb2-12e_coco/dino-4scale_r50_8xb2-12e_coco_20221202_182705-55b2bba2.pth"),
}
CLASSES = ("Birdnest", "Broken_Insulator", "Defective_Damper", "Flashover_Insulator",
           "Normal_Damper", "Normal_Insulators", "Self-Exploded_Insulator")
cfg_file, EPOCHS, BATCH, CKPT = SPEC[MODEL]
SMOKE = os.environ.get("SMOKE_EPOCHS")  # smoke tests only
if SMOKE:
    EPOCHS = int(SMOKE); WORK = REV / "smoke" / WORK.name; WORK.mkdir(parents=True, exist_ok=True)
cfg = Config.fromfile(str(CFG / cfg_file))
cfg.load_from = CKPT; cfg.work_dir = str(WORK); cfg.launcher = "none"
ev = lambda s: dict(type="CocoMetric", ann_file=str(ANN / f"{s}.json"), metric="bbox", classwise=True, format_only=False)
cfg.val_evaluator = ev("val"); cfg.test_evaluator = ev("test")

if MODEL == "rtmdet":  # mirrors train_rtmdet_fix.py
    for dl, split in (("train_dataloader", "train"), ("val_dataloader", "val"), ("test_dataloader", "test")):
        d = getattr(cfg, dl).dataset
        d.update(dict(type="CocoDataset", metainfo=dict(classes=CLASSES)))
        d.data_root = str(IMGS) + "/"; d.ann_file = str(ANN / f"{split}.json"); d.data_prefix = dict(img=f"{split}/images/")
    cfg.model.bbox_head.num_classes = 7
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=EPOCHS, val_interval=1)
    cfg.train_dataloader.batch_size = BATCH; cfg.train_dataloader.num_workers = 4
    cfg.val_dataloader.batch_size = 1; cfg.val_dataloader.num_workers = 2
    cfg.param_scheduler = [
        dict(type="LinearLR", start_factor=1e-5, by_epoch=False, begin=0, end=500),
        dict(type="CosineAnnealingLR", eta_min=2e-4, begin=10, end=150, T_max=140, by_epoch=True),
    ]
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=10, max_keep_ckpts=1, save_best="coco/bbox_mAP_50")
else:                  # mirrors train_sota_cv.py
    if MODEL == "dino":
        cfg.model.bbox_head.num_classes = 7
        if hasattr(cfg.model, "dn_label_vocab_size"):
            cfg.model.dn_label_vocab_size = 7
    else:
        cfg.model.roi_head.bbox_head.num_classes = 7
    cfg.train_cfg.max_epochs = EPOCHS
    sched = cfg.param_scheduler if isinstance(cfg.param_scheduler, list) else [cfg.param_scheduler]
    for s in sched:
        if hasattr(s, "end"):
            s.end = min(getattr(s, "end", EPOCHS), EPOCHS)
        if hasattr(s, "milestones"):
            s.milestones = [m for m in s.milestones if m < EPOCHS]
    for dl in ("train_dataloader", "val_dataloader", "test_dataloader"):
        getattr(cfg, dl).batch_size = BATCH; getattr(cfg, dl).num_workers = 4
    cfg.env_cfg = dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
                       dist_cfg=dict(backend="nccl"))
    cfg.default_hooks["checkpoint"] = dict(type="CheckpointHook", interval=max(1, EPOCHS // 10),
                                           save_best="coco/bbox_mAP_50", rule="greater", max_keep_ckpts=1)
    cfg.default_hooks["logger"] = dict(type="LoggerHook", interval=50)
    meta = dict(classes=CLASSES)
    trp = copy.deepcopy(cfg.train_dataloader.dataset.pipeline); tep = copy.deepcopy(cfg.test_dataloader.dataset.pipeline)
    cfg.train_dataloader.dataset = dict(type="CocoDataset", data_root=str(IMGS), ann_file=str(ANN / "train.json"),
        data_prefix=dict(img="train/images/"), filter_cfg=dict(filter_empty_gt=True, min_size=32), metainfo=meta, pipeline=trp)
    cfg.val_dataloader.dataset = dict(type="CocoDataset", data_root=str(IMGS), ann_file=str(ANN / "val.json"),
        data_prefix=dict(img="val/images/"), test_mode=True, metainfo=meta, pipeline=tep)
    cfg.test_dataloader.dataset = dict(type="CocoDataset", data_root=str(IMGS), ann_file=str(ANN / "test.json"),
        data_prefix=dict(img="test/images/"), test_mode=True, metainfo=meta, pipeline=tep)
    cfg.auto_scale_lr = dict(enable=False, base_batch_size=BATCH)

print(f"[sota_rev] model={MODEL} fold={FOLD} gpu={GPU} epochs={EPOCHS} batch={BATCH} work={WORK}", flush=True)
t0 = time.time()
Runner.from_cfg(cfg).train()
train_sec = time.time() - t0
json.dump({"name": WORK.name, "gpu": GPU, "epochs": EPOCHS, "batch": BATCH, "train_sec": round(train_sec, 1),
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(WORK / "time.json", "w"))

best = sorted(WORK.glob("best_coco_bbox_mAP_50_epoch_*.pth"), key=lambda p: p.stat().st_mtime)
assert best, "no best checkpoint written"
print(f"[sota_rev] TEST with {best[-1].name}", flush=True)
c2 = copy.deepcopy(cfg); c2.load_from = str(best[-1]); c2.work_dir = str(WORK / "test_eval_run")
metrics = Runner.from_cfg(c2).test()
json.dump({"best_ckpt": best[-1].name, **{k: v for k, v in metrics.items()}}, open(WORK / "test_eval.json", "w"), indent=1, default=str)
print(f"[sota_rev] DONE model={MODEL} fold={FOLD} train_sec={train_sec:.0f} mAP50={metrics.get('coco/bbox_mAP_50')}", flush=True)
