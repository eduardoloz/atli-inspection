# train/revision — PI-revision sweep (started 2026-11-28)

Runs requested by the 2026-10-23 review of the paper draft, all on the ATLI-updated benchmark
(974 images, five repeated 70/15/15 splits = `~/atli/CV_eduardo_{det,obb}/fold{0..4}`).

The server home quota is full, so everything lives under `/var/tmp/LozanoE_atli_rev/`
(`bin/` scripts, `queue*/` job files, `runs/`, `runs_mmdet/`, `logs/`, `status.txt`).
Stage-1 weights of older runs are read from `~/atli/runs/` (read-only).

| file | purpose |
|---|---|
| `run_yolo.sh` | two-stage runner (150 + 100 ep). `pretrained=` goes to stage 1 only; per-stage wall-clock; test metrics from a fresh process |
| `eval_one.py` | one checkpoint, one split, per-class P/R/AP -> JSON |
| `worker.sh` | one worker per GPU; claims job files atomically; starts a job only when no other user's process is on that GPU |
| `make_jobs.sh` | all job definitions (idempotent) |
| `train_sota_rev.py`, `convert_cv_to_coco_rev.py` | DINO-4scale / RTMDet-Tiny / Dynamic R-CNN on the benchmark splits (MMDetection defaults) |
| `build_ext_rev.py` | external-data datasets; re-runs the leakage gate of the external damper images against all 974 benchmark images (0 rejected) |
| `eval_s1_grafts.sh` | scores the stage-1 checkpoints of the backbone-graft / P2 runs |
| `collect_rev.py` | aggregates everything -> `rev_results.json` + printed summary |
| `latex_cells.py` | turns `rev_results.json` into ready-to-paste rows for the pending tables of `after_revisions.tex` (prints `\pend{}` until a condition has all five splits) |
| `yolov5n-obb.yaml` | YOLOv5nu backbone/neck + Ultralytics OBB head |

## Why the graft runs are being repeated

The old runners passed `EXTRA` to both stages. For graft and P2 runs `EXTRA` contained
`pretrained=yolo11n-obb.pt`, and the CLI reloads that checkpoint over the model whenever the
argument is present — including at stage 2, on top of the stage-1 weights. Stage-2 validation
mAP restarted at 0.000 (Ghost split 0: stage-1 best 0.786, stage-2 best 0.698). All 19
graft/P2 conditions are affected; their stage 2 is re-run from the saved stage-1 weights.

## Queues

`queue_time` (fold 0 of every timed configuration) runs one job at a time on one dedicated
GPU, so training-time records are comparable. `queue` holds everything else in priority order:
640/1280 grid cells, SOTA detectors, graft stage-2 reruns, YOLOv8n final, YOLOv5n OBB
configurations, COCO-initialised OBB controls, AABB + mixup + blur, backbone-initialisation
control, AABB + rotation, external-data experiment.

Monitor: `ssh $ATLI_SERVER 'tail -20 /var/tmp/LozanoE_atli_rev/status.txt'`
Collect: `ssh $ATLI_SERVER 'source /opt/miniconda3/etc/profile.d/conda.sh; conda activate ~/atli/env; python /var/tmp/LozanoE_atli_rev/bin/collect_rev.py'`
Stop cleanly after the running jobs: `touch /var/tmp/LozanoE_atli_rev/STOP`.

## Operating rules learned the hard way

- **Never overwrite a script in `bin/` in place while jobs run.** bash reads a script as it
  executes, so an `scp` over `run_yolo.sh` changed the stage-2 code of two running jobs
  (`DATA2: unbound variable`). Copy to a temporary name and `mv` it over the old file.
- A failed job stays in `queue*/failed/`. Re-queue it with
  `mv queue/failed/<job>.sh queue/pending/`; a completed stage 1 is detected and skipped.

## Server notes (2026-11-28)

- Home moved from `/mnt/sdb/home` to `/home`: console-script shebangs in the conda envs are
  stale. Call `python $ENV/bin/yolo ...` and `python -m pip`.
- `libGL.so.1` is no longer installed: MMDetection needs
  `PYTHONPATH=/var/tmp/LozanoE_atli_rev/pylibs_cv` (headless OpenCV).
- Label caches under `~/atli` cannot be rewritten (quota); Ultralytics rescans and continues.
