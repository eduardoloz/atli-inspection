# Review-to-change map for `after_revisions.tex` (2026-11-28)

Sources: the 34 meeting notes of 2026-10-23 (`NOTES_FROM_MEETING.md`) and the 41 comment
threads on the Overleaf project. `main.tex` on Overleaf is unchanged, so every tracked change
and comment is still there. Status: **done** = in the text now; **run** = text and table are
in place, numbers arrive from the sweep in `train/revision/`; **ask** = needs an author.

## Meeting notes

| # | Note | Status | Where / what |
|---|---|---|---|
| 1 | One name for the 974-image benchmark | done | `\bench` = "ATLI-updated benchmark", used everywhere, defined in III-A5 |
| 3 | Cite pHash | done | III-A4: pHash thesis + ImageHash library |
| 4 | Why the leakage gate is necessary; detail; what others did; diagram | done | III-A3 (problem), III-A4 (definition, objective, four precedents, method, application, limits), Fig. 1 |
| 6 | State the objective of everything explained | done | Solutions 1 and 2 open with their objective; each training technique has an "Objective:" sentence |
| 7, 9 | Number the dataset problems; Problem / Solution / Problem / Solution | done | III-A1 Problem 1, III-A2 Solution 1, III-A3 Problem 2, III-A4 Solution 2 |
| 8 | Separate paragraph after "evaluation split"; summary at the end | done | III-A5 "The ATLI-Updated Benchmark" |
| 10 | Name the external set | done | `\eds` = "External Damper Set (EDS)", introduced in III-A5 |
| 11 | Drop the 10,698-image item | done | In-domain pretraining removed from methods, results, intro and conclusion. The collection is mentioned only as the origin of the 178 added images |
| 12 | Screenshot | ask | The file is gone from the temp folder. Assumed to be the 1,343-image-pool sentence (comment: "Why not testing on the updated ATLI dataset?"), which is handled under 16 |
| 13 | Say where the new images came from, in a table | done / ask | Table I (image sources and use). The original source of the "Transmission (N).jpg" collection is not in the project files: red note in III-A2 |
| 14, 31 | Move the external-data paragraph; negative results as discussion | done | New Section V Discussion: external data, CPLID restoration, limitations |
| 15 | Where CPLID is used in training; same for COCO | done | Table I "Use" column; III-D1 (COCO for AABB, DOTA-v1 for OBB, no COCO/DOTA image in training); III-D3 (CPLID and EDS in two experiments only) |
| 16 | One dataset throughout; justify changes to the dataset | done / run | Problems 1 and 2 justify the changes. SOTA and external-data experiments are re-run on the benchmark (35 runs); earlier-pool numbers are no longer used |
| 17 | OBB citation | done | III-C2: DOTA, RoI Transformer, Oriented R-CNN, two insulator papers; ProbIoU in IV-C |
| 18 | Backbone table like the sample paper | done | Table V (parameters, GFLOPs) |
| 19 | Other YOLO versions; why v5/v8/v11 | done | Table IV and III-C1 |
| 20 | Move the backbone discussion to results | done | IV-F |
| 21 | Check "(detect)" means axis-aligned | done | Checked in the run scripts (`yolo detect`). Renamed AABB throughout |
| 22 | Augmentation and the leakage gate; images added to training | done | III-D3 |
| 23 | Move "For OBB models..." to results | done | IV-C |
| 24 | OBB vs regular comparison figure | done | Fig. 2 (labels on one image), Fig. 3 (predictions) |
| 25 | Standard deviation for recall | done | Tables VIII and IX |
| 26 | Configuration names | done | Table VII: Baseline-AABB, OS-AABB, OS-OBB, OSR-OBB, OSRM-OBB, OSRMB-OBB. Macros `\cBase` ... `\cFin` make a rename a one-line change |
| 27 | Table first, text after; enlarge the image across two columns | done | Table IX precedes its text; Fig. 3 is two columns wide with an AABB row and an OBB row |
| 28 | Fig. 2: all configurations for v5 and v8 | run | 25 runs (YOLOv5n OBB built with the Ultralytics head); Table X holds the cells, the figure is regenerated afterwards |
| 29 | Training-time records from one GPU | run | Timing lane: split 0 of every timed model, one at a time on one GPU. Columns in Tables VIII, X, XI |
| 30 | Show convergence after the SOTA table | done / run | Fig. 5, currently drawn from the earlier logs, regenerated from the new runs |
| 32, 34 | 1280 lowers FPS; standard resolution first; separate configuration for 1280 | done / run | Table VIII has 640 and 1280 column groups; three cells are running |
| 33 | Make the backbone section clear about the part that causes the loss | done / run | IV-F rewritten. The earlier losses were mostly a training error (see `results/revision_2026-11-28.md`); corrected stage-one values are in Table XII |

Notes 2 and 5 were empty.

## Overleaf comment threads

| Comment (on) | Status | Change |
|---|---|---|
| Explain the methods for the two problems in order | done | III-A1 to III-A4 |
| Reference for pHash, purpose of pHash | done | III-A4 |
| Definition of leakage gate, purpose, reference | done | III-A4 first paragraph |
| Solution to problem 1 before solution to problem 2, then summarize the benchmark, add the external damper pool | done | III-A2, III-A4, III-A5 |
| "Remove the two sets" (auxiliary list) | done | The four-item list is gone; Table I replaces it. If this meant removing the two Roboflow citations for EDS, that is a one-line edit in III-A5 |
| What are external-data experiments | done | Defined in V-A |
| What are in-domain pretraining experiments | done | Removed (note 11) |
| Are the earlier-pool comparison results in Section IV | done | The earlier pool is no longer used |
| Cite the reference of OBB | done | III-C2 |
| Table of lightweight backbones with parameters and FLOPs | done | Table V |
| Move the GFLOPs discussion to results | done | IV-F |
| What is online augmentation | done | III-D2 item 1 says it plainly |
| Scale augmentation: for all training images? | done | "Every training image", with the range |
| Figure for OBB vs regular box | done | Fig. 2 |
| What does the mixup ratio mean | done | It is a probability; text corrected |
| List the variants in bullets | done | V-A (three variants after note 11) |
| Scale-matched curation unclear | done | Defined in V-A |
| "native" | done | "benchmark" throughout |
| Move the OBB IoU sentence to results | done | IV-C |
| Describe the power measurement | n/a | Present in the collaborator's Section VI |
| STD for recall | done | Tables VIII, IX |
| "gains land where the inspection task needs them" unclear | done | Reworded in IV-B |
| "What confusion?" | done | "misclassified as their normal counterparts" |
| Italicize class names | done | Class macros, italic and capitalized, whole paper |
| Enlarge Fig. 1 to two columns | done | Fig. 3 |
| Training-time comparison (two places) | run | Tables X and XI |
| "detection mode" / "detection configuration" / "tuned nano recipe": consistent names | done | Configuration names |
| "cannot follow the recipe past OBB": not converging? | done / run | It was a tooling limit, not convergence. YOLOv5n OBB is now built and running |
| Cite MMDetection | done | IV-E |
| Why not the updated dataset | run | IV-E re-run |
| "stock configurations" | done | "default MMDetection configurations" |
| "+2.3 ± 5.0 points ??" | done | Removed |
| Which dataset ("image inspection pool") | done | Sentence removed |
| "harvested real data transfers poorly" | done | Reworded in V-A |
| Reason for the backbone loss at 1280 | done / run | IV-F |
| Two November threads on Related Work | n/a | Already marked done by a collaborator |

## Changes not asked for, made because the text was wrong

See `results/revision_2026-11-28.md` for evidence. In short: graft results withdrawn (training
error); OBB models start from DOTA-v1 checkpoints; the five splits are repeated random splits
with overlapping test sets; up to three test images per split have a training-set
near-duplicate; the qualitative figure compares OS-AABB with OSR-OBB; external-data ratios
were mislabeled; Dynamic R-CNN ran 75 epochs; hard-coded reference numbers in the
Introduction and Related Work converted to `\cite` keys (new references shift the numbering).

## Open questions (red notes in the PDF)

1. ATLI size: 732 (originating paper) or 1,046 (archived split)?
2. Source of the "Transmission (N).jpg" image collection, to cite in III-A2 and Table I.
3. The Introduction quotes TensorRT throughput (34.8 FPS) that Section VI no longer reports.
4. Section VI: the two Ghost rows use checkpoints from the faulty stage two; YOLOv5n is
   listed with 1.773M parameters, while the YOLOv5nu model that scored 73.1% has 2.51M.
5. Newer models (YOLO12n, YOLO26n) are listed in Table IV but not evaluated. Baseline runs
   would take about 6 GPU-hours if wanted.
