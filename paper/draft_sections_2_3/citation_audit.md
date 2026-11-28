# Citation audit — Sections 2–3 draft (`main.tex`)

**Audited:** 2026-09-10 · all 47 cite keys used in `paper/draft_sections_2_3/main.tex`
**Draft under audit:** [local PDF](main.pdf) · [Overleaf project](https://www.overleaf.com/project/6aa0740339f566201feeae3e)
**Method:** every DOI resolved against Crossref (publisher-deposited metadata); arXiv entries against the arXiv API; abstracts via Crossref/OpenAlex/arXiv/PMC; full-text quotes extracted from the 13 papers held locally in `local/ATLI/` and `local/refs/` and from open-access copies (PMC, Frontiers). Each entry below gives the claim our draft makes, a link to a PDF of the cited paper, and a verbatim quote from that paper supporting the claim.

Status legend: ✅ verified · ⚠️ verified with a caveat worth reading · ❌ needs a fix before submission.

---

## Issues found (ranked)

1. ❌ **`vazquez2026wildfire` — the Ghost-backbone claim is not in the cited paper.** The draft says *"a Ghost-modified backbone traded ∼8 mAP points for a 4× CPU speedup [vazquez2026wildfire]"* and grafts are *"mirroring the optimization methodology of [vazquez2026wildfire]"*. The published Sensors 26(10):3197 paper (checked in full text via [PMC13210558](https://pmc.ncbi.nlm.nih.gov/articles/PMC13210558/)) contains **no GhostNet/Ghost-backbone content**. The numbers live in the Vazquez **thesis**, Tables 5.8–5.9 (marked "© 2025 IEEE", i.e. a separate IEEE publication): base YOLOv5n test mAP 79.2 → Ghost-BN OpenVINO 71.3 / MG3x3-Half 71.2 (≈ −8 mAP) at 6.1 → 20.9 / 31.9 FPS on CPU (≈3.4–5.2×). **Fix:** cite the thesis or locate the 2025 IEEE optimization paper the thesis figures credit; a quick search did not surface it as published — confirm with Giovanny/the PI.
2. ❌ **`liu2020review` — wrong title in `refs.bib`.** The bib carries the arXiv-preprint title ("Review of data analysis in vision inspection of power lines…"). The published title (Crossref, Annual Reviews in Control 50:253–277) is **"Data analysis in visual power line inspection: An in-depth review of deep learning for component detection and fault diagnosis."** Volume/pages/DOI are correct; replace the title.
3. ⚠️ **`faisal2025powerline`/`fan2026survey` — "both are named core open challenges" is half-supported.** The Faisal review names class imbalance, data scarcity/quality, small-object detection, and "robust evaluation baselines" as open problems, but **never mentions cross-dataset duplication/overlap** (0 hits for "duplicat*" in the full text). If "both properties" means (imbalance, eval-set duplication), the second is our finding, not the surveys'. Suggest softening to "…data scarcity, imbalance, and evaluation quality are named core open challenges" or scoping the sentence to imbalance only.
4. ⚠️ **`oliveira2022furnas` — missing DOI.** Verified via OpenAlex/IEEE: **10.1109/SIBGRAPI55357.2022.9991806**. Add to the bib (the entry's page range 7–12 I could not confirm; the DOI is the safer anchor).
5. ⚠️ **`do2023outages` — missing DOI.** Crossref-verified: **10.1038/s41467-023-38084-6** (Nat. Commun. 14, 2470). Add to the bib.
6. ⚠️ **`farooq2026teyolov8` — example slightly over-claimed on both uses.** (a) Their augmentation stack includes **mixup but not blur** — the draft's "applies mixup and blur only inside undifferentiated augmentation stacks (e.g., [farooq…])" needs the example scoped to mixup, or a second example for blur. (b) On INT8: they report QAT 93.8 vs PTQ 93.3 mAP — supports "QAT preserves accuracy better than PTQ," but their gap is 0.5 pt; the draft's "has been reported to require quantization-aware training" is a fair but strong reading.
7. ⚠️ **`tsai2025atli` — "that study's best configuration (all layers unfrozen)" has a v11n exception.** The APET paper states "In general, unfreezing all layers in the Feature Extraction step obtains the best mAP@0.5 result in each version group," and that holds for v5n (78.9) and v8n (77.5) — but for **v11n the frozen-10 TL (76.8) beat unfrozen (76.1)**, and 76.8 is exactly the number our draft compares against. The draft's sentence is defensible (it describes the fine-tuning stage, which is always unfrozen) but a reviewer holding Table V may push; consider "matching that study's overall best configuration".
8. ⚠️ **`bao2022bcyolo` — "a 300-image DVDI sample":** the 300 is the size of the public Roboflow sample *we* audited, not DVDI's size (DVDI is a larger dataset). The sentence is accurate but easy to misread as DVDI ≈ 300 images; consider "a 300-image public sample of DVDI".
9. ✅ (note only) **Year conventions:** `abdelfattah2020ttpla` — Crossref says 2021 (Springer LNCS proceedings volume); bib's 2020 (ACCV 2020) is the standard citation, fine. `su2024cessd` — Crossref says 2023 (online-first); bib's 2024 (print issue, vol 83) is fine.

---

## Per-citation audit

### Core project citations

**`tsai2025atli`** — Tsai, Yang, Zhai, "Autonomous Transmission Line Inspection using Transfer Learning Enhanced Deep Learning Models," APET 2025, T0388. ⚠️ (see issue 7)
*Cited for:* the originating ATLI dataset; the 2-stage TL recipe (150+100 ep, lr 0.01→0.00334); the 76.8% v11n TL comparison; unfreeze-all confirmation.
*PDF:* no public copy found (APET proceedings); local: `local/refs/APET2025_T0388.pdf` (gitignored).
*Quotes:* "Containing a total of 732 images with no augmentations, ATLI has a combination of images with defective components and images with all normal components. About 200 images are taken from the CPLID dataset and other datasets while the remaining images are taken from the Internet." · "The general process of transfer learning includes three stages: 1) training a deep learning model from scratch on the source dataset; 2) training the DL model with the target data starting with the best weights obtained… referred to as Feature Extraction; and 3) unfreezing all layers and continuing training on the target dataset at a much lower learning rate, a stage called Fine-Tuning." · "In general, unfreezing all layers in the Feature Extraction step obtains the best mAP@0.5 result in each version group." · Table V: v11n (TL) 10-layer fz = **76.8** mAP@0.5; Unfrozen = 76.1; v5n unfrozen = 78.9; v8n unfrozen = 77.5. Hyperparameters table: lr0 fine-tuning 0.00334, lrf 0.1535, split 70/15/15 — all match our Table III.

**`vazquez2024wildfire`** — SmartNets 2024, DOI [10.1109/SmartNets61466.2024.10577715](https://doi.org/10.1109/SmartNets61466.2024.10577715). ✅
*Cited for:* companion wildfire TL work; (with 2026) the curated-source-beats-COCO result; tabulated validation accuracies (methodological contrast).
*Quote (abstract):* "This study highlights the importance of Transfer Learning (TL) to enhance the YOLOv5 convolutional neural network model's performance for detecting wildfire smoke and flames… We introduce the Aerial Fire and Smoke Essential (AFSE) dataset as the target dataset…"

**`vazquez2026wildfire`** — Sensors 26(10):3197, DOI [10.3390/s26103197](https://doi.org/10.3390/s26103197). ❌ for the Ghost claim (issue 1); ✅ for the other four uses.
*PDF:* [PMC13210558 (free full text)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13210558/) · [MDPI](https://www.mdpi.com/1424-8220/26/10/3197).
*Cited for and quotes:*
- 25–30 FPS real-time standard — confirmed in the paper's discussion ("often ~25–30 FPS"); thesis phrasing: "Given that drone footage involves fast motion events that can induce motion blur, 25-30 FPS provides an optimal standard for real-time object detection." ✅
- 14.4-mAP curated-source-beats-COCO — verbatim: "fine-tuning from FASDD with zero frozen layers reaches **79.2%** test mAP@0.5 after 150 epochs. Heterogeneous TL from COCO also improves performance but is less pronounced: fine-tuning with zero frozen layers reaches **64.8%** test mAP@0.5" (79.2 − 64.8 = 14.4). ✅
- power draw / energy-delay product instrumented — verbatim: "Average power P̄ is computed as the mean of P(t) over the interval. Energy consumption is computed as in (6)…"; EDP in their Tables 10/Figs 7–8. ✅
- Ghost-modified backbone ~8 mAP / 4× CPU — **not in this paper**; see issue 1. ❌

### Datasets

**`tao2020insulator`** (CPLID) — IEEE TSMC-S 50(4):1486–1498, DOI [10.1109/TSMC.2018.2871750](https://doi.org/10.1109/TSMC.2018.2871750). ✅
*Cited for:* CPLID as duplicate source (Sec. II); CPLID's defective images being synthetically composited (train-only restoration rationale).
*PDF:* local `local/ATLI/Detection_of_Power_Line_Insulator_Defects_Using_Aerial_Images_Analyzed_With_Convolutional_Neural_Networks.pdf`; paywalled at IEEE; dataset repo: [github.com/InsulatorData/InsulatorDataSet](https://github.com/InsulatorData/InsulatorDataSet).
*Quote:* "To address the scarcity of defect images in a real inspection environment, a data augmentation method is also proposed that includes four operations: 1) affine transformation; 2) insulator segmentation and background fusion; 3) Gaussian blur; and 4) brightness transformation." — directly supports "CPLID's defective-insulator images are synthetically composited." (The APET paper corroborates the size: "The Chinese Power Line Insulator Dataset (CPLID) contains 848 labeled insulator images.")

**`bao2022bcyolo`** (DVDI) — Remote Sensing 14(20):5176, DOI [10.3390/rs14205176](https://doi.org/10.3390/rs14205176). ⚠️ (issue 8)
*Cited for:* DVDI as duplicate source into ATLI.
*PDF:* [MDPI open access](https://www.mdpi.com/2072-4292/14/20/5176/pdf); local copy in `local/ATLI/`.
*Quote:* "We constructed a dataset of vibration dampers and insulators (DVDI) on transmission lines in images obtained by the UAV." · "The DVDI dataset includes normal and defective vibration dampers as well as normal and defective insulators."

**`oliveira2022furnas`** (PTL-AI Furnas) — SIBGRAPI 2022, DOI **10.1109/SIBGRAPI55357.2022.9991806** (add to bib). ⚠️ (issue 4)
*Cited for:* Furnas as duplicate source (32 eval images inside ATLI).
*PDF:* [IEEE Xplore](https://doi.org/10.1109/SIBGRAPI55357.2022.9991806) (paywalled; no OA copy found).
*Quote (abstract):* "We present a new images dataset called PTL-AI Furnas Dataset as a new benchmark for fault detection in power transmission lines. This dataset has 6,295 images, with resolution 1280×720… It contains annotations of 17,808 components classified as baliser, bird nest, insulator, spacer and stockbridge."

**`shuang2023rsin`** (RSIn-Dataset) — Drones 7(2):125, DOI [10.3390/drones7020125](https://doi.org/10.3390/drones7020125). ✅
*Cited for:* dataset lit-review anchor. *PDF:* [MDPI open access](https://www.mdpi.com/2504-446X/7/2/125/pdf); local `local/ATLI/drones-07-00125.pdf`.
*Quote:* "RSIn-Dataset: An UAV-Based Insulator Detection Aerial Images Dataset and Benchmark… datasets have a significant impact on deep learning [in] power line inspection based on computer vision."

**`abdelfattah2020ttpla`** (TTPLA) — ACCV 2020 / Springer LNCS 12627, DOI [10.1007/978-3-030-69544-6_36](https://doi.org/10.1007/978-3-030-69544-6_36). ✅ (year note, issue 9)
*Cited for:* dataset lit-review anchor. *PDF:* [arXiv:2010.10032](https://arxiv.org/pdf/2010.10032).
*Quote:* "Accurate detection and segmentation of transmission towers (TTs) and power lines (PLs) from aerial images plays a key role in protecting power-grid security and low-altitude UAV safety…"

**`vieiraesilva2021stnplad`** (STN PLAD) — SIBGRAPI 2021, DOI [10.1109/SIBGRAPI54419.2021.00037](https://doi.org/10.1109/SIBGRAPI54419.2021.00037). ✅
*Cited for:* dataset lit-review anchor. *PDF:* local `local/ATLI/STN_PLAD_...pdf`; paywalled at IEEE.
*Quote:* "It has 2,409 annotated objects divided into five classes: transmission tower, insulator, spacer, tower plate, and Stockbridge damper, which vary in size (resolution), orientation, illumination, angulation, and background."

**`lin2014coco`** (COCO) — ECCV 2014, DOI [10.1007/978-3-319-10602-1_48](https://doi.org/10.1007/978-3-319-10602-1_48). ✅
*Cited for:* TL source dataset. *PDF:* [arXiv:1405.0312](https://arxiv.org/pdf/1405.0312) · [Springer](https://link.springer.com/content/pdf/10.1007%2F978-3-319-10602-1_48.pdf).

### Damper-specific detectors

**`zhang2024dsanet`** (DSA-Net) — IEEE TIM 73, art. 3501022, DOI [10.1109/TIM.2023.3331418](https://doi.org/10.1109/TIM.2023.3331418). ✅
*Cited for:* damper lit anchor; **"63.6% AP"** as worst-class evidence.
*PDF:* local `local/ATLI/DSA-Net_...pdf`; paywalled at IEEE.
*Quote:* "…resulting in DSA-Net achieving the highest AP of **63.6% for the 'Damage' class**. However, further improvements are still required to elevate the detection of damage to a similarly high level." — their best model's damage class is the one they single out as still lagging; supports "worst or near-worst class."

**`su2024cessd`** (CE-SSD) — Multimed. Tools Appl. 83:36419–36431, DOI [10.1007/s11042-023-15063-z](https://doi.org/10.1007/s11042-023-15063-z). ✅ (year note, issue 9)
*Cited for:* **"40.0%"** damper AP as worst-class evidence.
*PDF:* local `local/ATLI/Transmission_line_defect_detection_based_on_featur.pdf`; paywalled at Springer.
*Quote (Table 5, TLDD dataset):* "CE-SSD (ours) 66.65 [mAP] … damper **39.95**" — damper (defined as "broken or missing dampers") is the second-lowest class for every method in the table (32.68–39.95 across models, above only broken strands). 39.95 rounds to the draft's 40.0%.

**`bao2021pmayolo`** (PMA-YOLO) — Remote Sensing 13(20):4134, DOI [10.3390/rs13204134](https://doi.org/10.3390/rs13204134). ✅
*Cited for:* damper lit anchor. *PDF:* [MDPI open access](https://www.mdpi.com/2072-4292/13/20/4134/pdf).
*Quote:* "The accurate detection and timely replacement of abnormal vibration dampers on transmission lines are critical for the safe and stable operation of power systems… we constructed a data set of abnormal vibration dampers (DAVDs)…"

**`huang2023damper`** — IEEE TIM 72, art. 5008114, DOI [10.1109/TIM.2022.3228008](https://doi.org/10.1109/TIM.2022.3228008). ✅
*Cited for:* damper lit anchor. *PDF:* paywalled at IEEE (no OA copy found).
*Quote (abstract):* "Metal dampers, a crucial protective fitting in the line, can effectively suppress the conductor's vibration energy… we are proposing a detection method for structural defect damper based on spatial relationship."

**`liu2021slippage`** — Electr. Power Syst. Res. 199:107449, DOI [10.1016/j.epsr.2021.107449](https://doi.org/10.1016/j.epsr.2021.107449). ✅
*Cited for:* damper lit anchor. *PDF:* paywalled at Elsevier. Title self-supporting: "Slippage fault diagnosis of dampers for transmission lines based on faster R-CNN and distance constraint" (Crossref-verified).

**`zhou2026carenet`** (CARE-Net) — Sensors 26(17):5648, DOI [10.3390/s26175648](https://doi.org/10.3390/s26175648). ✅
*Cited for:* "recent damper-condition detectors report only on custom single-purpose datasets."
*PDF:* [MDPI open access](https://www.mdpi.com/1424-8220/26/17/5648/pdf).
*Quote (abstract):* "Vibration damper detection in unmanned aerial vehicle (UAV)-based transmission line inspection presents distinctive task-specific challenges: the targets are not only small and weakly textured, but also characterized by slender structures." (Their evaluation is on a self-built damper dataset — consistent with "custom single-purpose.")

**`yang2025oneforall`** — Eng. Appl. Artif. Intell. 156:111129, DOI [10.1016/j.engappai.2025.111129](https://doi.org/10.1016/j.engappai.2025.111129). ✅
*Cited for:* "a recent domain-generalization study reports the same cross-domain loss for damper-defect detectors."
*PDF:* paywalled at [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0952197625011303).
*Support (abstract, paraphrase — full text paywalled):* proposes single-domain generalization for vibration-damper defect detection because detector performance degrades across domains; uses geometric-structural domain knowledge with MCL/MSM losses. The premise (cross-domain degradation motivates SDG) supports our sentence; quote the exact abstract sentence at submission time if a full-text copy is obtained.

### Detect-then-classify / transformer detectors

**`zhang2023padetr`** (PA-DETR) — IEEE TIM 72, art. 5016914, DOI [10.1109/TIM.2023.3282302](https://doi.org/10.1109/TIM.2023.3282302). ✅
*Cited for:* detect-then-classify proposed for visually similar defect pairs.
*PDF:* local `local/ATLI/PA-DETR_...pdf`; paywalled at IEEE.
*Quote (title):* "PA-DETR: End-to-End **Visually Indistinguishable Bolt Defects** Detection Method Based on Transmission Line Knowledge Reasoning."

**`souza2023hybridyolo`** (Hybrid-YOLO) — Int. J. Electr. Power Energy Syst. 148:108982, DOI [10.1016/j.ijepes.2023.108982](https://doi.org/10.1016/j.ijepes.2023.108982). ✅
*Cited for:* detect-then-classify for insulator defects. *PDF:* paywalled at Elsevier.
*Support:* Crossref-verified title "Hybrid-YOLO for classification of insulators defects in transmission lines based on UAV" — the hybrid = YOLO detection followed by a classification stage, matching "detect-then-classify."

**`zhang2024hcvit`** (HC-ViT) — IEEE TSMC-S 54(11):6510–6521, DOI [10.1109/TSMC.2024.3386873](https://doi.org/10.1109/TSMC.2024.3386873). ✅
*Cited for:* transformer-detector lit anchor. *PDF:* local `local/ATLI/Transmission Line Component Defect Detection Based on Patrol Images.pdf` (title page confirms it is the HC-ViT paper); paywalled at IEEE.

**`carion2020detr`** (DETR) — ECCV 2020. ✅ *PDF:* [arXiv:2005.12872](https://arxiv.org/pdf/2005.12872). *Quote:* "We present a new method that views object detection as a direct set prediction problem."

### Transfer learning in inspection

**`shakiba2022insulator`** — IEEE SMC Magazine 8(4):15–25, DOI [10.1109/MSMC.2022.3198027](https://doi.org/10.1109/MSMC.2022.3198027). ✅
*Cited for:* freezing-based feature extraction being standard classification-side practice (contrast to our unfreeze-all finding).
*PDF:* local `local/ATLI/A_Transfer_Learning-Based_Method_...pdf`; paywalled at IEEE.
*Quote:* "…a pretrained neural network with its fully connected layers removed is used, and its **convolutional and pooling layers become frozen** to carry out the feature extraction. For adaptation of the given pretrained neural network to the target dataset, the fully connected layers (classifier layers) need to update…"

**`pradeep2025insulator`** — Neural Comput. Appl. 37:6951–6976, DOI [10.1007/s00521-025-11011-0](https://doi.org/10.1007/s00521-025-11011-0). ✅
*Cited for:* TL-in-inspection lit anchor. *PDF:* paywalled at Springer; local `local/ATLI/An improved transfer learning model for detection of insulator defects.pdf`.

### Surveys & motivation

**`do2023outages`** — Nat. Commun. 14:2470 (2023), DOI **10.1038/s41467-023-38084-6** (add to bib). ⚠️ (issue 5)
*Cited for:* U.S. outage statistics anchor (intro placeholder).
*PDF:* [Nature open access](https://www.nature.com/articles/s41467-023-38084-6.pdf).
*Quote (abstract):* "Here, we characterize 2018–2020 outages, finding an average of 520 million customer-hours total without power annually across 2447 US counties (73.7% of the US population)."

**`nguyen2018autonomous`** — Int. J. Electr. Power Energy Syst. 99:107–120, DOI [10.1016/j.ijepes.2017.12.016](https://doi.org/10.1016/j.ijepes.2017.12.016). ✅ Review anchor; Crossref-verified; paywalled at Elsevier.

**`liu2020review`** — Annu. Rev. Control 50:253–277, DOI [10.1016/j.arcontrol.2020.09.002](https://doi.org/10.1016/j.arcontrol.2020.09.002). ❌ **title wrong in bib** (issue 2). Published title: "Data analysis in visual power line inspection: An in-depth review of deep learning for component detection and fault diagnosis." *PDF:* preprint [arXiv:2003.09802](https://arxiv.org/abs/2003.09802) (carries the bib's old title).

**`yang2020powerline`** — IEEE TIM 69(12):9350–9365, DOI [10.1109/TIM.2020.3031194](https://doi.org/10.1109/TIM.2020.3031194). ✅ Review anchor; paywalled.
*Quote (abstract):* "With the fast development of smart grid, the power line mileage and power equipments get rapid growth… the traditional maintenance mode has the disadvantages of over or under maintenance…"

**`faisal2025powerline`** — Applied Energy 385:125507, DOI [10.1016/j.apenergy.2025.125507](https://doi.org/10.1016/j.apenergy.2025.125507). ⚠️ (issue 3)
*Cited for:* review anchor; "imbalance and [duplication] named core open challenges."
*PDF:* open access (CC-BY) at [ScienceDirect](https://doi.org/10.1016/j.apenergy.2025.125507); local `local/ATLI/Deep learning in automated power line inspection A Review.pdf`.
*Quotes:* "The scarcity of large-scale, publicly available datasets remains a significant bottleneck, with most studies limited to sm[all]…" · "These questions encompass challenges related to data quality, the intricacies of small object detection, the application of deep learning in embedded systems, and the definition of robust evaluation baselines." · Class imbalance is named ("Power lines are often a small portion of the image, leading to class imbalance issues"). **No mention of cross-dataset duplication/leakage anywhere in the text.**

**`fan2026survey`** — Drones 10(1):55, DOI [10.3390/drones10010055](https://doi.org/10.3390/drones10010055). ⚠️ (same sentence as issue 3 — verify its full text names imbalance/eval-quality before submission)
*PDF:* [MDPI open access](https://www.mdpi.com/2504-446X/10/1/55/pdf).
*Quote (abstract):* "With the rapid development of the power Internet of Things (IoT), the traditional manual inspection mode can no longer meet the growing demand for power equipment inspection."

### Tools, methods & SOTA baselines

**`jocher2023ultralytics`** — [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics). ✅
*Cited for:* framework + nano-variant params/GFLOPs. Note: the draft's numbers (v5n 2.51M/7.2, v8n 3.08M/8.5, v11n 2.66M/6.7 with OBB heads, from our `results/model_flops.json` collector) correspond to the current Ultralytics checkpoints ("v5nu"-style heads) — intentionally different from the original-v5n 1.8–1.9M figure in the APET paper's Table II. No action needed; be ready for the question.

**`chen2019mmdetection`** — [arXiv:1906.07155](https://arxiv.org/pdf/1906.07155). ✅ "We present MMDetection, an object detection toolbox that contains a rich set of object detection and instance segmentation methods…"

**`zhang2023dino`** (DINO) — ICLR 2023, [arXiv:2203.03605](https://arxiv.org/pdf/2203.03605). ✅ "We present DINO (DETR with Improved deNoising anchOr boxes), a state-of-the-art end-to-end object detector."

**`lyu2022rtmdet`** — [arXiv:2212.07784](https://arxiv.org/pdf/2212.07784). ✅ "we aim to design an efficient real-time object detector that exceeds the YOLO series…"

**`zhang2020dynamicrcnn`** — ECCV 2020, [arXiv:2004.06002](https://arxiv.org/pdf/2004.06002). ✅ "we first point out the inconsistency problem between the fixed network settings and the dynamic training procedure…"

**`han2020ghostnet`** — CVPR 2020, [arXiv:1911.11907](https://arxiv.org/pdf/1911.11907). ✅ "Deploying convolutional neural networks (CNNs) on embedded devices is difficult due to the limited memory and computation resources. The redundancy in feature maps…"

**`howard2017mobilenets`** — [arXiv:1704.04861](https://arxiv.org/pdf/1704.04861). ✅ "MobileNets are based on a streamlined architecture that uses depth-wise separable convolutions to build light weight deep neural networks."

**`chen2023fasternet`** (FasterNet/PConv) — CVPR 2023, [arXiv:2303.03667](https://arxiv.org/pdf/2303.03667). ✅ "We observe that such reduction in FLOPs, however, does not necessarily lead to a similar level of reduction in latency." (Also independently supports the draft's GFLOPs-are-a-poor-proxy discussion.)

**`xia2018dota`** (DOTA) — CVPR 2018, [arXiv:1711.10398](https://arxiv.org/pdf/1711.10398). ✅
*Cited for:* the DOTA Task-1 rotated-box evaluation protocol used to score the YOLOv5-OBB fork. The dataset/benchmark paper defines the rotated-box detection task; the devkit implements the protocol.

**`zhang2018mixup`** — ICLR 2018, [arXiv:1710.09412](https://arxiv.org/pdf/1710.09412). ✅
*Cited for:* mixup as label-noise-tolerant regularizer. *Quote:* "mixup trains a neural network on convex combinations of pairs of examples and their labels… mixup regularizes the neural network to favor simple linear behavior in-between training examples… reduces the memorization of corrupt labels."

**`buslaev2020albumentations`** — Information 11(2):125, DOI [10.3390/info11020125](https://doi.org/10.3390/info11020125). ✅
*Cited for:* the blur-augmentation pipeline. *PDF:* [MDPI open access](https://www.mdpi.com/2078-2489/11/2/125/pdf).
*Quote (abstract):* "Data augmentation is a commonly used technique for increasing both the size and the diversity of labeled training sets… we present Albumentations, a fast and flexible open source library for image augmentation…"

**`akyon2022sahi`** (SAHI) — ICIP 2022, pp. 966–970, DOI [10.1109/ICIP46576.2022.9897990](https://doi.org/10.1109/ICIP46576.2022.9897990). ✅
*Cited for:* slicing-aided inference as the standard small-object technique (inapplicable at our native 640²/512²).
*PDF:* [arXiv:2202.06934](https://arxiv.org/pdf/2202.06934).
*Quote:* "Detection of small objects and objects far away in the scene is a major challenge in surveillance applications. Such objects are represented by small number of pixels in the image and lack sufficient details…"

**`laf2026yolo`** — [arXiv:2602.13378](https://arxiv.org/pdf/2602.13378). ✅
*Cited for:* P2 heads as a standard small-object technique in aerial detection. arXiv API confirms title ("LAF-YOLOv10 with Partial Convolution Backbone, Attention-Guided Feature Pyramid, Auxiliary P2 Head, and Wise-IoU Loss for Small Object Detection in Drone Aerial Imagery") and the auxiliary-P2-head component.

### 2025–2026 SOTA (refs_sota.bib)

**`hu2026poldyolo`** (POLD-YOLO) — Sensors 26(5):1733, DOI [10.3390/s26051733](https://doi.org/10.3390/s26051733). ✅ *PDF:* [MDPI](https://www.mdpi.com/1424-8220/26/5/1733/pdf). *Quote:* "This study aims to develop a highly efficient and accurate model for real-time insulator defect inspection on resource-constrained UAV platforms."

**`chen2025plddetr`** (PLD-DETR) — Electronics 14(20):4107, DOI [10.3390/electronics14204107](https://doi.org/10.3390/electronics14204107). ✅ *PDF:* [MDPI](https://www.mdpi.com/2079-9292/14/20/4107/pdf). *Quote:* "This paper proposes a Transformer-based framework… for transmission line defect detection."

**`wang2026mleyolo`** (MLE-YOLOv11n) — PLOS One 21(8):e0354898, DOI [10.1371/journal.pone.0354898](https://doi.org/10.1371/journal.pone.0354898). ✅ *PDF:* [PLOS open access](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0354898&type=printable). *Quote:* "Unmanned aerial vehicle (UAV)-based defect detection faces persistent challenges from small object scales, complex background clutter, and multi-scale feature misalignment in lightweig[ht detectors]…"

**`stefenon2026diffusion`** — Auton. Intell. Syst. 6(1):13, DOI [10.1007/s43684-026-00135-2](https://doi.org/10.1007/s43684-026-00135-2). ✅
*Cited for:* "synthetic-defect generation is emerging precisely because harvested real data transfers poorly."
*PDF:* [SpringerOpen](https://link.springer.com/content/pdf/10.1007/s43684-026-00135-2.pdf).
*Quote (abstract):* "Deep learning-based autonomous inspection of power grid insulators is challenged by data imbalance and model opacity… a conditional diffusion model generates realistic synthetic fault images to balance the dataset." (Supports the emergence of synthetic generation for data-scarce defects; their stated driver is imbalance/scarcity — poor transfer of harvested data is our framing, compatible but not verbatim theirs.)

**`farooq2026teyolov8`** — Front. Artif. Intell. 8:1732616, DOI [10.3389/frai.2025.1732616](https://doi.org/10.3389/frai.2025.1732616). ⚠️ (issue 6)
*PDF:* [Frontiers open access](https://www.frontiersin.org/articles/10.3389/frai.2025.1732616/pdf).
*Quotes:* "Data augmentation techniques, including random scaling (0.5–1.5), translation (±10%), rotation (±10°), color jittering, mosaic augmentation, and mixup, are applied to enhance model robustness…" (mixup inside an undifferentiated stack — **no blur** in their stack). · Table 5: INT8 (PTQ) 93.3% mAP vs INT8 (QAT) 93.8% — QAT preserves accuracy better than post-training quantization.

---

*Generated by the citation-audit pass, 2026-09-10. Local PDFs referenced above live under the gitignored `local/` tree; links marked "paywalled" verified via Crossref metadata rather than full text (quotes there come from local copies or publisher abstracts as noted).*

---

# Revision 2026-11-28: references added in `refs_rev.bib`

Used by `after_revisions.tex`. The first block below is the audit of the entries added on
2026-11-28. The six leakage-gate entries were verified on 2026-10-23:

- zauner2010phash: thesis PDF at phash.org/docs/pubs/thesis_zauner.pdf; title page July 2010, Hagenberg; Section 3.2 covers the DCT-based pHash. ✅
- buchner2013imagehash: GitHub JohannesBuchner/imagehash, BSD-2-Clause, "A Python Perceptual Image Hashing Module"; version 4.3.2 is what ran on the server. ✅
- barz2020traintest: J. Imaging 6(6):41, DOI 10.3390/jimaging6060041, Crossref-resolved; abstract: about 3.3% of CIFAR-10 and 10% of CIFAR-100 test images have training-set duplicates. ✅
- kapoor2023leakage: Patterns 4(9):100804, DOI 10.1016/j.patter.2023.100804, open access; 294 affected papers across 17 fields, taxonomy of 8 leakage types. ✅
- lee2022dedup: ACL 2022 Long, pp. 8424-8445, DOI 10.18653/v1/2022.acl-long.577; abstract: train-test overlap affects more than 4% of the validation set of standard datasets. ✅
- babu2026leakage: IEEE IV 2026, pp. 201-207, DOI 10.1109/IV66570.2026.11623865 (publisher/portal record). The hash threshold it uses was not checked in the PDF, so the paper cites it for the method only, with no numbers. ⚠️

## Audit of the 2026-11-28 additions

**Audited:** 2026-11-28 · 21 entries in `refs_rev.bib` (15 requested + 6 extra/optional, marked). The file compiles cleanly with the paper's own `IEEEtran.bst` (`\nocite{*}` test, no BibTeX warnings).
**Method:** every DOI resolved against Crossref publisher-deposited metadata (`api.crossref.org/works/<doi>`); arXiv entries against the arXiv API (`export.arxiv.org/api/query?id_list=...`); NeurIPS entries also against the proceedings site's own BibTeX; Springer chapters also against Springer's citation export; software DOIs against DataCite; Ultralytics facts against the live docs pages and the `ultralytics/ultralytics` repository (main = v8.4.220 on the audit date, plus tag v8.4.9). Abstracts via Crossref/OpenAlex where the publisher deposits them. Pages that blocked automated access (Springer landing pages, ScienceDirect, Taylor & Francis) are listed under Gaps.

Status legend: ✅ verified · ⚠️ partially verified, gap stated.

No key collides with `refs.bib`, `refs_extra.bib`, `refs_new.bib`, `refs_sota.bib`.

---

## Things that differ from the request (read first)

1. **ProbIoU has a peer-reviewed version under a different title and author name.** arXiv:2106.06072 ("Gaussian Bounding Boxes and Probabilistic Intersection-over-Union for Object Detection", Llerena, Zeni, Kirsten, Jung) was published as **"Probabilistic Intersection-Over-Union for Training and Evaluation of Oriented Object Detectors"**, Murrugarra-Llerena, Kirsten, Zeni, Jung, *IEEE Trans. Image Processing* 33:671–681, 2024, DOI 10.1109/TIP.2023.3348697 (the arXiv record's own journal-ref and DOI fields point to it). Both are in the bib (`llerena2021probiou`, `murrugarra2024probiou`); the TIP one is the better citation for an IEEE paper. Also: the arXiv listing metadata misspells the third author as "Kristen"; the PDF and TIP say "Kirsten".
2. **RoI Transformer title:** the CVPR title is as you wrote it; the arXiv preprint (1812.00155) is titled "…for *Detecting Oriented Objects* in Aerial Images". Bib uses the CVPR title.
3. **YOLOv6 — the 2022 paper is not the model Ultralytics documents.** `li2022yolov6` (arXiv:2209.02976) reports YOLOv6-N at 35.9 AP. The Ultralytics YOLOv6 page quotes 37.5 AP and cites **"YOLOv6 v3.0: A Full-Scale Reloading"** (arXiv:2301.05586, 9 authors), whose abstract gives exactly 37.5 AP / 1187 FPS. If the variant table uses the 4.7 M / 11.4 G / 37.5 row, cite `li2023yolov6v3` (added). Both are arXiv technical reports; neither has a peer-reviewed version that I could find.
4. **YOLOv12 page range conflict.** NeurIPS proceedings-site BibTeX: 78433–78457. Crossref + the DOI landing page (Curran print): 87151–87175. Same DOI (10.52202/085713-2627). Pages omitted from the bib entry; both ranges are in its comment.
5. **YOLOv12 numbers differ between the paper and Ultralytics docs.** NeurIPS camera-ready Table 1: YOLOv12-N = 2.6 M, **6.0 G**, **40.5** AP. Ultralytics docs: YOLO12n = 2.6 M, **7.5 B**, **40.6** mAP (40.6 is the arXiv-v1 abstract figure). Pick one source per table column and say which.
6. **YOLO26 has a citable paper.** arXiv:2606.03748, "Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models", Jocher, Qiu, Liu, Lyu, Akyon, Kalfaoglu (submitted 2 June 2026). It is what the docs page and the repo `CITATION.cff` (`preferred-citation`) now give. Preprint only.
7. **Sechidis title capitalisation** as published is "Multi-label" (lower-case l); the bib uses title case to match house style.
8. **YOLOv9 year:** Springer's print volume is dated 2025; first online 26 Oct 2024. Bib uses 2024 (conference year), same convention as the existing `abdelfattah2020ttpla` note.
9. **Ultralytics publishes no pretrained YOLOv6 checkpoint at all** (`yolov6n.pt` is not in the assets list; HTTP 404 on the assets release) — config only. The YOLOv6 docs page gives no params/FLOPs table either (see Part B).
10. **Ultralytics OBB validation mAP is ProbIoU-thresholded**, not exact rotated-polygon IoU: `OBBValidator._process_batch` matches predictions with `batch_probiou`. Relevant when comparing against DOTA-devkit rotated mAP from the YOLOv5-OBB fork.

---

## Part A — per-entry audit

| # | Key | What it is | Verified against | Confirmed | Status |
|---|---|---|---|---|---|
| 1 | `xie2021orientedrcnn` | Oriented R-CNN, ICCV 2021 | https://api.crossref.org/works/10.1109/ICCV48922.2021.00350 · arXiv 2108.05699 | Title; 5 authors (Xie, Cheng, Wang, Yao, Han); ICCV 2021; pp. 3500–3509; DOI | ✅ |
| 2 | `ding2019roitransformer` | RoI Transformer, CVPR 2019 | https://api.crossref.org/works/10.1109/CVPR.2019.00296 · arXiv 1812.00155 | CVPR title (differs from arXiv title); 5 authors (Ding, Xue, Long, Xia, Lu); pp. 2844–2853; DOI | ✅ |
| 3a | `llerena2021probiou` | ProbIoU preprint | https://arxiv.org/abs/2106.06072 (API + v1 PDF first page) | Title; 4 authors; 10 Jun 2021; "Kirsten" spelling taken from the PDF (listing says "Kristen") | ✅ |
| 3b | `murrugarra2024probiou` (extra) | ProbIoU journal version, IEEE TIP | https://api.crossref.org/works/10.1109/TIP.2023.3348697 | Title; 4 authors; vol 33; pp. 671–681; 2024; DOI; linked from the arXiv record | ✅ |
| 4a | `zhao2022tiltinginsulator` | Oriented boxes + YOLOv5 for tilted insulators (aerial) | https://api.crossref.org/works/10.3390/s22249773 · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC9784150/ | 5 authors; Sensors 22(24):9773; 2022; DOI. Full text: "combine the oriented bounding box with the YOLOv5 object detection model"; box = [x,y,w,h,θ] | ✅ |
| 4b | `qu2024orientedinsulator` | Lightweight oriented insulator detector, drone imagery, edge/TensorRT | https://api.crossref.org/works/10.3390/drones8070294 | 6 authors; Drones 8(7):294; 2024; DOI. Abstract: "lightweight insulator oriented detector… can predict rotated detection boxes… 41.89 FPS" on edge devices | ✅ |
| 4c | `zheng2022orientedinsulator` (optional) | Oriented Faster R-CNN for insulators, IEEE TII | https://api.crossref.org/works/10.1109/TII.2021.3123107 · abstract via https://api.openalex.org/works/https://doi.org/10.1109/TII.2021.3123107 | 8 authors; vol 18(8); pp. 5242–5252; Aug 2022; DOI. Abstract: "An oriented detection model for infrared images of insulators is constructed" | ⚠️ abstract only (IEEE page paywalled); **handheld infrared**, not UAV RGB — weaker precedent |
| 5 | `sechidis2011stratification` | Iterative stratification for multi-label data, ECML PKDD 2011 | https://api.crossref.org/works/10.1007/978-3-642-23808-6_10 · https://citation-needed.springer.com/v2/references/10.1007/978-3-642-23808-6_10?format=bibtex&flavour=citation | 3 authors; pp. 145–158; 2011; DOI; book = ECML PKDD 2011 Proceedings, Part III | ⚠️ all bib fields verified; LNCS volume number not returned by any source (Springer landing page blocked) so it is left out of the entry |
| 6a | `picard1984crossvalidation` | Origin citation for Monte Carlo CV | https://api.crossref.org/works/10.1080/01621459.1984.10478083 | 2 authors; JASA 79(387):575–583; Sept 1984; DOI | ⚠️ bibliographic fields verified; the MCCV attribution is confirmed only through `arlot2010survey` ("Monte-Carlo CV (MCCV, Picard and Cook, 1984)") — the paper's own text is paywalled, its abstract does not name the method |
| 6b | `xu2001mccv` | "Monte Carlo cross validation", chemometrics | https://api.crossref.org/works/10.1016/S0169-7439(00)00122-2 | 2 authors; Chemom. Intell. Lab. Syst. 56(1):1–11; Apr 2001; DOI | ⚠️ bibliographic fields verified; abstract/full text not retrievable (ScienceDirect 403, abstract withheld from Crossref/OpenAlex/Semantic Scholar). Scope is choosing calibration-model dimension, a narrower setting than ours |
| 6c | `arlot2010survey` (optional) | Survey that defines MCCV and repeated learning-testing | https://api.crossref.org/works/10.1214/09-SS054 · https://arxiv.org/abs/0907.4728 (full text read) | 2 authors; Statistics Surveys 4:40–79; 2010; DOI. Sec. 4.3.2 (arXiv v1): MCCV = "B independent subsets… randomly drawn, with uniform distribution among subsets of size n_t" | ✅ |
| 7 | `roberts2017blockcv` | Block / group-aware CV for structured data | https://api.crossref.org/works/10.1111/ecog.02881 | All 14 authors; Ecography 40(8):913–929; 2017; DOI. Abstract: "Block cross-validation, where data are split strategically rather than randomly" | ✅ |
| 8a | `li2022yolov6` | YOLOv6 (original report) | https://arxiv.org/abs/2209.02976 (API) | Title; all 18 authors; 7 Sept 2022; "technical report". Abstract: YOLOv6-N 35.9 AP | ✅ (preprint only) |
| 8b | `li2023yolov6v3` (extra) | YOLOv6 v3.0 — what Ultralytics cites | https://arxiv.org/abs/2301.05586 (API) · https://docs.ultralytics.com/models/yolov6/ | Title; all 9 authors; 13 Jan 2023. Abstract: YOLOv6-N 37.5 AP at 1187 FPS | ✅ (preprint only) |
| 8c | `wang2023yolov7` | YOLOv7, CVPR 2023 | https://api.crossref.org/works/10.1109/CVPR52729.2023.00721 | 3 authors; pp. 7464–7475; 2023; DOI | ✅ |
| 8d | `wang2024yolov9` | YOLOv9, ECCV 2024 | https://api.crossref.org/works/10.1007/978-3-031-72751-1_1 · Springer citation export (same pattern as row 5) | 3 authors; pp. 1–21; ECCV 2024 Proceedings Part XXXI; DOI | ⚠️ all bib fields verified; year convention (2024 conference / 2025 print) and LNCS volume number omitted |
| 8e | `wang2024yolov10` | YOLOv10, NeurIPS 2024 | https://api.crossref.org/works/10.52202/079017-3429 · https://proceedings.neurips.cc/paper_files/paper/2024/file/c34ddd05eb089991f06f3c5dc36836e0-Bibtex-Conference.bib | 7 authors; vol 37; pp. 107984–108011; DOI — both sources agree | ✅ |
| 8f | `tian2025yolov12` | YOLOv12, NeurIPS 2025 | https://api.crossref.org/works/10.52202/085713-2627 · https://proceedings.neurips.cc/paper_files/paper/2025/file/7103444259031cc58051f8c9a4868533-Bibtex-Conference.bib · https://www.proceedings.com/085713-2627.html | 3 authors; NeurIPS 2025 vol 38 (Main Conference); DOI | ⚠️ **page range conflict** (78433–78457 vs 87151–87175); pages omitted |
| 8g | `jocher2026yolo26` | YOLO26 paper | https://arxiv.org/abs/2606.03748 (API) · https://api.datacite.org/dois/10.48550/arXiv.2606.03748 · https://docs.ultralytics.com/models/yolo26/ · https://github.com/ultralytics/ultralytics/blob/main/CITATION.cff | Title; all 6 authors; 2 June 2026; v1 | ✅ (preprint only) |
| 8h | `jocher2020yolov5` (optional) | YOLOv5 software citation | https://docs.ultralytics.com/models/yolov5/ · https://api.datacite.org/dois/10.5281/zenodo.3908559 | Docs-recommended citation: Glenn Jocher, 2020, v7.0, that DOI | ⚠️ DOI resolves to the Zenodo record "ultralytics/yolov5: v7.0" dated 2022 with many listed contributors; author/year follow Ultralytics' recommended form, not the Zenodo record |
| 8i | `jocher2024yolo11` (optional) | YOLO11 software citation | https://docs.ultralytics.com/models/yolo11/ | Docs-recommended citation: Jocher and Qiu, 2024, v11.0.0; docs say DOI pending | ✅ (software, no DOI) |
| — | `jocher2023ultralytics` (existing, not re-issued) | Ultralytics framework | https://github.com/ultralytics/ultralytics/blob/main/CITATION.cff | Matches CITATION.cff: "Ultralytics YOLO", Jocher/Qiu/Chaurasia, v8.0.0, released 2023-01-10 | ✅ |

### Item 3 — does Ultralytics OBB use ProbIoU? Yes.

| Where | Evidence | URL |
|---|---|---|
| Docs, API reference | `probiou`: "Calculate probabilistic IoU between oriented bounding boxes… References: https://arxiv.org/pdf/2106.06072v1.pdf" (same for `batch_probiou`) | https://docs.ultralytics.com/reference/utils/metrics/ |
| Box regression loss | `RotatedBboxLoss.forward`: "Compute ProbIoU and DFL… losses for rotated bounding boxes"; `iou = probiou(pred_bboxes[fg_mask], target_bboxes[fg_mask])`; `loss_iou = ((1.0 - iou) * weight).sum() / target_scores_sum`. `v8OBBLoss` sets `self.bbox_loss = RotatedBboxLoss(...)` | https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/loss.py · pinned to the server's version: https://github.com/ultralytics/ultralytics/blob/v8.4.9/ultralytics/utils/loss.py#L231 |
| Label assignment | `RotatedTaskAlignedAssigner.iou_calculation` returns `probiou(gt_bboxes, pd_bboxes)` | https://github.com/ultralytics/ultralytics/blob/v8.4.9/ultralytics/utils/tal.py#L363 |
| Validation matching (mAP) | `OBBValidator._process_batch`: `iou = batch_probiou(batch["bboxes"], preds["bboxes"])` | https://github.com/ultralytics/ultralytics/blob/v8.4.9/ultralytics/models/yolo/obb/val.py#L95 |
| Rotated NMS | `TorchNMS.fast_nms(..., iou_func=batch_probiou)` | https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/nms.py |

The loss, assigner and validator calls were checked at main (v8.4.220), v8.4.9 and v8.3.0 and are present in all three; the NMS file was checked at main only.

### Item 8 — are separate Ultralytics entries warranted?

- Keep `jocher2023ultralytics` for **YOLOv8** and for the framework; it matches `CITATION.cff`.
- **YOLOv5:** separate entry is warranted if the table gives it its own row — different repository (`ultralytics/yolov5`), 2020, its own Zenodo DOI. Caveat: the docs' numbers are for **YOLOv5nu** (anchor-free head, shipped in the `ultralytics` package), not the original YOLOv5n (yolov5 repo README: 28.0 mAP, 1.9 M, 4.5 GFLOPs). If the runs used `yolov5nu.pt` through the `ultralytics` package, citing `jocher2023ultralytics` alone is also defensible.
- **YOLO11:** optional. Ultralytics' recommended citation is a 2024 software entry with a different author list (Jocher, Qiu). A 2023-dated citation for a 2024 model reads oddly in a version table; `jocher2024yolo11` fixes that.
- **YOLO26:** cite the arXiv paper (`jocher2026yolo26`).
- YOLOv6/v7/v9/v10/v12 are third-party models with their own papers (above).

### Gaps (what could not be checked)

- Springer landing pages (rows 5, 8d) redirect to a login wall; LNCS volume numbers were not confirmed and are not in the bib. Part numbers (III, XXXI) come from Crossref book records.
- `xu2001mccv`: no abstract or full text was reachable. Only the bibliographic record is confirmed.
- `picard1984crossvalidation`: full text not read; the MCCV attribution rests on Arlot and Celisse.
- `zheng2022orientedinsulator`: abstract read through OpenAlex, not the IEEE page.
- `arlot2010survey`: I read the arXiv v1 text; section numbering in the published Statistics Surveys PDF was not compared.
- Whether a peer-reviewed version of YOLOv6 / YOLOv6 v3.0 / YOLO26 exists: none found in Crossref title search; not exhaustively searched.

---

## Part B — official nano/tiny detection specs (Ultralytics docs, fetched 2026-11-28)

COCO val2017, 640 px, mAP50-95. Params and FLOPs as printed in the docs tables.

| Model | Params (M) | FLOPs (B) | mAP50-95 | Source URL | Note |
|---|---|---|---|---|---|
| YOLOv5nu | 2.6 | 7.7 | 34.3 | https://docs.ultralytics.com/models/yolov5/ | Anchor-free "u" variant. Original YOLOv5n (yolov5 repo): 1.9 M / 4.5 / 28.0 |
| YOLOv6n | 4.7 † | 11.4 † | 37.5 | https://docs.ultralytics.com/models/yolov6/ (mAP only) · † https://docs.ultralytics.com/models/yolov10/ (comparison table) and https://github.com/meituan/YOLOv6 (README) | **The Ultralytics YOLOv6 page has no params/FLOPs.** 4.7 / 11.4 come from the YOLOv10 page's comparison row "YOLOv6-3.0-N" (which lists 37.0 mAP) and from Meituan's README (37.5 mAP, self-distilled checkpoint). No Ultralytics-hosted pretrained weight |
| YOLOv8n | 3.2 | 8.7 | 37.3 | https://docs.ultralytics.com/models/yolov8/ | "Detection (COCO)" tab |
| YOLOv9t | 2.0 | 7.7 | 38.3 | https://docs.ultralytics.com/models/yolov9/ | |
| YOLOv10n | 2.3 | 6.7 | 38.5 | https://docs.ultralytics.com/models/yolov10/ | Params from the page's Comparisons table; FLOPs and AP appear in both tables |
| YOLO11n | 2.6 | 6.5 | 39.5 | https://docs.ultralytics.com/models/yolo11/ | |
| YOLO12n | 2.6 | 7.5 | 40.6 | https://docs.ultralytics.com/models/yolo12/ | NeurIPS paper Table 1 says 2.6 / 6.0 / 40.5 |
| YOLO26n | 2.4 | 5.5 | 40.9 | https://docs.ultralytics.com/models/yolo26/ | 40.1 in the end-to-end (NMS-free) column. Fused-model counts; the yaml header reports 2.57 M / 6.1 GFLOPs unfused |

Supplementary, **not from the docs**: building the configs locally with `ultralytics` 8.4.182 and fusing gives yolov5n 2.65 M / 7.7, yolov8n 3.15 M / 8.7, yolo11n 2.62 M / 6.5 (all match the docs after rounding) and **yolov6n 4.50 M / 12.9 GFLOPs** — Ultralytics' YOLOv6 re-implementation does not reproduce Meituan's 4.7 M / 11.4 G.

### OBB support per family

| Family | Official OBB config | Official pretrained OBB checkpoint | Pretraining data | Source URL |
|---|---|---|---|---|
| YOLOv5(u) | No | No | — | https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models/v5 (only `yolov5.yaml`, `yolov5-p6.yaml`) · https://docs.ultralytics.com/models/yolov5/ (Object Detection only) |
| YOLOv6 | No | No (no pretrained weights of any kind) | — | https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models/v6 · https://docs.ultralytics.com/models/yolov6/ |
| YOLOv8 | Yes — `yolov8-obb.yaml` | Yes — `yolov8{n,s,m,l,x}-obb.pt` | DOTAv1 | https://docs.ultralytics.com/models/yolov8/ ("OBB (DOTAv1)" tab: "these models trained on DOTAv1, which include 15 pretrained classes") |
| YOLOv9 | No | No | — | https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models/v9 · https://docs.ultralytics.com/models/yolov9/ (Detection and Segmentation only) |
| YOLOv10 | No | No | — | https://github.com/ultralytics/ultralytics/tree/main/ultralytics/cfg/models/v10 · https://docs.ultralytics.com/models/yolov10/ |
| YOLO11 | Yes — `yolo11-obb.yaml` | Yes — `yolo11{n,s,m,l,x}-obb.pt` | DOTAv1 | https://docs.ultralytics.com/models/yolo11/ ("OBB (DOTAv1)" tab, same sentence) |
| YOLO12 | Yes — `yolo12-obb.yaml` | **No** | — | https://docs.ultralytics.com/models/yolo12/ ("Only detection weights… are released… OBB architectures are defined in ultralytics/cfg/models/12/… no pretrained .pt files are currently available") |
| YOLO26 | Yes — `yolo26-obb.yaml` | Yes — `yolo26{n,s,m,l,x}-obb.pt` | DOTAv1 | https://docs.ultralytics.com/tasks/obb/ ("YOLO26 OBB models use the -obb suffix, e.g., yolo26n-obb.pt, and are pretrained on DOTAv1") |

Cross-checks for this table:
- Config presence: full repository tree listing (GitHub API), `ultralytics/cfg/models/{v5,v6,v8,v9,v10,11,12,26}`.
- Checkpoint presence: `GITHUB_ASSETS_NAMES` in https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/downloads.py (`-obb` suffix listed for yolov8, yolo11, yolo26 only; yolo12 commented "detect models only currently"), and direct requests to `https://github.com/ultralytics/assets/releases/download/v8.4.0/<name>`: `yolov8n-obb.pt`, `yolo11n-obb.pt`, `yolo26n-obb.pt` → 200; `yolo12n-obb.pt`, `yolov5nu-obb.pt`, `yolov9t-obb.pt`, `yolov10n-obb.pt`, `yolov6n.pt` → 404.
- DOTAv1 is already citable through the existing `xia2018dota` entry in `refs_new.bib`.

Nano OBB rows as printed (1024 px, DOTAv1 test, mAP50): YOLOv8n-obb 78.0 / 3.1 M / 21.4 B · YOLO11n-obb 78.4 / 2.7 M / 17.2 B · YOLO26n-obb 78.9 (e2e) / 2.4 M / 14.8 B.

