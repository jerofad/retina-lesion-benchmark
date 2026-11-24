# Experimental plan: cross-dataset retinal lesion segmentation benchmark

Target: MIDL 2027, Special Track *Clinical Translation & Validation*
(external / multi-site evaluation; robustness under distribution shift; reliability and subgroup analyses).

## Research questions

| ID | Question | Answered in |
|---|---|---|
| RQ1 | How well do current segmentation models segment DR lesions **in-domain** when evaluated with metrics that are not dominated by background pixels? | Phase 3 |
| RQ2 | How much does performance drop when a model trained on one dataset is applied to **another site**? | Phase 4 |
| RQ3 | **Why** does it drop? How much of the gap comes from acquisition (device, colour, scale, quality), case mix (lesion size, DR severity) and **annotation protocol**? | Phase 5 |
| RQ4 | How many **locally annotated images** does a new site need to close the gap? | Phase 6 |
| RQ5 | Can model **uncertainty** flag the failures caused by shift? (optional) | Phase 7 |

## Design principles

1. **One controlled pipeline.** Same preprocessing, augmentation, training budget, checkpoint selection and
   evaluation code for every model and dataset. Only the factor under study changes.
2. **Frozen splits.** Splits live in committed CSV manifests (`data/manifests/`). Nobody re-splits.
3. **Unknown is not negative.** A lesion a dataset does not annotate is *ignored* by losses and metrics,
   never treated as background (e.g. e-ophtha EX images say nothing about MA). This is carried by the `valid`
   vector of every sample.
4. **Test sets are touched once.** Model and hyper-parameter selection use validation splits only.
5. **Report uncertainty.** 3 seeds per configuration, image-level bootstrap 95% CIs, paired tests between models.

---

## Phase 0: Codebase foundation *(done in this change)*

- Removed the vessel pipeline (FIVES/CHASE/DRIVE loaders, configs, notebooks, scripts). It is recoverable
  from commit `3140a0a`; FR-UNet, SA-UNet and W-Net are ported from there in Phase 2.
- New package `lesionbench/` with `pyproject.toml`, pytest suite and ruff config.

## Phase 1: Data acquisition and harmonisation

**Owner:** Jerry (download, loaders), Kerol (metadata, statistics, image quality)

| Task | Status |
|---|---|
| Download script for scriptable datasets (`scripts/download_datasets.sh`) | done |
| Canonical lesion ontology (MA, HE, EX, SE, IRMA, NV) and per-dataset mapping | done |
| Source adapters for IDRiD, DDR, FGADR, DIARETDB1, e-ophtha, MAPLES-DR | done; verified on real IDRiD, DDR, DIARETDB1 (2026-11-06) |
| Manifests + deterministic splits (`scripts/build_manifests.py`) | done; committed for IDRiD (81), DDR (757), DIARETDB1 (89), e-ophtha (463, test only; 2026-11-24) |
| Preprocessing (FOV crop, square pad, resize) + PyTorch dataset with `valid` / `fov` | done |
| Visual check per dataset (`scripts/visualize_samples.py`) | done for IDRiD, DDR, DIARETDB1; FOV detection fixed for grey backgrounds (71 DDR images, 1 DIARETDB1) |
| DIARETDB1 v2.1 XML -> confidence-weighted agreement maps (`scripts/rasterize_diaretdb1.py`) | done |
| Request access: FGADR, e-ophtha, MESSIDOR (for MAPLES-DR) | **start now: approval can take weeks** |
| Metadata table per dataset: device, FOV, resolution, country, #images, grading (Kerol) | to do |
| Dataset statistics (Kerol): lesion prevalence per image, lesion-size distribution (connected components), lesion-pixel fraction, DR-grade mix, lesion counts vs grade (FGADR) | to do |
| Image-quality scores per image (from Julius' model) added as manifest column (Kerol) | to do |
| Preprocessed cache at training resolution (decoding 4288x2848 JPEGs every epoch is slow) | to do |

**Decisions to make in this phase**

- *Training resolution.* MAs are a few pixels wide at native resolution and vanish below ~1024 px. Proposed: 1024 px
  full images; test patch-based training at native resolution as an ablation if MA results are poor.
- *Lesion set.* Primary analysis on the **four core lesions** (MA, HE, EX, SE), annotated everywhere except
  e-ophtha (EX, MA only). IRMA/NV only in FGADR (+NV in MAPLES-DR): secondary, in-domain only.
- *DIARETDB1 consensus level.* Default 0.75 (original protocol); vary it in Phase 5. v2.1 ships XML only;
  maps are rasterised as confidence-weighted means (High 1, Medium 2/3, Low 1/3) over 4 experts, levels k/12.
- *Patient-level leakage.* DDR/FGADR have no patient IDs; note as a limitation unless duplicates are found
  (check with perceptual hashing during statistics).

**Exit criteria:** every dataset indexed with a committed manifest; overlay grids checked by eye; metadata
and statistics tables drafted.

### Dataset roles

| Dataset | Images (seg.) | Lesions | Origin | Role |
|---|---|---|---|---|
| IDRiD | 81 (54/27) | MA HE EX SE | India, 1 device | train + in-domain test |
| DDR | 757 (383/149/225) | MA HE EX SE | China, many devices | train + in-domain test |
| FGADR | 1,842 (no split, 60/20/20 by grade) | MA HE EX SE IRMA NV | UAE | train + in-domain test |
| DIARETDB1 | 89 (28/61) | MA HE EX SE | Finland, 4 experts | external test, annotator analysis |
| e-ophtha | 463 (EX 82, MA 381) | EX or MA | France (OPHDIAT) | external test |
| MAPLES-DR | 198 (138/60) | MA HE EX SE NV | France (MESSIDOR) | external test, protocol analysis |

Counts are from the original papers. Phase 1 statistics must confirm them.

## Phase 2: Training and evaluation pipeline

**Owner:** Jerry

- **Models.** All with an ImageNet-pretrained encoder where applicable, multi-label sigmoid head (one channel per lesion):
  - CNN (segmentation_models_pytorch): U-Net, U-Net++, DeepLabV3+, FPN, all with an ImageNet ResNet-50 encoder
    (the same smp weights as the Swin-UNETR ResNet-50 control). They used ResNet-34 until 2026-11-23 and were
    retrained with ResNet-50 so every ResNet in the benchmark is the same backbone. The ResNet-34 run folders and
    models were deleted on 2026-11-24; their collected results are kept in `outputs/dropped_resnet34/`. MA-Net was
    dropped: at 1024 px its position-attention block overflows fp16 under AMP (NaN outputs on DDR and FGADR); its
    checkpoints were deleted on 2026-11-24.
  - Transformer (smp >= 0.6): SegFormer (MiT-B2) and UPerNet + Swin-T (timm ImageNet weights, `img_size` = training
    resolution).
  - **Swin-UNETR** (`arch: swinunetr`): 2D port of MONAI's Swin-UNETR decoder (no MONAI dependency) on a timm
    ImageNet Swin-T (patch 4, so the stride-2 skip comes from a conv block instead of the patch embedding). MONAI's
    own pretrained Swin-UNETR weights are 3D CT and are not used.
  - **Foundation encoders, all on the same Swin-UNETR decoder** so only the pretraining differs: RETFound (ViT-L/16,
    colour-fundus MAE) and MedSAM (SAM ViT-B), connected UNETR-style (4 blocks upsampled to strides 2/4/8);
    FLAIR (fundus image-text ResNet-50). Controls with the same decoder: ImageNet ViT-L (`timm:vit_large_patch16_224`)
    and ImageNet ResNet-50.
  - Alternative ViT decoder (`arch: vitseg`: simple feature pyramid + high-res conv branch) kept as an ablation.
  - From the vessel benchmark: FR-UNet, SA-UNet, W-Net (port from `3140a0a`, generalise to C output channels)
  - nnU-Net: run by us through its own framework, not re-implemented: preprocessed images exported to nnU-Net raw
    format, overlapping lesions as region-based (sigmoid) training, fold 0 = our train/val split, probabilities
    imported back (as logits, log(p / (1 - p))) so the metrics code is identical
  - DR-specific baselines (DDR paper: DeepLabV3+, HED; FGADR: U-Net) are covered by the above
- **Losses** (masked by `valid`): BCE, Dice, BCE+Dice, Focal, Tversky / Focal-Tversky (heavy class imbalance:
  lesions are well under 1% of pixels).
- **Metrics** per lesion, computed inside the FOV, aggregated per image and per dataset, from per-image
  histograms of logits (exact up to 0.01 in logit; metric version 2 — version 1 binned probabilities and lost
  the ranking of pixels with p < 0.001 or p ≥ 0.999):
  - Primary: **AUPR** and **Dice** (pooled over a dataset and mean per image)
  - Lesion level: **FROC** / instance sensitivity at fixed false positives per image (connected components)
  - Secondary: IoU, sensitivity, specificity, ROC-AUC. Pixel accuracy only to show how misleading it is.
  - Image level: lesion present / absent AUROC (screening view)
- **Training protocol:** fixed epoch budget, AdamW + cosine schedule, AMP, checkpoint chosen by mean
  validation AUPR over core lesions, threshold chosen on validation (per lesion) and frozen for testing.
  One exception to AMP: Swin-UNETR Swin-T on DDR, seed 2, overflowed fp16 (NaN loss at epoch 30, and again at
  epoch 34 when resumed from epoch 20), so it was retrained from scratch in fp32 (`train.amp=false`) on
  2026-11-23; the fp16 attempt is kept in `outputs/dropped_fp16_nan/`.
- **Infrastructure:** YAML configs (one per dataset x model), experiment runner, results saved as tidy CSV
  (one row per image x lesion x run) so every later analysis reads the same files.

**Exit criteria:** U-Net on IDRiD reproduces published-range AUPR (EX ~0.8, HE ~0.6, SE ~0.6, MA ~0.4);
tests cover losses (masking), metrics (vs. sklearn) and the FROC implementation.

## Phase 3: In-domain benchmark (RQ1)

- Train every model x every training dataset {IDRiD, DDR, FGADR} x 3 seeds, test on the dataset's own test split.
- Main loss comparison on one strong model (e.g. U-Net + DeepLabV3+), then a fixed loss for all models.
- Output: in-domain leaderboard table per lesion; accuracy-vs-AUPR figure showing why pixel accuracy misleads.

## Phase 4: Cross-dataset generalisation (RQ2)

- **Train-on-one, test-on-all** matrix: 3 training sets x 6 test sets, core lesions, `valid`-masked.
- **Leave-one-dataset-out** and **merged training** (IDRiD+DDR+FGADR): does more diverse data help externally?
- Output: generalisation-gap heat maps per lesion; ranking stability across sites (does the in-domain winner stay the winner?).

## Phase 5: Explaining the gap (RQ3)

Each factor is varied while the rest stay fixed:

| Factor | Experiment |
|---|---|
| Acquisition | **Synthetic shift injection** on source test images (MedMNIST-C style): resolution/scale, colour/white balance, illumination, blur, JPEG, noise, matched to target statistics where possible. Is the drop reproduced? |
| Image quality | Stratify external results by quality score (Phase 1); performance vs. quality curves. |
| Case mix | **Composition reweighting**: reweight test images to match the target's lesion-size and DR-grade distribution. How much of the gap remains? |
| Annotation protocol | **Protocol-harmonised evaluation**: relaxed boundary tolerance, merged lesion instances, lesion-level instead of pixel-level matching, to emulate coarse vs. fine labelling. |
| Reference standard | **Annotator disagreement** (DIARETDB1 4 experts, MAPLES-DR multi-annotator data): score each expert against the others to get a human ceiling; vary DIARETDB1 consensus 0.25-1.0. |

Output: a decomposition figure showing how much of the external drop each factor explains.

## Phase 6: Data efficiency / local adaptation (RQ4)

- Fine-tune the best source model with k ∈ {0, 5, 10, 25, 50, all} labelled target images (5 random draws per k),
  compared with training from scratch on the same k.
- Targets: DDR and FGADR (large enough to hold out a fixed test set), plus IDRiD.
- Output: label-efficiency curves: "a clinic needs about N images to reach within X% of in-domain performance".

## Phase 7: Uncertainty (RQ5, optional)

- Deep ensembles (reuse the 3 seeds from Phase 3, no extra cost), MC-Dropout, test-time augmentation.
- Calibration (ECE, reliability diagrams) in- vs. out-of-domain; uncertainty-error correlation; failure detection
  (AUROC for flagging images with Dice below a threshold) under shift.

## Phase 8: Analysis and writing

- Statistics: image-level bootstrap CIs, paired Wilcoxon tests between models, Holm correction.
- Figures/tables from the tidy result CSVs only (no hand-copied numbers).
- Release: code, manifests, configs, trained weights.

---

## Compute estimate (rough)

Phase 3: ~8 models x 3 datasets x 3 seeds ≈ 72 runs. Phase 4 adds ~20 merged/LODO runs; evaluation on all test
sets is cheap. Phase 6: ~3 targets x 6 k x 5 draws ≈ 90 short fine-tuning runs. At 1024 px, roughly 1-4 GPU-hours
per run: a few hundred GPU-hours in total, fine on the cluster.

## Open questions for the team

1. Is TJDR (561 images, EX/HE/MA/SE, China) worth adding as another external set?
2. Should MAPLES-DR's training split be used for training in the merged setting, or kept external only?
3. Which image-quality model and output (score vs. class) do we use from Julius?
4. ~~Is nnU-Net run by us?~~ Yes (decided 2026-11-11).
