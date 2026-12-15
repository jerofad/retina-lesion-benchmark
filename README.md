# Retinal Lesion Segmentation Benchmark

A controlled benchmark of deep segmentation models for diabetic-retinopathy lesions (microaneurysms,
haemorrhages, hard and soft exudates) in colour fundus images, focused on **cross-dataset generalisation**:
how well models transfer to a new site, why they fail, and how much local annotation fixes it.

This repository holds the code, the configs and the frozen data splits needed to rerun every experiment.
Datasets, pretrained weights and outputs live outside it. No absolute path is hard-coded: every path in the
configs (`data.root`, `data.manifests`, `model.encoder_weights`, `output_dir`) is relative to the repository
root (run every command from there), and any config value can be overridden with `--set key=value`.

## Setup

```bash
git clone <repo-url> lesionbench && cd lesionbench
conda create -n lesionbench python=3.11 -y && conda activate lesionbench
# Install the CUDA build of PyTorch that matches the driver first (see pytorch.org), e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[retsam,download]"     # retsam: MONAI + einops (RetSAM models); download: gdown (DDR)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Versions of the reported runs (each run records its own in `env.json`): Python 3.11.18, PyTorch 2.14.1
(CUDA 13.0), timm 1.0.31, segmentation-models-pytorch 0.6.0, albumentations 2.0.8, NumPy 2.4.6, MONAI 1.5.2.
nnU-Net used nnunetv2 2.8.1 in a separate environment ([nnU-Net](#nnu-net)). Every training run had one
NVIDIA L40S (48 GB); runs of the configs had 8 CPU cores and 64 GB RAM, nnU-Net trainings 12 and 96 GB.

`configs/smoke/` holds small CPU settings (512 px, a few images, 2 epochs) that check the pipeline end to end
once the data is in place, e.g. `python scripts/train.py configs/smoke/unet_idrid.yaml`. Their numbers are
meaningless.

## Data

All raw datasets live under one **data root**, one folder per dataset, named as below. Inside each folder,
wrapper directories added by archives or mirrors are fine: the loaders search for the marker folder
recursively.

| Folder | Registry name | Access | Lesions | Split used |
|---|---|---|---|---|
| `IDRiD/` | `idrid` | script (torrent) | MA HE EX SE | official train/test, 20% of train → val |
| `DDR/` | `ddr` | script (Google Drive) | MA HE EX SE | official train/valid/test |
| `DiaRetDB1/` | `diaretdb1` | script | MA HE EX SE | official train/test lists |
| `FGADR/` | `fgadr` | agreement by email | MA HE EX SE IRMA NV | none official: 60/20/20, stratified by DR grade |
| `e-ophtha/` | `eophtha` | registration form | EX *or* MA per image | all test (external) |
| `MAPLES-DR/` | `maples` | annotations public, MESSIDOR images by form | MA HE EX SE NV | official train/test |

```bash
export DATA=/data/retina                                # any folder outside the repository
bash scripts/download_datasets.sh "$DATA"               # IDRiD, DDR, DIARETDB1; the others: $DATA/MANUAL_ACCESS.md
python scripts/rasterize_diaretdb1.py --dataset-dir "$DATA/DiaRetDB1"   # DIARETDB1 v2.1 ships XML only
ln -s "$DATA" data/raw                                  # the configs read data/raw (or: --set data.root="$DATA")
python scripts/visualize_samples.py --manifest data/manifests/idrid.csv --data-root "$DATA" \
    --out outputs/checks/idrid.png                      # lesion overlays: check each dataset loads correctly
```

**Splits.** The manifests in `data/manifests/` index every image with its split and mask files. They store
paths relative to the data root, so they work unchanged on any machine with the layout below, and they freeze
the splits: use them as they are. `scripts/build_manifests.py --data-root "$DATA"` writes them from the raw
data (splits that are not official are drawn with `SplitPolicy(val_fraction=0.2, test_fraction=0.2,
seed=2027)` from the sample ids); it is only needed to add a dataset.

Expected layouts (the authoritative description is the docstring of each class in `lesionbench/data/sources/`):

```
IDRiD/**/A. Segmentation/
    1. Original Images/{a. Training Set,b. Testing Set}/IDRiD_01.jpg
    2. All Segmentation Groundtruths/{a. Training Set,b. Testing Set}/1. Microaneurysms/IDRiD_01_MA.tif ...
DDR/**/lesion_segmentation/{train,valid,test}/image/*.jpg
                                             /label/{EX,HE,MA,SE}/*.tif
FGADR/**/Seg-set/Original_Images/*.png, <Lesion>_Masks/*.png, DR_Seg_Grading_Label.csv
DiaRetDB1/**/ddb1_fundusimages/image001.png          (written by scripts/rasterize_diaretdb1.py)
DiaRetDB1/**/ddb1_groundtruth/{hardexudates,softexudates,haemorrhages,redsmalldots}/image001.png
e-ophtha/**/e_optha_EX/{EX,healthy}/<exam>/*.jpg, Annotation_EX/<exam>/*_EX.png
e-ophtha/**/e_optha_MA/{MA,healthy}/<exam>/*.jpg, Annotation_MA/<exam>/*.png
MAPLES-DR/{train,test}/fundus/*.png, {microaneurysms,hemorrhages,exudates,cotton_wool_spots,neovascularization}/*.png
```

MAPLES-DR ships annotations only. With a local MESSIDOR copy, the [`maples-dr`](https://github.com/LIV4D/MAPLES-DR)
package exports images and masks into `MAPLES-DR/{train,test}/<biomarker>/`.

**Lesion mapping.** "–" means *not annotated*: the sample's `valid` flag is False for that lesion, and losses
and metrics ignore it. That differs from *annotated but absent*, an all-zero mask with `valid=True`.

| Canonical | IDRiD | DDR | FGADR | DIARETDB1 | e-ophtha | MAPLES-DR |
|---|---|---|---|---|---|---|
| MA | `1. Microaneurysms` | `MA` | `Microaneurysms_Masks` | `redsmalldots` | `e_optha_MA` | `microaneurysms` |
| HE | `2. Haemorrhages` | `HE` | `Hemohedge_Masks` | `haemorrhages` | – | `hemorrhages` |
| EX | `3. Hard Exudates` | `EX` | `HardExudate_Masks` | `hardexudates` | `e_optha_EX` | `exudates` |
| SE | `4. Soft Exudates` | `SE` | `SoftExudate_Masks` | `softexudates` | – | `cotton_wool_spots` |

The benchmark segments these four lesions (`data.lesions`); FGADR's IRMA and NV and MAPLES-DR's NV are not used.

## Pretrained weights

ImageNet encoders download automatically into the torch/timm cache. The foundation-model encoders load local
files; put them in any folder (below: `$WEIGHTS`) with this layout:

```
$WEIGHTS/
    retfound/RETFound_cfp_weights.pth     # RETFound (gated, Hugging Face)
    medsam/pytorch_model.bin              # huggingface.co/wanglab/medsam-vit-base
    flair/model.safetensors               # huggingface.co/jusiro2/FLAIR
    retsam/retsam_lesion.pth              # RetSAM encoder + lesion decoder, extracted (see below)
```

The configs refer to them as `weights/...`: either `ln -s "$WEIGHTS" weights`, or override per run, e.g.
`--set model.encoder_weights="$WEIGHTS/retfound/RETFound_cfp_weights.pth"`.

RetSAM: download `retsam_v1_for_public.ckpt` (9.2 GB) from huggingface.co/JerryWzh/RetSAM_public and keep only
the encoder and lesion decoder:
`python scripts/extract_retsam_weights.py <ckpt> --out-dir "$WEIGHTS/retsam" --revision <HF commit>` (writes
`retsam_lesion.pth`, 0.9 GB, and `SOURCE.json` with hashes). `configs/benchmark/retsam.yaml` uses the encoder
with RetSAM's own lesion decoder; `configs/benchmark/swinunetr_retsam.yaml` and
`configs/frozen_encoder/swinunetr_retsam_frozen.yaml` use the encoder alone with the shared Swin-UNETR decoder.
RetSAM's pretraining used pseudo-labels on all of DDR and DIARETDB1, so its results on those test sets are
possibly contaminated.

## Training protocol

Every config in `configs/benchmark/` holds one model and the same protocol; only the model block differs.
Images are cropped to the field of view, padded to square and resized to 1024 px; training uses augmentation.
Each run trains for 100 epochs with batch size 4, AdamW (lr 3e-4, weight decay 1e-4), a cosine schedule,
BCE + Dice loss, mixed precision (fp16) on CUDA and gradient clipping at 1.0. The pretrained ViT encoders
(RETFound, MedSAM, ImageNet ViT-L) train at 0.1 × lr with layer-wise decay 0.75; every other encoder trains at
lr. After each epoch the model is scored on the validation split of its training set: `best.pt` keeps the
epoch with the highest mean AUPR over lesions, `last.pt` the final epoch. Per-lesion thresholds are chosen on
the validation split (maximum pooled Dice) and frozen for every test set.

One run:

```bash
export OMP_NUM_THREADS=1     # DataLoader workers decode with OpenCV: one thread each
python scripts/train.py configs/benchmark/unet.yaml --eval-available-only --set \
    run_name=unet__idrid__s0 seed=0 "data.train=[idrid]" "data.val=[idrid]" output_dir=outputs/benchmark
```

It writes `<output_dir>/<run_name>/`: `config.yaml`, `best.pt`, `last.pt`, `history.csv`, `train.log`,
`thresholds.json`, `env.json` (git commit, library versions and GPU of each training session) and, once
finished, `DONE`, then evaluates `best.pt` ([Evaluation](#evaluation)). Running the same command again does
nothing for a finished run and resumes an interrupted one from `last.pt` (saved every 20 minutes), provided
the config is unchanged; `--overwrite` retrains from scratch.

## Experiment grids

Run names are `<config name>__<training set>__s<seed>`. A pooled training set (`idrid+ddr+fgadr`) trains one
model on the union of the three training splits and selects it on the union of their validation splits.

| Experiment | Configs | Training sets | Seeds | Runs | Output folder |
|---|---|---|---|---|---|
| Benchmark | 14 in `configs/benchmark/` + nnU-Net | `idrid`, `ddr`, `fgadr` | 0, 1, 2 | 126 + 9 | `outputs/benchmark` |
| Frozen encoder | 4 in `configs/frozen_encoder/` | `idrid`, `ddr`, `fgadr` | 0, 1, 2 | 36 | `outputs/frozen_encoder` |
| Pooled training | `segformer_mitb2`, `swinunetr_flair`, `swinunetr_retfound`, `retsam` (`configs/benchmark/`) + nnU-Net | `idrid+ddr+fgadr` | 0, 1, 2 | 12 + 3 | `outputs/combined` |
| RETFound base LR (optional, not in the reported results) | `configs/retfound_baselr/` | `idrid`, `ddr`, `fgadr` | 0, 1, 2 | 9 | `outputs/retfound_baselr` |

Some runs hit non-finite (NaN) losses in fp16 and were trained in fp32. These are the only overrides beyond
run name, seed, training set and output folder:

| Runs | Extra overrides |
|---|---|
| `retsam` on `fgadr` and on `idrid+ddr+fgadr`, all seeds | `train.amp=false model.params.decoder_checkpointing=true` |
| `swinunetr_retsam` on `fgadr`, all seeds | `train.amp=false` |
| `swinunetr_swint` on `ddr`, seed 2 | `train.amp=false` |

All runs of the table except nnU-Net ([nnU-Net](#nnu-net)) and the optional base-LR ablation:

```bash
export OMP_NUM_THREADS=1
BENCHMARK="unet unetplusplus deeplabv3plus fpn segformer_mitb2 upernet_swint swinunetr_swint
           swinunetr_r50_imagenet swinunetr_vitl_imagenet swinunetr_flair swinunetr_retfound
           swinunetr_medsam swinunetr_retsam retsam"
FROZEN="swinunetr_flair_frozen swinunetr_medsam_frozen swinunetr_retfound_frozen swinunetr_retsam_frozen"
POOLED="segformer_mitb2 swinunetr_flair swinunetr_retfound retsam"

train_run() {  # CONFIG_DIR MODEL TRAINING_SET SEED OUTPUT_DIR [extra KEY=VALUE ...]
  local dir=$1 model=$2 ds=$3 seed=$4 out=$5; shift 5
  python scripts/train.py "configs/$dir/$model.yaml" --eval-available-only --set \
      "run_name=${model}__${ds}__s${seed}" "seed=$seed" \
      "data.train=[${ds//+/,}]" "data.val=[${ds//+/,}]" "output_dir=$out" "$@"
}
extra_overrides() {  # MODEL TRAINING_SET SEED -> the extra overrides of the table above
  case "$1 $2 $3" in
    "retsam fgadr "* | "retsam idrid+ddr+fgadr "*) echo train.amp=false model.params.decoder_checkpointing=true ;;
    "swinunetr_retsam fgadr "*) echo train.amp=false ;;
    "swinunetr_swint ddr 2") echo train.amp=false ;;
  esac
}

for seed in 0 1 2; do
  for ds in idrid ddr fgadr; do
    for m in $BENCHMARK; do train_run benchmark "$m" $ds $seed outputs/benchmark $(extra_overrides "$m" $ds $seed); done
    for m in $FROZEN; do train_run frozen_encoder "$m" $ds $seed outputs/frozen_encoder; done
  done
  for m in $POOLED; do
    train_run benchmark "$m" idrid+ddr+fgadr $seed outputs/combined $(extra_overrides "$m" idrid+ddr+fgadr $seed)
  done
done
# Optional: train_run retfound_baselr swinunetr_retfound_baselr <ds> <seed> outputs/retfound_baselr
```

The runs are independent: on a cluster, submit each `train_run` as its own GPU job. Job time limits we used
on one L40S: 4 h (IDRiD), 12 h (DDR), 24 h (FGADR and pooled; 40 h for pooled RetSAM). A run that is stopped
resumes from `last.pt` when its command is run again.

## Evaluation

After training, `train.py` evaluates `best.pt` on the test splits of IDRiD, DDR, FGADR and DIARETDB1 (those on
disk) into `<run>/eval/<dataset>_test/`. The reported results use the **final-epoch weights** (`last.pt`,
epoch 100), with thresholds selected again on the validation split for those weights, on all six test sets:

```bash
TESTS="idrid ddr fgadr diaretdb1 eophtha maples"
for m in $BENCHMARK; do
  python scripts/evaluate_runs.py outputs/benchmark --runs "${m}__*" --checkpoint last.pt --eval-dir final_epoch \
      --dataset $TESTS --splits test
done
python scripts/evaluate_runs.py outputs/frozen_encoder --checkpoint last.pt --eval-dir final_epoch \
    --dataset $TESTS --splits test
for m in $POOLED; do
  python scripts/evaluate_runs.py outputs/combined --runs "${m}__*" --checkpoint last.pt --eval-dir final_epoch \
      --dataset $TESTS --splits test
done

# Tidy CSVs in <outputs>/results_final_epoch/: summary_all.csv (run x test set x lesion), per_image_all.csv,
# seeds_mean_sd.csv (mean, sd and n over seeds) and runs_status.csv
for out in outputs/benchmark outputs/frozen_encoder outputs/combined; do
  python scripts/collect_results.py $out --eval-dir final_epoch
done
```

Each result folder holds `summary.csv`, `per_image.csv` and `histograms.npz`. Per lesion, AUPR is pooled
over all field-of-view pixels of the test set and computed from per-image histograms of the logits; every
result file records its `metric_version`, and `collect_results.py` never mixes versions. `evaluate_runs.py`
only evaluates what is missing or outdated, so it can be rerun safely. `scripts/evaluate.py` scores a single
checkpoint on any dataset and split (`--data-root` for data on another machine).

### Degraded test images

Five models (`segformer_mitb2`, `swinunetr_medsam`, `swinunetr_retfound`, `retsam` and nnU-Net) are also
scored on synthetically degraded copies of their own in-domain test images: defocus blur (`defocus`), light
transmission disturbance (`light`) and haze (`haze`) at three severities each, calibrated against an
image-quality grader
(`configs/quality/degradations.json`). Each run keeps exactly the thresholds of its clean `final_epoch`
evaluation:

```bash
for m in segformer_mitb2 swinunetr_medsam swinunetr_retfound retsam; do   # nnU-Net: the same in its environment
  for ds in idrid ddr fgadr; do
    python scripts/evaluate_runs.py outputs/benchmark --runs "${m}__${ds}__s*" --dataset $ds --splits test \
        --checkpoint last.pt --eval-dir degraded --thresholds-from final_epoch \
        --degradation all --degradations-file configs/quality/degradations.json
  done
done
python scripts/collect_results.py outputs/benchmark --eval-dir degraded
```

## nnU-Net

nnU-Net trains in its own framework with its defaults (2d configuration, 1000 epochs, its own augmentation) on
the same preprocessed 1024 px images and the same train/val split (fold 0), and is then imported and scored
with this code (`lesionbench/models/nnunet.py`). nnunetv2 needs an older timm than the other models, so it
gets its own environment on top of the conda one; run every nnU-Net command below in it.

```bash
python -m venv --system-site-packages "$NNUNET_VENV" && "$NNUNET_VENV/bin/pip" install nnunetv2==2.8.1
source "$NNUNET_VENV/bin/activate"
export NNUNET=/data/nnunet                                       # any folder
export nnUNet_raw=$NNUNET/raw nnUNet_preprocessed=$NNUNET/preprocessed
```

Dataset IDs: `idrid` 901 (`Dataset901_IDRiD`), `ddr` 902 (`Dataset902_DDR`), `fgadr` 903 (`Dataset903_FGADR`),
`idrid+ddr+fgadr` 904 (`Dataset904_Combined`). For IDRiD, seed 0:

```bash
# 1. Export our preprocessed train/val images, plan, and put our split in place as fold 0
python scripts/nnunet_export.py idrid --dataset-id 901 --out "$nnUNet_raw"
nnUNetv2_plan_and_preprocess -d 901 -c 2d --verify_dataset_integrity -npfp 16 -np 16
cp "$nnUNet_raw/Dataset901_IDRiD/splits_final.json" "$nnUNet_preprocessed/Dataset901_IDRiD/"

# 2. Train repeat 0 (12 CPUs). nnU-Net has no seed option: repeats 0-2 are independent trainings,
#    each in its own results folder. Add --c to continue from checkpoint_latest.pth.
export nnUNet_results=$NNUNET/results_s0 nnUNet_n_proc_DA=11
nnUNetv2_train 901 2d 0 -tr nnUNetTrainer

# 3. Import as a run (best.pt = checkpoint_best, last.pt = checkpoint_final; thresholds on our validation
#    split), then evaluate it like every other run
unset nnUNet_compile
python scripts/nnunet_import.py idrid --seed 0 --dataset-id 901 --nnunet-root "$NNUNET" --out outputs/benchmark
python scripts/evaluate_runs.py outputs/benchmark --runs nnunet__idrid__s0 --dataset idrid ddr fgadr diaretdb1 \
    --splits test
python scripts/evaluate_runs.py outputs/benchmark --runs nnunet__idrid__s0 --checkpoint last.pt \
    --eval-dir final_epoch --dataset idrid ddr fgadr diaretdb1 eophtha maples --splits test
```

The pooled runs use `idrid+ddr+fgadr` with ID 904 and `--out outputs/combined`. `nnunet_import.py` refuses a
training that did not finish or did not use the exported split.

## Repository layout

```
lesionbench/
    data/             lesion ontology, dataset adapters (sources/), splits, manifests, image I/O,
                      preprocessing, augmentation, synthetic degradations, PyTorch dataset
    models/           model registry: smp CNNs/transformers, ViT and Swin-UNETR with foundation-model encoders,
                      RetSAM, nnU-Net wrapper
    config.py         YAML experiment config (dotted --set overrides)
    engine.py         training loop, threshold selection, evaluation
    losses.py, metrics.py, results.py
    bootstrap.py, stats.py   bootstrap confidence intervals and statistics
configs/
    benchmark/        one config per model, shared protocol
    frozen_encoder/   frozen-encoder ablation
    retfound_baselr/  RETFound base-learning-rate ablation
    quality/          calibrated degradation severities
    smoke/            small CPU settings
data/manifests/       frozen splits
scripts/
    download_datasets.sh, rasterize_diaretdb1.py, build_manifests.py, visualize_samples.py   data
    extract_retsam_weights.py                                                                weights
    train.py, evaluate.py, evaluate_runs.py, collect_results.py                              runs, results
    nnunet_export.py, nnunet_import.py                                                       nnU-Net
```

## Adding a dataset

1. Subclass `DatasetSource` in `lesionbench/data/sources/<name>.py`: set `name`, `dirname`, `lesions` and
   implement `_index`, documenting the expected layout in the docstring.
2. Register it in `lesionbench/data/sources/__init__.py`.
3. Write its manifest with `python scripts/build_manifests.py --data-root "$DATA" --datasets <name>`, check it
   with `visualize_samples.py` and commit it.

## Origin

Restructured from the retinal vessel benchmark *Benchmarking Retinal Blood Vessel Segmentation Models for
Cross-Dataset and Cross-Disease Generalization* ([berenslab/Retinal-Vessel-Segmentation-Benchmark](https://github.com/berenslab/Retinal-Vessel-Segmentation-Benchmark));
the vessel code is available at commit `3140a0a`.
