# Retinal Lesion Segmentation Benchmark

A controlled benchmark of deep segmentation models for diabetic-retinopathy lesions (microaneurysms,
haemorrhages, hard and soft exudates) in colour fundus images, focused on **cross-dataset generalisation**:
how well models transfer to a new site, why they fail, and how much local annotation fixes it.

The study design is in [docs/EXPERIMENTAL_PLAN.md](docs/EXPERIMENTAL_PLAN.md); dataset access, layouts and
lesion mapping are in [docs/DATASETS.md](docs/DATASETS.md).

> Status: Phase 2. Data layer, models, training and evaluation are in place and smoke-tested on CPU;
> full-scale runs are done on a GPU machine (see [Running on a new machine](#running-on-a-new-machine-gpu)).

## Setup

```bash
conda create -n lesionbench python=3.10 && conda activate lesionbench
pip install -e ".[dev]"
pytest
```

## Data

```bash
bash scripts/download_datasets.sh data/raw            # IDRiD, DDR, DIARETDB1
# FGADR, e-ophtha and MAPLES-DR need forms: see data/raw/MANUAL_ACCESS.md
python scripts/build_manifests.py --data-root data/raw
python scripts/visualize_samples.py --manifest data/manifests/idrid.csv --data-root data/raw --out outputs/idrid.png
```

Loading data for training:

```python
from lesionbench.data import (
    CORE_LESIONS, FundusPreprocessor, LesionSegmentationDataset, build_train_augmentation, load_records,
)

records = load_records("data/manifests", ["idrid", "ddr"], splits=["train"])
dataset = LesionSegmentationDataset(
    records, data_root="data/raw", lesions=CORE_LESIONS,
    preprocessor=FundusPreprocessor(size=1024), augmentation=build_train_augmentation(),
)
item = dataset[0]  # image [3,S,S], mask [4,S,S], valid [4], fov [1,S,S], sample_id
```

`valid` marks which lesion channels the sample's dataset actually annotates. Losses and metrics must ignore
channels where it is False.

## Running on a new machine (GPU)

Code, data and pretrained weights are kept separate. Only the code is in git. Datasets and weights live in
folders of your choice on the GPU machine, and **no absolute path is hard-coded anywhere**: every path in the
configs (`data.root`, `data.manifests`, `model.encoder_weights`, `output_dir`) is relative to the directory
you launch from (the repository root), and you can override any of them on the command line.

### 1. Code and environment

```bash
git clone <repo-url> lesionbench && cd lesionbench
conda create -n lesionbench python=3.10 -y && conda activate lesionbench
# Install the CUDA build of PyTorch that matches the driver first (see pytorch.org), e.g.:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[dev]"
pytest                                   # synthetic data only, no datasets needed
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 2. Data (outside the repository)

Put the raw datasets in any folder, e.g. `/data/retina` (below: `$DATA`). The folder names directly under it
must be the ones the dataset adapters expect:

```
$DATA/
    IDRiD/idrid/A. Segmentation/...
    DDR/DDR-dataset/lesion_segmentation/...
    DiaRetDB1/ddb1_fundusimages/, ddb1_groundtruth/    # after rasterize_diaretdb1.py, see below
    FGADR/Seg-set/...                                  # rename the extracted archive to FGADR
```

Either download fresh, or copy the existing `data/raw/` from the old machine (`rsync -a old:.../data/raw/ $DATA/`).

```bash
export DATA=/data/retina                                  # your choice; not stored anywhere in the code
bash scripts/download_datasets.sh "$DATA"                 # IDRiD, DDR, DIARETDB1 (FGADR etc.: $DATA/MANUAL_ACCESS.md)
python scripts/rasterize_diaretdb1.py --dataset-dir "$DATA/DiaRetDB1"
```

The manifests in `data/manifests/` are committed and store paths **relative to the data root**, so they work
unchanged on any machine with the layout above. That keeps the train/val/test splits frozen. Rebuild them
(`python scripts/build_manifests.py --data-root "$DATA"`) only when adding a dataset, and commit the result.

Point the code at the data in one of two ways:

```bash
# (a) per run, on the command line
python scripts/train.py configs/smoke/unet_idrid.yaml --set data.root="$DATA"

# (b) once, with a symlink, so the configs' default `data/raw` resolves (data/ is git-ignored)
ln -s "$DATA" data/raw
```

### 3. Pretrained weights (outside the repository)

The foundation-model encoders load local files. Put them in any folder (below: `$WEIGHTS`) with this layout:

```
$WEIGHTS/
    retfound/RETFound_cfp_weights.pth     # RETFound (gated, Hugging Face)
    medsam/pytorch_model.bin              # huggingface.co/wanglab/medsam-vit-base
    flair/model.safetensors               # huggingface.co/jusiro2/FLAIR
```

The configs refer to them as `weights/...`. Either `ln -s "$WEIGHTS" weights`, or override per run with
`--set model.encoder_weights="$WEIGHTS/retfound/RETFound_cfp_weights.pth"`. ImageNet encoders (`imagenet`)
download automatically into the torch/timm cache.

### 4. Train and evaluate

```bash
# outputs go to <output_dir>/<run_name>/ (default ./outputs; also git-ignored)
python scripts/train.py configs/smoke/unet_idrid.yaml \
    --set data.root="$DATA" output_dir=/scratch/lesionbench/outputs \
          data.image_size=1024 data.max_train_samples=null data.max_val_samples=null \
          data.num_workers=8 train.epochs=100 train.batch_size=4

python scripts/evaluate.py /scratch/lesionbench/outputs/smoke_unet_idrid/best.pt \
    --dataset diaretdb1 --splits test --data-root "$DATA"
```

`train.device: auto` picks the GPU, and AMP is enabled on CUDA. The configs in `configs/smoke/` are CPU
smoke settings (512 px, 8/4 images, 2 epochs, frozen ViT encoders), so for real runs override them as above or copy them
to a new `configs/<name>/` folder. For foundation models also set `model.params.freeze_encoder=false`.
A checkpoint records the data root it was trained with, so pass `--data-root` to `evaluate.py` when you
evaluate on a different machine.

## Running the benchmark on the UCT HPC (SLURM)

Everything cluster-specific lives in `slurm/`; paths, accounts and the conda env are set in `slurm/env.sh`
(data, weights and outputs under `/scratch/$USER/Retina-Lesion-Segmentation/` by default; override any
`LB_*` variable before sourcing it).

```bash
bash slurm/setup_env.sh                       # once: conda env, data/raw + weights symlinks, weight caches
source slurm/env.sh                           # paths + activate the env (every new shell)

# One run by hand (normally done by the feeder below)
sbatch --job-name=unet__idrid__s0 --output="$LB_LOGS/%x_%j.out" --time=04:00:00 \
    slurm/train.sbatch configs/benchmark/unet.yaml idrid 0

# The full benchmark: 12 models x {IDRiD, DDR, FGADR} x 3 seeds = 108 runs (runs/benchmark.tsv)
bash slurm/submit_runs.sh runs/benchmark.tsv --dry-run      # what would be submitted
bash slurm/submit_runs.sh runs/benchmark.tsv                # fill the queue; it then feeds itself
nohup bash slurm/submit_runs.sh runs/benchmark.tsv --watch > "$LB_LOGS/watch.log" 2>&1 &   # optional backstop

# Progress and results (tidy CSVs + mean/sd over seeds) in $LB_OUT/results/
squeue --me
python scripts/collect_results.py "$LB_OUT" --runlist runs/benchmark.tsv
```

- **Configs.** `configs/benchmark/<model>.yaml` hold one model each and the shared protocol (1024 px,
  100 epochs, batch 4, AdamW 3e-4, BCE+Dice). The training set, seed and run name
  (`<model>__<dataset>__s<seed>`) are set by `slurm/train.sbatch`. Each run is evaluated on the test split of
  every dataset that is on disk.
- **Queue.** The `l40sfree` account allows 25 submitted (16 running) jobs per user and 2 days per job, far
  fewer than 108 runs. `submit_runs.sh` keeps up to 20 runs queued and skips runs that are finished or already
  queued. Every job it submits runs one more pass when it ends, so each finished run frees its slot for the
  next one, and a failed run is resubmitted (up to 3 attempts in total). Only a job killed outright, e.g. at its
  time limit, cannot do this; the next pass from any other job, a `--watch` loop or `slurm/feeder.sbatch`
  (1 CPU on `ada`; it can wait for days when the `maths` account's 200-CPU group limit is in use) picks it up.
  A lock directory stops concurrent passes from double-submitting a run, and a duplicate job exits at once.
- **Resume.** A resubmitted run continues from `last.pt` (saved every 20 min). Its config must be unchanged;
  `scripts/train.py --overwrite` retrains from scratch. A finished run has a `DONE` file and is never
  retrained by accident.
- **Provenance.** `env.json` in every run folder records the git commit (and whether the tree was dirty),
  library versions, GPU and SLURM job of each training session. Commit before submitting.
- **Late test sets.** `python scripts/evaluate_runs.py "$LB_OUT" --dataset diaretdb1 --splits test`
  evaluates every finished run on a dataset that arrived after training.
- **Metric version.** Metrics are computed from per-image histograms of *logits* (0.01 wide on [-50, 50];
  `lesionbench/metrics.py`). Version 1 binned *probabilities* into 1000 equal-width bins, which tied every pixel
  with p < 0.001 (or p ≥ 0.999) and lost its ranking: lesions a model scored near zero got AUPR = prevalence,
  and AUPR read low elsewhere. Every result file records `metric_version`; `collect_results.py` never pools
  versions, and a run cannot resume from a `last.pt` of another version. Upgrade finished runs with
  `python scripts/evaluate_runs.py "$LB_OUT" --dataset idrid ddr fgadr diaretdb1 --splits test --upgrade-metric`
  (old results move to `eval_v1_probbins/`; thresholds are re-selected on each run's validation set). The
  checkpoint each run kept was still chosen with the version 1 metric; only retraining changes that.
- **Sizing.** `python scripts/profile_models.py configs/benchmark/*.yaml` gives peak GPU memory and seconds
  per step at the configured resolution and batch size (all 12 fit on an L40S at 1024 px, batch 4: ≤20 GB).

## Repository layout

```
lesionbench/data/
    lesions.py        canonical lesion ontology
    records.py        SampleRecord: one image + masks, dataset-agnostic
    sources/          one adapter per raw dataset (the only dataset-specific code)
    splits.py         deterministic, stratified split assignment
    manifest.py       CSV manifests (frozen splits, portable relative paths)
    io.py             image and mask reading
    preprocess.py     FOV crop, square pad, resize
    augment.py        training augmentation
    dataset.py        PyTorch dataset
lesionbench/models/   model registry: smp CNNs/transformers, ViT segmenter, Swin-UNETR (FM encoders)
lesionbench/config.py YAML experiment config (dotted --set overrides)
lesionbench/engine.py training loop, threshold selection, evaluation
lesionbench/losses.py, metrics.py
configs/              experiment configs (configs/smoke/: CPU smoke tests)
scripts/              download, manifest building, visual checks, train.py, evaluate.py
data/manifests/       committed manifests
docs/                 experimental plan, dataset documentation
tests/                unit tests on synthetic dataset layouts
```

## Adding a dataset

1. Subclass `DatasetSource` in `lesionbench/data/sources/<name>.py`: set `name`, `dirname`, `lesions` and
   implement `_index`, documenting the expected layout in the docstring.
2. Register it in `lesionbench/data/sources/__init__.py`.
3. Add a fake-layout builder to `tests/fake_datasets.py`, plus tests for its split and lesion mapping.

## Origin

Restructured from the retinal vessel benchmark *Benchmarking Retinal Blood Vessel Segmentation Models for
Cross-Dataset and Cross-Disease Generalization* ([berenslab/Retinal-Vessel-Segmentation-Benchmark](https://github.com/berenslab/Retinal-Vessel-Segmentation-Benchmark));
the vessel code is available at commit `3140a0a`.
