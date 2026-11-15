# Datasets

All raw datasets live under one **data root** (default `data/raw/`, git-ignored), one folder per dataset.
The folder names below are what the loaders expect. Inside each folder, wrapper directories added by
archives or mirrors are fine: the loaders search for the marker folder recursively.

| Folder | Registry name | Access | Lesions | Split used |
|---|---|---|---|---|
| `IDRiD/` | `idrid` | script (torrent) | MA HE EX SE | official train/test, 20% of train → val |
| `DDR/` | `ddr` | script (Google Drive) | MA HE EX SE | official train/valid/test |
| `DiaRetDB1/` | `diaretdb1` | script | MA HE EX SE | official train/test lists |
| `FGADR/` | `fgadr` | agreement by email | MA HE EX SE IRMA NV | none official: 60/20/20, stratified by DR grade |
| `e-ophtha/` | `eophtha` | registration form | EX *or* MA per image | all test (external) |
| `MAPLES-DR/` | `maples` | annotations public, MESSIDOR images by form | MA HE EX SE NV | official train/test |

## Workflow

```bash
# 1. Download what can be scripted; read data/raw/MANUAL_ACCESS.md for the rest
bash scripts/download_datasets.sh data/raw

# 1b. DIARETDB1 v2.1 ships XML annotations only: rasterise them into agreement maps
python scripts/rasterize_diaretdb1.py --dataset-dir data/raw/DiaRetDB1

# 2. Index everything that is present and write data/manifests/<dataset>.csv
python scripts/build_manifests.py --data-root data/raw

# 3. Check each new dataset visually
python scripts/visualize_samples.py --manifest data/manifests/idrid.csv \
    --data-root data/raw --out outputs/checks/idrid.png
```

Commit the manifests: they freeze the splits for everyone. Splits that are drawn rather than official use
`SplitPolicy(val_fraction=0.2, test_fraction=0.2, seed=2027)`. Changing these values changes the benchmark.

## Lesion mapping

| Canonical | IDRiD | DDR | FGADR | DIARETDB1 | e-ophtha | MAPLES-DR |
|---|---|---|---|---|---|---|
| MA | `1. Microaneurysms` | `MA` | `Microaneurysms_Masks` | `redsmalldots` | `e_optha_MA` | `microaneurysms` |
| HE | `2. Haemorrhages` | `HE` | `Hemohedge_Masks` | `haemorrhages` | – | `hemorrhages` |
| EX | `3. Hard Exudates` | `EX` | `HardExudate_Masks` | `hardexudates` | `e_optha_EX` | `exudates` |
| SE | `4. Soft Exudates` | `SE` | `SoftExudate_Masks` | `softexudates` | – | `cotton_wool_spots` |
| IRMA | – | – | `IRMA_Masks` | – | – | – |
| NV | – | – | `Neovascularization_Masks` | – | – | `neovascularization` |

"–" means **not annotated**: the sample's `valid` flag is False for that lesion and it must be ignored. That is
different from **annotated but absent** (no lesion of that type in the image), which gives an all-zero mask
with `valid=True`.

## Expected layouts

The authoritative description is the docstring of each class in `lesionbench/data/sources/`. Summary:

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

### MAPLES-DR export

MAPLES-DR ships annotations only. With a local MESSIDOR copy, use the
[`maples-dr`](https://github.com/LIV4D/MAPLES-DR) package to export images and masks into
`MAPLES-DR/{train,test}/<biomarker>/`. Adjust `MaplesDR._LESION_DIRS` if the exported folder names differ.

## Not yet verified on real data

The loaders were written from the published layouts and tested on synthetic copies (`tests/fake_datasets.py`).
After each download, run `build_manifests.py` and `visualize_samples.py` and check:

- IDRiD: mask colour channel and `_XX.tif` suffixes
- DDR: `label/` vs `segmentation label/`, mask suffix `.tif`
- FGADR: folder names (including the `Hemohedge` spelling) and the grading CSV format
- DIARETDB1: location of the split lists and **grey-level encoding of the consensus maps**
- e-ophtha: MA annotation file suffix
- MAPLES-DR: exported folder names
