"""Write result tables as a compilable LaTeX document.

``--table in-domain`` (default): one table per dataset. For each dataset, the models trained on its training
split are scored on its test split. Per lesion: AUPR pooled over all field-of-view pixels of the test set,
and IoU and Dice pooled likewise at the per-lesion threshold chosen on the validation set (maximum Dice),
each averaged over seeds; mAUPR, mIoU and mDice average the four lesions. The best value in each column (as
printed, 3 decimals) is bold.

``--table encoder-ablation``: one table of the Swin-UNETR encoder-adaptation runs (``ENCODER_ABLATION``:
fine-tuned as in the benchmark, frozen, RETFound at the base learning rate). Per row: trainable parameters,
in-domain mAUPR on each dataset, and cross-dataset mAUPR (the mean over the nine pairs of training set and
other test set, DIARETDB1 included), each as mean and standard deviation over seeds. The best value per
encoder and column is bold. Rows without runs are skipped (with a note), so the table can be made before
every ablation has run; a run without every test result is an error.

``--table ood``: per-lesion AUPR / IoU / Dice and their lesion mean on each external test set no model was
trained on (``OOD_DATASETS``: e-ophtha, which annotates EX and MA only, and DIARETDB1); rows are training
set x model. ``--table summary``: every metric of the evaluator except pixel accuracy (``SUMMARY_METRICS``),
averaged over the test set's lesions, in-domain and on each external test set; a lesion whose metric is
undefined (image AUROC when every test image contains the lesion) is left out of the mean and the cell is
marked with a dagger. ``--table all``: the in-domain tables, the in-domain summary, ``ood`` and the external
summaries in one document. In these tables the best mean is bold per training set.

``--sd`` puts mean +- standard deviation over seeds in every cell (for a lesion mean, the sd of the per-seed
means) and sets each table on a landscape page; ``--models frozen`` shows the frozen-encoder runs
(``FROZEN_GROUPS``) instead of the benchmark models; ``--text FILE`` also writes the tables as plain text
with the same numbers. These options build the in-domain tables with the same code as ``ood`` / ``summary``;
without them the in-domain and encoder-ablation tables are unchanged.

Reads one or more ``summary_all.csv`` from scripts/collect_results.py (several are combined, e.g. the
benchmark and an ablation folder) and refuses rows of another metric version, and any (model, training set,
test set, seed, lesion) that appears twice. ``--checkpoint`` says which weights the results come from and
goes into the captions and labels: ``best`` (default; the checkpoint with the highest mean validation AUPR,
from ``results/``) or ``final`` (final-epoch weights from
``evaluate_runs.py --checkpoint last.pt --eval-dir final_epoch``; every row must share one epoch). The header
comment states the metric version the checkpoints were selected with, read from the rows.

Examples:
    python scripts/make_latex_tables.py "$LB_OUT/results/summary_all.csv" \
        -o "$LB_OUT/results/results_tables.tex"
    python scripts/make_latex_tables.py "$LB_OUT/results_final_epoch/summary_all.csv" --checkpoint final \
        -o "$LB_OUT/results_final_epoch/results_tables.tex"
    python scripts/make_latex_tables.py --table encoder-ablation --checkpoint final \
        outputs/benchmark/results_final_epoch/summary_all.csv \
        outputs/frozen_encoder/results_final_epoch/summary_all.csv -o encoder_ablation_table.tex
    python scripts/make_latex_tables.py "$LB_OUT/results_final_epoch/summary_all.csv" --checkpoint final \
        --table all --sd -o tables_all_models.tex --text tables_all_models.txt
    python scripts/make_latex_tables.py outputs/frozen_encoder/results_final_epoch/summary_all.csv \
        --checkpoint final --table all --sd --models frozen -o tables_frozen.tex --text tables_frozen.txt
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from lesionbench.metrics import METRIC_VERSION

#: (run-name prefix, label) in table order; a rule separates the groups.
MODEL_GROUPS = [
    [
        ("unet", "U-Net (ResNet-50)"),
        ("unetplusplus", "U-Net++ (ResNet-50)"),
        ("deeplabv3plus", "DeepLabV3+ (ResNet-50)"),
        ("fpn", "FPN (ResNet-50)"),
    ],
    [
        ("segformer_mitb2", "SegFormer (MiT-B2)"),
        ("upernet_swint", "UPerNet (Swin-T)"),
    ],
    [
        ("swinunetr_swint", "SwinUNETR (Swin-T, ImageNet)"),
        ("swinunetr_r50_imagenet", "SwinUNETR (ResNet-50, ImageNet)"),
        ("swinunetr_flair", "SwinUNETR (ResNet-50, FLAIR)"),
        ("swinunetr_vitl_imagenet", "SwinUNETR (ViT-L, ImageNet)"),
        ("swinunetr_retfound", "SwinUNETR (ViT-L, RETFound)"),
        ("swinunetr_medsam", "SwinUNETR (ViT-B, MedSAM)"),
    ],
]
#: --table encoder-ablation: (encoder, rows) blocks; a row is (run-name prefix, how the encoder was trained,
#: trainable parameters in millions as logged in train.log). A rule separates the encoders.
ENCODER_ABLATION = [
    ("FLAIR ResNet-50", [
        ("swinunetr_flair", "fine-tuned (base rate)", 58.8),
        ("swinunetr_flair_frozen", "frozen", 35.3),
    ]),
    ("MedSAM ViT-B", [
        ("swinunetr_medsam", r"fine-tuned ($0.1\times$ rate, LLRD 0.75)", 114.1),
        ("swinunetr_medsam_frozen", "frozen", 24.4),
    ]),
    ("RETFound ViT-L", [
        ("swinunetr_retfound", r"fine-tuned ($0.1\times$ rate, LLRD 0.75)", 335.6),
        ("swinunetr_retfound_baselr", "fine-tuned (base rate)", 335.6),
        ("swinunetr_retfound_frozen", "frozen", 28.3),
    ]),
]  # fmt: skip
DATASETS = [("idrid", "IDRiD"), ("ddr", "DDR"), ("fgadr", "FGADR")]
TEST_DATASETS = ["idrid", "ddr", "fgadr", "diaretdb1"]  # every test set of the encoder-ablation table
LESIONS = ["EX", "HE", "SE", "MA"]  # column order
METRICS = [("aupr", "AUPR", "mAUPR"), ("iou", "IoU", "mIoU"), ("dice", "Dice", "mDice")]
LESION_NAMES = "EX: hard exudates, HE: haemorrhages, SE: soft exudates, MA: microaneurysms"

#: --models frozen: the frozen-encoder runs (outputs/frozen_encoder), in the order of the benchmark groups.
FROZEN_GROUPS = [
    [
        ("swinunetr_flair_frozen", "SwinUNETR (ResNet-50, FLAIR, frozen)"),
        ("swinunetr_retfound_frozen", "SwinUNETR (ViT-L, RETFound, frozen)"),
        ("swinunetr_medsam_frozen", "SwinUNETR (ViT-B, MedSAM, frozen)"),
    ],
]
MODEL_SETS = {"benchmark": MODEL_GROUPS, "frozen": FROZEN_GROUPS}
#: External test sets no model is trained on: (dataset, label, lesions it annotates in column order).
#: e-ophtha annotates each image for one lesion only (its EX or MA subset), so it scores EX and MA.
OOD_DATASETS = [("eophtha", "e-ophtha", ["EX", "MA"]), ("diaretdb1", "DIARETDB1", LESIONS)]
TEST_LESIONS = {**{dataset: LESIONS for dataset, _ in DATASETS}, **{d: les for d, _, les in OOD_DATASETS}}
#: --table summary: every metric of the evaluator except pixel accuracy (dominated by background), as
#: (summary.csv column, header).
SUMMARY_METRICS = [
    ("aupr", "AUPR"), ("dice", "Dice"), ("iou", "IoU"), ("sensitivity", "Sens."), ("specificity", "Spec."),
    ("roc_auc", "ROC-AUC"), ("dice_mean_image", "Dice/img"), ("aupr_mean_image", "AUPR/img"),
    ("image_auroc", "Img AUROC"),
]  # fmt: skip


def load_all(paths: list[Path]) -> dict[tuple[str, str, str, str], dict[str, dict]]:
    """``(model, training set, test set, seed) -> lesion -> summary row`` for every test result."""
    runs: dict[tuple[str, str, str, str], dict[str, dict]] = defaultdict(dict)
    for path in paths:
        with path.open(newline="") as file:
            for row in csv.DictReader(file):
                version = int(row.get("metric_version") or 1)
                if version != METRIC_VERSION:
                    raise SystemExit(
                        f"{path} has metric version {version} rows; tables need {METRIC_VERSION}"
                    )
                if row["eval_split"] == "test":
                    key = (row["model"], row["train_datasets"], row["eval_dataset"], row["seed"])
                    if row["lesion"] in runs[key]:
                        raise SystemExit(
                            f"{path}: {key} {row['lesion']} appears twice (two experiments mixed?)"
                        )
                    runs[key][row["lesion"]] = row
    return runs


def in_domain(runs: dict[tuple[str, str, str, str], dict[str, dict]]) -> dict[tuple[str, str, str], dict]:
    """``(model, dataset, seed) -> lesion -> summary row`` for in-domain test results."""
    return {(model, test, seed): rows for (model, train, test, seed), rows in runs.items() if train == test}


def checkpoint_provenance(runs, checkpoint: str) -> tuple[str, str, list[str]]:
    """Caption phrase, label prefix and header comment lines for the weights the results come from."""
    rows = [row for lesions in runs.values() for row in lesions.values()]
    selected_with = sorted({row.get("checkpoint_metric_version") or "1" for row in rows})
    sources = sorted({row.get("threshold_source") or "checkpoint" for row in rows})
    thresholds = f"% Thresholds: {', '.join(sources)} (picked on the validation set, maximum Dice)."
    if checkpoint == "final":
        epochs = sorted({int(row["checkpoint_epoch"]) for row in rows})
        if len(epochs) != 1:
            raise SystemExit(f"--checkpoint final needs one shared epoch; the rows come from epochs {epochs}")
        phrase = f"each scored with its final-epoch weights (epoch {epochs[0]}, no epoch selection)"
        comment = f"% Checkpoints: final-epoch weights (epoch {epochs[0]}) of every run; no epoch selection."
        return phrase, "tab:results-final-", [comment, thresholds]
    phrase = "each scored with its checkpoint of highest mean validation AUPR"
    versions = " and ".join(selected_with)
    comment = [
        f"% Checkpoints: highest mean validation AUPR during training, computed with metric version "
        f"{versions}.",
        thresholds,
    ]
    if selected_with != [str(METRIC_VERSION)]:
        comment.append("% Only retraining re-selects them with the current metric (README: Metric version).")
    return phrase, "tab:results-", comment


def dataset_table(runs, dataset: str, label: str, checkpoint_phrase: str, label_prefix: str) -> str:
    known = [model for group in MODEL_GROUPS for model, _ in group]
    present = {model for model, d, _ in runs if d == dataset}
    unknown = present - set(known)
    if unknown:
        raise SystemExit(f"no label for models {sorted(unknown)}; add them to MODEL_GROUPS")

    # values[model] = list of 15 numbers in column order; seeds[model] = number of runs
    values, seeds, n_images = {}, {}, None
    for model in known:
        model_runs = [lesions for (m, d, _), lesions in runs.items() if m == model and d == dataset]
        model_runs = [lesions for lesions in model_runs if all(les in lesions for les in LESIONS)]
        if not model_runs:
            continue
        seeds[model] = len(model_runs)
        n_images = n_images or int(model_runs[0]["EX"]["n_images"])
        row = []
        for metric, _, _ in METRICS:
            per_run_mean = [statistics.mean(float(r[les][metric]) for les in LESIONS) for r in model_runs]
            row.append(statistics.mean(per_run_mean))
            row += [statistics.mean(float(r[les][metric]) for r in model_runs) for les in LESIONS]
        values[model] = row
    if not values:
        raise SystemExit(f"no in-domain test results for {dataset}")

    printed = {model: [f"{v:.3f}" for v in row] for model, row in values.items()}
    best = [max(float(cells[i]) for cells in printed.values()) for i in range(len(METRICS) * 5)]
    most_seeds = max(seeds.values())

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{In-domain lesion segmentation on the {label} test set ({n_images} images): models "
        rf"trained on the {label} training split, {checkpoint_phrase}, mean over {most_seeds} seeds. "
        r"AUPR is pooled over all "
        r"field-of-view pixels of the test set; IoU and Dice are pooled likewise at the per-lesion threshold "
        r"chosen on the validation set (maximum Dice). mAUPR, mIoU and mDice average the four lesions "
        rf"({LESION_NAMES}). Best value in each column in bold."
        + (
            r" $^\dagger$Mean over fewer seeds (number in brackets)."
            if any(n < most_seeds for n in seeds.values())
            else ""
        )
        + "}",
        rf"\label{{{label_prefix}{dataset}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l" + " ccccc" * len(METRICS) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{5}}{{c}}{{{name}}}" for _, name, _ in METRICS) + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 5 * i}-{6 + 5 * i}}}" for i in range(len(METRICS))),
        "Method & " + " & ".join(" & ".join([mean, *LESIONS]) for _, _, mean in METRICS) + r" \\",
        r"\midrule",
    ]
    groups = [[(m, name) for m, name in group if m in values] for group in MODEL_GROUPS]
    for g, group in enumerate(g for g in groups if g):
        if g:
            lines.append(r"\midrule")
        for model, name in group:
            if seeds[model] < most_seeds:
                name += rf"$^\dagger$ ({seeds[model]})"
            cells = [
                rf"\textbf{{{cell}}}" if float(cell) == best[i] else cell
                for i, cell in enumerate(printed[model])
            ]
            lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


def ablation_rows(runs) -> dict[str, list]:
    """Run-name prefix -> per-seed values: in-domain mAUPR per dataset, then cross-dataset mAUPR.

    Prefixes without runs are left out. A seed must have all four lesions on every test set for every
    training set, so that each column of a row averages the same runs.
    """
    values = {}
    for _, rows in ENCODER_ABLATION:
        for prefix, _, _ in rows:
            seeds = sorted({seed for model, _, _, seed in runs if model == prefix}, key=int)
            per_seed = []
            for seed in seeds:
                maupr = {}
                for train, _ in DATASETS:
                    for test in TEST_DATASETS:
                        lesions = runs.get((prefix, train, test, seed), {})
                        if not all(les in lesions for les in LESIONS):
                            raise SystemExit(
                                f"{prefix} seed {seed}: incomplete {test} results for training on {train}"
                            )
                        maupr[train, test] = statistics.mean(float(lesions[les]["aupr"]) for les in LESIONS)
                cross = [v for (train, test), v in maupr.items() if train != test]
                per_seed.append([maupr[d, d] for d, _ in DATASETS] + [statistics.mean(cross)])
            if per_seed:
                values[prefix] = per_seed
    return values


def ablation_table(runs, checkpoint_phrase: str, label: str) -> str:
    values = ablation_rows(runs)
    most_seeds = max(len(v) for v in values.values())

    def cell(per_seed: list[list[float]], column: int, bold: bool) -> str:
        numbers = [run[column] for run in per_seed]
        mean = f"{statistics.mean(numbers):.3f}"
        mean = rf"\textbf{{{mean}}}" if bold else mean
        if len(numbers) < 2:
            return mean
        return mean + rf"{{\scriptsize$\pm${statistics.stdev(numbers):.3f}}}"

    n_columns = len(DATASETS) + 1
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Encoder adaptation on the shared Swin-UNETR decoder: each encoder fine-tuned as in the "
        r"benchmark or frozen (only the decoder and, for the ViTs, the feature upsampling blocks train)"
        + (
            ", and RETFound fine-tuned at the base learning rate"
            if "swinunetr_retfound_baselr" in values
            else ""
        )
        + rf"; {checkpoint_phrase}, mean {{\scriptsize$\pm$ standard deviation}} over {most_seeds} seeds. "
        r"In-domain: mAUPR (AUPR pooled over all field-of-view pixels of the test set, averaged over EX, HE, "
        r"SE and MA) of models trained and tested on the same dataset. Cross-dataset: mAUPR on the other "
        r"test sets (of IDRiD, DDR, FGADR and DIARETDB1), averaged over the nine pairs of training set and "
        r"other test set. The benchmark trained the ViT encoders at $0.1\times$ the base learning rate "
        r"($3\times10^{-4}$) with layer-wise learning-rate decay (LLRD) of 0.75, and the other encoders at "
        r"the base rate. Trainable parameters include the decoder. Best value per encoder in bold."
        + (
            r" $^\dagger$Mean over fewer seeds (number in brackets)."
            if any(len(v) < most_seeds for v in values.values())
            else ""
        )
        + "}",
        rf"\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llr" + "c" * n_columns + "}",
        r"\toprule",
        rf" & & & \multicolumn{{{len(DATASETS)}}}{{c}}{{In-domain mAUPR}} & Cross-dataset \\",
        rf"\cmidrule(lr){{4-{3 + len(DATASETS)}}}",
        "Encoder & Encoder training & Trainable (M) & "
        + " & ".join(name for _, name in DATASETS)
        + r" & mAUPR \\",
        r"\midrule",
    ]
    blocks = [(encoder, [r for r in rows if r[0] in values]) for encoder, rows in ENCODER_ABLATION]
    for b, (encoder, rows) in enumerate((encoder, rows) for encoder, rows in blocks if rows):
        if b:
            lines.append(r"\midrule")
        printed = {prefix: [f"{statistics.mean(r[c] for r in values[prefix]):.3f}" for c in range(n_columns)]
                   for prefix, _, _ in rows}  # fmt: skip
        best = [max(float(printed[prefix][c]) for prefix, _, _ in rows) for c in range(n_columns)]
        for i, (prefix, training, params) in enumerate(rows):
            if len(values[prefix]) < most_seeds:
                training += rf"$^\dagger$ ({len(values[prefix])})"
            cells = [
                cell(values[prefix], c, bold=len(rows) > 1 and float(printed[prefix][c]) == best[c])
                for c in range(n_columns)
            ]
            lines.append(
                f"{encoder if i == 0 else ''} & {training} & {params:.1f} & " + " & ".join(cells) + r" \\"
            )
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------
# Tables with standard deviations, external test sets and all metrics (--sd, --models, ood, summary, all).
# They are built once as a Table and rendered as LaTeX or plain text, so both show the same numbers.
# ---------------------------------------------------------------------------------------------------------

DATASET_LABELS = {**dict(DATASETS), **{dataset: label for dataset, label, _ in OOD_DATASETS}}


def number(row: dict, metric: str) -> float:
    """A summary.csv value; empty or 'nan' is NaN (an undefined metric). A missing column is an error."""
    if metric not in row:
        raise SystemExit(f"summary rows have no {metric!r} column (collected with an older collect_results.py?)")
    try:
        return float(row[metric])
    except (TypeError, ValueError):
        return math.nan


@dataclass
class Cell:
    """One table cell: the run-level values of the seeds (finite values only)."""

    values: list[float]
    partial: bool = False  # the metric was undefined for some lesion or seed, which the mean leaves out
    bold: bool = False

    def mean(self) -> str:
        return f"{statistics.mean(self.values):.3f}" if self.values else ""

    def sd(self) -> str:
        return f"{statistics.stdev(self.values):.3f}" if len(self.values) > 1 else ""


@dataclass
class Row:
    stub: list[str]
    cells: list[Cell]
    n_runs: int
    block: int = 0  # the best mean of a column is bold within its block (one training set)
    rule: bool = False  # a rule above this row


@dataclass
class Table:
    title: str  # plain text
    caption: str  # LaTeX
    label: str
    stub_headers: list[str]
    groups: list[tuple[str, int]]  # headers over the value columns: (header, number of columns)
    columns: list[str]
    rows: list[Row]
    notes: list[str] = field(default_factory=list)  # plain text; the caption says the same in LaTeX


def seed_runs(runs, model: str, train: str, test: str) -> list[dict[str, dict]]:
    """Lesion rows of each seed of (model, training set, test set), in seed order. Every seed must have every
    lesion its test set annotates, so that all columns of a row average the same runs."""
    found = sorted(
        ((seed, lesions) for (m, tr, te, seed), lesions in runs.items() if (m, tr, te) == (model, train, test)),
        key=lambda item: int(item[0]),
    )
    for seed, lesions in found:
        missing = [lesion for lesion in TEST_LESIONS[test] if lesion not in lesions]
        if missing:
            raise SystemExit(f"{model} seed {seed}: no {'/'.join(missing)} results on {test} (trained on {train})")
    return [lesions for _, lesions in found]


def make_cell(seeds: list[dict[str, dict]], metric: str, lesions: list[str]) -> Cell:
    """Per seed, the metric of one lesion (``lesions`` of length 1) or its mean over ``lesions``.

    A lesion whose metric is undefined (NaN, e.g. image AUROC when every test image contains the lesion) is
    left out of the seed's mean and the cell is marked partial; so is a seed without any defined value.
    """
    values, partial = [], False
    for lesion_rows in seeds:
        per_lesion = [number(lesion_rows[lesion], metric) for lesion in lesions]
        finite = [v for v in per_lesion if math.isfinite(v)]
        partial |= len(finite) < len(per_lesion)
        if finite:
            values.append(statistics.mean(finite))
    return Cell(values, partial)


def per_lesion_cells(seeds: list[dict[str, dict]], lesions: list[str]) -> list[Cell]:
    """AUPR, IoU and Dice: each the mean over ``lesions``, then one column per lesion."""
    cells = []
    for metric, _, _ in METRICS:
        cells.append(make_cell(seeds, metric, lesions))
        cells += [make_cell(seeds, metric, [lesion]) for lesion in lesions]
    return cells


def per_lesion_columns(lesions: list[str]) -> tuple[list[tuple[str, int]], list[str]]:
    groups = [(name, 1 + len(lesions)) for _, name, _ in METRICS]
    columns = [column for _, _, mean in METRICS for column in (mean, *lesions)]
    return groups, columns


def rows_by_training_set(runs, groups, test: str | None, cells) -> list[Row]:
    """One row per (training set, model) with results; ``test`` None scores each model on the test split of
    its own training set (in-domain). The training set names its block, which is separated by a rule."""
    rows = []
    for block, (train, train_label) in enumerate(DATASETS):
        block_rows = []
        for group in groups:
            for model, name in group:
                target = test or train
                seeds = seed_runs(runs, model, train, target)
                if seeds:
                    stub = ["" if block_rows else train_label, name]
                    block_rows.append(Row(stub, cells(seeds, target), len(seeds), block=block))
        if block_rows:
            block_rows[0].rule = bool(rows)
            rows += block_rows
    return rows


def image_counts(runs, test: str, lesions: list[str]) -> str:
    """'27 images', or per lesion when the lesions are scored on different images (e-ophtha)."""
    sample = next(rows for (_, _, te, _), rows in runs.items() if te == test)
    counts = {lesion: int(sample[lesion]["n_images"]) for lesion in lesions}
    if len(set(counts.values())) == 1:
        return f"{counts[lesions[0]]} images"
    parts = []
    for lesion in lesions:
        with_lesion = sample[lesion].get("n_images_with_lesion")
        parts.append(f"{lesion} on {counts[lesion]} images" + (f" ({with_lesion} with {lesion})" if with_lesion else ""))
    return ", ".join(parts)


def stat_phrase(sd: bool, seeds: int, latex: bool) -> str:
    if not sd:
        return f"mean over {seeds} seeds"
    pm = r"{\scriptsize$\pm$ standard deviation}" if latex else "± standard deviation"
    return f"mean {pm} over {seeds} seeds"


def finish(table: Table, sd: bool, by_block: bool, partial_note: str = "") -> Table:
    """Bold the best printed mean of each column (within each block when ``by_block``) and add the notes on
    markers that occur: every metric here is better when higher."""
    blocks = {row.block for row in table.rows} if by_block else {None}
    for block in blocks:
        rows = [row for row in table.rows if block is None or row.block == block]
        for c in range(len(table.columns)):
            means = [row.cells[c].mean() for row in rows if row.cells[c].values]
            if len(means) < 2:
                continue
            best = max(means, key=float)
            for row in rows:
                row.cells[c].bold = bool(row.cells[c].values) and row.cells[c].mean() == best
    most = max(row.n_runs for row in table.rows)
    where = " per training set" if by_block else ""
    table.caption += f" Best mean in each column{where} in bold."
    table.notes.insert(0, f"{stat_phrase(sd, most, False)}; * = best mean in the column{where}")
    if any(cell.partial for row in table.rows for cell in row.cells):
        text = partial_note or "the metric was undefined for some lesion or seed"
        table.caption += rf" $^\dagger$Mean over the lesions where the metric is defined: {text}."
        table.notes.append(f"† = mean over the lesions where the metric is defined: {text}")
    if any(row.n_runs < most for row in table.rows):
        table.caption += r" $^\ddagger$Mean over fewer seeds (number in brackets)."
        table.notes.append("‡ = mean over fewer seeds (number in brackets)")
    return table


def in_domain_sd_table(runs, groups, dataset: str, label: str, phrase: str, label_name: str, sd: bool):
    """The in-domain table of one dataset (as ``dataset_table``) built as a Table, with optional sd."""
    rows, first = [], True
    for group in groups:
        group_first = True
        for model, name in group:
            seeds = seed_runs(runs, model, dataset, dataset)
            if not seeds:
                continue
            rows.append(Row([name], per_lesion_cells(seeds, LESIONS), len(seeds), rule=group_first and not first))
            group_first = first = False
    if not rows:
        return None
    seeds = max(row.n_runs for row in rows)
    n_images = image_counts({k: v for k, v in runs.items() if k[1] == k[2] == dataset}, dataset, LESIONS)
    group_headers, columns = per_lesion_columns(LESIONS)
    caption = (
        rf"In-domain lesion segmentation on the {label} test set ({n_images}): models trained on the {label} "
        rf"training split, {phrase}, {stat_phrase(sd, seeds, True)}. AUPR is pooled over all field-of-view "
        r"pixels of the test set; IoU and Dice are pooled likewise at the per-lesion threshold chosen on the "
        rf"validation set (maximum Dice). mAUPR, mIoU and mDice average the four lesions ({LESION_NAMES})"
        + ("; their standard deviation is over the per-seed averages." if sd else ".")
    )
    title = f"In-domain: {label} test set ({n_images}), models trained on {label}; {phrase}"
    table = Table(title, caption, label_name, ["Method"], group_headers, columns, rows)
    return finish(table, sd, by_block=False)


def ood_table(runs, groups, test: str, test_label: str, lesions: list[str], phrase: str, label_name: str, sd: bool):
    """Per-lesion AUPR / IoU / Dice of every (training set, model) on an external test set."""
    rows = rows_by_training_set(runs, groups, test, lambda seeds, _: per_lesion_cells(seeds, lesions))
    if not rows:
        return None
    seeds = max(row.n_runs for row in rows)
    counts = image_counts(runs, test, lesions)
    group_headers, columns = per_lesion_columns(lesions)
    subset = ""
    if lesions != LESIONS:
        subset = (
            f" {test_label} annotates {' and '.join(lesions)} only, each image for one lesion, so the other "
            "lesions are not scored."
        )
    caption = (
        rf"Out-of-distribution lesion segmentation on {test_label} ({counts}), a dataset no model was trained "
        rf"on: models trained on IDRiD, DDR or FGADR, {phrase}, {stat_phrase(sd, seeds, True)}. AUPR is pooled "
        r"over all field-of-view pixels of the test set; IoU and Dice are pooled likewise at the per-lesion "
        r"threshold chosen on the validation split of the training set (maximum Dice). mAUPR, mIoU and mDice "
        rf"average {', '.join(lesions)}" + ("; their standard deviation is over the per-seed averages." if sd else ".")
        + subset
    )
    title = f"Out-of-distribution: {test_label} ({counts}), models trained on IDRiD / DDR / FGADR; {phrase}"
    table = Table(title, caption, label_name, ["Trained on", "Method"], group_headers, columns, rows)
    table.notes.append(f"mean columns (mAUPR, mIoU, mDice) average {', '.join(lesions)}" + subset)
    return finish(table, sd, by_block=True)


def summary_table(runs, groups, test: str | None, phrase: str, label_name: str, sd: bool):
    """Every metric of SUMMARY_METRICS, averaged over the test set's lesions, for every (training set, model);
    ``test`` None = in-domain (each model on its own training set's test split)."""
    rows = rows_by_training_set(
        runs, groups, test,
        lambda seeds, target: [make_cell(seeds, metric, TEST_LESIONS[target]) for metric, _ in SUMMARY_METRICS],
    )  # fmt: skip
    if not rows:
        return None
    seeds = max(row.n_runs for row in rows)
    # Which (test set, lesion) has which metric undefined, for the dagger note.
    known = {model for group in groups for model, _ in group}
    undefined = defaultdict(set)
    for (model, train, target, _), lesions in runs.items():
        if model in known and (target == test if test else target == train):
            for lesion in TEST_LESIONS[target]:
                for metric, header in SUMMARY_METRICS:
                    if not math.isfinite(number(lesions[lesion], metric)):
                        undefined[header].add(f"{DATASET_LABELS.get(target, target)} {lesion}")
    partial = "; ".join(
        f"{header} undefined for {', '.join(sorted(where))}"
        + (" (it needs test images with and without the lesion)" if header == "Img AUROC" else "")
        for header, where in undefined.items()
    )
    if test:
        lesions = TEST_LESIONS[test]
        setting = f"on {DATASET_LABELS[test]} ({image_counts(runs, test, lesions)}), out of distribution"
        lesion_text = f"the {len(lesions)} lesions it annotates ({', '.join(lesions)})"
    else:
        setting = "in-domain (each model on the test split of its training set)"
        lesion_text = "the four lesions"
    caption = (
        rf"All metrics {setting}: models trained on IDRiD, DDR or FGADR, {phrase}, each metric averaged over "
        rf"{lesion_text}, {stat_phrase(sd, seeds, True)}"
        + (" (standard deviation over the per-seed averages)" if sd else "")
        + ". AUPR and ROC-AUC are pooled over all field-of-view pixels of the test set; Dice, IoU, sensitivity "
        r"(Sens.) and specificity (Spec.) are pooled likewise at the per-lesion threshold chosen on the "
        r"validation split of the training set (maximum Dice). Dice/img: mean per-image Dice over the images "
        r"that contain the lesion or have false positives; AUPR/img: mean per-image AUPR over the images that "
        r"contain the lesion; Img AUROC: detection of the lesion in an image from its maximum logit. Pixel "
        r"accuracy is left out (dominated by background)."
    )
    title = f"All metrics {setting}, averaged over {lesion_text}; {phrase}"
    columns = [header for _, header in SUMMARY_METRICS]
    table = Table(title, caption, label_name, ["Trained on", "Method"], [], columns, rows)
    table.notes.append(
        "AUPR, ROC-AUC pooled over FOV pixels; Dice, IoU, Sens., Spec. pooled at the validation threshold; "
        "Dice/img, AUPR/img per-image means; Img AUROC = image-level detection from the max logit"
    )
    return finish(table, sd, by_block=True, partial_note=partial)


def latex_cell(cell: Cell, sd: bool) -> str:
    if not cell.values:
        return "--"
    text = rf"\textbf{{{cell.mean()}}}" if cell.bold else cell.mean()
    if sd and cell.sd():
        text += rf"{{\scriptsize$\pm${cell.sd()}}}"
    return text + (r"$^\dagger$" if cell.partial else "")


def render_latex(table: Table, sd: bool) -> str:
    """A table float; with ``sd`` on its own landscape page. Wide tables shrink to the line width."""
    most = max(row.n_runs for row in table.rows)
    n_stub = len(table.stub_headers)
    lines = [r"\begin{landscape}"] if sd else []
    lines += [
        r"\begin{table}[!htbp]" if sd else r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{table.caption}}}",
        rf"\label{{{table.label}}}",
        r"\footnotesize" if len(table.rows) > 15 else r"\small",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{" + "l" * n_stub + " " + "c" * len(table.columns) + "}",
        r"\toprule",
    ]
    if table.groups:
        cells, rules, start = [""] * n_stub, [], n_stub + 1
        for header, span in table.groups:
            cells.append(rf"\multicolumn{{{span}}}{{c}}{{{header}}}")
            rules.append(rf"\cmidrule(lr){{{start}-{start + span - 1}}}")
            start += span
        lines += [" & ".join(cells) + r" \\", "".join(rules)]
    lines += [" & ".join(table.stub_headers + table.columns) + r" \\", r"\midrule"]
    for row in table.rows:
        if row.rule:
            lines.append(r"\midrule")
        stub = list(row.stub)
        if row.n_runs < most:
            stub[-1] += rf"$^\ddagger$ ({row.n_runs})"
        lines.append(" & ".join(stub + [latex_cell(cell, sd) for cell in row.cells]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    if sd:
        lines.append(r"\end{landscape}")
    return "\n".join(lines)


def text_cell(cell: Cell, sd: bool) -> str:
    if not cell.values:
        return "--"
    text = cell.mean() + (f" ± {cell.sd()}" if sd and cell.sd() else "")
    return text + ("*" if cell.bold else "") + ("†" if cell.partial else "")


def render_text(table: Table, sd: bool) -> str:
    """The same table as aligned plain text."""
    most = max(row.n_runs for row in table.rows)
    header = table.stub_headers + table.columns
    body = []
    for row in table.rows:
        stub = list(row.stub)
        if row.n_runs < most:
            stub[-1] += f" ‡({row.n_runs})"
        body.append((row.rule, stub + [text_cell(cell, sd) for cell in row.cells]))
    widths = [max(len(text) for text in column) for column in zip(header, *(cells for _, cells in body))]

    def line(cells: list[str]) -> str:
        return "  ".join(text.ljust(width) for text, width in zip(cells, widths)).rstrip()

    lines = [table.title, "-" * len(table.title), *table.notes]
    if table.groups:
        n_stub = len(table.stub_headers)
        parts, start = ["  ".join(" " * w for w in widths[:n_stub])], n_stub
        for name, span in table.groups:
            width = sum(widths[start : start + span]) + 2 * (span - 1)
            parts.append(f" {name} ".center(width, "-"))
            start += span
        lines.append("  ".join(parts).rstrip())
    lines.append(line(header))
    for rule, cells in body:
        if rule:
            lines.append("")
        lines.append(line(cells))
    return "\n".join(lines)


def select_models(all_runs, models: str):
    """The runs of the ``--models`` set; models of the other set are left out (with a note)."""
    known = {model for group in MODEL_SETS[models] for model, _ in group}
    labelled = {model for groups in MODEL_SETS.values() for group in groups for model, _ in group}
    present = {model for model, _, _, _ in all_runs}
    if present - labelled:
        raise SystemExit(f"no label for models {sorted(present - labelled)}; add them to MODEL_GROUPS or FROZEN_GROUPS")
    if present - known:
        print(f"not in --models {models}, left out: {', '.join(sorted(present - known))}")
    runs = {key: rows for key, rows in all_runs.items() if key[0] in known}
    if not runs:
        raise SystemExit(f"no results for any model of --models {models}")
    return runs


def build_tables(kind: str, runs, models: str, phrase: str, label_prefix: str, sd: bool) -> list[Table]:
    """``in-domain`` (per dataset), ``summary`` (in-domain, then each external test set), ``ood`` (each
    external test set) or ``all`` (in-domain per dataset, in-domain summary, ood, external summaries)."""
    groups = MODEL_SETS[models]
    prefix = label_prefix + ("frozen-" if models == "frozen" else "")
    suffix = "-sd" if sd else ""
    tables: list[Table] = []

    def add(table: Table | None, what: str) -> None:
        if table is None:
            print(f"no results for {what}: table skipped")
        else:
            tables.append(table)

    if kind in ("in-domain", "all"):
        for dataset, label in DATASETS:
            add(in_domain_sd_table(runs, groups, dataset, label, phrase, f"{prefix}{dataset}{suffix}", sd),
                f"in-domain {label}")  # fmt: skip
    if kind in ("summary", "all"):
        add(summary_table(runs, groups, None, phrase, f"{prefix}summary-in-domain{suffix}", sd), "in-domain summary")
    if kind in ("ood", "all"):
        for dataset, label, lesions in OOD_DATASETS:
            add(ood_table(runs, groups, dataset, label, lesions, phrase, f"{prefix}ood-{dataset}{suffix}", sd),
                f"{label} (out of distribution)")  # fmt: skip
    if kind in ("summary", "all"):
        for dataset, label, _ in OOD_DATASETS:
            add(summary_table(runs, groups, dataset, phrase, f"{prefix}summary-{dataset}{suffix}", sd),
                f"{label} summary")  # fmt: skip
    if not tables:
        raise SystemExit("no results for any requested table")
    return tables


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "summary",
        type=Path,
        nargs="+",
        help="summary_all.csv from scripts/collect_results.py (several are combined)",
    )
    parser.add_argument("-o", "--out", type=Path, required=True, help="the .tex file to write")
    parser.add_argument(
        "--checkpoint", choices=("best", "final"), default="best", help="which weights the results come from"
    )
    parser.add_argument(
        "--table",
        choices=("in-domain", "encoder-ablation", "ood", "summary", "all"),
        default="in-domain",
        help="which table(s) to write",
    )
    parser.add_argument("--sd", action="store_true", help="mean ± standard deviation over seeds in every cell")
    parser.add_argument(
        "--models", choices=sorted(MODEL_SETS), default="benchmark", help="which labelled models the tables show"
    )
    parser.add_argument("--text", type=Path, default=None, help="also write the tables as plain text here")
    args = parser.parse_args()
    sources = ", ".join(str(path) for path in args.summary)

    all_runs = load_all(args.summary)
    new_style = args.table in ("ood", "summary", "all") or args.sd or args.models != "benchmark"
    if args.table == "encoder-ablation" and (args.sd or args.models != "benchmark" or args.text):
        raise SystemExit("--sd, --models and --text do not apply to --table encoder-ablation (it always has sd)")
    if args.text and not new_style:
        raise SystemExit("--text needs --sd, --models frozen or --table ood / summary / all")
    landscape = False
    if new_style:
        runs = select_models(all_runs, args.models)
        phrase, label_prefix, provenance = checkpoint_provenance(runs, args.checkpoint)
        built = build_tables(args.table, runs, args.models, phrase, label_prefix, args.sd)
        tables = [render_latex(table, args.sd) for table in built]
        landscape = args.sd
        if args.text:
            text_header = [
                f"Generated by scripts/make_latex_tables.py from {sources} on {date.today().isoformat()}.",
                f"Metric version {METRIC_VERSION}. {LESION_NAMES}.",
                *(line.lstrip("% ") for line in provenance),
            ]
            args.text.write_text("\n".join(text_header) + "\n\n" + "\n\n\n".join(render_text(t, args.sd) for t in built) + "\n")
            print(f"wrote {args.text}")
    elif args.table == "encoder-ablation":
        prefixes = {prefix for _, rows in ENCODER_ABLATION for prefix, _, _ in rows}
        runs = {key: rows for key, rows in all_runs.items() if key[0] in prefixes}
        if not runs:
            raise SystemExit(f"{sources} has no results for any model of the encoder-ablation table")
        for prefix in sorted(prefixes - {model for model, _, _, _ in runs}):
            print(f"no results for {prefix}: row skipped")
        phrase, _, provenance = checkpoint_provenance(runs, args.checkpoint)
        label = "tab:encoder-ablation" + ("-final" if args.checkpoint == "final" else "")
        tables = [ablation_table(runs, phrase, label)]
    else:
        runs = in_domain(all_runs)
        phrase, label_prefix, provenance = checkpoint_provenance(runs, args.checkpoint)
        present = [(dataset, label) for dataset, label in DATASETS if any(d == dataset for _, d, _ in runs)]
        if not present:
            raise SystemExit(f"{sources} has no in-domain test results")
        for dataset, label in DATASETS:
            if (dataset, label) not in present:
                print(f"no in-domain results for {label}: table skipped")
        tables = [dataset_table(runs, dataset, label, phrase, label_prefix) for dataset, label in present]
    header = [
        f"% Generated by scripts/make_latex_tables.py from {sources} on {date.today().isoformat()}.",
        f"% Metric version {METRIC_VERSION}. Edit the script, not this file.",
        *provenance,
        r"\documentclass[10pt]{article}",
        r"\usepackage[a4paper,margin=2cm]{geometry}",
        r"\usepackage{booktabs}",
        r"\usepackage{graphicx}",
        r"\usepackage[skip=6pt]{caption}",
        *([r"\usepackage{pdflscape}"] if landscape else []),
        r"\begin{document}",
        "",
    ]
    args.out.write_text("\n".join(header) + "\n\n".join(tables) + "\n\n\\end{document}\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
