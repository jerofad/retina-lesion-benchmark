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
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

from lesionbench.metrics import METRIC_VERSION

#: (run-name prefix, label) in table order; a rule separates the groups.
MODEL_GROUPS = [
    [
        ("unet", "U-Net (ResNet-34)"),
        ("unetplusplus", "U-Net++ (ResNet-34)"),
        ("deeplabv3plus", "DeepLabV3+ (ResNet-34)"),
        ("fpn", "FPN (ResNet-34)"),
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
        choices=("in-domain", "encoder-ablation"),
        default="in-domain",
        help="which table(s) to write",
    )
    args = parser.parse_args()
    sources = ", ".join(str(path) for path in args.summary)

    all_runs = load_all(args.summary)
    if args.table == "encoder-ablation":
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
        r"\begin{document}",
        "",
    ]
    args.out.write_text("\n".join(header) + "\n\n".join(tables) + "\n\n\\end{document}\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
