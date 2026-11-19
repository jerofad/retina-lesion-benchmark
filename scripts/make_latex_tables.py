"""Write the in-domain result tables (one per dataset) as a compilable LaTeX document.

For each dataset, the models trained on its training split are scored on its test split. Per lesion: AUPR
pooled over all field-of-view pixels of the test set, and IoU and Dice pooled likewise at the per-lesion
threshold chosen on the validation set (maximum Dice), each averaged over seeds; mAUPR, mIoU and mDice
average the four lesions. The best value in each column (as printed, 3 decimals) is bold.

Reads ``summary_all.csv`` from scripts/collect_results.py and refuses rows of another metric version, and
any (model, dataset, seed, lesion) that appears twice. ``--checkpoint`` says which weights the results come
from and goes into the captions and labels: ``best`` (default; the checkpoint with the highest mean
validation AUPR, from ``results/``) or ``final`` (final-epoch weights from
``evaluate_runs.py --checkpoint last.pt --eval-dir final_epoch``; every row must share one epoch). The header
comment states the metric version the checkpoints were selected with, read from the rows.

Examples:
    python scripts/make_latex_tables.py "$LB_OUT/results/summary_all.csv" \
        -o "$LB_OUT/results/results_tables.tex"
    python scripts/make_latex_tables.py "$LB_OUT/results_final_epoch/summary_all.csv" --checkpoint final \
        -o "$LB_OUT/results_final_epoch/results_tables.tex"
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
DATASETS = [("idrid", "IDRiD"), ("ddr", "DDR"), ("fgadr", "FGADR")]
LESIONS = ["EX", "HE", "SE", "MA"]  # column order
METRICS = [("aupr", "AUPR", "mAUPR"), ("iou", "IoU", "mIoU"), ("dice", "Dice", "mDice")]
LESION_NAMES = "EX: hard exudates, HE: haemorrhages, SE: soft exudates, MA: microaneurysms"


def load(path: Path) -> dict[tuple[str, str, str], dict[str, dict]]:
    """``(model, dataset, seed) -> lesion -> summary row`` for in-domain test results."""
    runs: dict[tuple[str, str, str], dict[str, dict]] = defaultdict(dict)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            version = int(row.get("metric_version") or 1)
            if version != METRIC_VERSION:
                raise SystemExit(f"{path} has metric version {version} rows; tables need {METRIC_VERSION}")
            if row["eval_split"] == "test" and row["train_datasets"] == row["eval_dataset"]:
                key = (row["model"], row["eval_dataset"], row["seed"])
                if row["lesion"] in runs[key]:
                    raise SystemExit(f"{path}: {key} {row['lesion']} appears twice (two experiments mixed?)")
                runs[key][row["lesion"]] = row
    return runs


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("summary", type=Path, help="summary_all.csv from scripts/collect_results.py")
    parser.add_argument("-o", "--out", type=Path, required=True, help="the .tex file to write")
    parser.add_argument(
        "--checkpoint", choices=("best", "final"), default="best", help="which weights the results come from"
    )
    args = parser.parse_args()

    runs = load(args.summary)
    phrase, label_prefix, provenance = checkpoint_provenance(runs, args.checkpoint)
    present = [(dataset, label) for dataset, label in DATASETS if any(d == dataset for _, d, _ in runs)]
    if not present:
        raise SystemExit(f"{args.summary} has no in-domain test results")
    for dataset, label in DATASETS:
        if (dataset, label) not in present:
            print(f"no in-domain results for {label}: table skipped")
    header = [
        f"% Generated by scripts/make_latex_tables.py from {args.summary} on {date.today().isoformat()}.",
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
    tables = [dataset_table(runs, dataset, label, phrase, label_prefix) for dataset, label in present]
    args.out.write_text("\n".join(header) + "\n\n".join(tables) + "\n\n\\end{document}\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
