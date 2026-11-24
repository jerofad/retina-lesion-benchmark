"""scripts/evaluate_runs.py --upgrade-metric and scripts/collect_results.py on a tiny trained run."""

from __future__ import annotations

import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
import torch

from fake_datasets import build_idrid
from lesionbench.config import config_from_dict
from lesionbench.data import get_source, write_manifest
from lesionbench.engine import train
from lesionbench.metrics import METRIC_VERSION

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def run_script(monkeypatch, name: str, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *args])
    return load_script(name).main()


def read(path: Path) -> list[dict]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def old_run(tmp_path):
    """A finished run made to look as if it had been trained and evaluated with metric version 1."""
    raw = tmp_path / "raw"
    build_idrid(raw)
    write_manifest(get_source("idrid").index(raw), tmp_path / "manifests" / "idrid.csv")
    config = config_from_dict(
        {
            "run_name": "tiny__idrid__s0",
            "output_dir": str(tmp_path / "outputs"),
            "data": {"root": str(raw), "manifests": str(tmp_path / "manifests"), "train": ["idrid"],
                     "val": ["idrid"], "image_size": 64, "max_train_samples": 3, "num_workers": 0},
            "model": {"arch": "unet", "encoder": "resnet18", "encoder_weights": None},
            "train": {"epochs": 2, "batch_size": 2, "device": "cpu"},
            "evaluate": [{"dataset": "idrid", "splits": ["test"]}],
        }
    )  # fmt: skip
    run_dir = train(config)
    for name in ("best.pt", "last.pt"):
        checkpoint = torch.load(run_dir / name, weights_only=False)
        del checkpoint["metric_version"]
        checkpoint["thresholds"] = {lesion: 0.5 for lesion in checkpoint["thresholds"]}
        torch.save(checkpoint, run_dir / name)
    for name in ("summary.csv", "per_image.csv"):  # version 1 files had no metric_version column
        path = run_dir / "eval" / "idrid_test" / name
        rows = [{k: v for k, v in r.items() if k != "metric_version"} for r in read(path)]
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return run_dir


def test_upgrade_moves_old_results_and_reevaluates(old_run, monkeypatch):
    outputs = str(old_run.parent)
    common = ["--dataset", "idrid", "--splits", "test", "--device", "cpu", "--num-workers", "0"]

    # Without --upgrade-metric a run with version 1 results is refused and left alone.
    assert run_script(monkeypatch, "evaluate_runs", outputs, *common) == 1
    assert not (old_run / "eval_v1_probbins").exists()

    assert run_script(monkeypatch, "evaluate_runs", outputs, *common, "--upgrade-metric") == 0
    moved = old_run / "eval_v1_probbins" / "idrid_test" / "summary.csv"
    assert moved.is_file() and "metric_version" not in read(moved)[0]
    rows = read(old_run / "eval" / "idrid_test" / "summary.csv")
    assert {r["metric_version"] for r in rows} == {str(METRIC_VERSION)}
    assert {r["threshold_source"] for r in rows} == {"reselected_on_val"}
    cached = json.loads((old_run / "eval" / "val_thresholds.json").read_text())
    assert cached["metric_version"] == METRIC_VERSION and cached["source"] == "reselected_on_val"
    for row in rows:
        assert float(row["threshold_logit"]) == cached["thresholds"][row["lesion"]]["logit"]

    # A second pass finds nothing to do and changes nothing.
    stamp = (old_run / "eval" / "idrid_test" / "summary.csv").stat().st_mtime_ns
    assert run_script(monkeypatch, "evaluate_runs", outputs, *common, "--upgrade-metric") == 0
    assert (old_run / "eval" / "idrid_test" / "summary.csv").stat().st_mtime_ns == stamp

    # collect_results never pools versions: current by default, older ones on request, into their own folder.
    assert run_script(monkeypatch, "collect_results", outputs) == 0
    current = read(old_run.parent / "results" / "summary_all.csv")
    assert current and {r["metric_version"] for r in current} == {str(METRIC_VERSION)}
    assert run_script(monkeypatch, "collect_results", outputs, "--metric-version", "1") == 0
    older = read(old_run.parent / "results_metric_v1" / "summary_all.csv")
    assert older and all(not r.get("metric_version") for r in older)
    status = read(old_run.parent / "results" / "runs_status.csv")
    assert status[0]["eval_metric_versions"] == str(METRIC_VERSION)


def test_final_epoch_results_go_to_their_own_folder(old_run, monkeypatch):
    outputs = str(old_run.parent)
    common = ["--dataset", "idrid", "--splits", "test", "--device", "cpu", "--num-workers", "0"]
    last = ["--checkpoint", "last.pt"]

    # A folder name collect_results would read together with eval/ is refused, and so is --upgrade-metric.
    for bad in (["--eval-dir", "eval_last"], ["--eval-dir", "final_epoch", "--upgrade-metric"]):
        with pytest.raises(SystemExit):
            run_script(monkeypatch, "evaluate_runs", outputs, *common, *last, *bad)

    # eval/ still holds version 1 results, but that does not concern final_epoch/.
    assert run_script(monkeypatch, "evaluate_runs", outputs, *common, *last, "--eval-dir", "final_epoch") == 0
    final_epoch = torch.load(old_run / "last.pt", weights_only=False)["epoch"]
    assert final_epoch == 2
    rows = read(old_run / "final_epoch" / "idrid_test" / "summary.csv")
    assert {r["checkpoint_epoch"] for r in rows} == {str(final_epoch)}
    assert {r["threshold_source"] for r in rows} == {"reselected_on_val"}
    assert {r["metric_version"] for r in rows} == {str(METRIC_VERSION)}
    cached = json.loads((old_run / "final_epoch" / "val_thresholds.json").read_text())
    assert cached["checkpoint"] == "last.pt" and cached["checkpoint_epoch"] == final_epoch
    for row in rows:
        assert float(row["threshold_logit"]) == cached["thresholds"][row["lesion"]]["logit"]
    assert not (old_run / "eval_v1_probbins").exists()
    assert not (old_run / "eval" / "val_thresholds.json").exists()

    # Collected into their own tables; the default collection (eval* folders) does not see them.
    assert run_script(monkeypatch, "collect_results", outputs, "--eval-dir", "final_epoch") == 0
    collected = read(old_run.parent / "results_final_epoch" / "summary_all.csv")
    assert collected and {r["checkpoint_epoch"] for r in collected} == {str(final_epoch)}
    assert run_script(monkeypatch, "collect_results", outputs, "--metric-version", "1") == 0
    older = read(old_run.parent / "results_metric_v1" / "summary_all.csv")
    assert older and all(r["eval_dataset"] == "idrid" and not r.get("metric_version") for r in older)


def write_summary(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def synthetic_rows(epoch=lambda seed: 100) -> list[dict]:
    """IDRiD in-domain rows for two models; SegFormer beats U-Net in every column."""
    rows = []
    for model, base in (("unet", 0.5), ("segformer_mitb2", 0.6)):
        for seed in ("0", "1", "2"):
            for lesion in ("MA", "HE", "EX", "SE"):
                rows.append({
                    "model": model, "run_name": f"{model}__idrid__s{seed}", "train_datasets": "idrid",
                    "eval_dataset": "idrid", "eval_split": "test", "seed": seed, "lesion": lesion,
                    "n_images": "27", "aupr": base, "iou": base - 0.25, "dice": base - 0.15,
                    "metric_version": str(METRIC_VERSION), "checkpoint_metric_version": "1",
                    "checkpoint_epoch": str(epoch(seed)), "threshold_source": "reselected_on_val",
                })  # fmt: skip
    return rows


def test_latex_tables(tmp_path, monkeypatch):
    summary, out = tmp_path / "summary_all.csv", tmp_path / "tables.tex"
    write_summary(summary, synthetic_rows())
    final = ["--checkpoint", "final", "-o", str(out)]
    assert run_script(monkeypatch, "make_latex_tables", str(summary), *final) == 0
    tex = out.read_text()
    assert "final-epoch weights (epoch 100, no epoch selection)" in tex
    assert r"\label{tab:results-final-idrid}" in tex
    assert "results-final-ddr" not in tex  # no DDR results: that table is skipped
    rows = {line.split(" & ")[0]: line for line in tex.splitlines() if " & " in line}
    assert rows["SegFormer (MiT-B2)"].count(r"\textbf") == 15
    assert r"\textbf" not in rows["U-Net (ResNet-50)"]

    assert run_script(monkeypatch, "make_latex_tables", str(summary), "-o", str(out)) == 0
    tex = out.read_text()
    assert "highest mean validation AUPR" in tex and "computed with metric version 1" in tex
    assert r"\label{tab:results-idrid}" in tex

    # Final-epoch rows from different epochs, and a result that appears twice, are refused.
    write_summary(summary, synthetic_rows(epoch=lambda seed: 99 if seed == "2" else 100))
    with pytest.raises(SystemExit, match="one shared epoch"):
        run_script(monkeypatch, "make_latex_tables", str(summary), *final)
    rows = synthetic_rows()
    write_summary(summary, rows + rows[:1])
    with pytest.raises(SystemExit, match="appears twice"):
        run_script(monkeypatch, "make_latex_tables", str(summary), "-o", str(out))


def ablation_rows(model: str, in_domain: float, cross: float, seeds=("0", "1", "2")) -> list[dict]:
    """Every training x test set pair; AUPR in_domain on the own test set, cross on the other test sets
    (DIARETDB1 +0.09, so its share of the cross-dataset mean shows), +0.01 per seed."""
    shared = {
        "eval_split": "test", "n_images": "27", "iou": 0.1, "dice": 0.2, "threshold_source": "checkpoint",
        "metric_version": str(METRIC_VERSION), "checkpoint_metric_version": "2", "checkpoint_epoch": "100",
    }  # fmt: skip
    rows = []
    for seed in seeds:
        for trained_on in ("idrid", "ddr", "fgadr"):
            for test in ("idrid", "ddr", "fgadr", "diaretdb1"):
                other = cross + 0.09 * (test == "diaretdb1")
                aupr = 0.01 * int(seed) + (in_domain if test == trained_on else other)
                run = {"model": model, "run_name": f"{model}__{trained_on}__s{seed}", "seed": seed}
                run |= {"train_datasets": trained_on, "eval_dataset": test, "aupr": aupr}
                rows += [{**shared, **run, "lesion": lesion} for lesion in ("MA", "HE", "EX", "SE")]
    return rows


def test_encoder_ablation_table(tmp_path, monkeypatch, capsys):
    full, frozen, out = tmp_path / "full.csv", tmp_path / "frozen.csv", tmp_path / "ablation.tex"
    # Fine-tuned FLAIR wins in-domain, frozen FLAIR cross-dataset; other models in the files are ignored.
    write_summary(full, ablation_rows("swinunetr_flair", 0.5, 0.2) + synthetic_rows())
    write_summary(frozen, ablation_rows("swinunetr_flair_frozen", 0.4, 0.3))
    table = ["--table", "encoder-ablation", "--checkpoint", "final", "-o", str(out)]
    assert run_script(monkeypatch, "make_latex_tables", str(full), str(frozen), *table) == 0
    assert "no results for swinunetr_retfound_baselr: row skipped" in capsys.readouterr().out
    tex = out.read_text()
    assert r"\label{tab:encoder-ablation-final}" in tex and "epoch 100, no epoch selection" in tex
    assert "MedSAM" not in tex and "RETFound" not in tex and r"\dagger" not in tex
    rows = [line for line in tex.splitlines() if "scriptsize$\\pm$0" in line]
    sd = r"{\scriptsize$\pm$0.010}"
    # in-domain 0.5 + 0.01 x seed; cross-dataset: 6 pairs at 0.2, 3 at 0.29 (DIARETDB1) -> 0.23 + 0.01 x seed
    assert rows == [
        r"FLAIR ResNet-50 & fine-tuned (base rate) & 58.8 & " + " & ".join([rf"\textbf{{0.510}}{sd}"] * 3)
        + rf" & 0.240{sd} \\",
        r" & frozen & 35.3 & " + " & ".join([f"0.410{sd}"] * 3) + rf" & \textbf{{0.340}}{sd} \\",
    ]  # fmt: skip

    # Fewer seeds are marked; incomplete runs, results that appear twice and no ablation runs are refused.
    write_summary(frozen, ablation_rows("swinunetr_flair_frozen", 0.4, 0.3, seeds=("0", "1")))
    assert run_script(monkeypatch, "make_latex_tables", str(full), str(frozen), *table) == 0
    assert r"frozen$^\dagger$ (2) & 35.3" in out.read_text()
    rows = ablation_rows("swinunetr_flair_frozen", 0.4, 0.3)
    write_summary(frozen, [r for r in rows if not (r["seed"] == "2" and r["eval_dataset"] == "diaretdb1")])
    with pytest.raises(SystemExit, match="seed 2: incomplete diaretdb1 results"):
        run_script(monkeypatch, "make_latex_tables", str(full), str(frozen), *table)
    with pytest.raises(SystemExit, match="appears twice"):
        run_script(monkeypatch, "make_latex_tables", str(full), str(full), *table)
    write_summary(full, synthetic_rows())
    with pytest.raises(SystemExit, match="no results for any model"):
        run_script(monkeypatch, "make_latex_tables", str(full), *table)


#: Lesions per test set and (images, images with the lesion), as in the real test sets.
TABLE_TESTS = {
    "idrid": {"EX": (27, 27), "HE": (27, 27), "SE": (27, 14), "MA": (27, 27)},
    "ddr": {lesion: (225, 100) for lesion in ("EX", "HE", "SE", "MA")},
    "fgadr": {lesion: (367, 200) for lesion in ("EX", "HE", "SE", "MA")},
    "diaretdb1": {lesion: (61, 20) for lesion in ("EX", "HE", "SE", "MA")},
    "eophtha": {"EX": (82, 47), "MA": (381, 148)},
}
LESION_OFFSET = {"EX": 0.3, "HE": 0.2, "SE": 0.1, "MA": 0.0}


def table_rows(model: str, base: float, seeds=("0", "1", "2")) -> list[dict]:
    """Every training set x test set (incl. e-ophtha with EX/MA only), all summary metrics.
    AUPR = base + lesion offset + 0.01 x seed, 0.2 lower out of domain; image AUROC is undefined on IDRiD for
    the lesions every IDRiD test image contains (as in the real data)."""
    rows = []
    for seed in seeds:
        for train in ("idrid", "ddr", "fgadr"):
            for test, lesions in TABLE_TESTS.items():
                for lesion, (n, with_lesion) in lesions.items():
                    aupr = base + LESION_OFFSET[lesion] + 0.01 * int(seed) - 0.2 * (test != train)
                    rows.append({
                        "model": model, "run_name": f"{model}__{train}__s{seed}", "train_datasets": train,
                        "eval_dataset": test, "eval_split": "test", "seed": seed, "lesion": lesion,
                        "n_images": str(n), "n_images_with_lesion": str(with_lesion),
                        "aupr": aupr, "iou": aupr - 0.1, "dice": aupr - 0.05, "sensitivity": 0.5,
                        "specificity": 0.99, "roc_auc": 0.9, "dice_mean_image": 0.4, "aupr_mean_image": 0.35,
                        "image_auroc": "nan" if with_lesion == n else 0.8,
                        "metric_version": str(METRIC_VERSION), "checkpoint_metric_version": "2",
                        "checkpoint_epoch": "100", "threshold_source": "checkpoint",
                    })  # fmt: skip
    return rows


def table_row(tex: str, label: str, starts: str) -> list[str]:
    """Cells of the first row starting with ``starts`` in the LaTeX table labelled ``label``."""
    table = tex.split(rf"\label{{{label}}}")[1].split(r"\end{table}")[0]
    line = next(line for line in table.splitlines() if line.startswith(starts))
    return line.removesuffix(r" \\").split(" & ")


def test_tables_with_sd_ood_and_summary(tmp_path, monkeypatch):
    summary, out, text = tmp_path / "summary_all.csv", tmp_path / "tables.tex", tmp_path / "tables.txt"
    write_summary(summary, table_rows("unet", 0.3) + table_rows("segformer_mitb2", 0.4))
    args = [str(summary), "--table", "all", "--sd", "--checkpoint", "final", "-o", str(out), "--text", str(text)]
    assert run_script(monkeypatch, "make_latex_tables", *args) == 0
    tex = out.read_text()
    assert tex.count(r"\begin{table}") == 8 and r"\usepackage{pdflscape}" in tex
    sd = r"{\scriptsize$\pm$0.010}"

    # In-domain IDRiD: SegFormer mAUPR = 0.4 + mean offset 0.15 + 0.01 x seed -> 0.560 +- 0.010; EX 0.710.
    cells = table_row(tex, "tab:results-final-idrid-sd", "SegFormer")
    assert cells[1:3] == [rf"\textbf{{0.560}}{sd}", rf"\textbf{{0.710}}{sd}"]
    assert table_row(tex, "tab:results-final-idrid-sd", "U-Net")[1] == f"0.460{sd}"

    # e-ophtha: EX and MA only; trained on IDRiD, U-Net EX 0.3 + 0.3 - 0.2 = 0.410, MA 0.110, mean 0.260.
    ood = tex.split(r"\label{tab:results-final-ood-eophtha-sd}")[1].split(r"\end{table}")[0]
    assert r"Trained on & Method & mAUPR & EX & MA & mIoU & EX & MA & mDice & EX & MA \\" in ood
    assert table_row(tex, "tab:results-final-ood-eophtha-sd", "IDRiD & U-Net")[2:5] == [
        f"0.260{sd}", f"0.410{sd}", f"0.110{sd}"
    ]  # fmt: skip
    assert "EX on 82 images (47 with EX), MA on 381 images (148 with MA)" in tex
    assert len(table_row(tex, "tab:results-final-ood-diaretdb1-sd", "IDRiD & U-Net")) == 2 + 15

    # Summary, in-domain: image AUROC on IDRiD is defined for SE only -> marked; on DDR it is not marked.
    zero = r"{\scriptsize$\pm$0.000}"
    assert table_row(tex, "tab:results-final-summary-in-domain-sd", "IDRiD & U-Net")[-1] == (
        rf"\textbf{{0.800}}{zero}$^\dagger$"
    )  # fmt: skip
    assert table_row(tex, "tab:results-final-summary-in-domain-sd", "DDR & U-Net")[-1] == rf"\textbf{{0.800}}{zero}"
    assert "Img AUROC undefined for IDRiD EX, IDRiD HE, IDRiD MA" in tex
    # e-ophtha summary: AUPR averaged over EX and MA; best per training set. The training set names only
    # the first row of its block.
    assert table_row(tex, "tab:results-final-summary-eophtha-sd", "DDR & U-Net")[2] == f"0.260{sd}"
    assert table_row(tex, "tab:results-final-summary-eophtha-sd", " & SegFormer")[2] == rf"\textbf{{0.360}}{sd}"

    # The text file shows the same numbers.
    txt = text.read_text()
    assert "0.560 ± 0.010*" in txt and "0.260 ± 0.010" in txt and "0.800 ± 0.000*†" in txt
    assert "† = mean over the lesions where the metric is defined" in txt and "final-epoch weights" in txt

    # Without --sd the in-domain means are those of the original table.
    plain = tmp_path / "plain.tex"
    assert run_script(monkeypatch, "make_latex_tables", str(summary), "--checkpoint", "final", "-o", str(plain)) == 0
    def means(cells: list[str]) -> list[str]:
        return [re.search(r"\d\.\d{3}", cell).group() for cell in cells[1:]]  # the first number is the mean

    for model in ("SegFormer", "U-Net"):
        old = table_row(plain.read_text(), "tab:results-final-idrid", model)
        new = table_row(tex, "tab:results-final-idrid-sd", model)
        assert means(old) == means(new) and len(old) == 16


def test_frozen_tables_and_guards(tmp_path, monkeypatch, capsys):
    summary, out, text = tmp_path / "summary_all.csv", tmp_path / "tables.tex", tmp_path / "tables.txt"
    write_summary(summary, table_rows("swinunetr_flair_frozen", 0.3) + table_rows("unet", 0.4))
    args = [str(summary), "--table", "ood", "--models", "frozen", "--checkpoint", "final", "-o", str(out)]
    assert run_script(monkeypatch, "make_latex_tables", *args) == 0
    assert "not in --models frozen, left out: unet" in capsys.readouterr().out
    tex = out.read_text()
    assert r"\label{tab:results-final-frozen-ood-eophtha}" in tex and "pdflscape" not in tex
    assert "SwinUNETR (ResNet-50, FLAIR, frozen)" in tex and "U-Net" not in tex
    # A single model per training set: nothing is bold; without --sd no standard deviations.
    assert r"\textbf" not in tex and r"\pm" not in tex

    # Fewer seeds are marked; a seed without a lesion of its test set, an unlabelled model and --text
    # with the original in-domain table are refused.
    rows = table_rows("swinunetr_flair_frozen", 0.3) + table_rows("swinunetr_medsam_frozen", 0.3, seeds=("0", "1"))
    write_summary(summary, rows)
    assert run_script(monkeypatch, "make_latex_tables", *args, "--text", str(text)) == 0
    assert r"SwinUNETR (ViT-B, MedSAM, frozen)$^\ddagger$ (2)" in out.read_text()
    assert "SwinUNETR (ViT-B, MedSAM, frozen) ‡(2)" in text.read_text()
    write_summary(summary, [r for r in rows if not (r["eval_dataset"] == "eophtha" and r["lesion"] == "MA"
                                                    and r["seed"] == "1")])  # fmt: skip
    with pytest.raises(SystemExit, match="seed 1: no MA results on eophtha"):
        run_script(monkeypatch, "make_latex_tables", *args)
    write_summary(summary, table_rows("swinunetr_retfound_baselr", 0.3))
    with pytest.raises(SystemExit, match="no label for models"):
        run_script(monkeypatch, "make_latex_tables", *args)
    write_summary(summary, table_rows("unet", 0.3))
    with pytest.raises(SystemExit, match="--text needs"):
        run_script(monkeypatch, "make_latex_tables", str(summary), "-o", str(out), "--text", str(text))
