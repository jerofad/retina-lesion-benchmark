"""Train one model from a YAML config, then evaluate the best checkpoint on the config's targets.

A run that already finished (``DONE`` in its folder) is skipped; an interrupted one resumes from its
``last.pt`` (``--resume auto``, the default) if its config is unchanged.

Example:
    python scripts/train.py configs/smoke/unet_idrid.yaml
    python scripts/train.py configs/smoke/unet_idrid.yaml --set train.epochs=1 model.encoder_weights=null
    python scripts/train.py configs/benchmark/unet.yaml --overwrite   # retrain from scratch
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lesionbench.config import ExperimentConfig, load_config
from lesionbench.data import load_records
from lesionbench.engine import train


def keep_available_eval_targets(config: ExperimentConfig) -> None:
    """Drop evaluation targets whose images or masks are not all on disk, with a warning.

    Training data is never skipped (a missing file fails the run). This only keeps a dataset that has
    not been downloaded yet from failing a finished training run; evaluate it later with
    scripts/evaluate_runs.py.
    """
    root, kept = Path(config.data.root), []
    for target in config.evaluate:
        try:
            records = load_records(config.data.manifests, [target.dataset], target.splits)
        except FileNotFoundError as error:
            print(f"[train.py] WARNING: not evaluating {target.dataset}: {error}", file=sys.stderr)
            continue
        paths = [path for record in records for path in (record.image, *record.masks.values())]
        missing = [path for path in paths if not (root / path).is_file()]
        if not records or missing:
            example = f", e.g. {root / missing[0]}" if missing else ""
            print(
                f"[train.py] WARNING: not evaluating {target.dataset}/{'+'.join(target.splits)}: "
                f"{len(missing)}/{len(paths)} files missing{example}. "
                "Run scripts/evaluate_runs.py once it is there.",
                file=sys.stderr,
            )
            continue
        kept.append(target)
    config.evaluate = kept


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="dotted config overrides")
    parser.add_argument(
        "--resume",
        choices=["auto", "never"],
        default="auto",
        help="auto: continue an interrupted run from last.pt; never: restart it from scratch",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="delete the run's previous outputs (even if finished) and retrain",
    )
    parser.add_argument(
        "--eval-available-only",
        action="store_true",
        help="skip (with a warning) evaluation datasets whose files are not all present",
    )
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    if args.eval_available_only:
        keep_available_eval_targets(config)
    train(config, resume=args.resume == "auto", overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
