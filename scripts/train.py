"""Train one model from a YAML config, then evaluate the best checkpoint on the config's targets.

Example:
    python scripts/train.py configs/smoke/unet_idrid.yaml
    python scripts/train.py configs/smoke/unet_idrid.yaml --set train.epochs=1 model.encoder_weights=null
"""

from __future__ import annotations

import argparse
import sys

from lesionbench.config import load_config
from lesionbench.engine import train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="dotted config overrides")
    args = parser.parse_args()
    train(load_config(args.config, args.set))
    return 0


if __name__ == "__main__":
    sys.exit(main())
