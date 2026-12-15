"""Extract the encoder and lesion decoder from the public RetSAM checkpoint (lesionbench.models.retsam).

The public checkpoint (Hugging Face ``JerryWzh/RetSAM_public``, ``retsam_v1_for_public.ckpt``, 9.2 GB) is a
PyTorch Lightning checkpoint: weights of the encoder, five task decoders and a coordinate head under
``state_dict`` (prefix ``model.``), plus optimizer state. This keeps ``swinViT.*`` and the lesion decoder
``decoder_modules.4.*`` (RetSAM names, prefix ``model.`` removed) and writes:

    <out-dir>/retsam_lesion.pth   the selected tensors (about 0.9 GB)
    <out-dir>/SOURCE.json         provenance: source repo, revision, file sha256, checkpoint epoch/step,
                                  hyper-parameters, tensor counts, sha256 of the output

It then rebuilds a RetSAM model with the checkpoint's own 5-class lesion head and loads the output into it,
so a file that does not match the architecture is caught here.

Example:
    python scripts/extract_retsam_weights.py \
        $LB_WEIGHTS/retsam/original/retsam_v1_for_public.ckpt --out-dir $LB_WEIGHTS/retsam \
        --revision 8e0b320c7c4d2f235d744e5bb482585b859f3dd8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

import torch

from lesionbench.models.retsam import LESION_DECODER, RetSAM, load_retsam_weights

logger = logging.getLogger("extract_retsam_weights")

REPO_ID = "JerryWzh/RetSAM_public"
#: Tensor counts of the public checkpoint (parameters + buffers): encoder and one task decoder.
EXPECTED_COUNTS = {"swinViT": 350, "decoder": 33}
#: The public lesion head: background, haemorrhage, exudate, cotton-wool spot, drusen.
LESION_CLASSES = 5


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def select(state: dict[str, torch.Tensor], decoder_index: int = LESION_DECODER) -> dict[str, torch.Tensor]:
    """Keep ``model.swinViT.*`` and ``model.decoder_modules.<i>.*``, without the ``model.`` prefix."""
    if not all(key.startswith("model.") for key in state):
        raise ValueError("expected every state_dict entry under 'model.' (Lightning module attribute)")
    decoder = f"decoder_modules.{decoder_index}."
    out = {}
    for key, value in state.items():
        name = key[len("model.") :]
        if name.startswith(("swinViT.", decoder)):
            out[name] = value.clone()  # detach from the memory-mapped checkpoint
    counts = {
        "swinViT": sum(k.startswith("swinViT.") for k in out),
        "decoder": sum(k.startswith(decoder) for k in out),
    }
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"tensor counts {counts}, expected {EXPECTED_COUNTS}")
    head = out[f"{decoder}out.conv.conv.weight"]
    if head.shape[0] != LESION_CLASSES:
        raise ValueError(
            f"decoder {decoder_index} has {head.shape[0]} outputs, the lesion head has {LESION_CLASSES}"
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="retsam_v1_for_public.ckpt")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Hugging Face commit the checkpoint came from")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    source_sha = sha256(args.checkpoint)
    logger.info("source sha256 %s", source_sha)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = select(checkpoint["state_dict"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "retsam_lesion.pth"
    tmp = out.with_name(out.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(out)

    model = RetSAM(num_classes=LESION_CLASSES)
    load_retsam_weights(model, out, load_head=True)  # raises unless every tensor matches

    info = {
        "source": {
            "repo_id": REPO_ID,
            "revision": args.revision,
            "filename": args.checkpoint.name,
            "size_bytes": args.checkpoint.stat().st_size,
            "sha256": source_sha,
            "epoch": checkpoint.get("epoch"),
            "global_step": checkpoint.get("global_step"),
            "pytorch_lightning_version": checkpoint.get("pytorch-lightning_version"),
            "hyper_parameters": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in checkpoint.get("hyper_parameters", {}).items()
            },  # fmt: skip
        },
        "kept": {
            "encoder": "swinViT.*",
            "decoder": f"decoder_modules.{LESION_DECODER}.* (lesion_s1: background, haemorrhage, exudate, "
            "cotton-wool spot, drusen)",
            "tensors": len(state),
            "parameters": int(sum(v.numel() for v in state.values() if v.is_floating_point())),
        },
        "output": {"file": out.name, "size_bytes": out.stat().st_size, "sha256": sha256(out)},
        "written": datetime.now().isoformat(timespec="seconds"),
    }
    (args.out_dir / "SOURCE.json").write_text(json.dumps(info, indent=2) + "\n")
    logger.info("wrote %s (%d tensors, %.1f M parameters) and SOURCE.json", out, len(state),
                info["kept"]["parameters"] / 1e6)  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
