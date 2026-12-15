"""nnU-Net (Isensee et al., Nat. Methods 2021), trained in its own framework and scored with our metric code.

nnU-Net is not re-implemented: scripts/nnunet_export.py writes our preprocessed train/val images (FOV crop,
1024 px, uint8) as an nnU-Net dataset with one region per lesion (overlapping lesions; sigmoid outputs),
``nnUNetv2_train`` trains it with its defaults, and scripts/nnunet_import.py turns the result into a run
folder whose ``best.pt``/``last.pt`` hold this wrapper's state (the nnU-Net network weights). Evaluation
then runs through the same data pipeline, thresholds and metrics as every other model (lesionbench.engine).

``forward`` takes the ImageNet-normalised batch every model gets, recovers the exact uint8 image (the pixels
nnU-Net was trained on), and runs nnU-Net's own inference on it, image by image:

1. ``DefaultPreprocessor.run_case_npy`` (crop to the non-zero region, per-channel z-score; the 2d
   configuration does not resample these images, which is checked);
2. ``nnUNetPredictor.predict_sliding_window_return_logits`` with nnU-Net's defaults (tile step 0.5, Gaussian
   tile weighting, test-time mirroring on both axes, fp16 autocast and fp16 accumulation);
3. the raw region logits (what nnU-Net applies its sigmoid to) are pasted back into the uncropped frame;
   pixels outside nnU-Net's crop box get ``OUTSIDE_LOGIT``. They are black, hence outside the FOV, which the
   metrics ignore.

Raw logits, not ``log(p / (1 - p))`` of exported probabilities: float32 probabilities saturate near 1 and
would tie the most confident pixels (the problem of metric version 1). nnU-Net accumulates its logits in
fp16 (resolution about 0.008 at |logit| ~ 10, 0.03 at ~ 40), its default behaviour, kept as is.

Config (written by scripts/nnunet_import.py)::

    model:
      arch: nnunet
      encoder: nnunet
      encoder_weights: null          # the weights are the checkpoint's model state
      params:
        model_dir: /.../<run>/nnunet  # plans.json and dataset.json of the trained model
        lesions: [MA, HE, EX, SE]     # output channel order (= data.lesions); regions matched by name
        configuration: 2d
        trainer: nnUNetTrainer
        mirroring_axes: [0, 1]
        tile_step_size: 0.5
        use_gaussian: true
        use_mirroring: true

Needs ``nnunetv2`` (installed only in the nnU-Net environment, see slurm/env.sh ``LB_VENV``); it is imported
when an nnU-Net model is built.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from torch import nn

from lesionbench.models.common import split_params, to_unit_range
from lesionbench.models.registry import BuildContext, ModelConfig, register

logger = logging.getLogger(__name__)

#: Logit outside nnU-Net's crop box (black pixels, outside the FOV). Inside the metric's [-50, 50] range.
OUTSIDE_LOGIT = -50.0
#: Largest distance of ``255 x`` (unit-range input) from an integer accepted as an exact uint8 image.
UINT8_TOLERANCE = 1e-3
#: nnU-Net's spacing for 2D natural images (NaturalImage2DIO).
NATURAL_IMAGE_SPACING = (999, 1, 1)

DEFAULTS = {
    "model_dir": None,
    "lesions": None,  # the run's lesion order (output channels); default: nnU-Net's region order
    "configuration": "2d",
    "trainer": "nnUNetTrainer",
    "mirroring_axes": [0, 1],
    "tile_step_size": 0.5,
    "use_gaussian": True,
    "use_mirroring": True,
}


def to_uint8_values(image: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalised batch -> the 0..255 integer values (float) it was made from; raises otherwise."""
    values = to_unit_range(image.float()) * 255.0
    rounded = values.round()
    error = float((values - rounded).abs().max()) if values.numel() else 0.0
    if error > UINT8_TOLERANCE or rounded.min() < 0 or rounded.max() > 255:
        raise ValueError(f"input is not an ImageNet-normalised uint8 image (max distance {error:.2e})")
    return rounded


def paste_into_frame(logits: torch.Tensor, bbox: list[list[int]], shape: tuple[int, int]) -> torch.Tensor:
    """``logits`` [C, 1, h, w] of nnU-Net's crop -> [C, H, W] in the full frame, ``OUTSIDE_LOGIT`` around."""
    (z0, z1), (x0, x1), (y0, y1) = bbox
    if (z0, z1) != (0, 1) or logits.shape[1:] != (1, x1 - x0, y1 - y0):
        raise ValueError(f"logits {tuple(logits.shape)} do not fit the crop box {bbox}")
    out = logits.new_full((logits.shape[0], *shape), OUTSIDE_LOGIT, dtype=torch.float32)
    out[:, x0:x1, y0:y1] = logits[:, 0].float()
    return out


class NnUNet(nn.Module):
    """nnU-Net's network (``.network``) plus its preprocessing and sliding-window inference (eval only).

    Output channels follow ``lesions`` (the run's lesion order); nnU-Net's regions are matched by name.
    """

    def __init__(
        self,
        plans: dict,
        dataset_json: dict,
        lesions: list[str],
        configuration: str = "2d",
        trainer: str = "nnUNetTrainer",
        mirroring_axes: list[int] | None = (0, 1),
        tile_step_size: float = 0.5,
        use_gaussian: bool = True,
        use_mirroring: bool = True,
    ) -> None:
        super().__init__()
        from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

        self.plans_manager = PlansManager(plans)
        self.configuration_manager = self.plans_manager.get_configuration(configuration)
        self.dataset_json = dataset_json
        self.label_manager = self.plans_manager.get_label_manager(dataset_json)
        if list(self.plans_manager.transpose_forward) != [0, 1, 2]:
            raise ValueError(
                f"plans transpose the axes ({self.plans_manager.transpose_forward}); not supported"
            )
        if not self.label_manager.has_regions:
            raise ValueError("expected a region-based nnU-Net dataset (one sigmoid region per lesion)")

        regions = [
            name for name, value in dataset_json["labels"].items() if name not in ("background", "ignore")
        ]
        if sorted(regions) != sorted(lesions):
            raise ValueError(f"nnU-Net regions {regions} do not match the run's lesions {lesions}")
        self.register_buffer("channel_order", torch.tensor([regions.index(name) for name in lesions]),
                             persistent=False)  # fmt: skip

        trainer_class = recursive_find_trainer_class_by_name(trainer)  # as nnUNetPredictor finds it
        self.network = trainer_class.build_network_architecture(
            self.plans_manager,
            self.configuration_manager,
            determine_num_input_channels(self.plans_manager, self.configuration_manager, dataset_json),
            self.label_manager.num_segmentation_heads,
            enable_deep_supervision=False,
        )
        self.trainer = trainer
        self.mirroring_axes = tuple(mirroring_axes) if mirroring_axes is not None else None
        self.tile_step_size, self.use_gaussian, self.use_mirroring = (
            tile_step_size,
            use_gaussian,
            use_mirroring,
        )
        self._predictor = None
        self._predictor_device = None

    def train(self, mode: bool = True) -> NnUNet:
        if mode:
            raise RuntimeError("the nnU-Net wrapper is for inference only (train with nnUNetv2_train)")
        return super().train(False)

    def _get_predictor(self, device: torch.device):
        if self._predictor is None or self._predictor_device != device:
            from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

            benchmark = torch.backends.cudnn.benchmark  # nnUNetPredictor switches it on globally; restore it
            predictor = nnUNetPredictor(
                tile_step_size=self.tile_step_size,
                use_gaussian=self.use_gaussian,
                use_mirroring=self.use_mirroring,
                perform_everything_on_device=device.type == "cuda",
                device=device,
                verbose=False,
                allow_tqdm=False,
            )
            torch.backends.cudnn.benchmark = benchmark
            predictor.manual_initialization(
                self.network, self.plans_manager, self.configuration_manager, None, self.dataset_json,
                self.trainer, self.mirroring_axes,
            )  # fmt: skip
            if predictor.network is not self.network:  # e.g. torch.compile via nnUNet_compile
                raise RuntimeError("nnUNetPredictor replaced the network (unset nnUNet_compile)")
            self._predictor, self._predictor_device = predictor, device
        return self._predictor

    def preprocess(self, values: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """One image's 0..255 values [3, H, W] -> nnU-Net's preprocessed array [3, 1, h, w] and properties."""
        data = values.detach().cpu().numpy()[:, None]  # (c, 1, X, Y) as NaturalImage2DIO reads a PNG
        preprocessor = self.configuration_manager.preprocessor_class(verbose=False)
        processed, _, properties = preprocessor.run_case_npy(
            data, None, {"spacing": NATURAL_IMAGE_SPACING}, self.plans_manager, self.configuration_manager,
            self.dataset_json,
        )  # fmt: skip
        if tuple(processed.shape[1:]) != tuple(properties["shape_after_cropping_and_before_resampling"]):
            raise ValueError(
                "nnU-Net resampled the image; the wrapper assumes the 2d configuration keeps its size"
            )
        return torch.from_numpy(processed), properties

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.training:
            raise RuntimeError("the nnU-Net wrapper is for inference only")
        with torch.autocast(image.device.type, enabled=False):
            values = to_uint8_values(image)
        predictor = self._get_predictor(image.device)
        outputs = []
        for one in values:
            processed, properties = self.preprocess(one)
            logits = predictor.predict_sliding_window_return_logits(processed.to(image.device))
            frame = paste_into_frame(logits, properties["bbox_used_for_cropping"], tuple(one.shape[1:]))
            outputs.append(frame.to(image.device).index_select(0, self.channel_order))
        return torch.stack(outputs).clone()  # a normal tensor (the predictor returns inference-mode tensors)


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"nnU-Net file not found: {path}")
    return json.loads(path.read_text())


@register("nnunet")
def build_nnunet(config: ModelConfig, context: BuildContext) -> nn.Module:
    own, rest = split_params(config.params, DEFAULTS)
    if rest:
        raise ValueError(f"Unknown model.params for arch 'nnunet': {sorted(rest)}")
    if config.encoder != "nnunet" or config.encoder_weights is not None:
        raise ValueError(
            "arch 'nnunet' takes encoder: nnunet and encoder_weights: null (weights are in the checkpoint)"
        )
    if own["model_dir"] is None:
        raise ValueError("arch 'nnunet' needs model.params.model_dir (plans.json, dataset.json)")
    model_dir = Path(own["model_dir"])
    dataset_json = _read_json(model_dir / "dataset.json")
    regions = [name for name in dataset_json["labels"] if name not in ("background", "ignore")]
    lesions = list(own["lesions"] or regions)
    if len(lesions) != context.num_classes:
        raise ValueError(f"nnU-Net model predicts {len(lesions)} lesions, the run {context.num_classes}")
    return NnUNet(
        _read_json(model_dir / "plans.json"),
        dataset_json,
        lesions=lesions,
        configuration=own["configuration"],
        trainer=own["trainer"],
        mirroring_axes=own["mirroring_axes"],
        tile_step_size=own["tile_step_size"],
        use_gaussian=own["use_gaussian"],
        use_mirroring=own["use_mirroring"],
    ).eval()
