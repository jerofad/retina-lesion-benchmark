"""Synthetic image degradations for the robustness experiment (docs/QUALITY_ROBUSTNESS_PLAN.md, Part C).

Applied at test time to the preprocessed image (``FundusPreprocessor`` output: FOV-cropped, square, 1024 px),
so a severity means the same thing on every dataset whatever its native resolution. Only pixels inside the
field of view change; pixels outside it keep their clean values (black, a grey camera background, or the
anti-aliased rim), and masks and FOV are never touched. The random parts (illumination direction, noise,
the geometry of ``light``) come from a generator seeded by ``sha256(name | severity | sample_id)``, so every
model sees bit-identical degraded images whatever the DataLoader worker layout. ``light`` seeds without the
severity, so its three severities share one geometry and differ only in intensity.

Corruptions and their single parameter ``value``:

==============  =======================================================================  ==================
name            model                                                                    value
==============  =======================================================================  ==================
defocus         Shen et al. ``DE_BLUR``: Gaussian kernel ``k`` x ``k`` px with sigma      kernel width k
                2.5 k (wider than the kernel, so close to a box blur), normalised         (odd, px at 1024)
                inside the FOV
light           Shen et al. ``DE_ILLUMINATION`` (light transmission disturbance):         intensity lambda
                brightness / contrast / saturation, a coloured halo ring at the           (1 = Shen's
                periphery, a dark "hole" disk; geometry from Shen's ranges, intensity     strongest setting)
                at the degrading end of Shen's ranges scaled by ``value``
haze            veil ``t * I + (1 - t) * A``; ``A`` = the image's mean FOV colour,        transmission t
                brightened half-way to white (cataract / media opacity; not Shen)
blur            Gaussian blur sigma normalised inside the FOV (first design, not used)   sigma in px
illumination    multiplicative gain falling linearly across the FOV, along a random       minimum gain
                direction (first design, not used)
noise           additive Gaussian noise, independent per pixel and channel (not used)     sd on 0-255 scale
jpeg            JPEG compression and decompression (not used)                            quality (1-100)
none            identity (checks that the degraded path reproduces clean results)        unused
==============  =======================================================================  ==================

Sources. ``defocus`` and ``light`` follow the released degradation code of Shen et al., "Modeling and
enhancing low-quality retinal fundus images", IEEE TMI 2021 (github.com/HzFu/EyeQ_enhancement, commit
cbd4a27, ``degradation_code/load_params_de.py``), which works on 512 px images in [0, 1]. Spatial sizes
there are fractions of the image width, so they carry over to 1024 px unchanged. Deviations, all stated in
the plan: the paper's Eq. 3 adds noise to the blur but the released code does not, and neither does
``defocus``; blur is normalised inside the FOV instead of darkening the rim; Shen samples every parameter at
random, here the intensities are fixed per severity; the colour operations follow torchvision's tensor
semantics (Shen applies the same torchvision functions to PIL images, which differs only in uint8 rounding).
``haze`` is a cataract-style atmospheric-scattering veil, not part of Shen's model. Severities are
calibrated with the image-quality grader (scripts/calibrate_degradations.py) and stored in
``configs/quality/degradations.json``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CORRUPTIONS = ("defocus", "light", "haze", "blur", "illumination", "noise", "jpeg")
SEVERITY_FREE_RNG = frozenset({"light"})  # one geometry per image for all severities
NONE = "none"


def degradation_rng(name: str, severity: int, sample_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{name}|{severity}|{sample_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


@dataclass(frozen=True)
class Degradation:
    """One corruption at one severity; called as ``degradation(image, fov, sample_id) -> image``."""

    name: str
    severity: int = 0
    value: float = 0.0

    def __post_init__(self) -> None:
        if self.name not in (*CORRUPTIONS, NONE):
            raise ValueError(f"unknown degradation {self.name!r}; expected one of {CORRUPTIONS + (NONE,)}")
        if self.name == NONE:
            if self.severity != 0:
                raise ValueError("the 'none' degradation has severity 0")
        elif self.severity < 1:
            raise ValueError(f"{self.name}: severity must be >= 1")
        _check_value(self.name, self.value)

    @property
    def tag(self) -> str:
        """Folder suffix and command-line name, e.g. ``blur-s2`` (``none`` for the identity)."""
        return NONE if self.name == NONE else f"{self.name}-s{self.severity}"

    def __call__(self, image: np.ndarray, fov: np.ndarray, sample_id: str) -> np.ndarray:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"expected an H x W x 3 uint8 image, got {image.dtype} {image.shape}")
        if fov.shape != image.shape[:2]:
            raise ValueError(f"FOV {fov.shape} does not match image {image.shape[:2]}")
        if self.name == NONE:
            return image
        severity = 0 if self.name in SEVERITY_FREE_RNG else self.severity
        rng = degradation_rng(self.name, severity, sample_id)
        degraded = _APPLY[self.name](image, fov.astype(bool), self.value, rng)
        return np.where(fov[..., None].astype(bool), degraded, image).astype(np.uint8)


def _check_value(name: str, value: float) -> None:
    ok = {
        NONE: lambda v: True,
        "defocus": lambda v: v >= 1 and float(v).is_integer() and int(v) % 2 == 1,
        "light": lambda v: 0 < v <= 2.5,  # keeps the brightness/contrast/saturation factors >= 0
        "blur": lambda v: v > 0,
        "illumination": lambda v: 0 <= v < 1,
        "haze": lambda v: 0 < v < 1,
        "noise": lambda v: v > 0,
        "jpeg": lambda v: 1 <= v <= 100 and float(v).is_integer(),
    }[name]
    if not ok(value):
        raise ValueError(f"{name}: invalid value {value}")


def _blur(image: np.ndarray, fov: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    weight = fov.astype(np.float32)
    blurred = cv2.GaussianBlur(image.astype(np.float32) * weight[..., None], (0, 0), sigma)
    norm = cv2.GaussianBlur(weight, (0, 0), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = blurred / norm[..., None]
    return np.clip(np.nan_to_num(out) + 0.5, 0, 255)


def _illumination(
    image: np.ndarray, fov: np.ndarray, min_gain: float, rng: np.random.Generator
) -> np.ndarray:
    theta = rng.uniform(0, 2 * np.pi)
    rows, cols = np.nonzero(fov)
    yy, xx = np.mgrid[0 : image.shape[0], 0 : image.shape[1]].astype(np.float32)
    projection = np.cos(theta) * xx + np.sin(theta) * yy
    inside = np.cos(theta) * cols + np.sin(theta) * rows
    low, high = float(inside.min()), float(inside.max())
    ramp = np.clip((projection - low) / max(high - low, 1.0), 0, 1)
    gain = 1.0 - (1.0 - min_gain) * ramp
    return np.clip(image.astype(np.float32) * gain[..., None] + 0.5, 0, 255)


def _haze(image: np.ndarray, fov: np.ndarray, transmission: float, rng: np.random.Generator) -> np.ndarray:
    mean = image[fov].astype(np.float32).mean(axis=0)
    veil = mean + 0.5 * (255.0 - mean)
    return np.clip(transmission * image.astype(np.float32) + (1 - transmission) * veil + 0.5, 0, 255)


def _noise(image: np.ndarray, fov: np.ndarray, sd: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sd, size=image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise + 0.5, 0, 255)


def _jpeg(image: np.ndarray, fov: np.ndarray, quality: float, rng: np.random.Generator) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _defocus(image: np.ndarray, fov: np.ndarray, width: float, rng: np.random.Generator) -> np.ndarray:
    """Shen ``DE_BLUR``: an odd ``k`` x ``k`` Gaussian kernel, sigma 2.5 k (Shen: k in [sigma/3, sigma/2])."""
    k = int(width)
    weight = fov.astype(np.float32)
    blurred = cv2.GaussianBlur(image.astype(np.float32) * weight[..., None], (k, k), 2.5 * k)
    norm = cv2.GaussianBlur(weight, (k, k), 2.5 * k)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = blurred / norm[..., None]
    return np.clip(np.nan_to_num(out) + 0.5, 0, 255)


# Shen's colour jitter: brightness 0.3, contrast 0.4, saturation 0.4 (factors drawn from [1 - x, 1 + x]).
LIGHT_COLOUR = {"brightness": 0.3, "contrast": 0.4, "saturation": 0.4}
# Shen's halo colours (weight_r / weight_g / weight_b, indexed by ``num``).
HALO_RGB = np.array([[251, 249, 246], [141, 238, 238], [177, 195, 147]], np.float32) / 255.0
GREY = np.array([0.2989, 0.587, 0.114], np.float32)  # torchvision rgb_to_grayscale


def adjust_brightness(img: np.ndarray, factor: float) -> np.ndarray:
    """torchvision ``adjust_brightness`` on a float image in [0, 1] (H x W x 3)."""
    return np.clip(factor * img, 0.0, 1.0)


def adjust_contrast(img: np.ndarray, factor: float) -> np.ndarray:
    """torchvision ``adjust_contrast``: blend with the mean grey level of the whole image."""
    mean = float((img @ GREY).mean())
    return np.clip(factor * img + (1.0 - factor) * mean, 0.0, 1.0)


def adjust_saturation(img: np.ndarray, factor: float) -> np.ndarray:
    """torchvision ``adjust_saturation``: blend with the image's own grey version."""
    grey = (img @ GREY)[..., None]
    return np.clip(factor * img + (1.0 - factor) * grey, 0.0, 1.0)


def _disk(h: int, w: int, centre: tuple[int, int], diameter: float) -> np.ndarray:
    """Shen's circle: ``sqrt((X - cx)^2 + (Y - cy)^2) <= int(diameter / 2)``; centre = (x, y)."""
    yy, xx = np.ogrid[:h, :w]
    return np.sqrt((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2) <= int(diameter / 2)


def _odd(n: int) -> int:
    return n + 1 if n % 2 == 0 else n


def light_params(h: int, w: int, rng: np.random.Generator, brightness: float) -> dict:
    """Shen's random draws for ``DE_HALO`` and ``DE_HOLE`` (``degrad_de.py``), with Shen's parameter names.

    Geometry only: the halo and hole intensities are applied later (scaled by the severity). Every value is
    drawn whatever the image, so the stream does not depend on the image content.
    """
    num = int(rng.integers(1 if brightness >= 0.2 else 0, 2, endpoint=True))
    cx = int(rng.integers(w // 2 - w // 8, w // 2 + w // 8, endpoint=True))
    cy = int(rng.integers(h // 2 - h // 8, h // 2 + h // 8, endpoint=True))
    dia_a = min(h, w) * (0.75 + 0.25 * rng.random())
    # Shen's expression, kept as written (it mixes h and w; identical for the square images used here).
    reach = np.sqrt(max(cx, h - cx) * max(cx, h - cx) + max(cy, h - cy) * max(cy, w - cy))
    dia_b_max = 2 * int(reach) / min(w, h)
    dia_b = min(h, w) * (1.0 + (dia_b_max - 1.0) * rng.random())
    dia_b += abs(max(cx - w / 2, cy - h / 2) + (max(w, h) * 2 / 3 if num == 0 else max(w, h) / 2))
    diameter = int(rng.integers(int(0.4 * w), int(0.7 * w), endpoint=True))
    centre = [int(rng.integers(w // 4, w * 3 // 4, endpoint=True)),
              int(rng.integers(h * 3 // 8, h * 5 // 8, endpoint=True))]  # fmt: skip
    rad_w = int(rng.integers(int(diameter * 0.55), int(diameter * 0.75), endpoint=True))
    rad_h = int(rng.integers(int(diameter * 0.55), int(diameter * 0.75), endpoint=True))
    sigma = 2 / 3 * max(rad_h, rad_w) * 1.2  # Shen: computed before the sizes are made odd
    return {
        "halo": {"num": num, "center_a": [cx, cy], "dia_a": dia_a, "center_b": [cx, cy], "dia_b": dia_b},
        "hole": {"diameter_circle": diameter, "center": centre, "rad_w": _odd(rad_w), "rad_h": _odd(rad_h),
                 "sigma": sigma,
                 "brightness": float(rng.uniform(-0.262, -0.26)),  # Shen: random.uniform(-0.26, -0.262)
                 "jitter": float(rng.random())},  # position inside [brightness - 0.06 m, brightness - 0.05 m]
    }  # fmt: skip


def hole_brightness(hole: dict, mean: float) -> float:
    """Shen's hole brightness for an image of mean intensity ``mean``; 0 (no hole) if ``mean <= 0.25``."""
    if mean <= 0.25:
        return 0.0
    low, high = hole["brightness"] - 0.06 * mean, hole["brightness"] - 0.05 * mean
    return low + (high - low) * hole["jitter"]


def _halo(img: np.ndarray, halo: dict, strength: float) -> np.ndarray:
    """Shen ``DE_HALO``: a blurred ring between two concentric circles, in one of three colours."""
    h, w = img.shape[:2]
    mean = float(img.mean())  # Shen: np.mean over the whole image and all channels
    centre = tuple(halo["center_a"])
    ring = np.abs(
        _disk(h, w, centre, halo["dia_a"]).astype(np.float32) - _disk(h, w, centre, halo["dia_b"])
    ) * np.float32(mean)
    dia = max(centre[0], h - centre[0], centre[1], h - centre[1]) * 2
    rad = int(abs(dia - halo["dia_a"]))
    ring = cv2.GaussianBlur(ring, (_odd(rad), _odd(rad)), 2 / 3 * rad)
    return np.clip(img + strength * ring[..., None] * HALO_RGB[halo["num"]], 0.0, 1.0)


def _hole(img: np.ndarray, fov: np.ndarray, hole: dict, strength: float) -> np.ndarray:
    """Shen ``DE_HOLE``: a blurred dark disk (under-exposure), skipped for dark images (mean <= 0.25)."""
    h, w = img.shape[:2]
    mean = float(img.sum() / (3 * max(int(fov.sum()), 1)))  # Shen: sum over the image / (3 x FOV pixels)
    factor = hole_brightness(hole, mean)
    if factor == 0.0:
        return img
    disk = _disk(h, w, tuple(hole["center"]), hole["diameter_circle"]).astype(np.float32) * np.float32(factor)
    disk = cv2.GaussianBlur(disk, (hole["rad_w"], hole["rad_h"]), hole["sigma"])
    return np.clip(img + strength * disk[..., None], 0.0, 1.0)


def _light(image: np.ndarray, fov: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Shen ``DE_ILLUMINATION`` = colour, then halo, then hole; intensities scaled by ``strength``."""
    img = image.astype(np.float32) / 255.0
    brightness = 1.0 - LIGHT_COLOUR["brightness"] * strength
    params = light_params(*img.shape[:2], rng, brightness)
    img = adjust_brightness(img, brightness)
    img = adjust_contrast(img, 1.0 - LIGHT_COLOUR["contrast"] * strength)
    img = adjust_saturation(img, 1.0 - LIGHT_COLOUR["saturation"] * strength)
    img = _halo(img, params["halo"], strength)
    img = _hole(img, fov, params["hole"], strength)
    return np.clip(img * 255.0 + 0.5, 0, 255)


_APPLY = {
    "defocus": _defocus, "light": _light, "haze": _haze, "blur": _blur, "illumination": _illumination,
    "noise": _noise, "jpeg": _jpeg,
}  # fmt: skip


# ---------------------------------------------------------------------------------------------
# Calibrated severities
# ---------------------------------------------------------------------------------------------


def load_degradations(path: Path | str) -> dict[str, Degradation]:
    """``tag -> Degradation`` for every calibrated corruption x severity in ``degradations.json``."""
    data = json.loads(Path(path).read_text())
    out = {}
    for name, entry in data["corruptions"].items():
        for severity, value in enumerate(entry["values"], start=1):
            degradation = Degradation(name, severity, float(value))
            out[degradation.tag] = degradation
    return out


def resolve_degradations(tags: list[str], path: Path | str | None) -> list[Degradation]:
    """Command-line tags (``blur-s2``, ``none``, ``all``) to degradations, in a fixed order."""
    needs_file = any(tag != NONE for tag in tags)
    calibrated = load_degradations(path) if path and needs_file else {}
    chosen: list[Degradation] = []
    for tag in tags:
        if tag == NONE:
            chosen.append(Degradation(NONE))
        elif tag == "all":
            if not calibrated:
                raise ValueError("'all' needs a degradations file")
            chosen += list(calibrated.values())
        elif tag in calibrated:
            chosen.append(calibrated[tag])
        else:
            raise ValueError(f"unknown degradation {tag!r}; calibrated: {sorted(calibrated)}")
    seen, unique = set(), []
    for degradation in chosen:
        if degradation.tag not in seen:
            seen.add(degradation.tag)
            unique.append(degradation)
    return unique
