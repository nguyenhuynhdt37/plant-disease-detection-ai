"""Minority-class image enrichment for PlantVillage (Phase 05).

WeightedRandomSampler decides *how often* a minority image is drawn, but every
draw shows the same picture again. The operators here decide *what* is shown:
each time a minority sample is drawn it can be turned into a new, plausible
image of the same class, so repeated draws stop being exact copies.

Two operators, both label-preserving:

* Lesion Transplant (disease classes): lesion pixels of a minority image are
  transplanted onto a healthy leaf of the *same crop*. The result keeps the
  donor's disease label. It needs a ``<Crop>___healthy`` class in train.
* Leaf Re-compose (every class, including minority healthy classes): the leaf
  is segmented, geometrically re-posed and composited onto the background of
  another training image.

Segmentation uses colour heuristics that suit PlantVillage's uniform lab
backgrounds. It is approximate by design; whenever a mask looks unreliable the
operator falls back to the original image instead of producing a broken one.
Only training rows are used as hosts/backgrounds, so val/test never leak in.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from scipy import ndimage
import torch

from src.data import PlantDataset


WORK_SIZE = 256

# Fractions of the leaf area a lesion mask must cover to be trusted.
MIN_LESION_FRACTION = 0.01
MAX_LESION_FRACTION = 0.60
# Fraction of the image a leaf mask must cover to be trusted.
MIN_LEAF_FRACTION = 0.05
MAX_LEAF_FRACTION = 0.95


def get_crop_name(class_name: str) -> str:
    """'Tomato___Leaf_Mold' -> 'Tomato'."""

    return class_name.split("___")[0]


def is_healthy_class(class_name: str) -> bool:
    return class_name.endswith("___healthy")


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------

def _largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(mask)
    if count == 0:
        return mask
    sizes = ndimage.sum(mask, labels, index=range(1, count + 1))
    return labels == (int(np.argmax(sizes)) + 1)


def leaf_mask(image: Image.Image) -> np.ndarray:
    """Boolean leaf mask: saturated or green-dominant pixels, cleaned up."""

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    hsv = np.asarray(image.convert("HSV"), dtype=np.float32)
    excess_green = 2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]

    mask = (hsv[..., 1] > 60) | (excess_green > 25)
    mask = ndimage.binary_opening(mask, iterations=2)
    mask = _largest_component(mask)
    mask = ndimage.binary_closing(mask, iterations=3)
    return ndimage.binary_fill_holes(mask)


def lesion_mask(image: Image.Image, leaf: np.ndarray) -> np.ndarray:
    """Boolean lesion mask: leaf pixels that are not healthy green.

    PIL hue is 0-255; healthy green sits roughly in 40-125. Brown, yellow-brown,
    dark necrosis and whitish powdery patches fall outside that band.
    """

    hsv = np.asarray(image.convert("HSV"), dtype=np.float32)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    off_green = (hue < 40) | (hue > 125)
    necrotic = val < 70
    powdery = (sat < 45) & (val > 150)

    mask = leaf & (off_green | necrotic | powdery)
    mask = ndimage.binary_opening(mask, iterations=1)
    labels, count = ndimage.label(mask)
    if count:
        sizes = ndimage.sum(mask, labels, index=range(1, count + 1))
        keep = np.isin(labels, np.flatnonzero(sizes >= 12) + 1)
        mask = mask & keep
    return mask


def _mask_fraction_ok(mask: np.ndarray, low: float, high: float, reference: np.ndarray | None = None) -> bool:
    denominator = reference.sum() if reference is not None else mask.size
    if denominator == 0:
        return False
    fraction = mask.sum() / denominator
    return low <= fraction <= high


# ---------------------------------------------------------------------------
# Geometry / compositing helpers
# ---------------------------------------------------------------------------

def _random_affine(image: Image.Image, mask: np.ndarray, rng: np.random.Generator,
                   max_rotation: float, scale_range: tuple[float, float], max_shift: float):
    """Apply one random flip/rotate/scale/shift to an image and its mask."""

    mask_image = Image.fromarray(mask.astype(np.uint8) * 255)

    if rng.random() < 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
        mask_image = mask_image.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        image = image.transpose(Image.FLIP_TOP_BOTTOM)
        mask_image = mask_image.transpose(Image.FLIP_TOP_BOTTOM)

    angle = float(rng.uniform(-max_rotation, max_rotation))
    scale = float(rng.uniform(*scale_range))
    size = image.size[0]
    shift_x = int(rng.uniform(-max_shift, max_shift) * size)
    shift_y = int(rng.uniform(-max_shift, max_shift) * size)

    def transform(img: Image.Image, resample) -> Image.Image:
        img = img.rotate(angle, resample=resample, translate=(shift_x, shift_y))
        if abs(scale - 1.0) > 1e-3:
            new_size = max(8, int(size * scale))
            img = img.resize((new_size, new_size), resample)
            canvas = Image.new(img.mode, (size, size))
            offset = (size - new_size) // 2
            if new_size >= size:
                img = img.crop((-offset, -offset, -offset + size, -offset + size))
                canvas = img
            else:
                canvas.paste(img, (offset, offset))
            img = canvas
        return img

    # Pixels rotated/shifted in from outside the frame are black; drop them from
    # the mask (with a small margin) so they never get composited as leaf.
    valid = transform(Image.new("L", image.size, 255), Image.NEAREST)
    valid = ndimage.binary_erosion(np.asarray(valid) > 127, iterations=3)

    image = transform(image, Image.BILINEAR)
    mask_image = transform(mask_image, Image.NEAREST)
    return image, (np.asarray(mask_image) > 127) & valid


def _feathered_alpha(mask: np.ndarray, radius: float) -> np.ndarray:
    alpha = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(alpha, dtype=np.float32)[..., None] / 255.0


def _composite(foreground: Image.Image, background: Image.Image, alpha: np.ndarray) -> Image.Image:
    fg = np.asarray(foreground.convert("RGB"), dtype=np.float32)
    bg = np.asarray(background.convert("RGB"), dtype=np.float32)
    out = alpha * fg + (1.0 - alpha) * bg
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _background_plate(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Background of an image with its leaf removed and filled in."""

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    leaf = ndimage.binary_dilation(leaf_mask(image), iterations=4)
    background_pixels = rgb[~leaf]
    if background_pixels.shape[0] < 0.05 * leaf.size:
        fill = np.full(3, 200.0, dtype=np.float32)
    else:
        fill = np.median(background_pixels, axis=0)

    noise = rng.normal(0.0, 6.0, size=rgb.shape).astype(np.float32)
    plate = np.where(leaf[..., None], fill + noise, rgb)
    plate_image = Image.fromarray(np.clip(plate, 0, 255).astype(np.uint8))
    return plate_image.filter(ImageFilter.GaussianBlur(2.0))


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

def lesion_transplant(donor: Image.Image, host: Image.Image, rng: np.random.Generator) -> Image.Image | None:
    """Transplant donor lesions onto a healthy host leaf. None if unreliable."""

    donor = donor.convert("RGB").resize((WORK_SIZE, WORK_SIZE), Image.BILINEAR)
    host = host.convert("RGB").resize((WORK_SIZE, WORK_SIZE), Image.BILINEAR)

    donor_leaf = leaf_mask(donor)
    host_leaf = leaf_mask(host)
    if not (_mask_fraction_ok(donor_leaf, MIN_LEAF_FRACTION, MAX_LEAF_FRACTION)
            and _mask_fraction_ok(host_leaf, MIN_LEAF_FRACTION, MAX_LEAF_FRACTION)):
        return None

    lesions = lesion_mask(donor, donor_leaf)
    if not _mask_fraction_ok(lesions, MIN_LESION_FRACTION, MAX_LESION_FRACTION, reference=donor_leaf):
        return None

    # Move lesions to a new position, then keep only what lands on the host leaf.
    donor, lesions = _random_affine(donor, lesions, rng, max_rotation=25,
                                    scale_range=(0.9, 1.1), max_shift=0.08)
    lesions = lesions & ndimage.binary_erosion(host_leaf, iterations=2)
    if lesions.sum() < MIN_LESION_FRACTION * host_leaf.sum():
        return None

    # Match the donor's brightness to the host leaf so lesions do not look pasted.
    donor_rgb = np.asarray(donor, dtype=np.float32)
    host_rgb = np.asarray(host, dtype=np.float32)
    gain = (host_rgb[host_leaf].mean() + 1e-6) / (donor_rgb[lesions].mean() + 1e-6)
    gain = float(np.clip(gain, 0.85, 1.15))
    donor = Image.fromarray(np.clip(donor_rgb * gain, 0, 255).astype(np.uint8))

    alpha = _feathered_alpha(lesions, radius=1.5)
    return _composite(donor, host, alpha)


def leaf_recompose(image: Image.Image, background_source: Image.Image, rng: np.random.Generator) -> Image.Image | None:
    """Re-pose the leaf and place it on another image's background."""

    image = image.convert("RGB").resize((WORK_SIZE, WORK_SIZE), Image.BILINEAR)
    background_source = background_source.convert("RGB").resize((WORK_SIZE, WORK_SIZE), Image.BILINEAR)

    leaf = leaf_mask(image)
    if not _mask_fraction_ok(leaf, MIN_LEAF_FRACTION, MAX_LEAF_FRACTION):
        return None

    image, leaf = _random_affine(image, leaf, rng, max_rotation=35,
                                 scale_range=(0.8, 1.05), max_shift=0.10)
    if not _mask_fraction_ok(leaf, MIN_LEAF_FRACTION * 0.5, MAX_LEAF_FRACTION):
        return None

    plate = _background_plate(background_source, rng)
    alpha = _feathered_alpha(leaf, radius=2.0)
    return _composite(image, plate, alpha)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

ENRICHMENT_MODES = ("lesion", "recompose", "full")


class EnrichedPlantDataset(PlantDataset):
    """PlantDataset that enriches minority samples on the fly.

    Each time a sample of ``enrich_class_ids`` is drawn, with probability
    ``enrich_prob`` it is replaced by a new image from one operator:

    * ``mode='lesion'``    -> Lesion Transplant only (disease classes).
    * ``mode='recompose'`` -> Leaf Re-compose only (all enriched classes).
    * ``mode='full'``      -> Lesion Transplant for disease classes that have a
      healthy host (50/50 with Re-compose), Re-compose for the rest.

    Failed operators fall back to the original image. ``stats`` counts what
    happened so the notebook can report the real enrichment rate.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        base_dir: Path,
        enrich_class_ids,
        mode: str = "full",
        enrich_prob: float = 0.5,
        dataset_name: str = "color",
        transform=None,
        host_df: pd.DataFrame | None = None,
    ) -> None:
        super().__init__(df=df, base_dir=base_dir, dataset_name=dataset_name, transform=transform)
        if mode not in ENRICHMENT_MODES:
            raise ValueError(f"mode must be one of {ENRICHMENT_MODES}, got {mode!r}")

        self.mode = mode
        self.enrich_prob = float(enrich_prob)
        self.enrich_class_ids = {int(class_id) for class_id in enrich_class_ids}

        pool = (host_df if host_df is not None else df).drop_duplicates("relative_path").reset_index(drop=True)
        self.background_pool = pool
        self.healthy_hosts = {
            get_crop_name(name): group.reset_index(drop=True)
            for name, group in pool[pool["class_name"].map(is_healthy_class)].groupby("class_name")
        }
        self.stats = {"drawn": 0, "lesion": 0, "recompose": 0, "fallback": 0}

    def _load(self, row: pd.Series) -> Image.Image:
        return Image.open(self._resolve_image_path(row)).convert("RGB")

    def _pick(self, pool: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
        return pool.iloc[int(rng.integers(len(pool)))]

    def _operator_for(self, class_name: str, rng: np.random.Generator) -> str:
        has_host = (not is_healthy_class(class_name)) and get_crop_name(class_name) in self.healthy_hosts
        if self.mode == "lesion":
            return "lesion" if has_host else "none"
        if self.mode == "recompose":
            return "recompose"
        return "lesion" if has_host and rng.random() < 0.5 else "recompose"

    def enrich(self, image: Image.Image, class_name: str, rng: np.random.Generator) -> tuple[Image.Image, str]:
        """Return (image, operator_used). Public so the notebook can visualise it."""

        operator = self._operator_for(class_name, rng)
        result = None
        if operator == "lesion":
            host = self._load(self._pick(self.healthy_hosts[get_crop_name(class_name)], rng))
            result = lesion_transplant(image, host, rng)
        elif operator == "recompose":
            background = self._load(self._pick(self.background_pool, rng))
            result = leaf_recompose(image, background, rng)

        if result is None:
            return image, "fallback" if operator != "none" else "none"
        return result, operator

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = self._load(row)
        class_id = int(row["class_id"])

        if class_id in self.enrich_class_ids:
            # Seeded from torch so set_seed() keeps runs reproducible.
            rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            if rng.random() < self.enrich_prob:
                self.stats["drawn"] += 1
                image, operator = self.enrich(image, row["class_name"], rng)
                if operator in self.stats:
                    self.stats[operator] += 1

        if self.transform:
            image = self.transform(image)
        return image, class_id


def compute_tempered_sampler_weights(class_counts: pd.Series, num_classes: int, alpha: float = 0.5) -> np.ndarray:
    """Sampler class weights 1 / n_c**alpha.

    alpha=1 is inverse frequency (every class drawn equally often); alpha=0 is
    plain uniform sampling. Values in between soften how many times a
    minority image is repeated per epoch.
    """

    counts = np.ones(num_classes, dtype=np.float32)
    for class_id, count in class_counts.items():
        counts[int(class_id)] = max(float(count), 1.0)
    weights = 1.0 / np.power(counts, alpha)
    return (weights / weights.sum() * num_classes).astype(np.float32)
