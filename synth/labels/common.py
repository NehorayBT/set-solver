"""Shared helpers for the label tools."""
from __future__ import annotations

import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sampler.scene_sampler import project  # noqa: E402

NUMBERS = [1, 2, 3]
COLORS = ["red", "green", "purple"]
SHAPES = ["diamond", "oval", "squiggle"]
FILLS = ["solid", "striped", "empty"]


def card81_name(cid: int) -> str:
    f, s, c, n = cid % 3, (cid // 3) % 3, (cid // 9) % 3, cid // 27
    return f"{NUMBERS[n]}-{COLORS[c]}-{SHAPES[s]}-{FILLS[f]}"


def shape27_id(color: int, shape: int, fill: int) -> int:
    return (color * 3 + shape) * 3 + fill


def shape27_name(i: int) -> str:
    f, s, c = i % 3, (i // 3) % 3, i // 9
    return f"{COLORS[c]}-{SHAPES[s]}-{FILLS[f]}"


@lru_cache(maxsize=64)
def load_geometry(style: str, cards_dir: str = "cards/out") -> dict:
    return json.loads((ROOT / cards_dir / style / "geometry.json").read_text())


def card_to_world(pts_card_mm, card: dict, W: float, H: float) -> np.ndarray:
    """Card frame (mm, origin top-left, y down) -> world mm on the card's top face."""
    p = np.asarray(pts_card_mm, float)
    q = np.stack([p[:, 0] - W / 2, -(p[:, 1] - H / 2)], 1)
    a = math.radians(card["rot_deg"])
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    xy = q @ R.T + np.asarray(card["center_mm"])
    return np.concatenate([xy, np.full((len(xy), 1), card["z_mm"])], 1)


def decode_idmap(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """16-bit PNG written by render_scene.py -> (slot+1, region, class) uint8 arrays."""
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im.dtype == np.uint16:
        im = np.round(im.astype(np.float32) / 257.0).astype(np.uint8)
    b, g, r = cv2.split(im)
    return r, g, b


def polygon_area(p) -> float:
    p = np.asarray(p, float)
    return 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))


def mask_polygons(mask: np.ndarray, eps: float = 0.7, min_area: float = 4.0) -> list:
    """Outer contours of a binary mask, simplified, in continuous pixel coords, largest first."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < min_area:
            continue
        a = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(float) + 0.5
        if len(a) >= 3:
            out.append(a)
    out.sort(key=lambda p: -polygon_area(p))
    return [np.round(p, 2).tolist() for p in out]


def bbox_of_mask(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def clip_polygon_to_image(poly, w, h):
    """Convex clip (card outline / quad) against the image rectangle."""
    rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    area, inter = cv2.intersectConvexConvex(np.asarray(poly, np.float32), rect)
    if inter is None or area <= 0:
        return None
    return inter.reshape(-1, 2)


def canonical_corners(corners):
    """Card corners (card order TL, TR, BR, BL; first edge = short side) re-ordered so that
    the sequence starts at the higher of the two possible start corners (TL or BR — the card
    looks the same rotated 180 degrees). The order keeps the card's direction of travel."""
    c = np.asarray(corners, float)
    start = 0 if (c[0, 1], c[0, 0]) <= (c[2, 1], c[2, 0]) else 2
    return np.roll(c, -start, 0), [(start + i) % 4 for i in range(4)]


# ---------------------------------------------------------------------------
# camera-style post effects (applied by the exporters, deterministic per image)
# ---------------------------------------------------------------------------
def postfx(img: np.ndarray, rng: np.random.Generator, cfg: dict | None = None) -> np.ndarray:
    cfg = cfg or {}
    out = img
    # small exposure change (Blender already exposed for the cards); brightening is capped
    # so the brightest 0.5% of the image (usually card paper) never gets pushed into clipping
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    gain = rng.uniform(*cfg.get("gain", [0.75, 1.15]))
    hi = float(np.percentile(gray, 99.5)) + 1e-3
    if gain > 1.0:
        gain = max(1.0, min(gain, 248.0 / hi))
    wb = rng.uniform(*cfg.get("wb_gain", [0.92, 1.08]), 3)
    lut = np.stack([np.clip(np.arange(256) * gain * g, 0, 255) for g in wb], 1).astype(np.uint8)
    out = cv2.merge([cv2.LUT(ch, lut[:, i]) for i, ch in enumerate(cv2.split(out))])
    r = rng.random()
    if r < cfg.get("blur_prob", 0.15):
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.4))
    elif r < cfg.get("blur_prob", 0.15) + cfg.get("motion_blur_prob", 0.08):
        k = int(rng.integers(3, 10))
        ker = np.zeros((k, k), np.float32)
        ker[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        ker = cv2.warpAffine(ker, M, (k, k))
        out = cv2.filter2D(out, -1, ker / max(ker.sum(), 1e-6))
    sigma = rng.uniform(*cfg.get("noise_sigma", [0, 6]))
    if sigma > 0.3:
        noise = np.empty(out.shape, np.int16)
        cv2.randn(noise, 0, sigma)
        out = cv2.add(out.astype(np.int16), noise, dtype=cv2.CV_16S)
        out = np.clip(out, 0, 255).astype(np.uint8)
    q = int(rng.integers(*cfg.get("jpeg_quality", [55, 96])))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
