"""Small card icons (white rounded card with its shapes), drawn with OpenCV only.

    icon = card_icon(card_id, height=64)   # BGRA uint8, transparent outside the rounded corners
    paste(frame, icon, x, y)               # alpha-blend onto a BGR frame (clipped at the edges)

The icons follow the card generator's layout: portrait card, shapes stacked along the long
side. Drawn 4x larger and scaled down, so edges are smooth.
"""
from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

INK_BGR = {0: (48, 32, 222), 1: (72, 150, 14), 2: (140, 40, 102)}   # red, green, purple
ASPECT = 0.68          # card width / height
SS = 4                 # supersampling


def _diamond(w, h):
    return np.array([[-w / 2, 0], [0, -h / 2], [w / 2, 0], [0, h / 2]])


def _oval(w, h, n=80):
    r = h / 2
    s = w / 2 - r
    left = [[-s + r * math.cos(t), r * math.sin(t)] for t in np.linspace(math.pi / 2, 3 * math.pi / 2, n // 2)]
    right = [[s + r * math.cos(t), r * math.sin(t)] for t in np.linspace(-math.pi / 2, math.pi / 2, n // 2)]
    return np.array(left + right)


def _squiggle(w, h, n=120):
    """Same model as the card generator, at the values fitted to real cards (mirrored = real orientation)."""
    A, B, T, K, E, P, L = 0.127, 0.148, 0.312, 0.033, 0.807, 2.41, 0.268
    u = (1 - np.cos(np.linspace(0, math.pi, n // 2))) - 1
    cap = np.clip(1 - np.abs(u) ** P, 0, None) ** (1 / P)
    t = T * cap * (1 + E * u ** 2 - K * np.exp(-(u / 0.4) ** 2))
    c = A * np.sin(math.pi * u) + B * u
    lean = L * np.sin(math.pi * u) * cap
    pts = np.concatenate([np.stack([u, c - t - lean], 1), np.stack([u, c + t - lean], 1)[::-1][1:-1]])
    pts -= (pts.max(0) + pts.min(0)) / 2
    pts *= np.array([w, h]) / (pts.max(0) - pts.min(0))
    pts[:, 0] *= -1
    return pts[::-1]


OUTLINES = [_diamond, _oval, _squiggle]


def attrs(cid: int):
    return cid // 27, (cid // 9) % 3, (cid // 3) % 3, cid % 3   # number, colour, shape, fill


@lru_cache(maxsize=512)
def card_icon(cid: int, height: int = 64) -> np.ndarray:
    """BGRA icon of card `cid` (0-80), `height` px tall."""
    n, col, shp, fil = attrs(cid)
    H = height * SS
    W = int(round(height * ASPECT)) * SS
    img = np.zeros((H, W, 4), np.uint8)
    # rounded white card with a thin grey border
    r = int(W * 0.12)
    card = np.zeros((H, W), np.uint8)
    cv2.rectangle(card, (r, 0), (W - 1 - r, H - 1), 255, -1)
    cv2.rectangle(card, (0, r), (W - 1, H - 1 - r), 255, -1)
    for cx, cy in [(r, r), (W - 1 - r, r), (r, H - 1 - r), (W - 1 - r, H - 1 - r)]:
        cv2.circle(card, (cx, cy), r, 255, -1)
    img[card > 0] = (255, 255, 255, 255)
    edge = cv2.morphologyEx(card, cv2.MORPH_GRADIENT, np.ones((SS + 1, SS + 1), np.uint8))
    img[edge > 0, :3] = (150, 150, 150)

    sw = W * 0.70
    sh = sw * 0.46
    gap = sh * 0.32
    stroke = max(SS, int(round(W * 0.045)))
    ink = INK_BGR[col]
    base = OUTLINES[shp](sw, sh)
    for i in range(n + 1):
        cy = H / 2 + (i - n / 2) * (sh + gap)
        poly = np.round(base + [W / 2, cy]).astype(np.int32)
        if fil == 0:                                    # solid
            cv2.fillPoly(img, [poly], (*ink, 255), cv2.LINE_AA)
            continue
        if fil == 1:                                    # striped: lines clipped to the shape
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [poly], 255)
            stripes = np.zeros((H, W), np.uint8)
            pitch = max(SS * 2, int(round(W * 0.06)))
            for x in range(0, W, pitch):
                cv2.line(stripes, (x, 0), (x, H), 255, max(1, pitch // 3))
            img[(m > 0) & (stripes > 0)] = (*ink, 255)
        cv2.polylines(img, [poly], True, (*ink, 255), stroke, cv2.LINE_AA)
    small = cv2.resize(img, (W // SS, H // SS), interpolation=cv2.INTER_AREA)
    return small


def paste(dst: np.ndarray, icon: np.ndarray, x: int, y: int, shadow: bool = True) -> None:
    """Alpha-blend a BGRA icon onto a BGR image with its top-left at (x, y)."""
    h, w = icon.shape[:2]
    H, W = dst.shape[:2]
    if shadow:
        sh = np.zeros_like(icon)
        sh[..., 3] = (icon[..., 3] * 0.45).astype(np.uint8)
        paste(dst, sh, x + max(1, w // 25), y + max(1, w // 25), shadow=False)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x0 >= x1 or y0 >= y1:
        return
    ic = icon[y0 - y:y1 - y, x0 - x:x1 - x]
    a = ic[..., 3:4].astype(np.float32) / 255.0
    roi = dst[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + ic[..., :3] * a).astype(np.uint8)


if __name__ == "__main__":       # writes all 81 icons to icons_preview.png
    tiles = [card_icon(i, 96) for i in range(81)]
    h, w = tiles[0].shape[:2]
    sheet = np.full((9 * (h + 8) + 8, 9 * (w + 8) + 8, 3), 70, np.uint8)
    for i, t in enumerate(tiles):
        paste(sheet, t, 8 + (i % 9) * (w + 8), 8 + (i // 9) * (h + 8), shadow=False)
    cv2.imwrite("icons_preview.png", sheet)
