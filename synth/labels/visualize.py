"""Draw the labels on the renders, to check them by eye.

  green   card outline (kept)        red   card outline (below --min-visible: ignored)
  cyan    visible part of the card   numbers 0-3: canonical corner order (pose / OBB)
  shapes  outlined in their own colour, with the card name next to the card

Usage:  python labels/visualize.py --data data/test [--count 20] [--min-visible 0.3]
writes data/test/previews/<id>.jpg (label overlay | ID render, side by side)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import decode_idmap

INK = {"red": (40, 40, 230), "green": (60, 170, 30), "purple": (170, 40, 120)}


def draw(img, ann, min_visible):
    out = img.copy()
    s = 4  # sub-pixel drawing
    P = lambda pts: (np.asarray(pts) * (1 << s)).round().astype(np.int32)  # noqa: E731
    for c in ann["cards"]:
        kept = c["visible_frac"] >= min_visible
        for vp in c["visible_polygons"]:
            cv2.polylines(out, [P(vp)], True, (255, 230, 0), 1, cv2.LINE_AA, s)
        cv2.polylines(out, [P(c["outline"])], True, (0, 200, 0) if kept else (0, 0, 255), 1, cv2.LINE_AA, s)
        for sh in c["shapes"]:
            cv2.polylines(out, [P(sh["polygon"])], True, INK[c["color"]], 1, cv2.LINE_AA, s)
        for i, (p, v) in enumerate(zip(c["corners_canonical"],
                                       [c["corner_visibility"][k] for k in c["canonical_order"]])):
            q = tuple(int(round(x)) for x in p)
            cv2.circle(out, q, 3, (0, 255, 0) if v == 2 else (0, 140, 255), -1, cv2.LINE_AA)
            cv2.putText(out, str(i), (q[0] + 3, q[1] - 3), 0, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
        ctr = np.asarray(c["corners"]).mean(0).astype(int)
        txt = f"{c['number']}{c['color'][0].upper()}{c['shape'][0].upper()}{c['fill'][:2]} {c['visible_frac']:.2f}"
        cv2.putText(out, txt, (int(ctr[0]) - 30, int(ctr[1])), 0, 0.33, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(out, txt, (int(ctr[0]) - 30, int(ctr[1])), 0, 0.33, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def idmap_color(path):
    slot, region, cls = decode_idmap(path)
    rng = np.random.default_rng(3)
    pal = rng.integers(60, 255, (256, 3)).astype(np.uint8)
    vis = pal[slot]
    vis[cls == 0] = (0, 0, 0)
    vis[cls == 2] = (80, 80, 80)
    vis[cls == 3] = (35, 35, 35)
    vis[region >= 2] = (vis[region >= 2] * 0.35).astype(np.uint8)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--min-visible", type=float, default=0.3)
    args = ap.parse_args()
    data = Path(args.data)
    (data / "previews").mkdir(exist_ok=True)
    for ap_ in sorted((data / "annotations").glob("*.json"))[: args.count]:
        ann = json.loads(ap_.read_text())
        img = cv2.imread(str(data / ann["image"]))
        over = draw(img, ann, args.min_visible)
        both = np.hstack([over, idmap_color(data / "idmaps" / f"{ap_.stem}.png")])
        cv2.imwrite(str(data / "previews" / f"{ap_.stem}.jpg"), both, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"previews -> {data / 'previews'}")


if __name__ == "__main__":
    main()
