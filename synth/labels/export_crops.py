"""Flattened card crops + attribute labels, for the stage-2 classifier.

Each sufficiently visible card is warped from its 4 corners to a square (the card is
stretched to fill it; inference warps the same way, so that's fine). Corners are jittered a
little to mimic an imperfect detector. Crops come both ways round (the card looks the same
rotated 180 degrees). Mirroring keeps the class, so flips are safe augmentations;
90-degree rotations are not used.

Usage:  python labels/export_crops.py --data data/v1 [--size 224 224] [--per-card 1]
writes the Ultralytics classification layout
  data/v1/export/crops/{train,val}/<NN_name>/<image>_<slot>_<k>.jpg
where NN is the card id (00-80), so the class index Ultralytics assigns = card id,
plus labels_{train,val}.csv with every attribute.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import card81_name, postfx
from export_yolo import is_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", type=int, nargs=2, default=[224, 224], help="crop width height")
    ap.add_argument("--per-card", type=int, default=1, help="crops per card (different jitter)")
    ap.add_argument("--jitter", type=float, default=0.03, help="corner noise, fraction of card size")
    ap.add_argument("--min-visible", type=float, default=0.6)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--no-postfx", action="store_true")
    ap.add_argument("--prefix", default="", help="file name prefix, to merge several datasets in one --out")
    ap.add_argument("--exclude-shapes", nargs="*", default=[], choices=["diamond", "oval", "squiggle"],
                    help="leave out cards with these shapes (e.g. old squiggles)")
    args = ap.parse_args()

    data = Path(args.data)
    out = Path(args.out) if args.out else data / "export" / "crops"
    cw, ch = args.size
    dst_quad = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    rows = {"train": ["file,card_id,number,color,shape,fill"], "val": ["file,card_id,number,color,shape,fill"]}
    class_dir = {cid: f"{cid:02d}_{card81_name(cid)}" for cid in range(81)}
    for s in rows:
        for d in class_dir.values():      # every class folder exists, even if empty
            (out / s / d).mkdir(parents=True, exist_ok=True)
    n = 0
    for apath in sorted((data / "annotations").glob("*.json")):
        ann = json.loads(apath.read_text())
        idx = int(ann["id"])
        rng = np.random.default_rng(idx * 104729 + 3)
        split = "val" if is_val(idx, args.val_frac) else "train"
        img = cv2.imread(str(data / ann["image"]))
        if not args.no_postfx:
            img = postfx(img, np.random.default_rng(idx * 7919 + 17))
        for c in ann["cards"]:
            if c["visible_frac"] < args.min_visible or c["shape"] in args.exclude_shapes:
                continue
            q = np.float32(c["corners"])                      # card order TL, TR, BR, BL
            size = float(np.linalg.norm(q[0] - q[2]))
            for k in range(args.per_card):
                qj = q + rng.normal(0, args.jitter * size, q.shape).astype(np.float32)
                H = cv2.getPerspectiveTransform(qj, dst_quad)
                crop = cv2.warpPerspective(img, H, (cw, ch), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
                name = f"{class_dir[c['card_id']]}/{args.prefix}{ann['id']}_{c['slot']:02d}_{k}.jpg"
                cv2.imwrite(str(out / split / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                rows[split].append(f"{split}/{name},{c['card_id']},{c['number']},{c['color']},{c['shape']},{c['fill']}")
                n += 1
    for s, r in rows.items():
        (out / f"labels_{args.prefix}{s}.csv").write_text("\n".join(r) + "\n")
    print(f"crops: {n} -> {out}")


if __name__ == "__main__":
    main()
