"""Find renders where the cards are washed out (paper clipped, little ink contrast).

    python tools/check_exposure.py --data data/v1            # report only
    python tools/check_exposure.py --data data/v1 --redo     # mark them to be rendered again

--redo deletes the meta file (and the image/ID render) of each washed-out scene, so the next
`python run_pipeline.py ...` with the same --out/--count renders them again with the current
Blender script. Scene descriptions are kept, so the scenes stay the same apart from exposure.
"""
import argparse
import glob
import os

import cv2
import numpy as np


def stats(data, sid):
    im = cv2.imread(os.path.join(data, "images", f"{sid}.jpg"))
    idm = cv2.imread(os.path.join(data, "idmaps", f"{sid}.png"), cv2.IMREAD_UNCHANGED)
    if im is None or idm is None:
        return None
    idm = np.round(idm / 257.0).astype(np.uint8)
    b, g, _ = cv2.split(idm)
    card = b == 1
    ink, paper = card & (g >= 2), card & (g == 1)
    if ink.sum() < 200 or paper.sum() < 200:
        return None
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return float((gray[paper] >= 250).mean()), float(gray[paper].mean() - gray[ink].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--max-clipped", type=float, default=0.35, help="max share of card paper at pure white")
    ap.add_argument("--min-contrast", type=float, default=40, help="min paper-minus-ink brightness")
    args = ap.parse_args()
    metas = sorted(glob.glob(os.path.join(args.data, "meta", "*.json")))
    bad = []
    for mp in metas:
        sid = os.path.basename(mp)[:-5]
        st = stats(args.data, sid)
        if st and st[0] > args.max_clipped and st[1] < args.min_contrast:
            bad.append(sid)
    print(f"{len(bad)} of {len(metas)} rendered scenes are washed out")
    if args.redo:
        for sid in bad:
            for sub, ext in (("meta", "json"), ("annotations", "json"), ("images", "jpg"), ("images", "png"),
                             ("idmaps", "png"), ("previews", "jpg")):
                p = os.path.join(args.data, sub, f"{sid}.{ext}")
                if os.path.exists(p):
                    os.remove(p)
        print("marked for re-rendering: run the same run_pipeline.py command again")


if __name__ == "__main__":
    main()
