"""Scene JSON + ID render -> one annotation JSON per image (the master labels).

Everything else (YOLO, COCO, crops, previews) is exported from these files.

Per card:  card id + attributes, 4 projected corners (card order TL, TR, BR, BL and a
canonical order for pose/OBB), full projected outline, visible outline(s) from the ID
render, boxes, visibility numbers, per-corner visibility.
Per shape: attributes, projected outline, visible outline(s), boxes, visibility.
Coordinates are continuous pixels: pixel (i, j) covers [i, i+1) x [j, j+1).

Usage:  python labels/build_annotations.py --data data/test [--force]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common import (bbox_of_mask, canonical_corners, card_to_world, clip_polygon_to_image,
                    decode_idmap, load_geometry, mask_polygons, polygon_area, project)


def rasterize(poly, w, h):
    m = np.zeros((h, w), np.uint8)
    p = np.round((np.asarray(poly) - 0.5) * 16).astype(np.int32)   # sub-pixel accurate fill
    cv2.fillPoly(m, [p], 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def annotate(scene: dict, meta: dict, idmap_path: Path) -> dict:
    cam = scene["camera"]
    w, h = cam["width"], cam["height"]
    slot_map, region_map, class_map = decode_idmap(idmap_path)
    assert slot_map.shape == (h, w), f"ID map size {slot_map.shape} != {(h, w)}"
    geom = load_geometry(scene["style"], scene.get("cards_dir", "cards/out"))
    W, H = scene["card_size_mm"]
    rect_card = [[0, 0], [W, 0], [W, H], [0, H]]

    cards, max_err = [], 0.0
    for c in scene["cards"]:
        info = geom["cards"][c["card_id"]]
        corners, _ = project(card_to_world(rect_card, c, W, H), cam)
        outline, _ = project(card_to_world(geom["card_outline_mm"], c, W, H), cam)
        # agreement between our projection and Blender's own camera
        bc = meta["card_corners_px"].get(str(c["slot"]))
        if bc is not None:
            max_err = max(max_err, float(np.abs(np.asarray(bc) - corners).max()))

        mask = (slot_map == c["slot"] + 1) & (class_map == 1)
        visible_px = int(mask.sum())
        area_total = polygon_area(outline)
        clipped = clip_polygon_to_image(outline, w, h)
        area_in_image = polygon_area(clipped) if clipped is not None else 0.0
        centre = corners.mean(0)
        corner_vis = []
        for p in corners:
            if not (0 <= p[0] < w and 0 <= p[1] < h):
                corner_vis.append(0)                     # outside the image
                continue
            # look a little inside the card: past the rounded corner (~4% of the diagonal), at least 3 px
            step = max(3.0, 0.07 * np.linalg.norm(corners[0] - corners[2]))
            q = p + (centre - p) / (np.linalg.norm(centre - p) + 1e-9) * step
            qi = np.clip(q.astype(int), 0, [w - 1, h - 1])
            corner_vis.append(2 if mask[qi[1], qi[0]] else 1)  # 2 visible, 1 hidden
        canon, order = canonical_corners(corners)

        shapes = []
        for s in info["shapes"]:
            poly, _ = project(card_to_world(s["polygon_mm"], c, W, H), cam)
            smask = mask & (region_map == s["index"] + 2)
            full = rasterize(poly, w, h)
            shapes.append({
                "index": s["index"],
                "class27": (info["attr_idx"]["color"] * 3 + info["attr_idx"]["shape"]) * 3 + info["attr_idx"]["fill"],
                "polygon": np.round(poly, 2).tolist(),
                "visible_polygons": mask_polygons(smask, eps=0.5, min_area=2),
                "bbox_visible": bbox_of_mask(smask),
                "bbox_full": [float(poly[:, 0].min()), float(poly[:, 1].min()),
                              float(poly[:, 0].max()), float(poly[:, 1].max())],
                "area_px": float(polygon_area(poly)),
                "visible_px": int(smask.sum()),
                "visible_frac": float(smask.sum() / max(full.sum(), 1)) if full.any() else 0.0,
            })

        cards.append({
            "slot": c["slot"], "card_id": c["card_id"],
            "number": info["number"], "color": info["color"], "shape": info["shape"], "fill": info["fill"],
            "attr_idx": info["attr_idx"],
            "corners": np.round(corners, 2).tolist(),
            "corners_canonical": np.round(canon, 2).tolist(),
            "canonical_order": order,
            "corner_visibility": corner_vis,
            "outline": np.round(outline, 2).tolist(),
            "visible_polygons": mask_polygons(mask),
            "bbox_visible": bbox_of_mask(mask),
            "bbox_full_clipped": None if clipped is None else
                [float(clipped[:, 0].min()), float(clipped[:, 1].min()),
                 float(clipped[:, 0].max()), float(clipped[:, 1].max())],
            "area_px": float(area_total),
            "area_in_image_px": float(area_in_image),
            "visible_px": visible_px,
            "visible_frac": float(visible_px / max(area_total, 1e-6)),      # of the whole card
            "unoccluded_frac": float(visible_px / max(area_in_image, 1e-6)),  # of the part inside the frame
            "truncated": bool(area_in_image < area_total * 0.999),
            "shapes": shapes,
        })

    return {
        "id": scene["id"], "image": meta["image"], "width": w, "height": h,
        "style": scene["style"], "layout": scene["layout"],
        "camera": {k: cam[k] for k in ("K", "matrix_world_mm", "elevation_deg", "azimuth_deg",
                                       "roll_deg", "lens_mm", "distance_mm")},
        "projection_check_px": round(max_err, 3),
        "cards": cards,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    data = Path(args.data)
    (data / "annotations").mkdir(exist_ok=True)
    n, worst = 0, 0.0
    for mp in sorted((data / "meta").glob("*.json")):
        out = data / "annotations" / mp.name
        if out.exists() and not args.force:
            continue
        scene = json.loads((data / "scenes" / mp.name).read_text())
        meta = json.loads(mp.read_text())
        ann = annotate(scene, meta, data / "idmaps" / f"{mp.stem}.png")
        worst = max(worst, ann["projection_check_px"])
        if ann["projection_check_px"] > 1.0:
            print(f"[warn] {mp.stem}: label projection differs from Blender by {ann['projection_check_px']} px")
        out.write_text(json.dumps(ann))
        n += 1
    print(f"annotations: {n} written, worst projection difference {worst:.3f} px")


if __name__ == "__main__":
    main()
