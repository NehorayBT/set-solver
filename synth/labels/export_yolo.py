"""Annotations -> a training-ready dataset (Ultralytics YOLO layout, or COCO json).

  --task   detect | obb | seg | pose | coco
  --classes card | card81 | shape27
      card     one class "card" (use with the crop classifier, recommended)
      card81   one class per card, e.g. "2-red-oval-striped"
      shape27  every single shape is an object, e.g. "red-oval-striped"

Partly visible objects below --min-visible are not labelled. By default their visible
pixels are painted over (inpainted), so the model is never shown an unlabelled card.

Examples
  python labels/export_yolo.py --data data/v1 --task pose --classes card
  python labels/export_yolo.py --data data/v1 --task seg  --classes card81 --no-postfx
then:  yolo pose train data=data/v1/export/pose_card/dataset.yaml model=yolo11n-pose.pt fliplr=0
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from common import card81_name, postfx, shape27_name


def is_val(index: int, frac: float) -> bool:
    return ((index * 2654435761) % 1_000_003) / 1_000_003 < frac


def norm(pts, w, h):
    p = np.asarray(pts, float).reshape(-1, 2)
    p = np.clip(p, 0, [w, h]) / [w, h]
    return " ".join(f"{v:.6f}" for v in p.reshape(-1))


def box_line(b, w, h):
    x0, y0, x1, y1 = b
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    return f"{(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def objects(ann, classes, min_vis, min_shape_vis):
    """Yields (kind, obj, card, class_id) for labelled objects; returns ignored polygons."""
    keep, ignore = [], []
    for c in ann["cards"]:
        card_ok = c["visible_frac"] >= min_vis and c["visible_px"] > 0
        if classes in ("card", "card81"):
            if card_ok:
                keep.append(("card", c, c, 0 if classes == "card" else c["card_id"]))
            elif c["visible_px"] > 0:
                ignore += c["visible_polygons"]
        else:  # shape27
            for s in c["shapes"]:
                if s["visible_px"] == 0:
                    continue
                if card_ok and s["visible_frac"] >= min_shape_vis:
                    keep.append(("shape", s, c, s["class27"]))
                else:
                    ignore += s["visible_polygons"]
    return keep, ignore


def yolo_line(task, kind, o, c, cls, w, h):
    if task == "detect":
        return f"{cls} {box_line(o['bbox_visible'], w, h)}"
    if task == "seg":
        return f"{cls} {norm(o['visible_polygons'][0], w, h)}" if o["visible_polygons"] else None
    if task == "obb":
        if kind == "card":
            clip = np.asarray(o["outline"], np.float32)
            rect = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
            area, inter = cv2.intersectConvexConvex(clip, rect)
            pts = inter.reshape(-1, 2) if inter is not None and area > 0 else clip
        else:
            pts = np.concatenate([np.asarray(p) for p in o["visible_polygons"]]).astype(np.float32)
        box = cv2.boxPoints(cv2.minAreaRect(pts.astype(np.float32)))
        return f"{cls} {norm(box, w, h)}"
    if task == "pose":
        if kind != "card":
            raise SystemExit("pose needs --classes card or card81")
        kp = []
        vis = [o["corner_visibility"][k] for k in o["canonical_order"]]
        for (x, y), v in zip(o["corners_canonical"], vis):
            kp.append("0 0 0" if v == 0 else f"{x / w:.6f} {y / h:.6f} {v}")
        return f"{cls} {box_line(o['bbox_full_clipped'], w, h)} {' '.join(kp)}"
    raise ValueError(task)


def paint_out(img, polys):
    if not polys:
        return img
    m = np.zeros(img.shape[:2], np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(np.asarray(p)).astype(np.int32)], 255)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    return cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)


def place_image(src: Path, dst: Path):
    try:
        os.link(src, dst)            # hard link: no extra disk space (works on NTFS without admin)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--task", required=True, choices=["detect", "obb", "seg", "pose", "coco"])
    ap.add_argument("--classes", default="card", choices=["card", "card81", "shape27"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--min-visible", type=float, default=0.3, help="cards: visible fraction of the whole card")
    ap.add_argument("--min-shape-visible", type=float, default=0.5)
    ap.add_argument("--no-postfx", action="store_true", help="skip camera effects (exposure, noise, blur, JPEG)")
    ap.add_argument("--no-inpaint", action="store_true", help="leave unlabelled partial objects as they are")
    args = ap.parse_args()

    data = Path(args.data)
    out = Path(args.out) if args.out else data / "export" / f"{args.task}_{args.classes}"
    names = (["card"] if args.classes == "card" else
             [card81_name(i) for i in range(81)] if args.classes == "card81" else
             [shape27_name(i) for i in range(27)])
    coco = {s: {"images": [], "annotations": [], "categories": [
        {"id": i, "name": n, **({"keypoints": ["c0", "c1", "c2", "c3"], "skeleton": [[1, 2], [2, 3], [3, 4], [4, 1]]}
                                if args.classes != "shape27" else {})} for i, n in enumerate(names)]}
            for s in ("train", "val")}
    for s in ("train", "val"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        if args.task != "coco":
            (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    n_img = n_obj = 0
    for apath in sorted((data / "annotations").glob("*.json")):
        ann = json.loads(apath.read_text())
        idx = int(ann["id"])
        split = "val" if is_val(idx, args.val_frac) else "train"
        w, h = ann["width"], ann["height"]
        keep, ignore = objects(ann, args.classes, args.min_visible, args.min_shape_visible)
        src = data / ann["image"]
        dst = out / "images" / split / f"{ann['id']}.jpg"
        if args.no_postfx and (args.no_inpaint or not ignore) and src.suffix == ".jpg":
            if not dst.exists():
                place_image(src, dst)
        else:
            img = cv2.imread(str(src))
            if ignore and not args.no_inpaint:
                img = paint_out(img, ignore)
            if not args.no_postfx:
                img = postfx(img, np.random.default_rng(idx * 7919 + 17))
            cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 97])
        if args.task == "coco":
            coco[split]["images"].append({"id": idx, "file_name": f"images/{split}/{dst.name}", "width": w, "height": h})
            for kind, o, c, cls in keep:
                b = o["bbox_visible"]
                a = {"id": len(coco[split]["annotations"]) + 1, "image_id": idx, "category_id": cls,
                     "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "area": float(o["visible_px"]),
                     "iscrowd": 0, "segmentation": [np.asarray(p).reshape(-1).tolist() for p in o["visible_polygons"]],
                     "attributes": {k: c[k] for k in ("card_id", "number", "color", "shape", "fill")}}
                if kind == "card":
                    vis = [o["corner_visibility"][k] for k in o["canonical_order"]]
                    a["keypoints"] = [v for (x, y), vv in zip(o["corners_canonical"], vis)
                                      for v in ((x, y, vv) if vv else (0, 0, 0))]
                    a["num_keypoints"] = sum(1 for v in vis if v)
                coco[split]["annotations"].append(a)
        else:
            lines = [yolo_line(args.task, kind, o, c, cls, w, h) for kind, o, c, cls in keep]
            (out / "labels" / split / f"{ann['id']}.txt").write_text("\n".join(l for l in lines if l) + "\n")
        n_img += 1
        n_obj += len(keep)

    if args.task == "coco":
        for s in ("train", "val"):
            (out / f"{s}.json").write_text(json.dumps(coco[s]))
    else:
        y = [f"path: {out.resolve().as_posix()}", "train: images/train", "val: images/val",
             f"nc: {len(names)}", "names:"] + [f"  {i}: {n}" for i, n in enumerate(names)]
        if args.task == "pose":
            y += ["kpt_shape: [4, 3]",
                  "# corners in canonical order; train with fliplr=0 (mirroring changes the order)"]
        (out / "dataset.yaml").write_text("\n".join(y) + "\n")
    print(f"{args.task}/{args.classes}: {n_img} images, {n_obj} objects -> {out}")


if __name__ == "__main__":
    main()
