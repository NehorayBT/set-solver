"""Procedural SET-style card generator.

For every style ("deck") it writes:
  style_XX/card_NN.png      RGBA texture of card NN (transparent outside the rounded corners)
  style_XX/card_NN_id.png   8-bit region map, same size, NO antialiasing:
                              0 = outside card, 1 = card paper, 2/3/4 = shape 0/1/2
  style_XX/back.png         a generic card back (for distractor stacks)
  style_XX/geometry.json    card size + exact shape outlines in card millimetres

Card coordinate frame (used by every later step):
  portrait card, origin at the top-left corner, x to the right, y downwards, millimetres.
  Shapes are stacked along y (the long axis) and are wider than they are tall.

Card id = ((number * 3 + color) * 3 + shape) * 3 + fill, every attribute in 0..2:
  number: 1, 2, 3     color: red, green, purple
  shape:  diamond, oval, squiggle     fill: solid, striped, empty

Usage:  python cards/generate_cards.py [--config config.yaml] [--styles N] [--preview]
"""
from __future__ import annotations

import argparse
import colorsys
import json
import math
from pathlib import Path

try:                      # pycairo: Windows wheels include cairo itself
    import cairo
except ImportError:       # cairocffi: needs a system cairo library
    import cairocffi as cairo
import cv2
import numpy as np
import yaml

NUMBERS = [1, 2, 3]
COLORS = ["red", "green", "purple"]
SHAPES = ["diamond", "oval", "squiggle"]
FILLS = ["solid", "striped", "empty"]


def card_id(n: int, c: int, s: int, f: int) -> int:
    return ((n * 3 + c) * 3 + s) * 3 + f


def card_attrs(cid: int) -> dict:
    f = cid % 3
    s = (cid // 3) % 3
    c = (cid // 9) % 3
    n = cid // 27
    return {"number": NUMBERS[n], "color": COLORS[c], "shape": SHAPES[s], "fill": FILLS[f],
            "idx": {"number": n, "color": c, "shape": s, "fill": f}}


# ---------------------------------------------------------------------------
# Shape outlines (closed polylines, centred at 0,0, width w, height h, CCW in y-down)
# ---------------------------------------------------------------------------
def outline_diamond(w: float, h: float, p: dict) -> np.ndarray:
    # Densify edges so later perspective projection / clipping stays smooth.
    corners = np.array([[-w / 2, 0], [0, h / 2], [w / 2, 0], [0, -h / 2]])
    pts = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        for t in np.linspace(0, 1, 16, endpoint=False):
            pts.append(a + (b - a) * t)
    return np.array(pts)


def outline_oval(w: float, h: float, p: dict, n: int = 160) -> np.ndarray:
    # Stadium: straight sides + semicircular ends of radius h/2.
    r = h / 2
    straight = w / 2 - r
    pts = []
    for t in np.linspace(math.pi / 2, 3 * math.pi / 2, n // 2):          # left cap
        pts.append([-straight + r * math.cos(t), -r * math.sin(t)])
    for t in np.linspace(-math.pi / 2, math.pi / 2, n // 2):             # right cap
        pts.append([straight + r * math.cos(t), -r * math.sin(t)])
    return np.array(pts)


def outline_squiggle(w: float, h: float, p: dict, n: int = 240) -> np.ndarray:
    """Chunky S-shaped blob, 180-degree rotationally symmetric, fitted to real SET squiggles
    (94% overlap with traced real outlines). u runs along the shape from -1 to 1:

    centre line  c(u) = A*sin(pi*u) + B*u                       (odd -> point symmetric)
    half width   t(u) = T * cap(u) * (1 + E*u^2 - K*exp(-(u/0.4)^2))   thick ends, slimmer waist
    lean         l(u) = L * sin(pi*u) * cap(u)                  pushes the end lobes up / down
    cap(u) = (1 - |u|^P)^(1/P)                                   P = 2 round ends, higher = blunter
    """
    A, B, T, K, E, P, L = (p[k] for k in ("sq_A", "sq_B", "sq_T", "sq_K", "sq_E", "sq_P", "sq_L"))
    u = (1 - np.cos(np.linspace(0, math.pi, n // 2))) - 1      # denser near the ends
    cap = np.clip(1 - np.abs(u) ** P, 0, None) ** (1 / P)
    t = T * cap * (1 + E * u ** 2 - K * np.exp(-(u / 0.4) ** 2))
    c = A * np.sin(math.pi * u) + B * u
    lean = L * np.sin(math.pi * u) * cap
    top = np.stack([u, c - t - lean], 1)
    bot = np.stack([u, c + t - lean], 1)[::-1]
    pts = np.concatenate([top, bot[1:-1]])
    pts -= (pts.max(0) + pts.min(0)) / 2
    pts *= np.array([w, h]) / (pts.max(0) - pts.min(0))
    if p["sq_mirror"]:                       # mirrored = the orientation of the real cards
        pts[:, 0] *= -1
        pts = pts[::-1]
    return pts


OUTLINES = {"diamond": outline_diamond, "oval": outline_oval, "squiggle": outline_squiggle}


def offset_polyline(pts: np.ndarray, d: float) -> np.ndarray:
    """Move a closed polyline outward by d (vertex normals). Good enough for d << radius."""
    prev = np.roll(pts, 1, 0)
    nxt = np.roll(pts, -1, 0)
    tang = nxt - prev
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12
    normal = np.stack([tang[:, 1], -tang[:, 0]], 1)
    # make normals point away from the centroid
    centroid = pts.mean(0)
    if np.mean(np.sum((pts - centroid) * normal, 1)) < 0:
        normal = -normal
    return pts + normal * d


# ---------------------------------------------------------------------------
# Style sampling
# ---------------------------------------------------------------------------
def jitter_color(rgb, rng, cc):
    h, s, v = colorsys.rgb_to_hsv(*(np.array(rgb) / 255.0))
    h = (h + rng.uniform(-1, 1) * cc["hue_jitter_deg"] / 360.0) % 1.0
    s = float(np.clip(s * rng.uniform(*cc["sat_scale"]), 0, 1))
    v = float(np.clip(v * rng.uniform(*cc["val_scale"]), 0, 1))
    return [round(x * 255) for x in colorsys.hsv_to_rgb(h, s, v)]


def paper_color(rng, cc):
    lo, hi = cc["paper_brightness"]
    b = rng.uniform(lo, hi)
    warm = rng.uniform(-1, 1) * cc["paper_tint"]
    return [int(np.clip(round(v), 0, 255)) for v in (b + warm, b + warm * 0.4, b - warm)]


def sample_style(rng: np.random.Generator, cc: dict) -> dict:
    W = rng.uniform(*cc["width_mm"])
    H = rng.uniform(*cc["height_mm"])
    sw = W * rng.uniform(*cc["shape_width_frac"])
    sh = sw * rng.uniform(*cc["shape_aspect"])
    gap = sh * rng.uniform(*cc["shape_gap_frac"])
    gap = min(gap, (H * 0.9 - 3 * sh) / 2)  # three shapes must fit
    pitch = rng.uniform(*cc["stripe_pitch_mm"])
    return {
        "width_mm": W, "height_mm": H,
        "corner_radius_mm": rng.uniform(*cc["corner_radius_mm"]),
        # one brightness + a small warm/cool tint, so paper never looks coloured
        "paper_rgb": paper_color(rng, cc),
        "paper_noise": rng.uniform(*cc["paper_noise"]),
        "shape_w_mm": sw, "shape_h_mm": sh, "shape_gap_mm": gap,
        "stroke_mm": rng.uniform(*cc["stroke_mm"]),
        "stripe_pitch_mm": pitch,
        "stripe_width_mm": pitch * rng.uniform(*cc["stripe_width_frac"]),
        "ink_blur_px": rng.uniform(*cc["ink_blur_px"]),
        "colors": {name: jitter_color(rgb, rng, cc) for name, rgb in cc["colors"].items()},
        **{f"sq_{k}": rng.uniform(*cc["squiggle"][k]) for k in ("A", "B", "T", "K", "E", "P", "L")},
        "sq_mirror": bool(rng.random() < cc["squiggle"]["real_orientation_prob"]),
        "back_rgb": [int(x) for x in rng.integers(20, 200, 3)],
    }


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def rounded_rect(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def poly_path(ctx, pts):
    ctx.move_to(*pts[0])
    for q in pts[1:]:
        ctx.line_to(*q)
    ctx.close_path()


def surface_to_rgba(surf) -> np.ndarray:
    """cairo ARGB32 (premultiplied BGRA) -> straight RGBA uint8."""
    h, w = surf.get_height(), surf.get_width()
    a = np.frombuffer(surf.get_data(), np.uint8).reshape(h, surf.get_stride() // 4, 4)[:, :w]
    bgra = a.copy()
    alpha = bgra[..., 3:4].astype(np.float32)
    rgb = np.where(alpha > 0, bgra[..., :3] * (255.0 / np.maximum(alpha, 1)), 0)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)[..., ::-1]
    return np.concatenate([rgb, bgra[..., 3:4]], -1)


def shape_layout(style: dict, number: int, rng: np.random.Generator, cc: dict):
    """Centres of the shapes in card mm, plus the per-card ink transform."""
    W, H = style["width_mm"], style["height_mm"]
    step = style["shape_h_mm"] + style["shape_gap_mm"]
    ys = [(i - (number - 1) / 2) * step for i in range(number)]
    off = rng.uniform(-1, 1, 2) * cc["print_offset_mm"]
    rot = math.radians(rng.uniform(-1, 1) * cc["print_rotation_deg"])
    centre = np.array([W / 2, H / 2]) + off
    return [centre + np.array([0.0, y]) for y in ys], rot, centre


def transform(pts, centre_local, rot, pivot):
    c, s = math.cos(rot), math.sin(rot)
    R = np.array([[c, -s], [s, c]])
    world = pts + centre_local
    return (world - pivot) @ R.T + pivot


def render_card(style: dict, cid: int, rng: np.random.Generator, cc: dict, ppm: float):
    a = card_attrs(cid)
    W, H, r = style["width_mm"], style["height_mm"], style["corner_radius_mm"]
    pw, ph = int(round(W * ppm)), int(round(H * ppm))

    # outlines in card mm (centreline of the printed stroke)
    base = OUTLINES[a["shape"]](style["shape_w_mm"], style["shape_h_mm"], style)
    centres, rot, pivot = shape_layout(style, a["number"], rng, cc)
    outlines = [transform(base, c, rot, pivot) for c in centres]
    stroke = style["stroke_mm"]
    # outer boundary of the inked area = label polygon
    label_polys = [offset_polyline(o, stroke / 2 if a["fill"] != "solid" else 0.0) for o in outlines]

    # ---- colour texture -------------------------------------------------
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, pw, ph)
    ctx = cairo.Context(surf)
    ctx.scale(pw / W, ph / H)
    rounded_rect(ctx, 0, 0, W, H, r)
    ctx.set_source_rgb(*(np.array(style["paper_rgb"]) / 255))
    ctx.fill()
    ink = cairo.ImageSurface(cairo.FORMAT_ARGB32, pw, ph)
    ictx = cairo.Context(ink)
    ictx.scale(pw / W, ph / H)
    col = np.array(style["colors"][a["color"]]) / 255
    ictx.set_source_rgb(*col)
    ictx.set_line_join(cairo.LINE_JOIN_ROUND)
    for o in outlines:
        if a["fill"] == "solid":
            poly_path(ictx, o)
            ictx.fill()
            continue
        if a["fill"] == "striped":
            ictx.save()
            poly_path(ictx, o)
            ictx.clip()
            ictx.set_line_width(style["stripe_width_mm"])
            x0, x1 = o[:, 0].min() - 2, o[:, 0].max() + 2
            y0, y1 = o[:, 1].min() - 2, o[:, 1].max() + 2
            # stripes run across the shape's short axis, rotated with the ink layer
            dx, dy = -math.sin(rot), math.cos(rot)
            px, py = math.cos(rot), math.sin(rot)
            cx, cy = o.mean(0)
            span = (x1 - x0) / 2 + 2
            k = -span
            while k <= span:
                bx, by = cx + px * k, cy + py * k
                ictx.move_to(bx - dx * (y1 - y0), by - dy * (y1 - y0))
                ictx.line_to(bx + dx * (y1 - y0), by + dy * (y1 - y0))
                k += style["stripe_pitch_mm"]
            ictx.stroke()
            ictx.restore()
        poly_path(ictx, o)
        ictx.set_line_width(stroke)
        ictx.stroke()

    card = surface_to_rgba(surf)
    ink_rgba = surface_to_rgba(ink)
    # soften print, then composite ink over paper
    k = style["ink_blur_px"]
    ink_a = cv2.GaussianBlur(ink_rgba[..., 3], (0, 0), k).astype(np.float32) / 255.0
    # ink density varies slightly over the card (uneven printing)
    density = cv2.resize(rng.uniform(0.88, 1.0, (4, 3)).astype(np.float32), (pw, ph),
                         interpolation=cv2.INTER_CUBIC)
    ink_a = ink_a * density
    rgb = card[..., :3].astype(np.float32)
    ink_rgb = np.array(style["colors"][a["color"]], np.float32)
    rgb = rgb * (1 - ink_a[..., None]) + ink_rgb * ink_a[..., None]
    # paper grain (off by default: Blender adds it in the material, which keeps PNGs small)
    if cc.get("bake_paper_grain", False):
        noise = rng.normal(0, style["paper_noise"], (ph // 2, pw // 2)).astype(np.float32)
        noise = cv2.resize(noise, (pw, ph), interpolation=cv2.INTER_LINEAR)
        rgb += noise[..., None]
    rgba = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), card[..., 3]])

    # ---- region map (no antialiasing) ----------------------------------
    idmap = np.zeros((ph, pw), np.uint8)
    cpoly = rounded_rect_poly(W, H, r) * np.array([pw / W, ph / H])
    cv2.fillPoly(idmap, [np.round(cpoly).astype(np.int32)], 1)
    for i, lp in enumerate(label_polys):
        q = lp * np.array([pw / W, ph / H])
        cv2.fillPoly(idmap, [np.round(q).astype(np.int32)], 2 + i)

    meta = {
        "id": cid,
        **{k2: a[k2] for k2 in ("number", "color", "shape", "fill")},
        "attr_idx": a["idx"],
        "ink_rotation_deg": math.degrees(rot),
        "shapes": [
            {"index": i,
             "polygon_mm": np.round(lp, 4).tolist(),
             "bbox_mm": np.round([*lp.min(0), *lp.max(0)], 4).tolist()}
            for i, lp in enumerate(label_polys)
        ],
    }
    return rgba, idmap, meta


def rounded_rect_poly(W, H, r, n=12):
    pts = []
    for cx, cy, a0 in [(W - r, r, -90), (W - r, H - r, 0), (r, H - r, 90), (r, r, 180)]:
        for t in np.linspace(a0, a0 + 90, n):
            pts.append([cx + r * math.cos(math.radians(t)), cy + r * math.sin(math.radians(t))])
    return np.array(pts)


def render_back(style: dict, ppm: float, rng) -> np.ndarray:
    """A generic (non-branded) card back: border + diagonal pattern."""
    W, H, r = style["width_mm"], style["height_mm"], style["corner_radius_mm"]
    pw, ph = int(round(W * ppm)), int(round(H * ppm))
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, pw, ph)
    ctx = cairo.Context(surf)
    ctx.scale(pw / W, ph / H)
    rounded_rect(ctx, 0, 0, W, H, r)
    ctx.set_source_rgb(*(np.array(style["paper_rgb"]) / 255))
    ctx.fill_preserve()
    ctx.clip()
    m = 3.5
    rounded_rect(ctx, m, m, W - 2 * m, H - 2 * m, max(r - m / 2, 0.5))
    base = np.array(style["back_rgb"]) / 255
    ctx.set_source_rgb(*base)
    ctx.fill_preserve()
    ctx.clip()
    ctx.set_source_rgb(*np.clip(base * 1.35 + 0.08, 0, 1))
    ctx.set_line_width(rng.uniform(0.6, 1.5))
    step = rng.uniform(2.5, 5)
    for k in np.arange(-H, W + H, step):
        ctx.move_to(k, 0)
        ctx.line_to(k + H, H)
        ctx.move_to(k + H, 0)
        ctx.line_to(k, H)
    ctx.stroke()
    return surface_to_rgba(surf)


# ---------------------------------------------------------------------------
def write_png(path: Path, img: np.ndarray):
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--config", default=str(root / "config.yaml"))
    ap.add_argument("--styles", type=int, default=None, help="override cards.num_styles")
    ap.add_argument("--preview", action="store_true", help="also write a contact sheet per style")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cc = cfg["cards"]
    ppm = cc["px_per_mm"]
    out = (root / cc["out_dir"]).resolve()
    n_styles = args.styles or cc["num_styles"]
    rng = np.random.default_rng(cfg["seed"])

    index = {"attributes": {"number": NUMBERS, "color": COLORS, "shape": SHAPES, "fill": FILLS},
             "card_id_formula": "((number_idx*3 + color_idx)*3 + shape_idx)*3 + fill_idx",
             "id_map_values": {"0": "outside", "1": "card paper", "2": "shape 0", "3": "shape 1", "4": "shape 2"},
             "frame": "card mm, origin top-left, x right, y down (portrait)",
             "styles": []}
    for si in range(n_styles):
        style = sample_style(rng, cc)
        sdir = out / f"style_{si:02d}"
        sdir.mkdir(parents=True, exist_ok=True)
        cards_meta = []
        thumbs = []
        for cid in range(81):
            rgba, idmap, meta = render_card(style, cid, rng, cc, ppm)
            write_png(sdir / f"card_{cid:02d}.png", rgba)
            cv2.imwrite(str(sdir / f"card_{cid:02d}_id.png"), idmap, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            meta["texture"] = f"card_{cid:02d}.png"
            meta["id_texture"] = f"card_{cid:02d}_id.png"
            cards_meta.append(meta)
            if args.preview:
                thumbs.append(rgba)
        write_png(sdir / "back.png", render_back(style, ppm, rng))
        geom = {
            "style": si,
            "width_mm": style["width_mm"], "height_mm": style["height_mm"],
            "corner_radius_mm": style["corner_radius_mm"],
            "texture_px": [int(round(style["width_mm"] * ppm)), int(round(style["height_mm"] * ppm))],
            "card_outline_mm": np.round(rounded_rect_poly(style["width_mm"], style["height_mm"],
                                                          style["corner_radius_mm"]), 4).tolist(),
            "style_params": {k: v for k, v in style.items()},
            "cards": cards_meta,
        }
        json.dump(geom, open(sdir / "geometry.json", "w"))
        index["styles"].append(f"style_{si:02d}")
        if args.preview:
            contact_sheet(thumbs, sdir / "preview.jpg")
        print(f"style {si:02d}: {style['width_mm']:.1f} x {style['height_mm']:.1f} mm -> {sdir}")
    json.dump(index, open(out / "index.json", "w"), indent=2)


def contact_sheet(cards, path, cols=9, thumb_w=160):
    h0, w0 = cards[0].shape[:2]
    th = int(thumb_w * h0 / w0)
    rows = math.ceil(len(cards) / cols)
    sheet = np.full((rows * (th + 8) + 8, cols * (thumb_w + 8) + 8, 3), 90, np.uint8)
    for i, c in enumerate(cards):
        t = cv2.resize(c, (thumb_w, th), interpolation=cv2.INTER_AREA)
        a = t[..., 3:4] / 255.0
        rgb = (t[..., :3] * a + 90 * (1 - a)).astype(np.uint8)
        y, x = 8 + (i // cols) * (th + 8), 8 + (i % cols) * (thumb_w + 8)
        sheet[y:y + th, x:x + thumb_w] = rgb
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
