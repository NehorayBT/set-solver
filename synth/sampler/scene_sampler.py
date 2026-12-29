"""Random seed -> scene description (JSON). Pure Python + numpy, no Blender needed.

Every scene file holds everything needed to render it AND to label it:
cards (which card, where, rotation, height), camera (pose + intrinsics), lights,
surface, environment and distractors. Lengths are millimetres, the table top is z = 0,
world z points up.

Usage:
  python sampler/scene_sampler.py --out data/test --count 5 [--start 0]
writes data/test/scenes/000000.json, 000001.json, ...
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CARD_THICKNESS_MM = 0.3
CARD_BASE_Z_MM = 0.2          # cards float 0.2 mm so paper sheets (0.1 mm) can sit below


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def weighted_choice(rng, items, weights):
    w = np.asarray(weights, float)
    return items[int(rng.choice(len(items), p=w / w.sum()))]


def kelvin_to_rgb(k: float) -> list[float]:
    """Approximate black-body colour (Tanner Helland), returns linear-ish 0..1 RGB."""
    t = k / 100.0
    r = 255 if t <= 66 else 329.698727446 * ((t - 60) ** -0.1332047592)
    g = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * ((t - 60) ** -0.0755148492)
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307)
    srgb = np.clip([r, g, b], 0, 255) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return [round(float(x), 4) for x in lin / lin.max()]


def rot2(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def card_corners_world(center, rot_deg, W, H):
    """Sharp rectangle corners of a card on the table (mm), in card order TL, TR, BR, BL.

    Card frame (from geometry.json): origin top-left, x right, y DOWN.
    World: x right, y up. Local (x, y) -> centred (x - W/2, -(y - H/2)) -> rotate -> translate.
    """
    local = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    q = np.stack([local[:, 0] - W / 2, -(local[:, 1] - H / 2)], 1)
    return q @ rot2(rot_deg).T + np.asarray(center)


def rects_overlap(c1, r1, c2, r2, W, H) -> bool:
    a = ((float(c1[0]), float(c1[1])), (W, H), float(r1))
    b = ((float(c2[0]), float(c2[1])), (W, H), float(r2))
    kind, _ = cv2.rotatedRectangleIntersection(a, b)
    return kind != cv2.INTERSECT_NONE


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------
def sample_layout(rng, L: dict, W: float, H: float):
    """Returns list of (center_xy_mm, rot_deg) for every card, plus a layout kind."""
    cards = []
    if rng.random() < L["grid_prob"]:
        g = weighted_choice(rng, L["grids"], [x["weight"] for x in L["grids"]])
        cols, rows = g["shape"]
        if rng.random() < 0.5:               # the grid can run either way relative to the cards
            cols, rows = rows, cols
        base_rot = 0.0 if rng.random() < 0.5 else 90.0
        fw, fh = (W, H) if base_rot == 0 else (H, W)
        sx = rng.uniform(*L["spacing_mm"])
        sy = sx * rng.uniform(0.7, 1.3)
        glob = rng.uniform(*L["global_rotation_deg"])
        R = rot2(glob)
        slots = [(c, r) for r in range(rows) for c in range(cols)]
        if rng.random() < L["missing_slot_prob"] and len(slots) > 3:
            drop = rng.choice(len(slots), size=int(rng.integers(1, 4)), replace=False)
            slots = [s for i, s in enumerate(slots) if i not in set(drop.tolist())]
        for c, r in slots:
            p = np.array([(c - (cols - 1) / 2) * (fw + sx), (r - (rows - 1) / 2) * (fh + sy)])
            p = R @ p + rng.normal(0, L["position_jitter_mm"], 2)
            j = float(np.clip(rng.normal(0, L["card_rotation_jitter_deg"]),
                              -3 * L["card_rotation_jitter_deg"], 3 * L["card_rotation_jitter_deg"]))
            if rng.random() < L["card_rotation_outlier_prob"]:
                j = rng.uniform(-30, 30)
            rot = base_rot + glob + j + (180.0 if rng.random() < L["card_orientation_flip_prob"] else 0.0)
            cards.append([p, rot % 360])
        kind = f"grid_{cols}x{rows}"
        # occasionally shove one card onto a neighbour
        if rng.random() < L["overlap_prob"] and len(cards) > 1:
            i = int(rng.integers(len(cards)))
            others = [k for k in range(len(cards)) if k != i]
            k = min(others, key=lambda k: np.linalg.norm(cards[k][0] - cards[i][0]))
            d = cards[k][0] - cards[i][0]
            cards[i][0] = cards[i][0] + d / np.linalg.norm(d) * (sx + rng.uniform(3, 15))
    else:
        n = int(rng.integers(L["scattered_count"][0], L["scattered_count"][1] + 1))
        half = math.sqrt(n) * math.hypot(W, H) * 0.75
        tries = 0
        while len(cards) < n and tries < 500:
            tries += 1
            p = rng.uniform(-half, half, 2)
            rot = rng.uniform(0, 360)
            if any(rects_overlap(p, rot, q, s, W, H) for q, s in cards) and rng.random() > 0.05:
                continue
            cards.append([p, rot])
        kind = "scattered"
    center = np.mean([c[0] for c in cards], 0)
    cards = [(c - center, r) for c, r in cards]
    return cards, kind


def assign_heights(cards, W, H, rng):
    """Cards that overlap earlier ones are laid on top of them (z in mm, top face)."""
    order = rng.permutation(len(cards))
    z = np.zeros(len(cards))
    placed = []
    for i in order:
        top = CARD_BASE_Z_MM
        for j in placed:
            if rects_overlap(cards[i][0], cards[i][1], cards[j][0], cards[j][1], W, H):
                top = max(top, z[j] + 0.05)
        z[i] = top + CARD_THICKNESS_MM
        placed.append(i)
    return z


# ---------------------------------------------------------------------------
# camera
# ---------------------------------------------------------------------------
def look_at_matrix(cam_pos, target, az_rad, roll_deg):
    """Blender camera-to-world rotation: columns = camera x (right), y (up), z (backwards)."""
    f = target - cam_pos
    f /= np.linalg.norm(f)
    h = -np.array([math.cos(az_rad), math.sin(az_rad), 0.0])  # horizontal, towards the table
    u = h - np.dot(h, f) * f
    if np.linalg.norm(u) < 1e-6:
        u = np.array([0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    x = np.cross(f, u)
    r = math.radians(roll_deg)
    x2 = math.cos(r) * x + math.sin(r) * u
    u2 = -math.sin(r) * x + math.cos(r) * u
    return np.stack([x2, u2, -f], 1)


def sample_camera(rng, C: dict, layout_radius: float):
    rw, rh = weighted_choice(rng, [a["ratio"] for a in C["aspect_ratios"]],
                             [a["weight"] for a in C["aspect_ratios"]])
    long_px = C["long_side_px"]
    if rw >= rh:
        Wpx, Hpx = long_px, int(round(long_px * rh / rw / 2) * 2)
    else:
        Hpx, Wpx = long_px, int(round(long_px * rw / rh / 2) * 2)
    mix = C["elevation_mixture"]
    rng_el = weighted_choice(rng, [m["range"] for m in mix], [m["weight"] for m in mix])
    el = rng.uniform(*rng_el)
    az = rng.uniform(*C["azimuth_deg"])
    roll = rng.uniform(0, 360) if el > C["roll_full_above_elevation"] else rng.uniform(-1, 1) * C["roll_deg_oblique"]
    fl = C["focal_35mm_equiv"]
    lens = rng.uniform(*weighted_choice(rng, [f["range"] for f in fl], [f["weight"] for f in fl]))
    sensor = 36.0
    fx = lens / sensor * max(Wpx, Hpx)
    short_half_fov = math.atan((min(Wpx, Hpx) / 2) / fx)
    fill = rng.uniform(*C["layout_fill"])
    dist = (layout_radius / fill) / math.tan(short_half_fov)
    dist = float(np.clip(dist, *C["distance_mm"]))
    off = rng.normal(0, C["look_at_offset_frac"] * layout_radius, 2)
    target = np.array([off[0], off[1], 0.0])
    e, a = math.radians(el), math.radians(az)
    pos = target + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
    Rcw = look_at_matrix(pos, target, a, roll)
    M = np.eye(4)
    M[:3, :3] = Rcw
    M[:3, 3] = pos
    K = [[fx, 0, Wpx / 2], [0, fx, Hpx / 2], [0, 0, 1]]
    cam = {
        "width": Wpx, "height": Hpx,
        "lens_mm": lens, "sensor_mm": sensor,
        "sensor_fit": "HORIZONTAL" if Wpx >= Hpx else "VERTICAL",
        "matrix_world_mm": M.tolist(),
        "K": K,
        "elevation_deg": el, "azimuth_deg": az, "roll_deg": roll,
        "distance_mm": dist, "layout_fill": fill,
        "dof": None,
    }
    if rng.random() < C["dof_prob"]:
        cam["dof"] = {"focus_mm": float(np.linalg.norm(pos - target)) * rng.uniform(0.9, 1.1),
                      "fstop": rng.uniform(*C["fstop"])}
    return cam


def project(points_world_mm: np.ndarray, cam: dict) -> tuple[np.ndarray, np.ndarray]:
    """World mm -> pixel coords (continuous: pixel i spans [i, i+1)). Also returns depth."""
    M = np.asarray(cam["matrix_world_mm"])
    R, C = M[:3, :3], M[:3, 3]
    pc = (points_world_mm - C) @ R          # camera frame: x right, y up, looking -z
    depth = -pc[:, 2]
    K = np.asarray(cam["K"])
    u = K[0, 2] + K[0, 0] * pc[:, 0] / depth
    v = K[1, 2] - K[1, 1] * pc[:, 1] / depth
    return np.stack([u, v], 1), depth


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------
def load_assets(E: dict):
    man = ROOT / E["assets_manifest"]
    assets = {"hdris": [], "textures": []}
    if man.exists():
        assets = json.loads(man.read_text())
    custom = ROOT / E["custom_textures_dir"]
    if custom.exists():
        for p in sorted(custom.iterdir()):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                assets["textures"].append({"name": p.stem, "diffuse": p.relative_to(ROOT).as_posix(),
                                           "size_mm": [1000, 1000], "custom": True})
    return assets


def sample_surface(rng, E, assets):
    if not assets["textures"] or rng.random() < E["plain_surface_prob"]:
        if rng.random() < E["white_surface_prob"]:
            b = rng.uniform(0.7, 0.95)
            rgb = [b * rng.uniform(0.97, 1.03) for _ in range(3)]
        else:
            rgb = [float(x) for x in rng.uniform(0.02, 0.8, 3) ** 1.5]
        return {"type": "plain", "rgb": rgb, "roughness": rng.uniform(0.3, 0.95),
                "noise": rng.uniform(0.0, 0.15)}
    t = assets["textures"][int(rng.integers(len(assets["textures"])))]
    return {"type": "texture", **t, "scale": rng.uniform(*E["surface_scale"]),
            "rot_deg": rng.uniform(0, 360), "offset": rng.uniform(0, 1, 2).tolist()}


def sample_world(rng, E, assets):
    if assets["hdris"]:
        h = assets["hdris"][int(rng.integers(len(assets["hdris"])))]
        return {"type": "hdri", "file": h["file"], "strength": rng.uniform(*E["hdri_strength"]),
                "rot_deg": rng.uniform(0, 360)}
    return {"type": "color", "rgb": [float(x) for x in rng.uniform(0.5, 1.0, 3)],
            "strength": rng.uniform(*E["no_hdri_color_strength"])}


def sample_lights(rng, E, need_one: bool):
    n = int(rng.integers(E["lights"][0], E["lights"][1] + 1))
    if need_one:
        n = max(n, 1)
    types = list(E["light_types"])
    out = []
    for _ in range(n):
        t = weighted_choice(rng, types, [E["light_types"][k][0] for k in types])
        _, energy, size = E["light_types"][t]
        ang = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(*E["light_distance_m"]) * 1000
        pos = [d * math.cos(ang) * rng.uniform(0, 1), d * math.sin(ang) * rng.uniform(0, 1),
               rng.uniform(*E["light_height_m"]) * 1000]
        out.append({"type": t, "pos_mm": pos, "target_mm": rng.normal(0, 150, 2).tolist() + [0.0],
                    "energy_w": rng.uniform(*energy), "size_m": rng.uniform(*size),
                    "rgb": kelvin_to_rgb(rng.uniform(*E["light_kelvin"])),
                    "spot_deg": rng.uniform(40, 120)})
    return out


INSIDE_OK = ("coin", "pencil", "sheet")   # only these may lie among / on / under the cards


def sample_distractors(rng, E, layout_radius, n_styles, style, cards_top_mm):
    n = int(rng.integers(E["distractor_count"][0], E["distractor_count"][1] + 1))
    kinds = list(E["distractors"])
    out = []
    for _ in range(n):
        inside = rng.random() < E["distractor_inside_prob"]
        pool = [k for k in kinds if k in INSIDE_OK] if inside else kinds
        k = weighted_choice(rng, pool, [E["distractors"][x] for x in pool])
        ang = rng.uniform(0, 2 * math.pi)
        if inside:
            r = layout_radius * rng.uniform(0.0, 1.0)
        else:
            r = layout_radius + rng.uniform(*E["distractor_ring_mm"])
        d = {"type": k, "pos_mm": [r * math.cos(ang), r * math.sin(ang)], "inside": bool(inside),
             # coins / pencils among the cards rest on top of them; sheets go underneath
             "base_z_mm": float(cards_top_mm) if inside and k != "sheet" else 0.0,
             "rot_deg": rng.uniform(0, 360),
             "rgb": [float(x) for x in rng.uniform(0.02, 0.9, 3) ** 1.3],
             "roughness": rng.uniform(0.1, 0.9), "metallic": 0.0}
        if k == "stack":
            d["count"] = int(rng.integers(3, 45))
            d["style"] = style if rng.random() < 0.8 else f"style_{int(rng.integers(n_styles)):02d}"
            d["messiness_mm"] = rng.uniform(0, 2.0)
        elif k == "box":
            d["size_mm"] = weighted_choice(rng, [[72, 150, 8], [150, 220, 25], [100, 100, 60], [60, 90, 15]],
                                           [3, 2, 1, 1])
            d["size_mm"] = [s * rng.uniform(0.85, 1.15) for s in d["size_mm"]]
        elif k == "cylinder":
            d["radius_mm"] = rng.uniform(25, 50)
            d["height_mm"] = rng.uniform(70, 220)
            d["glass"] = bool(rng.random() < 0.25)
        elif k == "coin":
            d["radius_mm"] = rng.uniform(8, 14)
            d["height_mm"] = rng.uniform(1.5, 2.5)
            d["metallic"] = 1.0
            d["rgb"] = weighted_choice(rng, [[0.9, 0.7, 0.4], [0.8, 0.8, 0.8], [0.7, 0.45, 0.3]], [1, 1, 1])
        elif k == "sheet":
            d["size_mm"] = weighted_choice(rng, [[210, 297], [148, 210], [300, 450], [100, 150]], [2, 2, 1, 1])
            if rng.random() < 0.5:
                d["rgb"] = [rng.uniform(0.85, 0.98)] * 3
        elif k == "pencil":
            d["radius_mm"] = rng.uniform(3, 5)
            d["height_mm"] = rng.uniform(100, 180)
        if not inside:                       # keep the whole object clear of the cards
            half = {"stack": 55.0, "pencil": d.get("height_mm", 0) / 2}.get(k)
            if half is None:
                half = 0.5 * max(d["size_mm"][:2]) if "size_mm" in d else d["radius_mm"]
            rr = r + half
            d["pos_mm"] = [rr * math.cos(ang), rr * math.sin(ang)]
        out.append(d)
    return out


# ---------------------------------------------------------------------------
def sample_scene(index: int, cfg: dict, cards_index: dict, assets: dict) -> dict:
    seed = int(cfg["seed"]) * 1_000_003 + index
    rng = np.random.default_rng(seed)
    styles = cards_index["styles"]
    style = styles[int(rng.integers(len(styles)))]
    geom = json.loads((ROOT / cfg["cards"]["out_dir"] / style / "geometry.json").read_text())
    W, H = geom["width_mm"], geom["height_mm"]

    layout, kind = sample_layout(rng, cfg["layout"], W, H)
    z = assign_heights(layout, W, H, rng)
    w = np.array([cfg["layout"].get("shape_weights", [1, 1, 1])[(i // 3) % 3] for i in range(81)], float)
    ids = rng.choice(81, size=len(layout), replace=False, p=w / w.sum())
    cards = []
    for slot, ((c, r), cid, zz) in enumerate(zip(layout, ids, z)):
        cards.append({"slot": slot, "card_id": int(cid), "center_mm": [float(c[0]), float(c[1])],
                      "rot_deg": float(r), "z_mm": float(zz)})
    all_corners = np.concatenate([card_corners_world(c["center_mm"], c["rot_deg"], W, H) for c in cards])
    radius = float(np.max(np.linalg.norm(all_corners, axis=1)))

    E = cfg["environment"]
    world = sample_world(rng, E, assets)
    Rn = cfg["render"]
    vts = list(Rn["view_transforms"])
    scene = {
        "id": f"{index:06d}", "index": index, "seed": seed,
        "cards_dir": cfg["cards"]["out_dir"], "style": style, "card_size_mm": [W, H], "card_thickness_mm": CARD_THICKNESS_MM,
        "layout": kind, "layout_radius_mm": radius,
        "cards": cards,
        "camera": sample_camera(rng, cfg["camera"], radius),
        "surface": sample_surface(rng, E, assets),
        "world": world,
        "lights": sample_lights(rng, E, need_one=world["type"] != "hdri"),
        "card_material": {"roughness": rng.uniform(*E["card_roughness"]),
                          "specular": rng.uniform(*E["card_specular"]),
                          "grain": rng.uniform(*E["card_grain"])},
        "distractors": sample_distractors(rng, E, radius, len(styles), style,
                                          max(c["z_mm"] for c in cards) + 0.05),
        "render": {"samples": int(rng.integers(Rn["samples"][0], Rn["samples"][1] + 1)),
                   "view_transform": weighted_choice(rng, vts, [Rn["view_transforms"][v] for v in vts]),
                   "exposure": rng.uniform(*Rn["exposure"]),
                   "auto_exposure": bool(Rn.get("auto_exposure", True)),
                   "ae_card_target": rng.uniform(*Rn["ae_card_target"]),
                   "max_bounces": Rn["max_bounces"], "rgb_format": Rn["rgb_format"]},
    }
    return scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--out", required=True, help="dataset folder, e.g. data/test")
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cards_index = json.loads((ROOT / cfg["cards"]["out_dir"] / "index.json").read_text())
    assets = load_assets(cfg["environment"])
    out = Path(args.out) / "scenes"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.start, args.start + args.count):
        p = out / f"{i:06d}.json"
        if p.exists():
            continue
        p.write_text(json.dumps(sample_scene(i, cfg, cards_index, assets)))
    print(f"scenes {args.start}..{args.start + args.count - 1} -> {out}  "
          f"(hdris: {len(assets['hdris'])}, textures: {len(assets['textures'])})")


if __name__ == "__main__":
    main()
