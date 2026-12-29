"""Render scenes described by scenes/*.json with Blender (tested with Blender 5.3).

For each scene it writes:
  <data>/images/<id>.jpg   colour render (what the model trains on)
  <data>/idmaps/<id>.png   16-bit flat ID render of the same view, no antialiasing:
                             R = card slot + 1 (0 = not a card)
                             G = region on the card: 1 paper/edge, 2/3/4 = shape 0/1/2
                             B = class: 0 sky/background, 1 card, 2 distractor, 3 table
  <data>/meta/<id>.json    Blender's own camera data, corner projections, timing

Run (normally through run_pipeline.py):
  blender -b --factory-startup -P blender/render_scene.py -- --root <synth> --data <data> --start 0 --count 50
Already-rendered scenes are skipped, so a crashed or stopped run can simply be restarted.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy  # noqa: I001  (bpy first: as a pip module it provides bmesh/mathutils)
import bmesh
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

MM = 0.001
ID_SCALE = 1.0 / 255.0


# ---------------------------------------------------------------------------
# arguments
# ---------------------------------------------------------------------------
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="synth folder (has config.yaml, cards/, assets/)")
    ap.add_argument("--data", required=True, help="dataset folder (has scenes/)")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10 ** 9)
    ap.add_argument("--device", default="AUTO", help="AUTO, OPTIX, CUDA, HIP, METAL, ONEAPI or CPU")
    ap.add_argument("--samples-scale", type=float, default=1.0, help="multiply scene sample counts")
    return ap.parse_args(argv)


# ---------------------------------------------------------------------------
# device / render setup
# ---------------------------------------------------------------------------
def setup_device(kind: str) -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    if kind == "CPU":
        scene.cycles.device = "CPU"
        return "CPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    order = ["OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"] if kind == "AUTO" else [kind]
    for backend in order:
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == backend]
        if devs:
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = "GPU"
            return f"{backend}: " + ", ".join(d.name for d in devs)
    scene.cycles.device = "CPU"
    return "CPU (no GPU backend found)"


def set_input(node, names, value):
    for n in ([names] if isinstance(names, str) else names):
        if n in node.inputs:
            node.inputs[n].default_value = value
            return
    raise KeyError(f"{node.bl_idname} has none of {names}")


def mix_rgba_sockets(node):
    ins = [s for s in node.inputs if s.type == "RGBA"]
    out = [s for s in node.outputs if s.type == "RGBA"][0]
    fac = [s for s in node.inputs if s.name == "Factor" and s.type == "VALUE"][0]
    return fac, ins[0], ins[1], out


# ---------------------------------------------------------------------------
# caches (kept across scenes in one Blender process)
# ---------------------------------------------------------------------------
class Cache:
    def __init__(self, root: Path):
        self.root = root
        self.images: dict[str, bpy.types.Image] = {}
        self.order: list[str] = []
        self.geometry: dict[str, dict] = {}

    def image(self, rel: str, colorspace="sRGB", limit=500):
        key = f"{rel}|{colorspace}"
        if key in self.images:
            try:
                _ = self.images[key].name   # still valid?
                self.order.remove(key)
                self.order.append(key)
                return self.images[key]
            except ReferenceError:
                del self.images[key]
        img = bpy.data.images.load(str(self.root / rel), check_existing=False)
        img.colorspace_settings.name = colorspace
        self.images[key] = img
        self.order.append(key)
        while len(self.order) > limit:
            old = self.order.pop(0)
            im = self.images.pop(old)
            if im.users == 0:
                bpy.data.images.remove(im)
        return img

    def geom(self, style: str, cards_dir: str):
        key = f"{cards_dir}/{style}"       # both card sets have style_00, style_01, ...
        if key not in self.geometry:
            self.geometry[key] = json.loads((self.root / cards_dir / style / "geometry.json").read_text())
        return self.geometry[key]


def clear_scene(cache: Cache):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras,
                 bpy.data.worlds, bpy.data.node_groups):
        for b in list(coll):
            coll.remove(b)
    keep = set(cache.images.values())
    for im in list(bpy.data.images):
        if im not in keep and im.users == 0 and im.type == "IMAGE":
            bpy.data.images.remove(im)


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------
def new_material(name):
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes") and not m.node_tree:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return m, nt, out


def principled(nt, out, rgb=None, roughness=0.5, metallic=0.0, specular=0.5):
    p = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if rgb is not None:
        p.inputs["Base Color"].default_value = (*rgb[:3], 1.0)
    p.inputs["Roughness"].default_value = roughness
    p.inputs["Metallic"].default_value = metallic
    set_input(p, ["Specular IOR Level", "Specular"], specular)
    nt.links.new(p.outputs[0], out.inputs["Surface"])
    return p


def card_face_material(name, tex_img, cm: dict):
    """Printed card face: texture * paper grain, slight bump, gloss from scene params."""
    m, nt, out = new_material(name)
    p = principled(nt, out, roughness=cm["roughness"], specular=cm["specular"])
    uv = nt.nodes.new("ShaderNodeTexCoord")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = tex_img
    tex.interpolation = "Linear"
    tex.extension = "EXTEND"
    nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4000.0           # object coords are metres -> ~0.25 mm grain
    nt.links.new(uv.outputs["Object"], noise.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    fac, a, b, res = mix_rgba_sockets(mix)
    fac.default_value = cm["grain"] * 2.0
    nt.links.new(tex.outputs["Color"], a)
    nt.links.new(noise.outputs["Fac"], b)
    nt.links.new(res, p.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    set_input(bump, ["Distance"], 0.0002)
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    return m


def id_material(name, r: int, g: int, b: int, region_img=None):
    """Flat emission: (R, G, B) / 255. With region_img, G comes from the card's region map."""
    m, nt, out = new_material(name)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    comb = nt.nodes.new("ShaderNodeCombineColor")
    comb.inputs["Red"].default_value = r * ID_SCALE
    comb.inputs["Green"].default_value = g * ID_SCALE
    comb.inputs["Blue"].default_value = b * ID_SCALE
    if region_img is not None:
        uv = nt.nodes.new("ShaderNodeTexCoord")
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = region_img
        tex.interpolation = "Closest"
        tex.extension = "EXTEND"
        nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex.outputs["Color"], sep.inputs["Color"])
        mx = nt.nodes.new("ShaderNodeMath")
        mx.operation = "MAXIMUM"
        mx.inputs[1].default_value = 1 * ID_SCALE           # region 0 (outside corner) -> paper
        nt.links.new(sep.outputs["Red"], mx.inputs[0])
        nt.links.new(mx.outputs[0], comb.inputs["Green"])
    nt.links.new(comb.outputs[0], em.inputs["Color"])
    return m


def assign(obj, mats):
    """Object-linked material slots, so meshes can be shared between cards."""
    while len(obj.material_slots) < len(mats):
        obj.data.materials.append(None)
    for slot, m in zip(obj.material_slots, mats):
        slot.link = "OBJECT"
        slot.material = m


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
def card_mesh(name, geom, thickness_mm):
    """Rounded-corner card: top face (slot 0) with UVs, bottom (slot 1), sides (slot 2).
    Local frame: centred, x right, y up (card y-down flipped), top face at z = 0."""
    W, H = geom["width_mm"], geom["height_mm"]
    outline = geom["card_outline_mm"]
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    T = thickness_mm * MM
    top = [bm.verts.new(((x - W / 2) * MM, -(y - H / 2) * MM, 0.0)) for x, y in outline]
    bot = [bm.verts.new(((x - W / 2) * MM, -(y - H / 2) * MM, -T)) for x, y in outline]
    ft = bm.faces.new(top)
    fb = bm.faces.new(bot[::-1])
    n = len(top)
    sides = [bm.faces.new((top[i], top[(i + 1) % n], bot[(i + 1) % n], bot[i])) for i in range(n)]
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if ft.normal.z < 0:     # keep the printed face up
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    ft.material_index, fb.material_index = 0, 1
    for f in sides:
        f.material_index = 2
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            u = co.x / (W * MM) + 0.5
            v = co.y / (H * MM) + 0.5            # card y-down -> texture v-up
            loop[uv_layer].uv = (u, v) if f is not fb else (1 - u, v)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for _ in range(3):
        me.materials.append(None)
    return me


def box_mesh(name, sx, sy, sz):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0, 0, sz / 2), verts=bm.verts)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def cylinder_mesh(name, r, h, segments=48):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segments,
                          radius1=r, radius2=r, depth=h)
    bmesh.ops.translate(bm, vec=(0, 0, h / 2), verts=bm.verts)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = len(p.vertices) == 4
    return me


def link(obj):
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# scene building
# ---------------------------------------------------------------------------
def build_scene(sc: dict, cache: Cache, cards_dir: str):
    scene = bpy.context.scene
    geom = cache.geom(sc["style"], cards_dir)
    style_dir = f"{cards_dir}/{sc['style']}"
    cm = sc["card_material"]
    rgb_mats: dict[bpy.types.Object, list] = {}
    id_mats: dict[bpy.types.Object, list] = {}

    # --- cards ---------------------------------------------------------
    mesh = card_mesh("card", geom, sc["card_thickness_mm"])
    back_img = cache.image(f"{style_dir}/back.png")
    back_mat = card_face_material("back", back_img, cm)
    edge_mat, nt, out = new_material("edge")
    principled(nt, out, rgb=(0.85, 0.85, 0.82), roughness=0.7)
    card_objs = []
    for c in sc["cards"]:
        info = geom["cards"][c["card_id"]]
        o = link(bpy.data.objects.new(f"card_{c['slot']:02d}", mesh))
        o.location = (c["center_mm"][0] * MM, c["center_mm"][1] * MM, c["z_mm"] * MM)
        o.rotation_euler = (0, 0, math.radians(c["rot_deg"]))
        face = card_face_material(f"face_{c['slot']}", cache.image(f"{style_dir}/{info['texture']}"), cm)
        rgb_mats[o] = [face, back_mat, edge_mat]
        region = cache.image(f"{style_dir}/{info['id_texture']}", colorspace="Non-Color")
        idm_face = id_material(f"id_face_{c['slot']}", c["slot"] + 1, 1, 1, region_img=region)
        idm_rest = id_material(f"id_rest_{c['slot']}", c["slot"] + 1, 1, 1)
        id_mats[o] = [idm_face, idm_rest, idm_rest]
        card_objs.append((c, o))

    # --- table ---------------------------------------------------------
    table = link(bpy.data.objects.new("table", box_mesh("table", 12.0, 12.0, 0.001)))
    table.location.z = -0.001
    s = sc["surface"]
    tm, nt, out = new_material("table")
    if s["type"] == "plain":
        p = principled(nt, out, rgb=s["rgb"], roughness=s["roughness"])
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 40.0
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        fac, a, b, res = mix_rgba_sockets(mix)
        fac.default_value = s["noise"]
        a.default_value = (*s["rgb"], 1)
        nt.links.new(noise.outputs["Fac"], b)
        nt.links.new(res, p.inputs["Base Color"])
    else:
        p = principled(nt, out, roughness=0.6)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        size_m = [v * MM * s["scale"] for v in s.get("size_mm", [1000, 1000])]
        mp.inputs["Scale"].default_value = (1 / size_m[0], 1 / size_m[1], 1)
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(s["rot_deg"]))
        mp.inputs["Location"].default_value = (s["offset"][0], s["offset"][1], 0)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

        def tex(rel, cs):
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = cache.image(rel, colorspace=cs, limit=500)
            nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
            return t
        nt.links.new(tex(s["diffuse"], "sRGB").outputs["Color"], p.inputs["Base Color"])
        if s.get("rough"):
            nt.links.new(tex(s["rough"], "Non-Color").outputs["Color"], p.inputs["Roughness"])
        if s.get("normal"):
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(tex(s["normal"], "Non-Color").outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], p.inputs["Normal"])
    table.data.materials.append(None)
    rgb_mats[table] = [tm]
    id_mats[table] = [id_material("id_table", 0, 0, 3)]

    # --- distractors ---------------------------------------------------
    id_dis = id_material("id_distractor", 0, 0, 2)
    for k, d in enumerate(sc["distractors"]):
        objs = build_distractor(k, d, sc, cache, cards_dir, cm)
        for o, mats in objs:
            rgb_mats[o] = mats
            id_mats[o] = [id_dis] * len(mats)

    for o, mats in rgb_mats.items():
        assign(o, mats)

    # --- world ---------------------------------------------------------
    w = bpy.data.worlds.new("world")
    if hasattr(w, "use_nodes") and not w.node_tree:
        w.use_nodes = True
    scene.world = w
    nt = w.node_tree
    nt.nodes.clear()
    wout = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    nt.links.new(bg.outputs[0], wout.inputs["Surface"])
    wd = sc["world"]
    bg.inputs["Strength"].default_value = wd["strength"]
    if wd["type"] == "hdri":
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0, 0, math.radians(wd["rot_deg"]))
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = cache.image(wd["file"], colorspace="Linear Rec.709", limit=500)
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = (*wd["rgb"], 1)

    # --- lights --------------------------------------------------------
    lights = []
    for i, L in enumerate(sc["lights"]):
        ld = bpy.data.lights.new(f"light_{i}", L["type"])
        ld.energy = L["energy_w"]
        ld.color = L["rgb"]
        if L["type"] == "AREA":
            ld.size = L["size_m"]
        else:
            ld.shadow_soft_size = L["size_m"]
        if L["type"] == "SPOT":
            ld.spot_size = math.radians(L["spot_deg"])
            ld.spot_blend = 0.3
        lo = link(bpy.data.objects.new(f"light_{i}", ld))
        lo.location = Vector(L["pos_mm"]) * MM
        direction = Vector(L["target_mm"]) * MM - lo.location
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lo.visible_camera = False
        lights.append(lo)

    # --- camera --------------------------------------------------------
    cd = sc["camera"]
    cam = bpy.data.cameras.new("cam")
    cam.lens = cd["lens_mm"]
    cam.sensor_fit = cd["sensor_fit"]
    cam.sensor_width = cam.sensor_height = cd["sensor_mm"]
    cam.shift_x = cam.shift_y = 0.0
    cam.clip_start, cam.clip_end = 0.005, 200.0
    co = link(bpy.data.objects.new("cam", cam))
    M = Matrix(cd["matrix_world_mm"])
    M.translation = M.translation * MM
    co.matrix_world = M
    scene.camera = co
    scene.render.resolution_x, scene.render.resolution_y = cd["width"], cd["height"]
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1.0
    if cd.get("dof"):
        cam.dof.use_dof = True
        cam.dof.focus_distance = cd["dof"]["focus_mm"] * MM
        cam.dof.aperture_fstop = cd["dof"]["fstop"]

    return {"rgb": rgb_mats, "id": id_mats, "lights": lights, "cards": card_objs, "camera": co, "world": bg}


def build_distractor(k, d, sc, cache, cards_dir, cm):
    """Returns [(object, [materials])]. Objects stand on the table (z = 0)."""
    x, y = d["pos_mm"][0] * MM, d["pos_mm"][1] * MM
    z0 = d.get("base_z_mm", 0.0) * MM          # > 0 when lying on top of the cards
    rot = math.radians(d["rot_deg"])
    t = d["type"]

    def plain(name, rgb, rough, metal=0.0, glass=False):
        m, nt, out = new_material(name)
        p = principled(nt, out, rgb=rgb, roughness=rough, metallic=metal)
        if glass:
            set_input(p, ["Transmission Weight", "Transmission"], 1.0)
            p.inputs["Roughness"].default_value = 0.03
        return m

    res = []
    if t == "stack":
        geom = cache.geom(d["style"], cards_dir)
        mesh = card_mesh(f"stack_{k}", geom, sc["card_thickness_mm"])
        back = card_face_material(f"stack_back_{k}", cache.image(f"{cards_dir}/{d['style']}/back.png"), cm)
        edge, nt, out = new_material(f"stack_edge_{k}")
        principled(nt, out, rgb=(0.85, 0.85, 0.82), roughness=0.7)
        T = sc["card_thickness_mm"] * MM
        import random
        rnd = random.Random(sc["seed"] * 31 + k)
        for i in range(d["count"]):
            o = link(bpy.data.objects.new(f"stack_{k}_{i}", mesh))
            j = d["messiness_mm"] * MM
            o.location = (x + rnd.gauss(0, j), y + rnd.gauss(0, j), (i + 1) * T + 0.0002)
            o.rotation_euler = (0, 0, rot + math.radians(rnd.gauss(0, d["messiness_mm"] * 1.5)))
            res.append((o, [back, back, edge]))
        return res
    if t in ("box", "sheet"):
        sx, sy = d["size_mm"][0] * MM, d["size_mm"][1] * MM
        sz = d["size_mm"][2] * MM if t == "box" else 0.0001
        o = link(bpy.data.objects.new(f"{t}_{k}", box_mesh(f"{t}_{k}", sx, sy, sz)))
        o.location = (x, y, 0.0)
        o.rotation_euler = (0, 0, rot)
        if t == "box":
            bev = o.modifiers.new("bevel", "BEVEL")
            bev.width = min(sx, sy, sz) * 0.15
            bev.segments = 3
        o.data.materials.append(None)
        return [(o, [plain(f"{t}_{k}", d["rgb"], d["roughness"])])]
    if t in ("cylinder", "coin", "pencil"):
        r, h = d["radius_mm"] * MM, d["height_mm"] * MM
        o = link(bpy.data.objects.new(f"{t}_{k}", cylinder_mesh(f"{t}_{k}", r, h, 6 if t == "pencil" else 48)))
        if t == "pencil":                      # lying on its side (hexagonal)
            o.location = (x, y, z0 + r * 0.87)
            o.rotation_euler = (math.pi / 2, 0, rot)
        else:
            o.location = (x, y, z0)
        o.data.materials.append(None)
        return [(o, [plain(f"{t}_{k}", d["rgb"], d["roughness"], d["metallic"], d.get("glass", False))])]
    return res


# ---------------------------------------------------------------------------
# render passes
# ---------------------------------------------------------------------------
def render_rgb(sc, built, path: Path, samples_scale: float):
    scene = bpy.context.scene
    for o, mats in built["rgb"].items():
        assign(o, mats)
    for lo in built["lights"]:
        lo.hide_render = False
    cy = scene.cycles
    cy.samples = max(1, int(sc["render"]["samples"] * samples_scale))
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    try:
        cy.denoiser = "OPENIMAGEDENOISE"
        cy.denoising_use_gpu = True
    except (TypeError, AttributeError):
        pass
    cy.max_bounces = sc["render"]["max_bounces"]
    cy.diffuse_bounces = cy.glossy_bounces = 3
    cy.transmission_bounces = 6
    cy.caustics_reflective = cy.caustics_refractive = False
    cy.pixel_filter_type = "BLACKMAN_HARRIS"
    cy.filter_width = 1.5
    built["camera"].data.dof.use_dof = bool(sc["camera"].get("dof"))
    vs = scene.view_settings
    vs.view_transform = sc["render"]["view_transform"]
    vs.look = "None"
    vs.exposure = sc["render"]["exposure"]
    vs.gamma = 1.0
    scene.render.dither_intensity = 1.0
    im = scene.render.image_settings
    if sc["render"]["rgb_format"] == "PNG":
        im.file_format, im.color_mode, im.color_depth = "PNG", "RGB", "8"
    else:
        im.file_format, im.color_mode, im.quality = "JPEG", "RGB", 95
    if sc["render"].get("auto_exposure"):
        # small random offset, capped so the cards can't be pushed into clipping
        vs.exposure = auto_exposure(sc, built, path) + max(-0.5, min(0.15, sc["render"]["exposure"]))
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def _preview_luma(path: Path, exposure: float):
    """Tiny low-sample render at the given exposure -> display luminance (rows top to bottom)."""
    import numpy as np
    scene = bpy.context.scene
    scene.view_settings.exposure = exposure
    tmp = path.with_name(path.stem + "_ae.png")
    scene.render.filepath = str(tmp)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(tmp), check_existing=False)
    w, h = img.size
    px = np.empty(len(img.pixels), np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    tmp.unlink(missing_ok=True)
    rgb = px.reshape(h, w, 4)[::-1, :, :3]          # Blender stores rows bottom-up
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def _card_mask(sc, built, w, h):
    """Pixels inside the (slightly shrunk) projected card quads, at preview resolution."""
    import numpy as np
    scene = bpy.context.scene
    co = built["camera"]
    ys, xs = np.mgrid[0:h, 0:w]
    px, py = xs + 0.5, ys + 0.5
    m = np.zeros((h, w), bool)
    Wc, Hc = sc["card_size_mm"]
    for _, o in built["cards"]:
        pts = []
        for x, y in [(0, 0), (Wc, 0), (Wc, Hc), (0, Hc)]:
            v = world_to_camera_view(scene, co, o.matrix_world @ Vector(((x - Wc / 2) * MM, -(y - Hc / 2) * MM, 0)))
            pts.append((v.x * w, (1 - v.y) * h, v.z))
        if any(p[2] <= 0 for p in pts):
            continue
        q = np.array([p[:2] for p in pts])
        q = q.mean(0) + (q - q.mean(0)) * 0.8               # stay off the card edges
        pos = np.ones((h, w), bool)
        neg = np.ones((h, w), bool)
        for i in range(4):
            (x0, y0), (x1, y1) = q[i], q[(i + 1) % 4]
            cr = (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)
            pos &= cr >= 0
            neg &= cr <= 0
        m |= pos | neg
    return m


def auto_exposure(sc, built, path: Path) -> float:
    """Expose for the cards, like a phone exposing for its subject: the cards' median
    brightness (mostly paper) is brought to the scene's target, so paper stays below
    clipping and the ink keeps its colour. Falls back to the bright end of the frame
    when no card is in view."""
    import numpy as np
    scene = bpy.context.scene
    cy = scene.cycles
    im = scene.render.image_settings
    keep = (scene.render.resolution_percentage, cy.samples, cy.use_denoising, scene.render.filepath,
            im.file_format, im.color_depth)
    scene.render.resolution_percentage = 12
    cy.samples, cy.use_denoising = 8, False
    im.file_format, im.color_depth = "PNG", "8"
    r = sc["render"]
    target = r.get("ae_card_target")
    if target is None:     # scenes sampled before this setting existed: derive it from the seed
        target = 0.68 + 0.24 * ((sc["seed"] * 0.6180339887) % 1.0)

    def meter(lum, mask):
        return float(np.median(lum[mask])) if mask.sum() >= 12 else float(np.percentile(lum, 98))

    stops = -2.0                                   # start dark so the cards are not clipped
    lum = _preview_luma(path, stops)
    mask = _card_mask(sc, built, lum.shape[1], lum.shape[0])
    v = meter(lum, mask)
    if v > 0.97:                                   # still clipped: go much darker
        stops = -6.0
        v = meter(_preview_luma(path, stops), mask)
    stops += 2.2 * math.log2(target / max(v, 1e-3))
    stops = max(-10.0, min(6.0, stops))
    for _ in range(2):                             # refine (tone curves are not pure gamma)
        v = meter(_preview_luma(path, stops), mask)
        if abs(v - target) < 0.02:
            break
        stops += -1.0 if v > 0.97 else 2.2 * math.log2(target / max(v, 1e-3)) * 0.9
        stops = max(-10.0, min(6.0, stops))
    (scene.render.resolution_percentage, cy.samples, cy.use_denoising, scene.render.filepath,
     im.file_format, im.color_depth) = keep
    return stops


def render_ids(sc, built, path: Path):
    scene = bpy.context.scene
    for o, mats in built["id"].items():
        assign(o, mats)
    for lo in built["lights"]:
        lo.hide_render = True
    built["world"].inputs["Strength"].default_value = 0.0
    cy = scene.cycles
    cy.samples = 1
    cy.use_adaptive_sampling = False
    cy.use_denoising = False
    cy.max_bounces = 0
    cy.pixel_filter_type = "BOX"
    cy.filter_width = 0.01
    built["camera"].data.dof.use_dof = False   # labels are the sharp geometry
    vs = scene.view_settings
    vs.view_transform = "Raw"
    vs.look = "None"
    vs.exposure = 0.0
    vs.gamma = 1.0
    scene.render.dither_intensity = 0.0
    im = scene.render.image_settings
    im.file_format, im.color_mode, im.color_depth = "PNG", "RGB", "16"
    im.compression = 15
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def camera_meta(sc, built):
    scene = bpy.context.scene
    W, H = scene.render.resolution_x, scene.render.resolution_y
    co = built["camera"]
    bpy.context.view_layer.update()
    Wc, Hc = sc["card_size_mm"]
    corners = {}
    for c, o in built["cards"]:
        local = [Vector(((x - Wc / 2) * MM, -(y - Hc / 2) * MM, 0)) for x, y in
                 [(0, 0), (Wc, 0), (Wc, Hc), (0, Hc)]]
        pts = []
        for v in local:
            p = world_to_camera_view(scene, co, o.matrix_world @ v)
            pts.append([p.x * W, (1 - p.y) * H])
        corners[str(c["slot"])] = pts
    return {"width": W, "height": H, "matrix_world_m": [list(r) for r in co.matrix_world],
            "lens_mm": co.data.lens, "card_corners_px": corners}


# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    root = Path(args.root).resolve()
    data = Path(args.data).resolve()
    scenes = sorted((data / "scenes").glob("*.json"))
    scenes = [p for p in scenes if args.start <= int(p.stem) < args.start + args.count]
    for sub in ("images", "idmaps", "meta"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    device = setup_device(args.device)
    print(f"[render] device: {device}  scenes: {len(scenes)}", flush=True)
    cache = Cache(root)
    cards_dir = "cards/out"
    done = 0
    for p in scenes:
        meta_path = data / "meta" / f"{p.stem}.json"
        if meta_path.exists():
            continue
        sc = json.loads(p.read_text())
        t0 = time.time()
        clear_scene(cache)
        built = build_scene(sc, cache, sc.get("cards_dir", cards_dir))
        ext = "png" if sc["render"]["rgb_format"] == "PNG" else "jpg"
        render_rgb(sc, built, data / "images" / f"{p.stem}.{ext}", args.samples_scale)
        t1 = time.time()
        render_ids(sc, built, data / "idmaps" / f"{p.stem}.png")
        meta = camera_meta(sc, built)
        meta.update({"device": device, "rgb_seconds": round(t1 - t0, 2),
                     "total_seconds": round(time.time() - t0, 2), "image": f"images/{p.stem}.{ext}"})
        meta_path.write_text(json.dumps(meta))   # written last: marks the scene as done
        done += 1
        print(f"[render] {p.stem}  {meta['total_seconds']:.1f}s  ({len(sc['cards'])} cards)", flush=True)
    print(f"[render] finished {done} scenes", flush=True)


if __name__ == "__main__":
    main()
