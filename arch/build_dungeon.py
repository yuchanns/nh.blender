"""The Well of Vesper. Blender 5.3, EEVEE and Freestyle.

taskpolicy -a /Applications/Blender.app/Contents/MacOS/Blender --background --python shots/nh-blender/build_dungeon.py
Set NH_SAMPLES=8 for previews. Distances are metres. Camera faces -X, +Y.
Utility maps use opaque first hits. Decode world normals as normalize(2 * rgb - 1).
Linear camera distance is 17 + 17 * depth. Sample both maps as non-color data.
"""

import os
import random
import struct
import subprocess
import zlib
from collections import defaultdict
from contextlib import contextmanager
from math import atan2, cos, pi, radians, sin, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

OUT = Path(__file__).resolve().parent
rng = random.Random(731)
U, pick = rng.uniform, rng.choice
TAU = 2 * pi
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
mats = {}
batches = defaultdict(lambda: ([], [], []))
frame = Matrix.Identity(4)
section = "Shell"


def rgb(hexcode):
    def linear(v):
        return v / 12.92 if v < 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    return tuple(linear(int(hexcode[i : i + 2], 16) / 255) for i in (0, 2, 4))


def watercolor():
    tree = bpy.data.node_groups.new("Vesper | ink and wash", "ShaderNodeTree")
    for name in ("Pigment", "Glow"):
        tree.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketColor")
    tree.interface.new_socket(name="Surface", in_out="OUTPUT", socket_type="NodeSocketShader")
    new, link = tree.nodes.new, tree.links.new

    def feed(socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            link(value, socket)
        else:
            socket.default_value = value

    def math(op, a, b):
        node = new("ShaderNodeMath")
        node.operation = op
        feed(node.inputs[0], a)
        feed(node.inputs[1], b)
        return node.outputs[0]

    def vec(op, a, b=None):
        node = new("ShaderNodeVectorMath")
        node.operation = op
        feed(node.inputs[0], a)
        if b is not None:
            feed(node.inputs[3 if op == "SCALE" else 1], b)
        return node.outputs["Value" if op in ("DOT_PRODUCT", "DISTANCE") else "Vector"]

    def noise(coords, size, detail):
        node = new("ShaderNodeTexNoise")
        node.inputs["Scale"].default_value = size
        node.inputs["Detail"].default_value = detail
        node.inputs["Roughness"].default_value = 0.64
        link(coords, node.inputs["Vector"])
        return node.outputs["Fac"]

    def mix(op, t, a, b):
        node = new("ShaderNodeMixRGB")
        node.blend_type = op
        for i, value in enumerate((t, a, b)):
            feed(node.inputs[i], value)
        return node.outputs[0]

    ins = new("NodeGroupInput").outputs
    geo = new("ShaderNodeNewGeometry").outputs
    pos = geo["Position"]
    lambert = new("ShaderNodeBsdfDiffuse")
    lambert.inputs["Color"].default_value = (1, 1, 1, 1)
    light = new("ShaderNodeShaderToRGB")
    link(lambert.outputs[0], light.inputs[0])
    luma = new("ShaderNodeRGBToBW")
    link(light.outputs[0], luma.inputs[0])
    # A continuous field across adjacent blocks keeps the brush marks in world space.
    wash = noise(vec("MULTIPLY", pos, (0.77, 1.33, 2.5)), 2.4, 4)
    brush = noise(vec("MULTIPLY", pos, (0.46, 1.5, 2.8)), 11, 2)
    wash_offset = math("SUBTRACT", wash, 0.5)
    broken = math(
        "ADD",
        math("MULTIPLY", wash_offset, 0.11),
        math("MULTIPLY", math("SUBTRACT", brush, 0.5), 0.04),
    )
    value = math("ADD", luma.outputs[0], broken)
    ramp = new("ShaderNodeValToRGB")
    ramp.label = "Indigo shadow / umber / body / light"
    ramp.color_ramp.interpolation = "CONSTANT"
    stops = ramp.color_ramp.elements
    stops.remove(stops[1])
    for x, tint in [
        (0, (0.061, 0.078, 0.135)),
        (0.14, (0.24, 0.255, 0.34)),
        (0.38, (0.57, 0.565, 0.59)),
        (0.98, (1.08, 0.979, 0.86)),
    ]:
        stop = stops.new(x) if x else stops[0]
        stop.color = (*tint, 1)
    link(value, ramp.inputs[0])
    # Separate hue from intensity so no continuous specular response survives.
    tint = vec("SCALE", vec("NORMALIZE", light.outputs[0]), 1.73)
    tone = mix("MULTIPLY", 0.63, ramp.outputs[0], tint)
    paint = vec("MULTIPLY", ins["Pigment"], tone)
    # Keep the neutral wash at unit gain as pigment contrast changes.
    paint = vec("SCALE", paint, math("ADD", 1.0, math("MULTIPLY", wash_offset, 0.44)))
    paint = vec("ADD", paint, (0.0011, 0.00125, 0.0025))
    facing = math("ABSOLUTE", vec("DOT_PRODUCT", geo["Normal"], geo["Incoming"]), 0)
    rim = math("MULTIPLY", math("LESS_THAN", facing, 0.21), math("GREATER_THAN", value, 0.58))
    paint = mix("ADD", rim, paint, vec("SCALE", tint, 0.082))

    # Cross the nib strokes in the deepest band only. The screen-space pitch
    # keeps marks legible even on the receding sides of small props.
    uv = new("ShaderNodeTexCoord").outputs["Window"]
    hatch = None
    for slope, size in ((0.73, 92), (-0.49, 111)):
        wave = new("ShaderNodeTexWave")
        wave.inputs["Scale"].default_value = size
        phase = vec("DOT_PRODUCT", uv, (1, slope, 0))
        feed(wave.inputs["Vector"], math("ADD", phase, math("MULTIPLY", brush, 0.0016)))
        mark = math("GREATER_THAN", wave.outputs["Fac"], 0.85)
        hatch = mark if hatch is None else math("MAXIMUM", hatch, mark)
    shade = math("MULTIPLY", math("LESS_THAN", value, 0.14), hatch)
    paint = mix("MULTIPLY", math("MULTIPLY", shade, 0.38), paint, (0.55, 0.51, 0.62, 1))
    out = new("ShaderNodeEmission")
    link(vec("ADD", paint, ins["Glow"]), out.inputs[0])
    link(out.outputs[0], new("NodeGroupOutput").inputs[0])
    return tree


def palette():
    group = watercolor()
    pigments = {
        "sand": "b49a7d",
        "clay": "987d6b",
        "honey": "c6a782",
        "trim": "e0c7a0",
        "grout": "8e7669",
        "sand_joint": "634937",
        "ochre": "b39477",
        "paver": "bb9f81",
        "slate": "465762",
        "slate2": "3c4d5a",
        "blue": "546670",
        "edge": "819095",
        "deep": "37384a",
        "basalt": "191b2a",
        "rock": "303042",
        "mortar": "374652",
        "lime": "b8bfa8",
        "ivory": "ead9b6",
        "wax": "ffebc7",
        "black": "141120",
        "wood": "553437",
        "nut": "794737",
        "oak": "965f3c",
        "lightwood": "b88a57",
        "velvet": "801f36",
        "wine": "48162d",
        "red": "983340",
        "paper": "e1c18e",
        "book": "294354",
        "jade": "30534a",
        "moss": "487346",
        "leaf": "789450",
        "fir": "214836",
        "shadow": "112930",
        "fern": "35694c",
        "bread": "c38b4c",
        "leather": "653939",
        "iron": "393744",
        "gold": "d9ad62",
        "brass": "b4874c",
        "bronze": "875638",
        "silver": "bccad1",
        "patina": "42716c",
        "ember": "ea602d",
        "fire": "ffae4b",
        "hot": "ffe8ac",
        "star": "ffca72",
        "water": "368f86",
        "glint": "e8f3ce",
        "spray": "82b9aa",
        "foam": "cde4cf",
        "brew": "b5d488",
        "spore": "d5e697",
        "cap": "92b8a0",
        "pane": "aedcc1",
        "sky": "efffc4",
        "amethyst": "704455",
        "ruby": "893b40",
        "cordial": "c14959",
        "tonic": "55b6bc",
        "marine": "3d6869",
        "mint": "687347",
        "amber": "ae6738",
        "glass": "5e9690",
        "elixir": "a5cd95",
        "cliff": "090d18",
        "wisp": "e1ffc2",
        "silhouette": "060910",
        "sunleaf": "b3c85e",
    }
    glow = {
        "ember": 0.94,
        "fire": 1.15,
        "hot": 1.85,
        "star": 1.14,
        "brew": 0.54,
        "wisp": 0.79,
        "spore": 1.32,
        "pane": 1.05,
        "sky": 1.6,
        "elixir": 0.62,
        "foam": 0.34,
        "spray": 0.52,
        "water": 0.253,
        "glint": 0.75,
        "cap": 0.682,
        "cordial": 0.64,
        "tonic": 0.62,
    }
    for name, base in pigments.items():
        mat = mats[name] = bpy.data.materials.new(name)
        nt = mat.node_tree
        nt.nodes.clear()
        shader = nt.nodes.new("ShaderNodeGroup")
        shader.node_tree = group
        shader.name = "Wash"
        color = rgb(base)
        shader.inputs["Pigment"].default_value = (*color, 1)
        shader.inputs["Glow"].default_value = (*(v * glow.get(name, 0) for v in color), 1)
        output = nt.nodes.new("ShaderNodeOutputMaterial")
        output.location.x = 360
        surface = shader.outputs[0]
        if name in ("water", "spray", "glass", "ember", "wisp"):
            blend = nt.nodes.new("ShaderNodeMixShader")
            blend.inputs[0].default_value = {
                "wisp": 0.46,
                "water": 0.81,
                "spray": 0.75,
                "glass": 0.54,
                "ember": 0.84,
            }[name]
            nt.links.new(nt.nodes.new("ShaderNodeBsdfTransparent").outputs[0], blend.inputs[1])
            nt.links.new(surface, blend.inputs[2])
            surface = blend.outputs[0]
        nt.links.new(surface, output.inputs["Surface"])


@contextmanager
def at(x, y, z, angle=0, scale=1, tilt=0, roll=0):
    global frame
    prev = frame
    frame = (
        frame
        @ Matrix.Translation((x, y, z))
        @ Matrix.Rotation(angle, 4, "Z")
        @ Matrix.Rotation(tilt, 4, "X")
        @ Matrix.Rotation(roll, 4, "Y")
        @ Matrix.Scale(scale, 4)
    )
    try:
        yield
    finally:
        frame = prev


MAIN_INK = {"Architecture", "HeroProps", "Foliage"}
FINE_INK = {"gold", "brass", "bronze", "wax", "iron", "paper", "patina", "red", "ivory", "lime", "silver"}
NO_INK = {"water", "spray", "foam", "spore", "hot", "star", "brew", "elixir", "wisp", "glint"}


def mesh(mat, verts, faces, bevel=0, smooth=False, group=None):
    if group is None:
        group = section
        if mat in NO_INK:
            group = "Luminaries"
        elif section in MAIN_INK and (mat in FINE_INK or 0 < bevel <= 0.013):
            group = "Interior"
    v, f, m = batches[group, round(bevel * frame.to_scale().x, 4), smooth]
    start = len(v)
    v.extend(tuple(frame @ Vector(pt)) for pt in verts)
    for face in faces:
        f.append(tuple(start + i for i in face))
        m.append(mat)


def flush():
    contours = bpy.data.collections.new("Contours")
    scene.collection.children.link(contours)
    groups = {}
    for key, _, _ in batches:
        if key not in groups:
            groups[key] = bpy.data.collections.new(key)
            scene.collection.children.link(groups[key])
    for (group, b, smooth), (vs, fs, ms) in batches.items():
        data = bpy.data.meshes.new(group)
        data.from_pydata(vs, [], fs)
        ids = {key: i for i, key in enumerate(dict.fromkeys(ms))}
        for key in ids:
            data.materials.append(mats[key])
        data.polygons.foreach_set("material_index", np.array([ids[k] for k in ms], dtype=np.int32))
        if smooth:
            data.polygons.foreach_set("use_smooth", np.ones(len(fs), dtype=bool))
        data.update()
        obj = bpy.data.objects.new(group, data)
        groups[group].objects.link(obj)
        if group in MAIN_INK:
            contours.objects.link(obj)
        if b:
            mod = obj.modifiers.new("Chisel", "BEVEL")
            mod.width = b * (0.21 if group == "FloorSlabs" else 0.66)
            mod.segments = 1
            mod.harden_normals = True
            mod.use_clamp_overlap = False
            mod.angle_limit = 0.48
            mod = obj.modifiers.new("Plane normals", "WEIGHTED_NORMAL")
            mod.keep_sharp = True
    print("Geometry", sum(len(f) for v, f, m in batches.values()), "faces", flush=True)
    batches.clear()


def prism(mat, xy, lo, hi, b=0.01):
    n = len(xy)
    mesh(
        mat,
        [(x, y, z) for z in (lo, hi) for x, y in xy],
        [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
        + [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)],
        b,
    )


def box(m, x, y, z, w, d, h, b=0.014):
    a, c = w / 2, d / 2
    prism(
        m,
        [(x - a, y - c), (x + a, y - c), (x + a, y + c), (x - a, y + c)],
        z - h / 2,
        z + h / 2,
        min(b, 0.38 * min(w, d, h)),
    )


def panel(m, xz, y, d, b=0.01):
    with at(0, y, 0, tilt=pi / 2):
        prism(m, xz, -d / 2, d / 2, b)


def ring_faces(n, k, close=False):
    return [
        (a * n + j, a * n + (j + 1) % n, ((a + 1) % k) * n + (j + 1) % n, ((a + 1) % k) * n + j)
        for a in range(k - 1 + int(close))
        for j in range(n)
    ]


def lathe(m, x, y, z, profile, n=28, flute=0):
    pts = []
    for r, h in profile:
        for j in range(n):
            a = j * TAU / n
            rr = r * (1 + flute * cos(a * 12))
            pts.append((x + rr * cos(a), y + rr * sin(a), z + h))
    k = len(profile)
    mesh(
        m,
        pts,
        ring_faces(n, k) + [tuple(reversed(range(n))), tuple(range((k - 1) * n, k * n))],
        smooth=True,
    )


def cyl(m, x, y, z, r, h, n=20):
    t = min(r * 0.09, h * 0.17)
    lathe(m, x, y, z, [(r - t, -h / 2), (r, -h / 2 + t), (r, h / 2 - t), (r - t, h / 2)], n)


def pipe(m, ps, r, closed=False, n=7, group=None):
    path = list(map(Vector, ps))
    verts = []
    guide = Vector((0, 0, 1))
    for i, p in enumerate(path):
        tangent = (
            (path[(i + 1) % len(path)] if closed or i + 1 < len(path) else p)
            - (path[i - 1] if i or closed else p)
        ).normalized()
        if abs(tangent.dot(guide)) > 0.98:
            guide = Vector((1, 0, 0)) if abs(tangent.x) < 0.8 else Vector((0, 1, 0))
        u = tangent.cross(guide).normalized()
        guide = u.cross(tangent)
        radius = r[i] if isinstance(r, list) else r
        verts.extend(
            p + radius * (u * cos(j * TAU / n) + tangent.cross(u) * sin(j * TAU / n)) for j in range(n)
        )
    mesh(m, verts, ring_faces(n, len(ps), closed), smooth=True, group=group)


def hoop(m, x, y, z, r, t, vertical=False, ratio=1, n=28):
    pts = []
    for j in range(n):
        a = TAU * j / n
        s = r * ratio * sin(a)
        pts.append((x + r * cos(a), y + (0 if vertical else s), z + (s if vertical else 0)))
    pipe(m, pts, t, True)


icos = {}


def blob(m, x, y, z, a, b=None, c=None, rough=0, level=1):
    if level not in icos:
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=level, radius=1)
        bm.verts.index_update()
        icos[level] = ([tuple(v.co) for v in bm.verts], [tuple(v.index for v in f.verts) for f in bm.faces])
        bm.free()
    vs, fs = icos[level]
    pts = []
    for i, j, k in vs:
        h = 1 + U(-rough, rough) if rough else 1
        pts.append((x + i * a * h, y + j * (b or a) * h, z + k * (c or a) * h))
    mesh(m, pts, fs, smooth=rough < 0.18)


def light(x, y, z, power, col, size=0.24, target=None, spot=0):
    data = bpy.data.lights.new(section, "SPOT" if spot else "AREA" if target else "POINT")
    scale = frame.to_scale().x
    data.energy = power * scale**2
    size *= scale
    data.color = rgb(col)
    ob = bpy.data.objects.new(section, data)
    scene.collection.objects.link(ob)
    ob.location = frame @ Vector((x, y, z))
    if target:
        ob.rotation_euler = (frame @ Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()
    if spot:
        data.spot_size = spot
        data.spot_blend = 0.58
    if not target or spot:
        data.shadow_soft_size = size
    else:
        data.shape = "DISK"
        data.size = size


# All wall modules face local -Y. Openings are built around the arch intrados.
WARM = ("sand", "clay", "sand", "honey")
COLD = ("slate", "slate2", "blue", "slate")


def grid(x, y, z=0, angle=0, scale=1, **kwargs):
    """Map the prototype's south-positive rows to Blender's negative Y."""
    return at(x, -y, z, angle, scale, **kwargs)


def pieces(a, b, c, d, opening):
    """Split a tile or foundation course around a rectangular shaft."""
    if opening:
        left, right, back, front = opening
        if b > left and a < right and d > back and c < front:
            yield a, b, c, min(back, d)
            yield a, b, max(front, c), d
            yield a, left, max(c, back), min(d, front)
            yield right, b, max(c, back), min(d, front)
            return
    yield a, b, c, d


def paving(x0, x1, y0, y1, tone, opening=None):
    colors = {
        "warm": ["ochre", "paver", "paver", "honey"],
        "cool": ["slate", "slate2", "blue", "slate"],
        "path": ["slate2", "slate", "slate2", "mortar"],
    }[tone]
    grout = "sand_joint" if tone == "warm" else "deep"

    for a, b, c, d in pieces(x0, x1, y0, y1, opening):
        if a < b and c < d:
            box(grout, (a + b) / 2, -(c + d) / 2, -0.061, b - a - 0.001, d - c - 0.001, 0.082, 0)
    for x in np.arange(x0, x1, 1):
        for y in np.arange(y0, y1, 1):
            m = pick(colors)
            for a, b, c, d in pieces(x, min(x + 1, x1), y, min(y + 1, y1), opening):
                if b - a < 0.03 or d - c < 0.03:
                    continue
                a, b, c, d = a + 0.014, b - 0.014, -d + 0.014, -c - 0.014
                t = [min(U(0.02, 0.069), (b - a) * 0.24, (d - c) * 0.24) for _ in range(4)]
                prism(
                    m,
                    [
                        (a + t[0], c),
                        (b - t[1], c),
                        (b, c + t[1]),
                        (b, d - t[2]),
                        (b - t[2], d),
                        (a + t[3], d),
                        (a, d - t[3]),
                        (a, c + t[0]),
                    ],
                    -0.084,
                    0,
                    0.036,
                )


def wall(a, b, z, h, cold=False, cut=False):
    global section
    previous = section
    section = "Masonry"
    colors = COLD if cold else WARM
    trim = "edge" if cold else "honey"
    x = (a + b) / 2
    box("mortar" if cold else "grout", x, 0.3, z + h / 2, b - a, 0.5, h)
    rows = max(1, round(h / 0.39))
    dy = h / rows
    for i in range(rows):
        l = a
        while l < b - 0.01:
            w = min(U(0.61, 1.15), b - l)
            if b - l - w < 0.38:
                w = b - l
            box(
                pick(colors),
                l + w / 2,
                0.258 + U(-0.017, 0.017),
                z + (i + 0.5) * dy,
                w - 0.014,
                0.58,
                dy - 0.012,
                0.034,
            )
            l += w
    section = previous
    moldings = (
        [(h + 0.03, 0.71, 0.145)]
        if cut
        else [(0.1, 0.74, 0.2), (h - 0.1, 0.68, 0.09), (h + 0.03, 0.79, 0.145)]
    )
    for dz, d, height in moldings:
        box(trim if not cut else "slate2" if cold else "clay", x, 0.25, z + dz, b - a, d, height, 0.025)
    count = max(1, round((b - a) / 0.86))
    for i in range(count):
        box(
            pick(colors) if cut else trim,
            a + (i + 0.5) * (b - a) / count,
            0.25,
            z + h + 0.16,
            (b - a) / count - 0.014,
            0.83,
            0.145,
            0.026,
        )


def pillar(x, z, h, cold=False):
    m, trim = ("slate", "edge") if cold else ("sand", "trim")
    with at(x, -0.12, z):
        for dz, w, t in [
            (0.14, 0.65, 0.28),
            (0.34, 0.54, 0.13),
            (h - 0.42, 0.54, 0.11),
            (h - 0.27, 0.65, 0.22),
            (h - 0.1, 0.72, 0.1),
            (h + 0.06, 0.52, 0.22),
        ]:
            box(trim, 0, 0, dz, w, w, t, 0.036)
        box(m, 0, 0, h / 2, 0.435, 0.46, h - 0.6, 0.035)
        for xx in (-0.16, 0.16):
            cyl(trim, xx, -0.23, h / 2, 0.063, h - 0.74, 10)
        panel(
            "brass" if not cold else "blue",
            [(-0.084, h - 0.78), (0, h - 1.03), (0.084, h - 0.78), (0, h - 0.57)],
            -0.251,
            0.034,
        )
        lathe(trim, 0, 0, h + 0.17, [(0.29, 0), (0.28, 0.08), (0.22, 0.13), (0.13, 0.35), (0.025, 0.62)], 8)
        blob("gold" if not cold else "edge", 0, 0, h + 0.8, 0.059)


def curve(r, s, h, t):
    # Two circular arcs with offset centres meet in a cusp.
    if t > 1:
        x, y = curve(r, s, h, 2 - t)
        return -x, y
    offset = (h * h - r * r) / (2 * r)
    a = atan2(h, offset) * abs(t)
    return ((r + offset) * cos(a) - offset, s + (r + offset) * sin(a))


def arch(z, r, s, h, cold=False, fill=None, depth=0.46, band=0.23):
    m, trim = ("blue", "edge") if cold else ("honey", "trim")
    with at(0, 0, z):
        for side in (-1, 1):
            x = side * (r + band * 0.5)
            for j in range(5):
                box(m, x, 0.03, (j + 0.5) * s / 5, band, depth, s / 5 - 0.009, 0.021)
            for dz, th in ((0.095, 0.19), (s - 0.045, 0.138)):
                box(trim, x, 0.03, dz, band + 0.15, depth + 0.14, th, 0.023)
            cyl(trim, side * (r + 0.026), -0.5 * depth, 0.5 * s, 0.048, s - 0.12, 12)
            for j in range(8):
                t = (j + 0.016) / 8
                u = (j + 0.984) / 8
                poly = [
                    curve(r, s, h, t),
                    curve(r + band, s, h + band * 1.23, t),
                    curve(r + band, s, h + band * 1.23, u),
                    curve(r, s, h, u),
                ]
                if side < 0:
                    poly = [(-a, b) for a, b in reversed(poly)]
                panel(trim if j % 3 else m, poly, 0.03, depth, 0.013)
        for dr, width in ((0, 0.042), (band, 0.034)):
            pipe(
                trim,
                [
                    (
                        curve(r + dr, s, h + dr * 1.23, j / 24)[0],
                        0.02 - depth / 2,
                        curve(r + dr, s, h + dr * 1.23, j / 24)[1],
                    )
                    for j in range(49)
                ],
                width,
            )
        panel(
            trim,
            [(-0.12, s + h + 0.29), (0, s + h - 0.105), (0.12, s + h + 0.29), (0, s + h + 0.41)],
            -0.5 * depth,
            0.17,
            0.018,
        )
        if fill:
            panel(fill, [(-r, 0), (r, 0)] + [curve(r, s, h, i / 20) for i in range(41)], 0.22, 0.07, 0.004)


def door(r, s, h):
    for j in range(9):
        l = -r + j * 2 * r / 9
        a, b = l + 0.006, l + 2 * r / 9 - 0.006

        def top(u):
            k = (h * h - r * r) / (2 * r)
            return s + sqrt(max(0, (r + k) ** 2 - (abs(u) + k) ** 2))

        panel(pick(["nut", "oak", "nut"]), [(a, 0), (b, 0), (b, top(b)), (a, top(a))], 0, 0.135, 0.009)
    for dz in (0.18, s * 0.72, s + 0.045):
        box("iron", 0, -0.084, dz, r * 1.9, 0.068, 0.114)
        for j in range(-3, 4):
            blob("brass", r * j * 0.269, -0.128, dz, 0.028, level=2)
        for side in (-1, 1):
            with at(side * r * 0.84, -0.115, dz):
                panel("iron", [(-0.09, 0), (0, -0.14), (0.09, 0), (0, 0.14)], 0, 0.04)
    for side in (-1, 1):
        box("iron", side * r * 0.9, -0.083, s * 0.53, 0.072, 0.048, s)
    for side in (-1, 1):
        pipe(
            "iron",
            [(side * x, -0.085, z) for x, z in (curve(r - 0.062, s, h - 0.092, i / 18) for i in range(19))],
            0.038,
        )
        with at(0, -0.102, s + 0.049):
            vine = []
            for j in range(28):
                a = 4.73 + j * 0.221
                length = 0.214 - 0.0061 * j
                vine.append((side * (0.244 + length * cos(a)), -0.009, 0.215 + length * sin(a)))
            pipe("iron", vine, 0.024)
            blob("brass", side * 0.244, -0.04, 0.215, 0.039, level=2)
    panel(
        "brass",
        [(-0.056, s + 0.327), (0, s + 0.182), (0.056, s + 0.327), (0, s + 0.543)],
        -0.115,
        0.026,
        0.007,
    )
    x = r * 0.53
    box("iron", x, -0.099, 0.79, 0.18, 0.064, 0.23)
    blob("gold", x, -0.162, 0.82, 0.052, level=2)
    hoop("brass", x, -0.173, 0.723, 0.102, 0.022, True)


STAIRS = (10.18, 3.17)
TRAP = (7, 3.3)


def aperture(x, y, w, d):
    return x - w / 2, x + w / 2, y - d / 2, y + d / 2


def stairs_up():
    for i in range(5):
        height = 0.135 * (i + 1)
        x = 0.99 - i * 0.22
        box("sand", x, -4.39, height / 2, 0.219, 1.04, height, 0.016)
        box("trim", x + 0.012, -4.39, height - 0.025, 0.245, 1.07, 0.055, 0.012)
        for side in (-1, 1):
            box("honey", x, -4.39 + side * 0.52, height, 0.21, 0.08, 0.105, 0.014)


def stairs_down():
    # The lowest tread stays above the underside of the slab.
    with grid(*STAIRS):
        for i in range(5):
            x = (i - 2) * 0.264
            z = -0.015 - i * 0.097
            box("blue" if i % 2 else "slate", x, 0, (z - 0.46) / 2, 0.263, 1.08, z + 0.46, 0.012)
            box("edge", x + 0.108, 0, z - 0.019, 0.051, 1.08, 0.043, 0.009)
            for y in (-0.55, 0.55):
                box("blue", x, y, 0.016, 0.26, 0.088, 0.082, 0.013)
        for y in (-0.554, 0.554):
            box("slate", 0, y, -0.224, 1.32, 0.056, 0.45)
            for x in (-0.61, 0.61):
                box("slate", x, y, 0.075, 0.14, 0.14, 0.154, 0.014)
                box("edge", x, y, 0.16, 0.17, 0.17, 0.044)
        box("slate", 0.66, 0, -0.223, 0.04, 1.08, 0.445)
        box("spray", 0.514, 0, -0.39, 0.246, 1.05, 0.015)
        light(0.411, 0, -0.148, 15, "62e3d2", 0.19)


def passage():
    with grid(5.12, 3, angle=pi / 2, scale=0.59):
        arch(0, 0.865, 1.55, 1.07, depth=0.57, band=0.282)
        box("trim", 0, 0, 0.009, 1.75, 0.57, 0.033)
    # Hinge on the back jamb. The clear path runs below the leaf in plan.
    with grid(5.29, 2.49, 0.014, angle=-0.065, scale=0.59):
        for z in (0.19, 1.13):
            cyl("brass", 0, 0, z, 0.058, 0.27)
        with at(0.841, 0, 0):
            door(0.84, 1.51, 1.04)
    with grid(7.18, 2.21, scale=0.602):
        arch(0, 0.815, 1.53, 0.98, True, "black", 0.55, 0.235)
        door(0.799, 1.517, 0.968)
    with grid(*TRAP, scale=0.656):
        box("black", 0, 0, -0.184, 1.16, 1.16, 0.156)
        for a in range(4):
            with at(0, 0, 0, a * pi / 2):
                box("iron", 0, -0.535, -0.019, 1.08, 0.09, 0.086)
                for j in (-1, 0, 1):
                    blob("brass", j * 0.39, -0.536, 0.025, 0.028)
        for i in range(-1, 2):
            box("iron", i * 0.313, 0, -0.072, 0.076, 0.98, 0.08)
            for j in range(-1, 2):
                lathe("silver", i * 0.313, j * 0.313, -0.055, [(0.089, 0), (0.072, 0.065), (0.002, 0.358)], 7)
    with grid(5.94, 3.56, 0.006, 0.17, 0.785):
        panel_blade = [(-0.25, -0.05), (0.16, -0.057), (0.38, 0), (0.16, 0.057), (-0.25, 0.05)]
        prism("silver", panel_blade, 0, 0.029, 0.006)
        pipe("iron", [(-0.24, 0, 0.037), (0.28, 0, 0.037)], 0.008)
        pipe("ivory", [(-0.217, -0.048, 0.031), (0.162, -0.05, 0.031), (0.377, 0, 0.03)], 0.007)
        box("gold", -0.245, 0, 0.028, 0.055, 0.29, 0.055)
        box("wood", -0.366, 0, 0.024, 0.21, 0.067, 0.065)
        blob("gold", -0.48, 0, 0.035, 0.05)


def layout():
    global section
    section = "FloorSlabs"
    # The three disjoint foundations meet along the corridor ends.
    trap = aperture(*TRAP, 0.76, 0.76)
    stairwell = aperture(*STAIRS, 1.32, 1.08)
    # A hairline joint keeps Freestyle from welding adjacent courses.
    for x0, x1, y0, y1, opening in [
        (-0.28, 5.28, -0.28, 5.28, None),
        (5.28, 7.72, 1.92, 4.48, trap),
        (7.72, 11.78, -0.28, 4.48, stairwell),
    ]:
        for m, top, bottom, setback in [
            ("deep", -0.09, -0.18, 0),
            ("basalt", -0.18, -0.226, 0.017),
            ("rock", -0.226, -0.405, 0),
            ("deep", -0.405, -0.447, 0.009),
            ("basalt", -0.447, -0.55, 0.03),
        ]:
            hole = opening if top > -0.447 else None
            for a, b, c, d in pieces(x0, x1, y0 + setback, y1 - setback, hole):
                box(
                    m,
                    (a + b) / 2,
                    -(c + d) / 2,
                    (top + bottom) / 2,
                    b - a - 0.001,
                    d - c - 0.001,
                    top - bottom - 0.0006,
                    0.012,
                )
    paving(0, 5, 0, 5, "warm")
    paving(5, 8, 2.2, 4.2, "path", trap)
    paving(8, 11.5, 0, 4.2, "cool", stairwell)

    section = "Architecture"
    # Local +Y points into the stone. Keep the cap outside the last walkable cell.
    with grid(0, 0, scale=0.51):
        wall(-0.55, 10.35, 0, 3.152)
        for x in (0.36, 2.29, 6.34, 9.62):
            pillar(x, 0, 3.152)
    with grid(0, 0, angle=pi / 2, scale=0.51):
        wall(-9.82, 0, 0, 3.152)
        for x in (-9.58, -4.54):
            pillar(x, 0, 3.152)
    # Corbelled end stones finish the two exposed wall returns.
    for x, y, cold in [(-0.138, 5.14, False), (11.64, -0.138, True)]:
        with grid(x, y):
            top = 1.866 if cold else 1.607
            stone, trim = ("slate", "edge") if cold else ("sand", "honey")
            box(stone, 0, 0, top / 2, 0.278, 0.278, top, 0.019)
            for z, w, h in [
                (top - 0.17, 0.357, 0.09),
                (top - 0.063, 0.422, 0.12),
                (top + 0.052, 0.51, 0.103),
            ]:
                box(trim, 0, 0, z, w, w, h, 0.021)
    with grid(5.25, 0, angle=pi / 2, scale=0.51):
        # Cut the return below the sight line to the banner and sconce.
        wall(-4.59, 0, 0, 1.31)
    with grid(5.25, 2.2, scale=0.51):
        wall(0, 5.39, 0, 3.45, True)
    with grid(8, 0, angle=pi / 2, scale=0.51):
        wall(-4.31, 0, 0, 3.66, True)
    with grid(8, 0, scale=0.51):
        wall(-0.55, 6.89, 0, 3.66, True)
        for x in (0.39, 6.61):
            pillar(x, 0, 3.66, True)

    for x, y, length, angle, cold in [
        (5.28, 5, 5.56, pi, False),
        (5, 3.66, 1.34, -pi / 2, False),
        (11.78, 4.2, 6.50, pi, True),
        (11.5, 0, 4.2, -pi / 2, True),
    ]:
        with grid(x, y, angle=angle, scale=0.51):
            wall(0, length / 0.51, -0.202, 0.368, cold, True)
    stairs_up()
    stairs_down()
    passage()


def flame(x, y, z, h):
    # Orient the three tongues toward the orthographic camera in any local frame.
    right = frame.to_3x3().inverted() @ Vector((1, 1, 0))
    with at(x, y, z, atan2(right.y, right.x), h):
        sway = U(-0.23, 0.23)
        for j, (mat, height, width) in enumerate(
            (("ember", 1, 0.212), ("fire", 0.81, 0.154), ("hot", 0.58, 0.084))
        ):
            points = []
            for i in range(13):
                t = i / 12
                shift = sway * t + 0.121 * sin(7 * t - 1 + sway * 5) * t
                points.append((shift, -j * 0.043, height * t))
            widths = [width * (0.31 + sin(pi * (i / 12) ** 0.63)) * (1 - i / 12) ** 0.94 for i in range(13)]
            ribbon(mat, points, widths, (1, 0, 0), (0, -0.1, 0), "Luminaries")


def candles(x, y, z, count=4, scale=1):
    with at(x, y, z, scale=scale):
        for j in range(count):
            a = j * 2.4
            r = 0.127 * sqrt(j)
            x, y = r * cos(a), r * sin(a)
            h = U(0.21, 0.51) if j else 0.57
            cyl("wax", x, y, 0.016, 0.083, 0.032)
            lathe(
                "wax",
                x,
                y,
                0,
                [(0.061, 0.01), (0.037, 0.04), (0.032, h), (0.032, h + 0.006), (0.009, h - 0.016)],
                14,
            )
            for ai in (-1.65, -0.36, 1.23):
                dx, dy = x + 0.032 * cos(ai), y + 0.032 * sin(ai)
                pipe("wax", [(dx, dy, h), (dx, dy, h - U(0.039, 0.13))], [0.009, 0.005])
            flame(x, y, h, 0.127)
        light(0.062, -0.06, 0.59, 4.1 * count, "ffac49", 0.126)


def flask(x, y, z, color, size=1, style=0):
    with at(x, y, z, scale=size):
        body = [
            [(0.091, 0), (0.148, 0.045), (0.168, 0.158), (0.134, 0.237), (0.056, 0.278)],
            [(0.129, 0), (0.154, 0.024), (0.154, 0.21), (0.142, 0.248), (0.071, 0.27)],
            [(0.154, 0), (0.176, 0.044), (0.066, 0.283)],
        ][style % 3]
        lathe(
            color,
            0,
            0,
            0,
            body + [(0.061, 0.35), (0.08, 0.364), (0.077, 0.405), (0.051, 0.405), (0.047, 0.36)],
            20,
        )
        hoop("gold", 0, 0, 0.329, 0.064, 0.014)
        cyl("lightwood", 0, 0, 0.417, 0.047, 0.079)
        blob("ivory", 0.029, -0.146, 0.177, 0.018, 0.011, 0.042, level=2)
        if color in ("tonic", "cordial"):
            blob("glint", 0.062, -0.149 if style == 0 else -0.112, 0.18, 0.022, 0.016, 0.05, level=2)
            hoop("gold", 0, 0, 0.359, 0.08, 0.009)
        if style == 1:
            cyl("paper", 0, 0, 0.133, 0.156, 0.076)


def tome(x, y, z, color, size=1, angle=0):
    with at(x, y, z, angle, size):
        box("paper", 0, 0, 0.068, 0.46, 0.325, 0.093)
        for dz in (0.014, 0.122):
            box(color, 0, 0, dz, 0.505, 0.374, 0.028, 0.009)
        box(color, 0, -0.172, 0.07, 0.5, 0.055, 0.121)
        for u in (-0.193, -0.149, 0.149, 0.193):
            box("gold", u, -0.202, 0.072, 0.019, 0.019, 0.108)
        for u in (-0.213, 0.213):
            box("gold", u, 0, 0.14, 0.012, 0.317, 0.009)
        with at(0, 0, 0.142, pi / 4):
            box("gold", 0, 0, 0, 0.147, 0.147, 0.014)
            box("jade", 0, 0, 0.011, 0.104, 0.104, 0.013)


def cloth(x, y, z, w, d):
    # A folded free edge with piping following the same displaced surface.
    def pt(f, t, off):
        return (
            (f - 0.5) * w + x,
            y
            + 0.34
            - min(t, 0.68)
            - max(0, t - 0.68) * 0.09
            + max(t - 0.64, 0) * 0.08 * cos(f * 8 * pi)
            - off,
            z
            + 0.011 * sin(f * 8 * pi)
            - max(0, t - 0.68) * (1 + 0.048 * cos(f * 6 * pi))
            + 0.01 * sin(t * 5)
            + off,
        )

    for mat, l, r, a, b, off in [
        ("velvet", 0, 1, 0, d, 0),
        ("gold", 0.035, 0.071, 0, d, 0.007),
        ("gold", 0.929, 0.965, 0, d, 0.007),
        ("gold", 0, 1, d - 0.082, d - 0.05, 0.009),
        ("brass", 0, 1, d - 0.129, d - 0.114, 0.009),
    ]:
        ts = [a] + [t for t in (0.62, 0.66, 0.68, 0.71, 0.78, 1, 1.24) if a < t < b] + [b]
        v = [pt(l + (r - l) * j / 32, t, off) for t in ts for j in range(33)]
        mesh(mat, v, [(i, i + 33, i + 34, i + 1) for i in range(len(v) - 33) if i % 33 != 32], smooth=True)


def runner():
    global section
    section = "HeroProps"
    with grid(2.75, 2.8, scale=0.72):
        box("wine", 0, 0, 0.016, 3.75, 3.89, 0.032)
        box("velvet", 0, 0, 0.033, 3.64, 3.76, 0.018)
        for side in (-1, 1):
            for t in (1.697, 1.782):
                box("gold", 0, t * side, 0.045, 3.51, 0.024, 0.009)
            for i in range(-9, 10):
                with at(i * 0.18, side * 1.566, 0.045, pi / 4):
                    box("brass", 0, 0, 0, 0.061, 0.061, 0.011)
            for i in range(-24, 25):
                box("paper", side * 1.93, i * 0.071, 0.021, 0.14, 0.024, 0.022)
            box("gold", 1.74 * side, 0, 0.045, 0.032, 3.56, 0.011)
        for i in range(4):
            with at(0, 0, 0.049, i * pi / 2):
                pipe("brass", [(0, 0.88, 0), (-0.88, 0, 0)], 0.014)
                pipe("gold", [(-0.16, 0.53, 0), (0, 0.72, 0), (0.16, 0.53, 0)], 0.011)


def workbench():
    with grid(2.1, 1.8, 0.034, 0.14, 0.445):
        for x in (-1.18, 1.18):
            for y in (-0.426, 0.426):
                box("wood", x, y, 0.587, 0.207, 0.21, 1.16, 0.034)
                for h, w, d, m in [
                    (0.087, 0.271, 0.174, "iron"),
                    (0.18, 0.267, 0.045, "brass"),
                    (0.379, 0.231, 0.055, "bronze"),
                    (0.94, 0.257, 0.083, "iron"),
                    (1.058, 0.298, 0.133, "nut"),
                ]:
                    box(m, x, y, h, w, w, d, 0.019)
                blob("gold", x, y - 0.14, 0.09, 0.033, level=2)
        light(0.1, -1.05, 0.75, 15, "ffcb85", 0.39, (0, -0.12, 0.53))
        box("wood", 0, 0.026, 0.308, 2.46, 0.852, 0.128, 0.025)
        box("brass", 0, -0.403, 0.324, 2.26, 0.013, 0.027)
        for j, color in enumerate(("wine", "jade", "nut")):
            tome(-0.655, -0.108, 0.373 + j * 0.162, color, 1.19, U(-0.19, 0.19))
        for j, color in enumerate(("amber", "jade", "marine")):
            flask(-0.052 + j * 0.385, -0.084, 0.373, color, 1.09, 1)
        box("wood", 0, 0, 1.068, 2.59, 1.03, 0.222, 0.03)
        box("brass", 0, -0.525, 1.007, 2.42, 0.031, 0.028)
        for j in range(-5, 6):
            with at(j * 0.201, -0.528, 1.109, pi / 4, tilt=pi / 2):
                box("bronze", 0, 0, 0, 0.102, 0.102, 0.028)
        box("iron", 0, 0, 1.203, 2.785, 1.582, 0.108, 0.022)
        for j in range(4):
            plank = (j - 1.5) * 0.405
            box("nut" if j % 2 else "wood", 0, plank, 1.307, 2.81, 0.403, 0.149, 0.025)
            for i in range(5):
                x0 = -1.24 + 0.31 * ((i + 3 * j) % 6)
                length = 0.28 + 0.38 * cos(2 * i + j) ** 2
                pipe(
                    "oak" if i % 2 else "wood",
                    [
                        (x0 + length * t, plank + 0.053 * (i - 2) + 0.011 * sin(8 * t + j + i), 1.382)
                        for t in np.linspace(0, 1, 9)
                    ],
                    [0.001 + 0.006 * sin(pi * k / 8) for k in range(9)],
                    n=4,
                    group="Inlay",
                )
        for side in (-1, 1):
            box("brass", side * 1.327, 0, 1.385, 0.076, 1.615, 0.018)
            for j in range(5):
                blob("gold", side * 1.327, -0.682 + j * 0.341, 1.397, 0.022)
        with at(-0.304, 0.038, 1.383):
            for a in range(3):
                with at(0, 0, 0, TAU * a / 3):
                    cyl("iron", 0, -0.285, 0.069, 0.069, 0.138)
            lathe(
                "bronze",
                0,
                0,
                0,
                [
                    (0.205, 0.074),
                    (0.352, 0.1),
                    (0.437, 0.218),
                    (0.436, 0.368),
                    (0.364, 0.504),
                    (0.379, 0.564),
                    (0.433, 0.589),
                    (0.425, 0.64),
                    (0.356, 0.635),
                    (0.33, 0.524),
                ],
                48,
                0.02,
            )
            for h, r, m in [
                (0.151, 0.402, "brass"),
                (0.284, 0.439, "patina"),
                (0.436, 0.409, "gold"),
                (0.587, 0.425, "gold"),
            ]:
                hoop(m, 0, 0, h, r, 0.023)
            for j in range(16):
                with at(0, 0, 0, j * pi / 8):
                    hoop("brass", 0, -0.437, 0.295, 0.084, 0.012, True, 1.23, 12)
                    blob("gold", 0, -0.449, 0.293, 0.024)
            for x in (-0.46, 0.46):
                hoop("gold", x, 0, 0.425, 0.125, 0.031, True)
            cyl("brew", 0, 0, 0.59, 0.355, 0.04)
            for _ in range(26):
                a, r = U(0, TAU), U(0.03, 0.315)
                blob(
                    pick(["brew", "brew", "spore"]),
                    r * sin(a),
                    r * cos(a),
                    0.61 + pick([0, 0, 0, U(0.06, 0.42)]),
                    U(0.013, 0.054),
                    level=2,
                )
            for j in range(3):
                pipe(
                    "wisp",
                    [
                        (
                            0.114 * (j - 1) + 0.061 * sin(t * 0.41 + j),
                            0.062 * cos(t * 0.42 + j),
                            0.637 + t * 0.032,
                        )
                        for t in range(22)
                    ],
                    [0.011 * (1 - t / 23) for t in range(22)],
                )
            light(0, 0, 0.818, 12, "bfd587", 0.22)
        with at(0.703, 0.126, 1.39):
            lathe(
                "glass",
                0,
                0,
                0,
                [
                    (0.133, 0),
                    (0.229, 0.106),
                    (0.246, 0.259),
                    (0.147, 0.416),
                    (0.084, 0.497),
                    (0.069, 0.766),
                    (0.046, 0.779),
                ],
                28,
            )
            lathe("marine", 0, 0, 0.027, [(0.093, 0), (0.197, 0.089), (0.22, 0.23), (0.207, 0.286)], 24)
            for h, r in [(0.045, 0.169), (0.49, 0.092), (0.726, 0.081)]:
                hoop("gold", 0, 0, h, r, 0.019)
            pipe(
                "brass",
                [
                    (0, 0, 0.74),
                    (0.023, 0, 0.87),
                    (0.112, 0, 0.87),
                    (0.344, 0, 0.677),
                    (0.429, 0, 0.485),
                ],
                0.034,
            )
            flask(0.42, 0, 0, "amber", 0.91, 2)
        flask(0.586, -0.386, 1.39, "ruby", 1.14)
        candles(-1.057, 0.12, 1.39, 3, 0.83)
        tome(1.092, -0.37, 1.39, "jade", 0.81, -0.083)


def chest():
    with grid(3.55, 3.22, 0.034, 0.153, 0.584):
        box("wood", 0, 0, 0.309, 1.36, 0.811, 0.61, 0.044)
        for z in (0.084, 0.53):
            box("iron", 0, 0, z, 1.415, 0.856, 0.092)
        for x in (-0.527, 0.527):
            box("iron", x, 0, 0.311, 0.126, 0.87, 0.591)
            for z in (0.129, 0.299, 0.496):
                blob("gold", x, -0.452, z, 0.027)
        box("brass", 0, -0.454, 0.432, 0.215, 0.083, 0.215)
        box("black", 0, -0.499, 0.439, 0.043, 0.021, 0.086)
        box("black", 0, 0, 0.611, 1.24, 0.736, 0.041)
        with at(0, 0.396, 0.613, tilt=-1.91):
            for i in range(13):
                a = pi * (i + 0.5) / 13
                with at(0, -0.397 + 0.404 * cos(a), 0.387 * sin(a), tilt=a):
                    box("nut", 0, 0, 0, 1.395, 0.074, 0.104, 0.009)
                    for x in (-0.535, 0.535):
                        box("iron", x, 0, 0, 0.125, 0.114, 0.107, 0.009)
            for x in (-0.671, 0.671):
                with at(x, 0, 0, pi / 2):
                    panel(
                        "oak",
                        [(-0.4 + 0.407 * cos(pi * j / 16), 0.405 * sin(pi * j / 16)) for j in range(17)],
                        0,
                        0.071,
                    )
            box("brass", 0, -0.804, 0.005, 1.409, 0.067, 0.077)
        for j in range(93):
            x, y = U(-0.568, 0.568), U(-0.307, 0.307)
            for i in range(1 + int(4 * max(0, 1 - (x / 0.62) ** 2 - (y / 0.385) ** 2))):
                with at(x, y, 0.642 + 0.038 * i, U(0, TAU), tilt=U(-0.33, 0.33)):
                    cyl(pick(["gold", "gold", "brass"]), 0, 0, 0, 0.069, 0.038, 12)
        for _ in range(14):
            cyl("gold", U(-0.84, 0.89), U(-0.902, -0.462), 0.026, 0.065, 0.04, 12)
        light(0, -0.23, 0.99, 13, "ffbf42", 0.215)


def stores():
    for x, y, s in [(0.379, 3.35, 0.678), (0.927, 3.18, 0.603)]:
        with grid(x, y, scale=s):
            lathe("oak", 0, 0, 0, [(0.326, 0), (0.35, 0.06), (0.39, 0.45), (0.353, 0.84), (0.322, 0.91)], 18)
            for j in range(18):
                with at(0, 0, 0, j * TAU / 18):
                    pipe("nut", [(0, -0.34, 0.03), (0, -0.391, 0.45), (0, -0.343, 0.883)], 0.009)
            for z, r in [(0.074, 0.352), (0.313, 0.383), (0.659, 0.376), (0.852, 0.35)]:
                cyl("iron", 0, 0, z, r + 0.01, 0.069)
                for j in range(8):
                    blob("brass", (r + 0.018) * cos(j * pi / 4), (r + 0.018) * sin(j * pi / 4), z, 0.018)
            hoop("lightwood", 0, 0, 0.906, 0.326, 0.026)
    with grid(0.493, 2.637, 0, 0.07, 0.658):
        box("nut", 0, 0, 0.432, 0.875, 0.87, 0.86)
        for i in range(4):
            with at(0, 0, 0.44, i * pi / 2):
                for sign in (-1, 1):
                    box("oak", 0.381 * sign, -0.432, 0, 0.098, 0.118, 0.853)
                    box("lightwood", 0, -0.441, 0.382 * sign, 0.87, 0.084, 0.092)
                with at(0, -0.455, 0, roll=pi / 4):
                    box("oak", 0, 0, 0, 0.962, 0.079, 0.105)
        for i in range(5):
            box("oak", 0, (i - 2) * 0.166, 0.875, 0.86, 0.159, 0.05)
        candles(0, 0, 0.903, 4, 0.77)
    chest()
    light(1.917, -3.165, 0.343, 2.1, "f16868", 0.14)
    light(2.552, -3.64, 0.289, 2.3, "6bcfd0", 0.154)
    flask(1.912, -3.165, 0.034, "cordial", 0.719)
    flask(2.56, -3.64, 0.034, "tonic", 0.706, 2)
    tome(1.693, -4.381, 0.008, "book", 0.966, 0.294)
    with grid(1.21, 2.479, 0.091, 0.44, 0.817, roll=pi / 2):
        cyl("paper", 0, 0, 0, 0.1, 0.61)
        for z in (-0.27, 0, 0.27):
            cyl("red" if not z else "gold", 0, 0, z, 0.105, 0.061 if not z else 0.019)
        for dx in (-0.069, 0.069):
            hoop("red", -0.13, -0.035, dx, 0.056, 0.016, True, 1.25)
        for r in (0.059, 0.032):
            with at(0, 0, 0.308):
                hoop("nut", 0, 0, 0, r, 0.006)
    with grid(3.08, 4.467, 0.095, 0.33, 0.693):
        blob("bread", 0, 0, 0, 0.329, 0.166, 0.137, level=2)
        for i in (-1, 0, 1):
            pipe(
                "paper",
                [(0.14 * i - 0.04, -0.089, 0.086), (0.122 * i, 0, 0.135), (0.12 * i + 0.037, 0.073, 0.103)],
                0.016,
            )


def vault():
    global section
    section = "HeroProps"
    with grid(2.212, 0.161, scale=0.519):
        arch(0, 1.016, 1.79, 1.131, fill="wood", depth=0.59)
        for j, (h, k) in enumerate(((0.286, 6), (0.948, 7), (1.573, 6), (2.176, 4))):
            box("nut", 0, 0.026, h, 2.03 if j != 3 else 1.59, 0.527, 0.123)
            box("brass", 0, -0.235, h, 2.02 if j != 3 else 1.56, 0.031, 0.045)
            for i in range(k):
                x = (i - (k - 1) / 2) * 0.279
                if (j, i) in ((0, 3), (2, 1), (3, 2)):
                    for dx, height in [(-0.065, 0.32), (0.061, 0.387)]:
                        with at(x + dx, -0.061, h + 0.062, roll=dx * 0.75):
                            cyl("paper", 0, 0, height / 2, 0.06, height, 12)
                            cyl("wine", 0, 0, height / 2, 0.064, 0.038, 12)
                            cyl("nut", 0, 0, height, 0.027, 0.004, 12)
                    continue
                flask(
                    x,
                    -0.031,
                    h + 0.062,
                    "elixir"
                    if (j, i) in ((1, 2), (2, 4))
                    else pick(["amber", "mint", "amber", "marine", "amethyst", "ruby"]),
                    U(0.65, 0.874),
                    rng.randrange(3),
                )
        light(0, -0.473, 1.42, 11, "ffb562")
    with grid(3.785, 0.128, 1.516, scale=0.611):
        for x in (-0.639, 0.639):
            pipe("brass", [(x, 0, 0), (x, 0.492, 0)], 0.032)
            blob("gold", x, 0, 0, 0.061, level=2)
        pipe("gold", [(-0.748, 0, 0), (0.748, 0, 0)], 0.041)
        for l, r, mat, d in [
            (-0.582, 0.582, "velvet", 0),
            (-0.54, -0.501, "gold", 0.016),
            (0.501, 0.54, "gold", 0.016),
        ]:
            points = []
            for i in range(36):
                a = l + i * (r - l) / 35
                y = -0.054 * sin(18 * a) - d
                hem = 2.33 - 0.72 * abs(a) - (0.123 if i % 8 == 3 else 0)
                points.extend([(a, y, -hem), (a, y, 0)])
            mesh(mat, points, [(j, j + 2, j + 3, j + 1) for j in range(0, 70, 2)])
        for r in (0.251, 0.193):
            hoop("gold", 0, -0.092, -0.603, r, 0.021, True)
        for j in range(8):
            with at(0, -0.09, -0.603, roll=j * pi / 4):
                panel(
                    "gold",
                    [(-0.052, 0.28), (0, 0.246), (0.052, 0.28), (0, 0.54 if j % 2 == 0 else 0.391)],
                    0,
                    0.02,
                    0.003,
                )
    with grid(0.168, 1.393, angle=pi / 2, scale=0.512):
        arch(0, 1.011, 1.728, 1.16, fill="basalt", depth=0.88, band=0.31)
        box("sand", 0, -0.19, 0.134, 2.29, 1.24, 0.268, 0.04)
        with at(0, -0.412, 0.271):
            for j in range(3):
                with at(0, 0, 0, j * TAU / 3):
                    pipe("iron", [(0, -0.57, 0), (0, -0.398, 0.45), (0, -0.499, 0.819)], 0.051)
                    blob("brass", 0, -0.561, 0.058, 0.082)
            lathe(
                "iron",
                0,
                0,
                0,
                [
                    (0.127, 0.356),
                    (0.421, 0.51),
                    (0.546, 0.732),
                    (0.565, 0.82),
                    (0.485, 0.826),
                    (0.426, 0.72),
                ],
            )
            for h, r in ((0.49, 0.402), (0.72, 0.54), (0.82, 0.559)):
                hoop("brass", 0, 0, h, r, 0.032)
            for j in range(11):
                a = j * TAU / 11
                flame(0.324 * cos(a), 0.313 * sin(a), 0.771, U(0.33, 0.86))
            flame(0, 0, 0.788, 1.39)
            light(0, -0.27, 1.351, 138, "ff993d", 0.42)
    for x, y, a in [(4.498, 0.087, 0), (0.087, 3.48, pi / 2)]:
        with grid(x, y, 1.163, a, 0.634):
            box("iron", 0, 0, 0, 0.16, 0.133, 0.463)
            pipe("iron", [(0, 0, -0.135), (0, -0.247, -0.067), (0, -0.349, 0.15)], 0.04)
            lathe("brass", 0, -0.349, 0.056, [(0.042, 0), (0.154, 0.19), (0.175, 0.239), (0.131, 0.248)])
            flame(0, -0.35, 0.292, 0.47)
            light(0, -0.378, 0.573, 36, "ff932d", 0.173)
    runner()
    workbench()
    stores()
    candles(3.087, -0.604, 0.006, 5, 0.69)


def seal(x, y, z, r):
    for k, t in ((1, 0.016), (0.83, 0.012), (0.345, 0.021)):
        hoop("star", x, y, z, r * k, t, n=48)
    for j in range(8):
        with at(x, y, z, j * pi / 4):
            pipe("star", [(-r * 0.21, r * 0.29, 0), (0, r * 0.766, 0), (r * 0.21, r * 0.29, 0)], 0.012)
            blob("hot", 0, r * 0.918, 0, 0.019)


def altar():
    global section
    section = "HeroProps"
    with grid(10.737, 0.897, scale=0.48):
        for z, w, d, h, m in [
            (0.107, 2.68, 1.71, 0.214, "blue"),
            (0.254, 2.446, 1.54, 0.154, "edge"),
            (0.412, 2.085, 1.147, 0.163, "lime"),
            (0.731, 1.85, 0.889, 0.557, "lime"),
            (1.017, 2.13, 1.06, 0.119, "brass"),
            (1.152, 2.358, 1.231, 0.223, "ivory"),
        ]:
            box(m, 0, 0, z, w, d, h, 0.043)
        for x in (-0.841, 0.841):
            lathe(
                "ivory",
                x,
                -0.449,
                0.477,
                [(0.144, 0), (0.147, 0.082), (0.099, 0.123), (0.098, 0.388), (0.146, 0.421), (0.147, 0.49)],
                24,
                0.094,
            )
        cloth(0, -0.294, 1.284, 0.985, 1.412)
        seal(0, -0.107, 1.33, 0.389)
        with at(0, -0.708, 0.904, tilt=pi / 2):
            seal(0, 0, 0, 0.207)
        for side in (-1, 1):
            candles(side * 0.847, 0.05, 1.264, 5, 0.93)
            candles(side * 1.101, -0.63, 0.335, 3, 0.68)
        light(0, -0.19, 1.711, 24, "ffbe47", 0.318)


def window():
    global section
    section = "Architecture"
    with grid(9.7, 0.148, scale=0.495):
        arch(0.425, 1.01, 1.738, 1.49, True, "pane", 0.632, 0.256)
        box("edge", 0, -0.094, 0.428, 2.78, 0.911, 0.215, 0.042)
        for j in (-1, 0, 1):
            box("iron", j * 0.493, 0.056, 1.336, 0.063, 0.114, 1.803)
            for sign in (-1, 1):
                pipe(
                    "slate",
                    [
                        (
                            j * 0.497 + sign * curve(0.47, 2.134, 0.832, t / 16)[0],
                            0.043,
                            curve(0.47, 2.134, 0.832, t / 16)[1],
                        )
                        for t in range(17)
                    ],
                    0.045,
                )
        for h in (0.88, 1.576, 2.148):
            box("iron", 0, 0.057, h, 2.045, 0.055, 0.042)
        for j in range(4):
            x = (j - 1.5) * 0.494
            for h in (1.195, 1.857):
                pipe(
                    "blue",
                    [
                        (x, 0.067, h - 0.324),
                        (x + 0.245, 0.067, h),
                        (x, 0.067, h + 0.324),
                        (x - 0.245, 0.067, h),
                    ],
                    0.016,
                    True,
                )
        for j in range(6):
            a = TAU * j / 6
            hoop("slate", 0.256 * cos(a), -0.022, 2.796 + 0.255 * sin(a), 0.143, 0.032, True)
        hoop("edge", 0, -0.03, 2.796, 0.454, 0.056, True)
        blob("sky", 0, -0.038, 2.791, 0.122, level=2)
        light(0, -0.389, 2.428, 192, "b2f1cd", 1.657, (-2, -3, 0.38))
        light(0, -0.374, 2.859, 650, "9af4d5", 0.16, (-1.426, -3.831, 0), 0.9)


def fountain():
    global section
    section = "HeroProps"
    with grid(9.487, 1.739, scale=0.438):
        lathe(
            "lime",
            0,
            0,
            0,
            [
                (1.19, 0),
                (1.283, 0.051),
                (1.29, 0.148),
                (1.18, 0.191),
                (1.091, 0.27),
                (1.122, 0.472),
                (1.214, 0.567),
                (1.219, 0.649),
                (1.137, 0.698),
                (1.028, 0.649),
                (0.977, 0.314),
                (0.296, 0.252),
            ],
            72,
            0.033,
        )
        for r, z, t, m in [
            (1.214, 0.161, 0.054, "edge"),
            (1.128, 0.466, 0.044, "patina"),
            (1.186, 0.643, 0.059, "ivory"),
            (1.041, 0.608, 0.022, "gold"),
        ]:
            hoop(m, 0, 0, z, r, t, n=64)
        for i in range(24):
            with at(0, 0, 0, TAU * i / 24):
                blob("ivory", 0, -1.118, 0.346, 0.091, 0.073, 0.154, level=2)
        cyl("water", 0, 0, 0.539, 1.038, 0.096, 64)
        lathe(
            "lime",
            0,
            0,
            0.531,
            [
                (0.37, 0),
                (0.417, 0.141),
                (0.298, 0.224),
                (0.218, 0.353),
                (0.268, 0.514),
                (0.539, 0.599),
                (0.679, 0.771),
                (0.684, 0.881),
                (0.563, 0.89),
                (0.492, 0.73),
            ],
            48,
            0.042,
        )
        for z, r in ((0.692, 0.381), (1.027, 0.26), (1.359, 0.684)):
            hoop("ivory", 0, 0, z, r, 0.042)
        cyl("water", 0, 0, 1.362, 0.609, 0.063, 48)
        lathe(
            "ivory",
            0,
            0,
            1.369,
            [(0.186, 0), (0.204, 0.094), (0.115, 0.223), (0.211, 0.389), (0.246, 0.442), (0.139, 0.482)],
            36,
            0.067,
        )
        hoop("brass", 0, 0, 1.792, 0.223, 0.026)
        for k, angle in enumerate((0.07, 0.91, 1.38, 2.31, 3.35, 3.69, 4.53, 5.21, 5.89)):
            with at(0, 0, 0, angle):
                # Each spill follows gravity from a different notch in the fluted lip.
                reach = 0.29 + 0.064 * sin(k * 2.27)
                rise = 0.11 + 0.17 * cos(k * 1.75) ** 2

                def drop(t, drift=0, k=k, reach=reach, rise=rise):
                    return (
                        drift + 0.012 * sin(t * 5 + k),
                        -0.615 - reach * t,
                        1.396 + rise * t - (0.8 + rise) * t * t,
                    )

                if k not in (1, 5, 8):
                    width = 0.034 if k % 3 else 0.057
                    path = [drop(i / 20) for i in range(21)]
                    widths = [width * (1 - 0.76 * t + 0.09 * sin(10 * t)) for t in np.linspace(0, 1, 21)]
                    ribbon("spray", path, widths, (1, 0, 0), (0, -0.26, 0), "Luminaries")
                    for start, end in ((0.02, 0.37), (0.58, 0.86)):
                        pipe(
                            "glint",
                            [drop(t, width * (1 - t)) for t in np.linspace(start, end, 11)],
                            [0.002 + 0.007 * sin(pi * i / 10) for i in range(11)],
                            n=4,
                        )
                else:
                    for t in (0.04, 0.13, 0.27, 0.48, 0.74, 0.91):
                        blob("foam", *drop(t), 0.012, 0.013, 0.026)
                if k % 2 == 0:
                    pipe(
                        "spray",
                        [
                            (0, -0.09 - 0.43 * t, 1.849 + rise * 2 * t - (0.447 + rise * 2) * t * t)
                            for t in np.linspace(0, 1, 17)
                        ],
                        [0.006 + 0.013 * (1 - i / 16) for i in range(17)],
                    )
                for radius in (0.105, 0.182):
                    pipe(
                        "foam",
                        [
                            (radius * cos(t), -0.895 + 0.63 * radius * sin(t), 0.602)
                            for t in np.linspace(-0.4 + k, 3.91 + k, 13)
                        ],
                        [0.002 + 0.009 * sin(pi * i / 12) for i in range(13)],
                        n=4,
                    )
                for _ in range(6):
                    blob("foam", U(-0.099, 0.099), U(-1, -0.83), U(0.605, 0.749), U(0.012, 0.027))
        pipe("spray", [(0, 0, 1.84), (0.013, 0, 1.976), (0, 0, 2.137)], [0.072, 0.057, 0.017])
        for _ in range(23):
            blob("spray", U(-0.103, 0.108), U(-0.063, 0.051), U(1.875, 2.238), U(0.009, 0.032))
        for i in (0, 1, 5, 6, 9, 11, 14, 17, 18):
            with at(0, 0, 0, TAU * i / 20):
                moss(0, -1.168, 0.694, 0.324, 0.162, 0.152)
                drape(0, -1.225, 0.698, 0.45, 0.263)
        light(0, 0, 2.241, 23, "95cdbc", 0.342)
        light(0.522, -0.56, 0.834, 5, "79b5aa", 0.24)


def ribbon(mat, centers, widths, across, fold, group):
    # Offset each half of the leaf from a common keel. No duplicate tip vertices.
    verts, faces = [], []
    for i, (center, width) in enumerate(zip(centers, widths)):
        p = Vector(center)
        if i == len(centers) - 1:
            k = len(verts)
            verts.append(p)
            faces.extend([(k - 3, k - 2, k), (k - 2, k - 1, k)])
            break
        u = Vector(across) * width
        verts.extend([p - u, p + Vector(fold) * width, p + u * U(0.75, 1.18)])
        if i:
            k = 3 * i
            faces.extend([(k - 3, k - 2, k + 1, k), (k - 2, k - 1, k + 2, k + 1)])
    mesh(mat, verts, faces, group=group)


def moss(x, y, z, a, b, h):
    # Overlapping rosettes of flat, notched leaves with a swept tip.
    world = frame @ Vector((x, y, z))
    sun = 8 < world.x < 10.5 and -2.2 < world.y < 0.1
    with at(x, y, z):
        for j in range(25):
            angle = j * 2.4 + U(-0.29, 0.29)
            dx, dy = cos(angle), sin(angle)
            layer = j // 9
            reach = U(0.87, 1.33) - layer * 0.156
            width = min(a, b) * U(0.15, 0.36)
            bend = U(-0.36, 0.36)
            base = 0.12 + 0.38 * layer
            centers, widths = [], []
            for i, fraction in enumerate((0.09, 0.66, 1, 0.55, 0.79, 0.48, 0)):
                t = i / 6
                d = (0.05 + 0.95 * t) * reach
                centers.append(
                    (
                        a * (dx * d - dy * bend * t * t),
                        b * (dy * d + dx * bend * t * t),
                        h * (base + 0.43 * sin(t * pi) - 0.54 * t * t),
                    )
                )
                widths.append(width * fraction)
            color = pick((("shadow", "fir"), ("fern", "fir", "moss"), ("moss", "fern", "leaf"))[layer])
            if sun and layer == 2 and j % 3 == 0:
                color = "sunleaf"
            ribbon(
                color,
                centers,
                widths,
                (dy, -dx, 0),
                (0, 0, 0.33),
                "Foliage" if j % 6 == 0 else "Understory",
            )


def drape(x, y, z, h, w):
    with at(x, y, z):
        for j in range(7):
            root = w * (j - 3) * 0.316
            length = h * U(0.63, 1.28) * (1 - 0.38 * abs(root / w))
            sway = w * U(-0.36, 0.36)
            width = w * U(0.17, 0.38)
            centers, widths = [], []
            count = max(9, int(length * 14))
            for k in range(count + 1):
                t = k / count
                c = (root + sway * t + 0.039 * sin(t * 7 + j), -0.031 * j - 0.058 * sin(t * 4), -length * t)
                centers.append(c)
                notch = U(0.4, 0.69) if k % 2 else U(0.87, 1.21)
                widths.append(width * (1 - t) ** 0.59 * notch)
                if k % 3 == 1 and t < 0.83:
                    s = (-1 if k % 2 else 1) * width * (1 - t * 0.5)
                    u, v, f = c
                    mesh(
                        pick(["fern", "moss", "fir", "leaf"]),
                        [
                            (u, v - 0.02, f),
                            (u + s * 1.32, v - 0.044, f - abs(s) * 0.46),
                            (u + s * 1.85, v - 0.062, f - abs(s) * 2.25),
                            (u + s * 0.44, v - 0.057, f - abs(s) * 1.24),
                        ],
                        [(0, 1, 2, 3)],
                        group="Understory",
                    )
            ribbon(
                pick(["shadow", "fir", "fern", "moss"]),
                centers,
                widths,
                (-1, 0, 0),
                (0, -0.34, 0),
                "Foliage" if j % 2 == 0 else "Understory",
            )


def foliage(x, y, z, size, dark=False):
    with at(x, y, z, scale=size):
        for j in range(10):
            with at(0, 0, 0, j * 2.4 + U(-0.2, 0.2)):
                mat = "silhouette" if dark else pick(["fir", "moss", "fern", "shadow"])
                w, h, l = U(0.024, 0.072), U(0.37, 0.89), U(0.29, 0.67)
                pts = [(0, l * t * t, h * (1.53 * t - 0.83 * t * t)) for t in np.linspace(0, 1, 11)]
                ribbon(
                    mat,
                    pts,
                    [w * s for s in (0.13, 0.35, 0.58, 0.79, 0.95, 1, 0.87, 0.65, 0.45, 0.23, 0)],
                    (1, 0, 0),
                    (0, -0.3, 0.32),
                    "Foliage" if j % 3 == 0 else "Understory",
                )
                if j % 3:
                    continue
                for k in range(2, 9):
                    _, v, f = pts[k]
                    for side in (-1, 1):
                        a = side * w * 3.4 * (1 - k / 12)
                        mesh(
                            mat,
                            [
                                (0, v, f),
                                (a * 0.63, v + 0.014, f + 0.04),
                                (a, v + l * 0.19, f + 0.082),
                                (a * 0.33, v + l * 0.16, f + 0.027),
                            ],
                            [(0, 1, 2, 3)],
                            group="Understory",
                        )


def caps(x, y, z, size, dark=False):
    with at(x, y, z, scale=size):
        for j in range(4):
            with at(
                0.21 * cos(2.4 * j) * sqrt(j),
                0.16 * sin(2.4 * j) * sqrt(j),
                0,
                2.4 * j,
                1.16 if not j else U(0.44, 0.87),
                tilt=U(-0.32, 0.32),
            ):
                stem, top = ("silhouette", "silhouette") if dark else ("lime", "cap")
                pipe(
                    stem,
                    [(0, 0, 0), (0.044, 0, 0.16), (0.038, 0, 0.32), (-0.032, 0, 0.46), (-0.052, 0, 0.55)],
                    [0.026, 0.016, 0.013, 0.014, 0.023],
                    n=6,
                )
                with at(-0.052, 0, 0.543, roll=U(-0.29, 0.29)):
                    verts = []
                    for r, h in [
                        (0.016, -0.007),
                        (0.219, -0.04),
                        (0.156, 0.014),
                        (0.05, 0.054),
                        (0.006, 0.06),
                    ]:
                        for k in range(24):
                            t = k * TAU / 24
                            verts.append((r * cos(t), 0.8 * r * sin(t), h + r * 0.073 * cos(t * 5)))
                    mesh(
                        top,
                        verts,
                        ring_faces(24, 5) + [tuple(range(96, 120))],
                        smooth=True,
                        group="Foliage",
                    )


def grove():
    global section
    section = "Foliage"
    for x, y, angle, roots in [
        (8, 0, 0, (0.22, 0.52, 0.85, 2.49, 2.79, 3.04, 3.38)),
        (8, 0, pi / 2, (-1.97, -1.62, -1.32, -0.97, -0.63, -0.29)),
    ]:
        with grid(x, y, 1.97, angle, 0.53):
            for u in roots:
                moss(u / 0.53, 0.06, 0, 0.55, 0.37, 0.31)
                drape(u / 0.53, -0.139, 0, U(1.05, 2.62), 0.37)
    for x, y in [(8.24, 0.43), (8.26, 1.33), (8.49, 0.31), (9, 0.31), (11.21, 0.33), (11.31, 1.52)]:
        moss(x, -y, 0.06, 0.31, 0.24, 0.14)
        foliage(x, -y, 0.07, 0.62)
    for x, y in [(8.08, 4.31), (11.64, 1.76), (11.62, 4.29)]:
        moss(x, -y, 0.21, 0.21, 0.17, 0.092)
        foliage(x, -y, 0.21, 0.28)
    for x, y in [(8.48, 1.73), (8.87, 0.51), (11.27, 1.78), (11.21, 3.93)]:
        caps(x, -y, 0.012, 0.377)
    with grid(8.535, 3.514):
        blob("blue", 0, 0, 0.24, 0.416, 0.352, 0.389, 0.227, 2)
        moss(-0.017, 0.046, 0.598, 0.333, 0.285, 0.133)
        foliage(-0.08, 0.037, 0.611, 0.332)
        drape(-0.11, -0.173, 0.556, 0.223, 0.096)
        moss(0.194, -0.191, 0.087, 0.19, 0.132, 0.102)
    for i in range(68):
        blob(pick(["spore", "cap", "glint"]), U(8.25, 11.25), U(-2.76, -0.31), U(0.19, 1.92), U(0.004, 0.014))
    for i in range(29):
        blob("star", U(0.29, 4.73), U(-3.48, -0.2), U(0.29, 1.92), U(0.003, 0.009))


def haze(name, start, end, radius, tint, strength):
    # A feathered density profile keeps the shaft inside the window opening.
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    new, link = nt.nodes.new, nt.links.new
    nt.nodes.clear()
    tex = new("ShaderNodeTexCoord")
    spread = new("ShaderNodeVectorMath")
    spread.operation = "MULTIPLY"
    spread.inputs[1].default_value = (2, 2, 1.13)
    link(tex.outputs["Generated"], spread.inputs[0])
    mask = new("ShaderNodeVectorMath")
    mask.operation = "DISTANCE"
    mask.inputs[1].default_value = (1, 1, 0.411)
    link(spread.outputs[0], mask.inputs[0])
    ramp = new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = 0.19
    ramp.inputs["From Max"].default_value = 0.992
    ramp.inputs["To Min"].default_value = strength
    ramp.inputs["To Max"].default_value = 0
    link(mask.outputs["Value"], ramp.inputs["Value"])
    vol = new("ShaderNodeVolumePrincipled")
    vol.inputs["Density"].default_value = 0.026
    vol.inputs["Color"].default_value = (*rgb(tint), 1)
    vol.inputs["Emission Color"].default_value = (*rgb(tint), 1)
    vol.inputs["Anisotropy"].default_value = 0.361
    link(ramp.outputs[0], vol.inputs["Emission Strength"])
    link(vol.outputs[0], new("ShaderNodeOutputMaterial").inputs["Volume"])
    axis = Vector(end) - Vector(start)
    # Keep generated coordinates local to an individual volume.
    data = bpy.data.meshes.new(name)
    data.from_pydata(
        [
            (x * radius, y * radius, z * axis.length)
            for z in (0, 1)
            for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ],
        [],
        ring_faces(4, 2) + [(3, 2, 1, 0), (4, 5, 6, 7)],
    )
    data.materials.append(mat)
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = start
    obj.rotation_euler = axis.to_track_quat("Z", "Y").to_euler()


def mist():
    haze("Brazier", (0.41, -1.4, 1.512), (0.95, -1.43, 0.6), 0.48, "ff9445", 0.27)
    haze("Brew", (1.951, -1.798, 1.178), (1.954, -1.822, 0.891), 0.185, "bddd88", 0.621)
    haze("Threshold", (4.93, -3, 1.1), (6.35, -3.29, 0.052), 0.491, "ffba69", 0.432)
    haze("Window light", (9.7, -0.18, 1.48), (8.79, -2.87, 0.063), 0.646, "88ebbb", 0.291)
    haze("Tracery", (9.47, -0.211, 1.51), (8.56, -2.811, 0.143), 0.132, "c6ffce", 1.462)
    haze("Tracery II", (9.98, -0.206, 1.58), (9.07, -2.827, 0.217), 0.113, "aafae3", 1.08)
    haze("Below", (10.49, -3.17, -0.35), (10.52, -3.17, 0.23), 0.365, "56cabe", 0.915)


def lighting():
    global section
    section = "Light"
    world = scene.world = bpy.data.worlds.new("Violet hour")
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.085, 0.097, 0.172, 1)
    bg.inputs[1].default_value = 0.423
    world.mist_settings.start = 17
    world.mist_settings.depth = 17
    world.mist_settings.falloff = "LINEAR"
    light(1.64, -6.12, 1.49, 17, "d5a994", 2.32, (2.18, -5.27, -0.12))
    light(10.33, -5.74, 1.68, 21, "8db5d0", 2.71, (9.53, -4.47, -0.11))
    light(0.88, -4.38, 1.99, 18, "ffca82", 0.77, (0.54, -3.68, 0.29))
    light(3.32, -1.72, 1.84, 22, "ffcb8a", 0.67, (3.57, -0.07, 1))
    light(3.08, -3.1, 2.42, 12, "ffcf87", 0.76, (3.08, -4.46, 0))
    light(1.79, -1.61, 3.89, 85, "ffdbac", 1.58, (2.21, -2.34, 0))
    light(3.5, -4.68, 2.51, 25, "ffd494", 1.49, (2.67, -2.6, 0.41))
    light(4.6, -2.97, 1, 283, "ffaf52", 0.15, (5.98, -3.16, 0.01), 1.151)
    light(5.13, -3.08, 1.12, 52, "ff9e38", 0.173)
    light(5.47, -3.08, 0.74, 157, "ffbc60", 0.163, (5.98, -3.31, 0), 1.46)
    light(7.25, -3.7, 1.14, 5.5, "ccdef8", 0.381, (7, -3.3, 0.06))
    light(6.56, -3.84, 1.76, 16, "b6d7ff", 0.79, (7.1, -2.18, 0.63))
    light(6.96, -3.81, 3.31, 42, "96b5df", 2.19, (6.88, -3.25, 0))
    light(9.2, -4.23, 1.56, 17, "a5dded", 0.47, (8.62, -3.41, 0.34))
    light(9.83, -2.64, 1.26, 13, "a7fae3", 0.31, (9.52, -1.9, 0.56))
    light(10.41, -3.56, 1.12, 9, "7edcdf", 0.29, (9.96, -3.19, -0.11))
    light(9.78, -2.37, 4.16, 83, "95c4df", 2.34, (9.83, -2.05, 0))
    light(9.43, -1.52, 2.89, 61, "a8ead2", 0.16, (9.48, -1.88, 0.27), 0.783)
    light(8.89, -2.06, 1.91, 19, "b9f0bd", 0.62, (8.04, -0.78, 1.44))
    light(2.51, -2.37, 3.17, 72, "ffe2a3", 0.23, (2.08, -1.83, 0.68), 1.021)


def camera():
    cam = bpy.data.cameras.new("Dimetric")
    cam.type = "ORTHO"
    ob = bpy.data.objects.new(cam.name, cam)
    scene.collection.objects.link(ob)
    scene.camera = ob
    ob.rotation_euler = (radians(60), 0, radians(45))
    rotation = ob.rotation_euler.to_matrix()
    # Frame actual geometry before adding the volume bounds or the distant backdrop.
    projected = np.array([p for verts, _, _ in batches.values() for p in verts]) @ np.array(rotation)
    lo, hi = projected.min(axis=0), projected.max(axis=0)
    width, height, _ = hi - lo
    cam.ortho_scale = max(width, height * 16 / 9) / (1 - 2 * 0.08)
    center = (lo + hi) * 0.5
    ob.location = rotation @ Vector(center + (0, 0, 25.5))
    print("Projection", width, height, "scale", cam.ortho_scale, flush=True)
    # A distant, camera-parallel slate plane gives empty pixels a real normal and depth.
    with at(*(rotation @ Vector(center - (0, 0, 8))), angle=radians(45), tilt=radians(60)):
        mesh("cliff", [(-15, -9, 0), (15, -9, 0), (15, 9, 0), (-15, 9, 0)], [(0, 1, 2, 3)], group="Backdrop")


def png(path, pix):
    def chunk(tag, buf):
        return struct.pack(">I", len(buf)) + tag + buf + struct.pack(">I", zlib.crc32(tag + buf))

    h, w, c = pix.shape
    bits = pix.dtype.itemsize * 8
    rows = pix.astype(">u2" if bits == 16 else "u1")
    raw = b"".join(b"\0" + row.tobytes() for row in rows)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bits, 2 if c == 3 else 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 5))
        + chunk(b"IEND", b"")
    )


def export(folder):
    # Normal and linear Mist are 16-bit UNORM. AO is linear.
    # Diffuse and emission are displayable sRGB textures with highlights clipped at 1.
    maps = {}
    for key in ("albedo", "normal", "ao", "depth", "emissive"):
        path = next(folder.glob("*" + key + "*.exr"))
        img = bpy.data.images.load(str(path), check_existing=False)
        img.colorspace_settings.name = "Non-Color"
        w, h = img.size
        if (w, h) != (1600, 900):
            raise ValueError(f"Unexpected {key} resolution: {w} x {h}")
        buf = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(buf)
        bpy.data.images.remove(img)
        a = buf.reshape((h, w, 4))[::-1, :, :3]
        if not np.isfinite(a).all() or np.ptp(a) < 0.05:
            raise ValueError(f"Missing or invalid {key} pass")
        print(key, a.min(), a.mean(), a.max(), flush=True)
        if key == "normal":
            if a.min() >= -0.4 or a.max() <= 0.9:
                raise ValueError("Expected signed world normals")
            # Preserve antialiased boundaries. Normalize after decoding in the shader.
            a = a * 0.5 + 0.5
        elif key == "depth" and (a.min() <= 0 or a.max() >= 1):
            raise ValueError("Geometry outside the linear mist interval")
        elif key in ("albedo", "emissive"):
            a = np.maximum(a, 0)
            a = np.where(a < 0.0031308, 12.92 * a, 1.055 * a ** (1 / 2.4) - 0.055)
        if key in ("depth", "ao"):
            a = a[:, :, :1]
        a = np.clip(a, 0, 1)
        b = (a * 255 + 0.5).astype(np.uint8)
        maps[key] = np.repeat(b, 3, axis=2) if key == "ao" else b
        png(OUT / (key + ".png"), (a * 65535 + 0.5).astype(np.uint16) if key in ("depth", "normal") else b)
    # Check all four extents on the rendered foreground, including overhangs.
    rows, cols = np.where(maps["depth"][:, :, 0] < 225)
    margins = np.array([cols.min(), w - 1 - cols.max(), rows.min(), h - 1 - rows.max()]) / [w, w, h, h]
    print("Frame margins (left, right, top, bottom)", margins, flush=True)
    if margins.min() < 0.075:
        raise ValueError("Diorama too close to frame boundary")
    finish(maps["ao"][:, :, 0], maps["emissive"], maps["depth"])
    png(
        OUT / "passes_sheet.png",
        np.vstack((np.hstack((maps["albedo"], maps["normal"])), np.hstack((maps["ao"], maps["emissive"])))),
    )


def ink_lines(layer):
    scene.render.use_freestyle = True
    layer.use_freestyle = True
    fs = layer.freestyle_settings
    fs.crease_angle = radians(130)
    for old in list(fs.linesets):
        fs.linesets.remove(old)
    for name, collection, weight, alpha in [
        ("Quill", "Contours", 1.59, 0.97),
        ("Etching", "Interior", 0.88, 0.58),
    ]:
        lines = fs.linesets.new(name)
        lines.select_by_collection = True
        lines.collection = bpy.data.collections[collection]
        lines.select_silhouette = lines.select_border = lines.select_crease = True
        style = lines.linestyle
        style.color = rgb("150f1c")
        style.thickness = weight
        style.alpha = alpha
        style.use_length_min = True
        style.length_min = 4.5 if weight > 1.5 else 2.5
        nib = style.thickness_modifiers.new("Broad nib", "CALLIGRAPHY")
        nib.thickness_min, nib.thickness_max = 0.62 * weight, 1.14 * weight
        nib.orientation = radians(38)
        taper = style.thickness_modifiers.new("Lift", "ALONG_STROKE")
        taper.mapping = "CURVE"
        taper.curve.initialize()
        curve = taper.curve.curves[0]
        curve.points[-1].location = (1, 0)
        for x in (0.16, 0.84):
            curve.points.new(x, 1)
        taper.curve.update()
        taper.value_min, taper.value_max = 0.12 * weight, weight
        taper.influence = 0.57
        noise = style.thickness_modifiers.new("Pressure", "NOISE")
        noise.amplitude, noise.period = 0.12 * weight, 17
        noise.blend = "MIX"
        noise.influence = 0.44


def utility_materials():
    # The utility frame shares the first visible surface, including glass and water.
    for mat in mats.values():
        tree = mat.node_tree
        wash = tree.nodes["Wash"]
        diffuse = tree.nodes.new("ShaderNodeBsdfDiffuse")
        diffuse.inputs[0].default_value = wash.inputs["Pigment"].default_value
        shader = diffuse.outputs[0]
        color = wash.inputs["Glow"].default_value
        if any(color[:3]):
            glow = tree.nodes.new("ShaderNodeEmission")
            glow.inputs["Color"].default_value = color
            add = tree.nodes.new("ShaderNodeAddShader")
            tree.links.new(shader, add.inputs[0])
            tree.links.new(glow.outputs[0], add.inputs[1])
            shader = add.outputs[0]
        tree.links.new(shader, tree.nodes["Material Output"].inputs["Surface"])
    for ob in scene.objects:
        if ob.type == "MESH" and ob.active_material and ob.active_material.name not in mats:
            ob.hide_render = True


def blur(image, radius):
    # Three box passes approximate a Gaussian while keeping the cost independent of radius.
    for _ in range(3):
        for axis in (0, 1):
            planes = np.swapaxes(image, axis, 0)
            pad = np.pad(planes, ((radius + 1, radius), (0, 0), (0, 0)), mode="edge")
            sums = pad.cumsum(axis=0, dtype=np.float64)
            n = 2 * radius + 1
            image = np.swapaxes((sums[n:] - sums[:-n]) / n, axis, 0).astype(np.float32)
    return image


def finish(occlusion, radiance, depth):
    # Work on the ungraded sRGB plate. Grain follows paper fibres at three scales.
    img = bpy.data.images.load(str(OUT / "beauty_npr.png"), check_existing=False)
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    buf = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(buf)
    a = buf.reshape(h, w, 4)[::-1, :, :3].copy()
    bpy.data.images.remove(img)
    # Keep inking intact while letting warm light bleed a little outside the flames.
    ao = occlusion[:, :, None].astype(np.float32) / 255
    a *= 0.65 + 0.35 * ao
    emission = (radiance.astype(np.float32) / 255) ** 2
    aura = blur(emission, 6) * 0.56 + blur(emission, 29) * 0.94
    a += aura * (1 - a)
    random_field = np.random.default_rng(812)

    def fibers(step):
        field = random_field.standard_normal((h // step + 2, w // step + 2)).astype(np.float32)
        y, x = np.ogrid[:h, :w]
        i, j = y // step, x // step
        u, v = (x % step) / step, (y % step) / step
        return (field[i, j] * (1 - u) + field[i, j + 1] * u) * (1 - v) + (
            field[i + 1, j] * (1 - u) + field[i + 1, j + 1] * u
        ) * v

    # The backdrop is separated by a depth gap, independent of room lighting.
    y, x = np.ogrid[:h, :w]
    x, y = x / w, y / h
    fog = 0.86 + fibers(152) * 0.15 + fibers(62) * 0.055 + fibers(24) * 0.024
    warm = np.exp(-((x - 0.26) ** 2 / 0.055 + (y - 0.42) ** 2 / 0.092))
    cold = np.exp(-((x - 0.77) ** 2 / 0.054 + (y - 0.38) ** 2 / 0.133))
    mist = warm[:, :, None] * [0.132, 0.073, 0.046] + cold[:, :, None] * [0.025, 0.119, 0.119]
    # Faint skylight filtered by distant clefts, beyond the silhouette.
    for u, width in [(0.664, 0.013), (0.769, 0.029), (0.87, 0.017)]:
        shaft = np.exp(-(((x - u + 0.067 * y) / width) ** 2) - ((y - 0.16) / 0.207) ** 2)
        mist += shaft[:, :, None] * [0.005, 0.034, 0.028]
    background = np.clip((depth.astype(np.float32) - 224) / 23, 0, 1)
    a += background * mist * fog[:, :, None]
    grain = fibers(1) * 0.0025 + fibers(3) * 0.003 + fibers(9) * 0.0025
    a += grain[:, :, None] * np.minimum(1, 0.12 + a * 2.2)
    png(OUT / "beauty.png", (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def render(folder):
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 900
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.filepath = str(OUT / "beauty_npr.png")
    scene.view_settings.view_transform = "Standard"
    scene.eevee.taa_render_samples = int(os.getenv("NH_SAMPLES", "64"))
    scene.eevee.shadow_pool_size = "1536"
    scene.eevee.use_volume_custom_range = True
    scene.eevee.volumetric_start = 16
    scene.eevee.volumetric_end = 35
    scene.eevee.volumetric_tile_size = "4"
    vl = scene.view_layers[0]
    ink_lines(vl)
    nt = bpy.data.node_groups.new("Candle bloom", "CompositorNodeTree")
    scene.compositing_node_group = nt
    rl = nt.nodes.new("CompositorNodeRLayers")
    nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    result = nt.nodes.new("NodeGroupOutput")
    glow = nt.nodes.new("CompositorNodeGlare")
    glow.inputs["Type"].default_value = "Fog Glow"
    glow.inputs["Threshold"].default_value = 0.73
    glow.inputs["Strength"].default_value = 0.42
    glow.inputs["Size"].default_value = 0.63
    nt.links.new(rl.outputs["Image"], glow.inputs["Image"])
    nt.links.new(glow.outputs["Image"], result.inputs["Image"])
    print("Drawing ink plate", flush=True)
    bpy.ops.render.render(write_still=True)
    print("Drawing utility plates", flush=True)
    scene.render.use_freestyle = vl.use_freestyle = False
    utility_materials()
    scene.eevee.taa_render_samples = 24
    scene.eevee.fast_gi_distance = 0.66
    scene.eevee.fast_gi_quality = 1
    scene.eevee.fast_gi_ray_count = 6
    vl.use_pass_diffuse_color = vl.use_pass_normal = vl.use_pass_mist = True
    vl.use_pass_ambient_occlusion = vl.use_pass_emit = True
    nt.nodes.remove(glow)
    nt.nodes.remove(rl)
    rl = nt.nodes.new("CompositorNodeRLayers")
    nt.links.new(rl.outputs["Image"], result.inputs["Image"])
    for key, src in [
        ("albedo", "Diffuse Color"),
        ("normal", "Normal"),
        ("ao", "Ambient Occlusion"),
        ("depth", "Mist"),
        ("emissive", "Emission"),
    ]:
        node = nt.nodes.new("CompositorNodeOutputFile")
        node.directory = str(folder)
        node.file_name = key
        node.format.media_type = "IMAGE"
        node.format.file_format = "OPEN_EXR"
        node.format.color_depth = "32"
        node.format.color_mode = "RGB"
        node.file_output_items.new("RGBA", key)
        nt.links.new(rl.outputs[src], node.inputs[key])
    bpy.ops.render.render()
    export(folder)
    subprocess.run(
        [
            "sips",
            "-s",
            "format",
            "jpeg",
            "-s",
            "formatOptions",
            "94",
            "-z",
            "1080",
            "1920",
            str(OUT / "passes_sheet.png"),
            "--out",
            str(OUT / "passes_sheet_preview.jpg"),
        ],
        check=True,
    )


if __name__ == "__main__":
    palette()
    layout()
    vault()
    window()
    altar()
    fountain()
    grove()
    camera()
    flush()
    lighting()
    mist()
    with TemporaryDirectory(dir=OUT) as tmp:
        render(Path(tmp))
