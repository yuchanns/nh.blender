"""Single-sample dimetric plates. Run with Blender's bundled NumPy.

taskpolicy -a /Applications/Blender.app/Contents/MacOS/Blender --background --python shots/nh-blender/render_pixel.py

Normals are world-space RGB16 UNORM. Decode with normalize(2 * rgb - 1).
The 1x plate is the unlit master, emission is additive display RGB.
"""

import sys
from contextlib import contextmanager
from functools import wraps
from math import cos, pi, sin
from pathlib import Path
from random import Random

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT))
from render_ab import RAMPS, color_bytes
from render_ab import dungeon as d

W, H = 800, 450
INDEX = {name: i for i, name in enumerate(RAMPS)}
RAMP = np.array([[color_bytes(c) for c in ramp.split()] for ramp in RAMPS.values()], np.float32)
PLANTS = "shadow fir moss fern leaf sunleaf"
GLASS = "ruby glass elixir marine cordial tonic amber mint amethyst"
LIGHT = "hot ember fire glint spore wisp star foam spray"
FOLIAGE = Random(436)
CARDINAL = ((-1, 0), (1, 0), (0, -1), (0, 1))


def shift(field, direction):
    return np.roll(field, direction, axis=(0, 1))


def unit(v):
    return v / np.maximum(1e-7, np.linalg.norm(v, axis=-1, keepdims=True))


def dot(a, b):
    return np.sum(a * b, axis=-1)


def byte(a):
    return np.rint(np.clip(a, 0, 255)).astype(np.uint8)


def moss(x, y, z, a, b, h):
    # Interlocking lobes keep each cushion readable even on the fountain rim.
    with d.at(x, y, z):
        d.blob("shadow", 0, 0, 0, a, b, h * 0.44, level=2)
        for i in range(8):
            angle = i * pi / 4 + 0.24
            r = FOLIAGE.uniform(0.32, 0.48)
            d.blob(
                "moss" if i % 3 else "fir",
                0.78 * a * cos(angle),
                0.77 * b * sin(angle),
                0.31 * h,
                r * a,
                0.47 * b,
                h * FOLIAGE.uniform(0.54, 1.17),
                level=2,
            )
        for i in range(3):
            d.blob(
                "leaf" if i else "moss",
                0.41 * a * cos(i * 2.1),
                0.36 * b * sin(i * 2.1),
                0.87 * h,
                0.40 * a,
                0.44 * b,
                h * 0.75,
                level=2,
            )


def drape(x, y, z, h, w):
    with d.at(x, y, z):
        for i in (-1, 0, 1):
            length = h * FOLIAGE.uniform(0.64, 1.12) * (1 - abs(i) * 0.33)
            count = max(2, round(length / (0.48 * w)))
            for j in range(count):
                t = j / count
                width = w * (0.47 - 0.22 * t)
                dx = w * (i * 0.61 + 0.16 * sin(5 * t + i) + (-1) ** j * 0.115)
                d.blob(
                    "fir" if i and j % 3 else "moss",
                    dx,
                    -0.06 - 0.06 * cos(i * 2) - 0.05 * sin(4 * t),
                    -t * length,
                    width,
                    width * 0.71,
                    length / count * 0.82,
                    level=2,
                )


def ferns(x, y, z, size, dark=False):
    with d.at(x, y, z, scale=size):
        for j in range(7):
            with d.at(0, 0, 0, j * 2.4):
                h = FOLIAGE.uniform(0.45, 0.91)
                d.ribbon(
                    "moss" if j % 2 else "fern",
                    [(0, 0.46 * t * t, h * t * (1.66 - t)) for t in np.linspace(0, 1, 6)],
                    [0.04, 0.099, 0.125, 0.113, 0.075, 0.008],
                    (1, 0, 0),
                    (0, -0.31, 0.32),
                    "Foliage",
                )


class Geometry:
    """Preserve both assembly and primitive identity before material batching."""

    def __init__(self):
        self.vertices, self.faces, self.parts = d.batches["Pixel", 0, False]
        self.solids = []
        self.tags = []
        self.kind, self.owner, self.serial = "layout", 0, 0

    @contextmanager
    def assembly(self, name):
        previous = self.kind, self.owner
        self.serial += 1
        self.kind, self.owner = name, self.serial
        try:
            yield
        finally:
            self.kind, self.owner = previous

    def tag(self, builder):
        @wraps(builder)
        def build(*args, **kwargs):
            with self.assembly(builder.__name__):
                return builder(*args, **kwargs)

        return build

    def mesh(self, mat, verts, faces, bevel=0, smooth=False, group=None):
        kind = self.kind
        if d.section == "FloorSlabs":
            kind = "floor"
        elif d.section == "Masonry":
            kind = "brick"
        elif mat in PLANTS.split():
            kind = "plant"
        elif kind == "workbench" and d.frame.translation.z > 0.64:
            kind = "kettle" if d.frame.translation.x < 2.1 else "retort"
        if group == "Inlay" or (kind == "runner" and mat not in ("wine", "velvet")):
            return
        start = len(self.vertices)
        self.vertices.extend(tuple(d.frame @ Vector(v)) for v in verts)
        part = len(self.tags)
        self.tags.append((INDEX[mat], kind, self.owner))
        polygons = [tuple(start + i for i in f) for f in faces]
        self.faces.extend(polygons)
        self.parts.extend([part] * len(polygons))
        if mat not in (LIGHT + " cliff pane sky brew water").split():
            self.solids.extend(polygons)

    def build(self):
        d.mesh = self.mesh
        d.moss, d.drape, d.foliage = moss, drape, ferns
        # Each placement in stores and passage is a separate prop even when
        # it shares its palette and construction with the next one.
        grid, box, panel, prism = d.grid, d.box, d.panel, d.prism

        def fitted_prism(mat, xy, lo, hi, b=0.01):
            if d.section == "FloorSlabs" and hi == 0 and len(xy) == 8:
                # Replace subpixel paving gaps with a single tinted seam.
                left, back = np.min(xy, axis=0) - 0.014
                right, front = np.max(xy, axis=0) + 0.014
                xy = [(left, back), (right, back), (right, front), (left, front)]
            return prism(mat, xy, lo, hi, b)

        d.prism = fitted_prism

        def fitted_box(m, x, y, z, w, depth, h, b=0.014):
            # Fill hairline gaps intended for HD Freestyle. A material ID
            # seam can be drawn consistently even at grazing incidence.
            if d.section == "Masonry" and depth == 0.58:
                y, w, h = 0.258, w + 0.014, h + 0.012
            elif self.kind == "wall" and depth == 0.83:
                w += 0.014
            elif self.kind == "arch" and b == 0.021:
                h += 0.009
            elif self.kind == "chest" and m == "nut":
                depth = max(depth, 0.098)
            return box(m, x, y, z, w, depth, h, b)

        def fitted_panel(m, xz, y, depth, b=0.01):
            if self.kind == "arch" and b == 0.013:
                # Extend each voussoir to the radial bisector of its gap.
                pts = np.array(xz)
                xz = pts + (pts - pts[::-1]) * (0.016 / 0.968)
            return panel(m, xz, y, depth, b)

        d.box, d.panel = fitted_box, fitted_panel

        @contextmanager
        def placement(*args, **kwargs):
            with self.assembly(self.kind), grid(*args, **kwargs):
                yield

        d.grid = placement
        for name in [
            "wall",
            "pillar",
            "arch",
            "door",
            "stairs_up",
            "stairs_down",
            "passage",
            "vault",
            "runner",
            "workbench",
            "stores",
            "chest",
            "flask",
            "tome",
            "candles",
            "flame",
            "window",
            "altar",
            "fountain",
            "grove",
        ]:
            setattr(d, name, self.tag(getattr(d, name)))
        for builder in (d.layout, d.vault, d.window, d.altar, d.fountain, d.grove, d.camera):
            builder()
        self.shadow = BVHTree.FromPolygons(self.vertices, self.solids)
        self.surface = BVHTree.FromPolygons(self.vertices, self.faces)


class Plate:
    def __init__(self, geo):
        self.tree = geo.shadow
        cam = d.scene.camera
        self.pitch = W / cam.data.ortho_scale
        self.rotation = np.array(cam.rotation_euler.to_matrix(), np.float32)
        self.origin = np.array(cam.location, np.float32)
        self.rows, self.cols = np.mgrid[:H, :W]
        xy = np.stack([self.cols + 0.5 - W / 2, H / 2 - self.rows - 0.5], axis=2)
        starts = (self.origin + xy @ self.rotation[:, :2].T / self.pitch).astype(np.float32)
        ray = Vector(-self.rotation[:, 2])
        self.depth = np.empty((H, W), np.float32)
        normal = np.empty((H, W, 3), np.float32)
        face = np.empty((H, W), np.int32)
        # One primary ray through the center of every cell. Never filter IDs.
        for i, start in enumerate(starts.reshape(-1, 3)):
            y, x = divmod(i, W)
            _, n, face[y, x], self.depth[y, x] = geo.surface.ray_cast(Vector(start), ray)
            normal[y, x] = -n if n.dot(ray) > 0 else n
        self.pos = starts - self.depth[:, :, None] * self.rotation[:, 2]
        self.packed = np.rint(np.clip(normal * 0.5 + 0.5, 0, 1) * 65535).astype(np.uint16)
        self.n = unit(self.packed.astype(np.float32) / 32767.5 - 1)
        self.part = np.array(geo.parts, np.int32)[face]
        material, kind, owner = zip(*geo.tags)
        self.mat = np.array(material)[self.part]
        self.kind = np.array(kind)[self.part]
        self.owner = np.array(owner)[self.part]
        self.live = ~self.is_mat("cliff")
        self.plant = self.is_mat(PLANTS)
        self.warm = (self.pos[:, :, 0] < 5.31) & ~self.is_mat("edge blue slate slate2 mortar")
        self.ao = self.occlusion()

    def is_mat(self, names):
        return np.isin(self.mat, [INDEX[n] for n in names.split()])

    def is_kind(self, names):
        return np.isin(self.kind, names.split())

    def project(self, pos):
        x, y, _ = (np.array(pos) - self.origin) @ self.rotation * self.pitch
        return round(W / 2 + x - 0.5), round(H / 2 - y - 0.5)

    def visibility(self, direction, distance, mask):
        start = self.pos[mask] + 0.009 * self.n[mask]
        cast = self.tree.ray_cast
        if np.ndim(direction) == 1:
            v = Vector(direction)
            hits = (cast(Vector(p), v, distance)[2] is None for p in start)
        else:
            hits = (
                cast(Vector(p), Vector(v), r)[2] is None
                for p, v, r in zip(start, direction[mask], distance[mask])
            )
        result = np.ones((H, W), bool)
        result[mask] = np.fromiter(hits, bool, count=len(start))
        return result

    def occlusion(self):
        blocked = np.zeros((H, W), np.float32)
        total = blocked.copy()
        for i in range(24):
            z = (i + 0.5) / 12 - 1
            r = (1 - z * z) ** 0.5
            v = np.array([r * cos(i * 2.4), r * sin(i * 2.4), z], np.float32)
            weight = np.maximum(dot(self.n, v), 0)
            total += weight
            blocked += weight * ~self.visibility(v, 0.235, self.live & (weight > 0.05))
        return 1 - blocked / total


def thin(mask):
    # Remove L corners sequentially. A deletion is safe only if the remaining
    # 8-neighbors form one connected arc and the stroke keeps both endpoints.
    ring = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    for _ in range(2):
        neighbors = [shift(mask, offset) for offset in CARDINAL]
        elbows = mask & (neighbors[0] | neighbors[1]) & (neighbors[2] | neighbors[3])
        for y, x in zip(*np.where(elbows)):
            around = [mask[y + dy, x + dx] for dy, dx in ring]
            if not ((around[0] or around[4]) and (around[2] or around[6])):
                continue
            if all(around[::2]):
                continue
            # A diagonal attached to neither cardinal belongs to another
            # branch. Removing its center would disconnect the stroke.
            if any(around[i] and not (around[i - 1] or around[(i + 1) % 8]) for i in (1, 3, 5, 7)):
                continue
            mask[y, x] = False
    return mask


def linework(p):
    kind = p.is_kind
    ground = kind("floor brick")
    wall = kind("wall")
    plant = p.plant
    quiet = kind("runner plant flame")
    trim = kind("wall pillar arch stairs_up stairs_down workbench door altar vault layout")
    glow = p.is_mat(LIGHT) | (kind("grove") & p.is_mat("cap"))
    top = p.n[:, :, 2] > 0.72
    rank = np.select(
        [~p.live, ground, wall | kind("runner"), kind("flask candles tome kettle retort"), plant],
        [0, 1, 2, 4, 5],
        default=3,
    )
    contour = np.zeros((H, W), bool)
    crease = contour.copy()
    rim = contour.copy()
    warm = p.warm.copy()
    for delta in CARDINAL:

        def other(a, offset=delta):
            return shift(a, offset)

        step = p.depth - other(p.depth)
        different = p.part != other(p.part)
        separate = (p.owner != other(p.owner)) | (p.kind != other(p.kind))
        behind = (rank < other(rank)) | ((rank == other(rank)) & (step > 0))
        jump = (step > 0.105) & different
        boundary = (separate | jump) & behind & ~other(glow) & ~glow
        boundary &= ~(ground & other(ground) & (p.kind == other(p.kind)))
        boundary &= ~(plant & other(plant)) & ~(quiet & other(quiet) & ~separate)
        boundary &= ~(wall & other(wall) & (abs(step) < 0.09))
        # Preserve both bowl lips and the silhouette of each metal spike.
        waterline = other(p.is_mat("water")) & kind("fountain") & p.is_mat("lime ivory patina")
        spike = kind("passage") & other(p.is_mat("silver")) & ~p.is_mat("silver")
        boundary |= waterline | spike
        contour |= boundary
        warm[boundary] = other(p.warm)[boundary]

        # A single owner for each seam avoids double strokes on sloping faces.
        shared = ~separate & ~quiet & ~ground & ~glow & ~other(glow)
        turns = dot(p.n, other(p.n)) < 0.53
        lip = ~top & other(top) & turns & (abs(step) < 0.09)
        crease |= shared & lip & (trim | kind("stores chest fountain passage tome"))
        joint = different & (p.part > other(p.part))
        crease |= (
            shared
            & joint
            & kind("arch door pillar wall stairs_up stairs_down altar")
            & (
                p.is_mat("trim honey sand edge blue slate lime ivory nut oak")
                & other(p.is_mat("trim honey sand edge blue slate lime ivory nut oak"))
            )
        )
        crease |= shared & (step > 0.063) & different & trim
        crease |= (
            shared
            & kind("stores workbench chest")
            & ~p.is_mat("iron")
            & other(p.is_mat("iron"))
            & (step > 0.006)
        )
        crease |= shared & kind("fountain") & p.is_mat("lime") & other(p.is_mat("ivory edge patina"))
        crease |= plant & other(plant) & (step > 0.135) & different
        crease |= shared & ~different & turns & ~top & ~other(top) & (delta == (0, 1)) & trim
        rim |= (
            top
            & ~plant
            & ~ground
            & ~quiet
            & ~glow
            & ((other(~top) & turns & (abs(step) < 0.09)) | (step < -0.09))
        )
    contour = thin(contour)
    connected = np.zeros_like(contour)
    for delta in CARDINAL + ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        connected |= shift(contour, delta)
    contour &= connected
    neighbors = sum(shift(contour, dxy) for dxy in CARDINAL)
    crease &= ~contour & (neighbors < 2)
    crease = thin(crease)
    rim = thin(rim & ~crease & ~contour)
    print("Stroke pixels", contour.sum(), crease.sum(), rim.sum(), flush=True)
    return contour, crease, rim, warm


def paint(p, lines):
    contour, _, rim, warm = lines
    nz = p.n[:, :, 2]
    facing = dot(p.n, unit(np.array([0.48, -0.26, 0.88])))
    tones = facing + 0.53 * (p.ao - 0.85)
    band = np.digitize(tones, [0.17, 0.69])
    band[p.is_kind("brick")] = 1
    band[p.is_kind("floor") & (nz > 0.8)] = 2
    band[p.is_mat("basalt rock deep") & (nz < 0.5)] = 1
    band[p.is_mat(LIGHT + " pane brew")] = 2
    band[p.is_mat("water")] = 1
    band[p.is_kind("altar") & p.is_mat("ivory")] = 1
    rgb = RAMP[p.mat, band]
    # Compress the masonry's contrast so the silhouettes carry the detail.
    for name, color, amount in [("brick", "d4975e", 0.52), ("floor", "edaf68", 0.36)]:
        where = p.is_kind(name) & ~p.is_mat("basalt rock deep")
        avg = np.where(p.warm[:, :, None], color_bytes(color), color_bytes("91a9cd"))
        rgb[where] = rgb[where] * (1 - amount) + avg[where] * amount
    # Recessed brick courses are a single low-contrast step.
    for surface, gain in [(p.is_kind("brick"), 0.88), (p.is_kind("floor") & (nz > 0.9), 0.85)]:
        seam = np.zeros((H, W), bool)
        for offset in CARDINAL:
            seam |= surface & shift(surface, offset) & (p.part > shift(p.part, offset))
        rgb[thin(seam)] *= gain
    # Three inks for the canopy, with a local vote on tone only.
    tone = (
        nz
        + 0.28 * p.n[:, :, 0]
        + 0.33 * p.is_mat("leaf fern")
        - 0.29 * p.is_mat("fir shadow")
        + 0.72 * (p.ao - 0.73)
    )
    total, count = tone.copy(), np.ones_like(tone)
    for offset in CARDINAL:
        total += shift(tone * p.plant, offset)
        count += shift(p.plant, offset)
    tone = total / count
    rgb[p.plant] = np.array([color_bytes(c) for c in ("185449", "398944", "96ce49")])[
        np.digitize(tone[p.plant], [0.08, 0.91])
    ]
    # A leaf tip needs at least one neighbor in the same shade.
    for _ in range(2):
        votes = np.stack([shift(rgb, delta) for delta in CARDINAL])
        same = np.all(votes == rgb, axis=-1)
        lonely = p.plant & ~same.any(axis=0)
        for delta, colors in zip(CARDINAL, votes):
            fix = lonely & shift(p.plant, delta)
            rgb[fix] = colors[fix]
            lonely[fix] = False
    # Reweave the subpixel runner border on a true 2:1 diamond.
    cx, cy = p.project((2.75, -2.8, 0.066))
    dx, dy = abs(p.cols - cx), abs(p.rows - cy)
    radius = round(1.74 * 0.72 * 2**0.5 * p.pitch)
    rug = p.is_kind("runner")
    rgb[rug & (dy == (radius - dx) // 2)] = color_bytes("ffd883")
    rgb[rug & (dy == (radius - 5 - dx) // 2)] = color_bytes("ec8945")
    rgb[rug & (np.maximum(dx, 2 * dy) == 42)] = color_bytes("ef9242")
    rgb[rug & (np.maximum(dx, 2 * dy) == 34) & (np.minimum(dx, 2 * dy) < 10)] = color_bytes("ffd883")
    rgb[rim] = rgb[rim] * 1.16 + np.where(warm[rim, None], [12, 10, 6], [6, 13, 15])
    # Keep the highlights anchored to individual visible primitives.
    shiny = p.is_mat(GLASS + " gold silver water patina") & ~contour
    for part in np.unique(p.part[shiny]):
        rows, cols = np.where(shiny & (p.part == part))
        if len(rows) < 5:
            continue
        x, y = cols.mean() - cols.std() * 0.81, rows.mean() - rows.std() * 0.74
        nearest = np.argsort((cols - x) ** 2 + (rows - y) ** 2)[: 1 + int(len(rows) > 30)]
        rgb[rows[nearest], cols[nearest]] = [255, 255, 224]
    return byte(rgb)


def ink(rgb, lines):
    contour, crease, _, warm = lines
    dark = np.where(warm[:, :, None], color_bytes("23141d"), color_bytes("151b2e"))
    result = rgb.copy()
    result[crease] = 0.76 * dark[crease] + 0.24 * rgb[crease]
    result[contour] = dark[contour]
    return byte(result)


def emission(p, albedo):
    emissive = np.zeros_like(albedo, np.float32)
    for names, tint, gain in [
        ("fire ember hot", (255, 137, 29), 1),
        ("star", (255, 181, 61), 0.9),
        ("brew spore wisp", (39, 255, 113), 0.8),
        ("pane sky", (95, 239, 255), 0.48),
        ("water foam glint spray", (18, 205, 255), 0.52),
        ("cap", (63, 250, 174), 0.46),
        (GLASS, None, 0.48),
    ]:
        mask = p.is_mat(names)
        emissive[mask] = gain * (np.array(tint) if tint else albedo[mask])
    return byte(emissive)


def moonbeam(p):
    # Clip the shaft to the visible surface in camera space. Its bright ribs
    # follow the window mullions and diverge slightly on the way to the floor.
    start = (np.array([9.7, -0.26, 1.55]) - p.origin) @ p.rotation
    end = (np.array([9.32, -2.42, 0.01]) - p.origin) @ p.rotation
    axis = end - start
    u = (p.cols + 0.5 - W / 2) / p.pitch - start[0]
    v = (H / 2 - p.rows - 0.5) / p.pitch - start[1]
    length = np.linalg.norm(axis[:2])
    t = (axis[0] * u + axis[1] * v) / length**2
    cross = (axis[0] * v - axis[1] * u) / length / (0.31 + 0.23 * t.clip(0, 1))
    fade = np.clip((t + 0.05) * 7, 0, 1) * np.clip((1.14 - t) * 3, 0, 1)
    clip = np.clip((p.depth + start[2] + t * axis[2] + 0.28) * 2, 0, 1)
    light = sum(
        intensity * np.exp(-(((cross - center) / width) ** 2))
        for center, width, intensity in [
            (-0.75, 0.09, 0.45),
            (-0.43, 0.17, 0.73),
            (0, 0.26, 1),
            (0.49, 0.14, 0.52),
            (0, 0.95, 0.43),
        ]
    )
    return (fade * light * clip)[:, :, None] * [45, 92, 76]


def illuminate(p, albedo, emit):
    warm = p.warm[:, :, None]
    base = albedo.astype(np.float32)
    sky = unit(np.array([-0.58, 0.34, 1], np.float32))
    diffuse = np.maximum(0, dot(p.n, sky))
    direct = p.visibility(sky, 2.7, p.live & (diffuse > 0))
    key = diffuse * (0.22 + 0.78 * direct)
    ambient = np.where(warm, [0.75, 0.61, 0.62], [0.55, 0.64, 0.81])
    ambient += key[:, :, None] * np.where(warm, [0.24, 0.22, 0.13], [0.24, 0.29, 0.27])
    rgb = base * ambient + np.where(warm, [11, 4, 15], [6, 6, 18])
    rgb *= 0.66 + 0.34 * p.ao[:, :, None]
    # Positions and half-power distances are in the same world units as
    # the geometry. Restrict visibility queries to each light's influence.
    amber = (1, 0.61, 0.175)
    gold = (1, 0.68, 0.218)
    cyan = (0.18, 0.9, 1)
    lamps = [
        ((0.58, -1.39, 0.91), 1.29, 1.14, amber),
        ((0.37, -3.48, 1.48), 0.95, 1.11, amber),
        ((4.5, -0.36, 1.49), 1.06, 1.19, amber),
        ((2.21, -0.62, 0.87), 0.66, 0.56, gold),
        ((1.96, -1.8, 1.02), 0.54, 0.91, (0.095, 1, 0.49)),
        ((1.65, -1.83, 0.89), 0.32, 0.56, gold),
        ((0.53, -2.68, 0.88), 0.53, 0.72, gold),
        ((3.57, -3.35, 0.63), 0.68, 0.91, gold),
        ((3.13, -0.65, 0.42), 0.58, 0.85, gold),
        ((1.92, -3.165, 0.33), 0.21, 0.61, (1, 0.18, 0.26)),
        ((2.55, -3.64, 0.32), 0.24, 0.72, cyan),
        ((5.01, -3.08, 0.85), 1.04, 0.96, gold),
        ((6.32, -3.29, 1.34), 1.71, 0.56, (0.91, 0.74, 0.65)),
        ((9.7, -0.37, 1.46), 1.35, 0.72, (0.41, 1, 0.91)),
        ((9.49, -1.74, 0.94), 0.91, 0.47, cyan),
        ((9.57, -1.99, 0.4), 0.68, 0.38, cyan),
        ((10.59, -3.17, -0.15), 0.6, 1.17, cyan),
        ((10.72, -1.05, 0.98), 1.09, 1.2, (1, 0.47, 0.055)),
        ((10.31, -1.21, 0.47), 0.45, 0.97, amber),
        ((11.24, -1.25, 0.48), 0.51, 1.05, amber),
    ]
    light = np.zeros_like(base)
    for center, radius, power, color in lamps:
        v = np.array(center, np.float32) - p.pos
        dist = np.maximum(np.linalg.norm(v, axis=2), 0.001)
        falloff = np.maximum(0, 1 - (dist / (radius * 2.35)) ** 2) ** 2 / (
            1 + 0.6 * (dist / radius) ** 2
        )
        active = p.live & (falloff > 0.004)
        direction = v / dist[:, :, None]
        lambert = np.maximum(dot(p.n, direction), 0)
        vis = p.visibility(direction, dist - 0.022, active & (lambert > 0))
        strength = power * falloff * (0.16 + (0.2 + 0.8 * vis) * lambert)
        light += strength[:, :, None] * color
    # Pool and bars of light projected through the open doorway.
    x, y, z = np.moveaxis(p.pos, -1, 0)
    reach = np.maximum(0, x - 5.04)
    across = abs(y + 3.05 + reach * 0.17)
    door = np.clip((0.48 + reach * 0.18 - across) * 18, 0, 1) * np.exp(-0.88 * reach**2)
    spill = (door * (x > 5.08) * (z < 0.055))[:, :, None]
    light += spill * [0.76, 0.33, 0.015]
    moon = np.exp(-(((x - 9.22) / 0.84) ** 2) - ((y + 2.19) / 1.18) ** 2)
    light += (moon * (z < 0.37))[:, :, None] * [0.19, 0.49, 0.54]
    light[p.is_kind("fountain plant altar")] *= 0.71
    rgb += (base * 0.72 + 41) * light * (0.73 + 0.27 * p.ao[:, :, None])
    rgb = rgb * (1 - spill * [0.02, 0.08, 0.47]) + spill * [49, 31, 0]
    # Retain a warm reflection in the pale altar stone.
    altar = p.is_kind("altar") & ~p.is_mat("velvet gold star")
    rgb[altar] *= [1.05, 0.92, 0.77]
    # Soft shoulder keeps highlights colorful instead of clipping every
    # warm surface to white. Self-lit pixels retain their original hue.
    excess = np.maximum(rgb - 210, 0)
    rgb = np.minimum(rgb, 210) + 49 * (1 - np.exp(-excess / 49))
    rgb = np.maximum(rgb, base * (0.22 + emit.max(axis=2, keepdims=True) / 280))
    rgb[p.is_mat("fire hot star spray foam glint")] = base[p.is_mat("fire hot star spray foam glint")]
    rgb[~p.live] = [44, 41, 73]
    shaft = moonbeam(p)
    shaft[p.is_kind("fountain plant")] *= 0.35
    rgb += shaft
    source = emit.astype(np.float32)
    bloom = sum(d.blur(source, r) * gain for r, gain in [(2, 0.43), (6, 0.46), (15, 0.52)])
    # Very small flames still need a halo wider than their physical emitter.
    for pos, size, tint in [
        ((0.4, -1.39, 0.87), 23, (98, 43, 8)),
        ((0.31, -3.48, 1.48), 16, (102, 54, 12)),
        ((4.5, -0.31, 1.48), 16, (102, 54, 12)),
        ((1.96, -1.79, 0.93), 11, (7, 101, 47)),
        ((10.33, -0.92, 0.86), 13, (112, 52, 8)),
        ((11.12, -0.92, 0.86), 13, (112, 52, 8)),
        ((9.49, -1.74, 0.94), 14, (7, 32, 42)),
    ]:
        u, v = p.project(pos)
        bloom += np.exp(-((p.cols - u) ** 2 + (p.rows - v) ** 2) / size**2)[:, :, None] * tint
    rgb += bloom * np.maximum(0.18, 1 - rgb / 315)
    rgb[p.is_mat("silver")] = np.maximum(
        rgb[p.is_mat("silver")], base[p.is_mat("silver")] * [0.77, 0.82, 1]
    )
    # Keep the gold thread and silver glints visible in cooler shadows.
    glint = (base[:, :, 0] == 255) & (base[:, :, 1] == 255) & (base[:, :, 2] == 224)
    rgb[glint] = base[glint]
    # Keep reflective pools and colored glass saturated under bloom.
    for names, weight in [("water", 0.76), (GLASS, 0.58), ("brew", 0.83), ("star gold", 0.32)]:
        mask = p.is_mat(names)
        rgb[mask] = (1 - weight) * rgb[mask] + weight * base[mask]
    rgb[p.plant] = 0.46 * base[p.plant] + 0.54 * rgb[p.plant]
    # Occluded floor samples define the hard, directional pool shadows.
    floor = p.is_kind("floor runner") & (p.n[:, :, 2] > 0.9)
    rgb[floor & ~direct] *= [0.84, 0.81, 0.89]
    return byte(rgb)


def motes(p, rgb, lines):
    # Scatter sparingly in illuminated air. The point sources stay off
    # silhouettes and always land on an integer pixel center.
    contour, crease, _, _ = lines
    safe = p.live & ~contour & ~crease & ~p.plant
    for offset in CARDINAL:
        safe &= ~shift(contour | crease, offset)
    rng = Random(112)
    result = rgb.astype(np.float32)
    for pos, radius, count, color in [
        ((0.53, -1.5, 1.04), 32, 9, (255, 230, 144)),
        ((0.42, -3.51, 1.4), 21, 5, (255, 235, 167)),
        ((4.5, -0.42, 1.5), 21, 5, (255, 235, 167)),
        ((2.03, -1.75, 1.11), 15, 5, (213, 255, 148)),
        ((5.38, -3.29, 0.66), 27, 6, (255, 221, 131)),
        ((9.43, -1.59, 1.17), 49, 18, (176, 255, 246)),
        ((10.71, -1.11, 0.96), 26, 7, (255, 219, 121)),
    ]:
        x0, y0 = p.project(pos)
        for j in range(count):
            x, y = x0 + rng.randint(-radius, radius), y0 + rng.randint(-radius, radius)
            if not safe[y, x]:
                continue
            tint = np.array(color)
            intensity = rng.uniform(0.45, 0.91)
            kernel = np.arange(-5, 6) ** 2
            halo = np.exp(-(kernel[:, None] + kernel[None, :]) / 10)
            result[y - 5 : y + 6, x - 5 : x + 6] += halo[:, :, None] * tint * 0.23 * intensity
            result[y, x] = np.maximum(result[y, x], tint * intensity + 40)
            if j % 7 == 0:
                for dy, dx in CARDINAL:
                    result[y + dy, x + dx] += tint * 0.31
                result[y, x] = [255, 255, 236]
    return byte(result)


def main():
    geo = Geometry()
    geo.build()
    p = Plate(geo)
    lines = linework(p)
    albedo = paint(p, lines)
    emit = emission(p, albedo)
    base = ink(albedo, lines)
    lit = ink(motes(p, illuminate(p, albedo, emit), lines), lines)
    outline = lines[0]
    if not np.array_equal(base[outline], lit[outline]):
        raise ValueError("Lighting altered the silhouette")
    if np.any(outline & shift(outline, (1, 0)) & shift(outline, (0, 1)) & shift(outline, (1, 1))):
        raise ValueError("Found a solid two-pixel outline block")
    if not np.isfinite(p.depth).all() or np.ptp(p.ao) < 0.1 or not emit.any():
        raise ValueError("Missing lighting inputs")
    for name, pixels in [("1x", base), ("normal_1x", p.packed), ("emissive_1x", emit)]:
        d.png(OUT / f"pixel_v2_{name}.png", pixels)
    crops = []
    for name, plate in [("base", base), ("lit", lit)]:
        full = plate.repeat(2, 0).repeat(2, 1)
        d.png(OUT / f"pixel_v2_{name}.png", full)
        crops.append(full[50:850, 450:1250])
    d.png(OUT / "pixel_v2_zoom.png", np.hstack(crops))
    print("Pixel plates ready", flush=True)


if __name__ == "__main__":
    main()
