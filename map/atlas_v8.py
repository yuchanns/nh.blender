"""Shared native texel layout, projection and atlas packing. No Blender dependencies."""

import json
from math import sqrt
from pathlib import Path

import numpy as np
try:
    from PIL import Image
except ImportError:
    Image = None

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "arch"
CROP = (59, 3, 77, 15)
W, H = 800, 450
N, FPS = 36, 12
CX, CY, HALF = 7.15, 6.59, 35.5
RISE = HALF * sqrt(1.5)
UNIT = 1 / 8192
ZERO = 32768
PIXEL = np.dtype(
    [("albedo", "u1", 4), ("normal", "u1", 3), ("height", "<u2"), ("emission", "u1", 3)]
)


def project(x, y, z=0):
    return W / 2 + HALF * (x - CX - y + CY), H / 2 + HALF / 2 * (
        x - CX + y - CY
    ) - RISE * z


def unproject(u, v, z):
    a = (u - W / 2) / (2 * HALF)
    b = (v - H / 2 + RISE * z) / HALF
    return CX + b + a, CY + b - a


def encode(rgb, normal, z, emission=0):
    height = np.rint(z / UNIT) + ZERO
    assert ((height > 0) & (height < 65536)).all(), (height.min(), height.max())
    result = np.zeros(height.shape, PIXEL)
    result["albedo"][..., :3] = np.clip(np.rint(rgb), 0, 255)
    result["albedo"][..., 3] = 255
    result["normal"] = np.rint(np.clip((normal + 1) * 127.5, 0, 255))
    result["height"] = height
    result["emission"] = np.clip(np.rint(emission), 0, 255)
    return result


def coverage(pixels):
    return pixels["albedo"][..., 3] != 0


def load(folder):
    manifest = json.loads((folder / "xian8_atlas.json").read_text())
    atlas = np.empty(manifest["size"][::-1], PIXEL)
    for key, filename in manifest["buffers"].items():
        with Image.open(folder / filename) as im:
            assert im.mode == {"albedo": "RGBA", "height": "I;16"}.get(key, "RGB")
            assert im.size == tuple(manifest["size"])
            atlas[key] = np.asarray(im)
    return manifest, atlas


def frames(atlas, module):
    for x, y, w, h in module["rects"]:
        yield atlas[y : y + h, x : x + w]


# Order and spelling are the glyph_to_cmap ordering in driver.c.
JOINTS = {
    "NS": "vwall",
    "EW": "hwall",
    "ES": "tlcorn",
    "WS": "trcorn",
    "EN": "blcorn",
    "WN": "brcorn",
    "NESW": "crwall",
    "NEW": "tuwall",
    "SEW": "tdwall",
    "NSW": "tlwall",
    "NSE": "trwall",
}
SIDES = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
DOORS = ("doorway", "broken_door", "open_door", "closed_door")
SOIL = -0.46
REVIEW = Path("/private/tmp/xian8_review_r2")
SEED = 7319


def phase_origin(phase):
    # Preserve the exact fractional part of the reference camera at the origin.
    u, v = project(phase, 0)
    return u % 1, v % 1


def sampling(module, phase):
    return module["phases"][str(phase)] if phase and "phases" in module else module


class Library:
    def __init__(self):
        self.tiles = []
        self.modules = {}
        self.lookup = {}

    def add(
        self, uid, samples, *, terrain=None, orientation=None, footprint=(1, 1), **props
    ):
        assert uid not in self.modules
        count = len(samples[0][1])
        assert count in (1, N) and len(samples) in (1, 4)
        m = dict(
            id=uid,
            height_scale=UNIT,
            height_zero=ZERO,
            footprint=footprint,
            frame_count=count,
            fps=FPS if count > 1 else 0,
            **props,
        )
        if terrain:
            m["terrain"] = terrain
            mapping = self.lookup.setdefault(terrain, {})
            key = orientation or props.get("room_material", "default")
            mapping.setdefault(key, []).append(uid)
            if orientation:
                m["orientation"] = orientation
            m["edges"] = {
                face: "bank"
                if terrain == "stone"
                else "joint"
                if orientation and face in orientation
                else "ground"
                for face in SIDES
            }
        else:
            m.setdefault("prop", uid)
            m["edges"] = {face: "overlay" for face in SIDES}
        self.modules[uid] = m
        for phase, (anchor, pixels) in enumerate(samples):
            assert pixels.dtype == PIXEL and pixels.ndim == 3 and len(pixels) == count
            rows, cols = np.where(coverage(pixels).any(axis=0))
            left, top = int(cols.min()), int(rows.min())
            data = pixels[:, top : rows.max() + 1, left : cols.max() + 1].copy()
            target = (
                m
                if phase == 0
                else m.setdefault("phases", {}).setdefault(str(phase), {})
            )
            target["anchor"] = [round(anchor[0] - left, 7), round(anchor[1] - top, 7)]
            target["rects"] = []
            self.tiles.append((target, data))

    def save(self, folder, sun_direction):
        width = 2048
        x = y = 1
        row_height = 0
        for sample, poses in sorted(self.tiles, key=lambda item: -item[1].shape[1]):
            _, h, w = poses.shape
            assert w + 2 <= width
            shared = {}
            for frame in poses:
                key = frame.tobytes()
                if key not in shared:
                    if x + w + 1 > width:
                        x, y = 1, y + row_height + 2
                        row_height = 0
                    shared[key] = [x, y, w, h]
                    x += w + 2
                    row_height = max(row_height, h)
                sample["rects"].append(shared[key])
        height = y + row_height + 1
        atlas = np.zeros((height, width), PIXEL)
        for sample, poses in self.tiles:
            for (x, y, w, h), frame in zip(sample["rects"], poses):
                atlas[y : y + h, x : x + w] = frame
        files = {k: f"xian8_atlas_{k}.png" for k in PIXEL.names}
        folder.mkdir(parents=True, exist_ok=True)
        for channel, filename in files.items():
            Image.fromarray(np.ascontiguousarray(atlas[channel])).save(
                folder / filename
            )
        self.lookup["room_dark"] = self.lookup["room_lit"]
        manifest = {
            "version": 8,
            "revision": 2,
            "size": [width, height],
            "buffers": files,
            "fps": FPS,
            "loop_frames": N,
            "projection": {
                "type": "orthographic",
                "native_size": [W, H],
                "crop": CROP,
                "center": [CX, CY],
                "east": [HALF, HALF / 2],
                "south": [-HALF, HALF / 2],
                "up": [0, -RISE],
                "axes": "X east, Y south, Z up in cell units. The crop origin is absolute cell (59,3). For a full map use absolute X,Y and translate the viewport by integer pixels.",
                "forward": "Let X,Y be relative to the selected level origin. U=400+35.5*((X-7.15)-(Y-6.59)), V=225+17.75*((X-7.15)+(Y-6.59))+up[1]*Z.",
                "sampling": "Use phase=(X+Y) mod 4 on the integer grid. Phase 0 uses anchor and rects at module level. For 1..3 use phases[str(phase)] when present. These are single center samples of identical geometry at the four subpixel alignments, independent of variant and time. No interpolation.",
                "placement": "A is the ground center XYZ of the instance including any prop offset. Rects are [left,top,width,height]. Blit at B=round(project(A)-anchor). Terrain lands exactly. Snap free props to integer pixels. Anchor is measured from the top left corner of the rect.",
                "inverse": "For zero-based local texel i,j, z=(height_u16-height_zero)*height_scale. Let (u,v)=B+(i+0.5,j+0.5)-project(A), equal to (i+0.5,j+0.5)-anchor for grid samples. a=u/71, b=(v-up[1]*z)/35.5. World XYZ=A+(b+a,b-a,z). Add the chosen level origin, (59,3,0) for the crop or (0,0,0) for a full map, to obtain absolute level coordinates.",
                "depth": "At a common screen pixel larger world Z wins. For ties the later instance wins in stable terrain, attachment and scenery order. Mist blends last without depth writes.",
            },
            "height_zero": ZERO,
            "height_scale": UNIT,
            "soil_z": SOIL,
            "height_format": "R16 unsigned raw. 32768 represents the walkable floor. Zero is reserved for uncovered texels.",
            "normal": "RGB8 data. Normalize(2*rgb/255-1) in grid axes.",
            "albedo": "Unlit display RGB8 with binary coverage in A. Transparent samples are zero in every buffer.",
            "emission": "Additive display RGB8, black on non-emitters.",
            "footprint": "Width and depth in cells about the ground anchor. Terrain occupies one cell. Props can overhang. Mount heights are local.",
            "animation": "Index rects by tick modulo frame_count at 12 fps. Tick 36 repeats tick 0. Identical poses may share a rect. Use the same rect for all four channels.",
            "sun": {
                "direction": sun_direction,
                "color": [0.473, 0.43, 0.286],
                "ambient": [0.773, 0.782, 0.891],
            },
            "point_lights": "Add light.offset to instance XYZ. Multiply strength by gains[tick%36].",
            "selection": "Look up terrain, then orientation for walls and gates, room material for room_lit/room_dark, default otherwise. Pick any listed id by cell hash. Render underlay first where specified. Optional facade props mount on rear walls along matching axes.",
            "room_materials": {
                "room_modulo_3": ["timber", "stone", "earth"],
                "default": "stone",
                "lighting": "room_dark and room_lit share unlit surfaces.",
            },
            "variant_hash": "Use the little-endian integer of BLAKE2s with digest_size 4 of ASCII seed/x/y/variant (absolute decimal coordinates) modulo the selected list length.",
            "mounts": {
                "wall": "All sockets share the rail profile. Add aligned facade bays for rear walls. Use corner_timber or corner_plaster at a rear ES turn. Short masonry runs up to 2.51 cells retain low rails. Use aligned rail props for timber fronts.",
                "attachments": "Place the underlay at the same grid origin with the room material. The optional attachment shares the ground anchor and alignment. Lotus is registered to the height of the fountain pool.",
                "lamps": "Paper lamps hang from the wall origin. The candle sits on a post at Z=0.448. The stone lamp stands on the supporting ground or post.",
                "reference": "shots/nh-map/level_v8.py defines the deterministic assembly and scatter rules.",
            },
            "terrain_map": self.lookup,
            "wall_joints": JOINTS,
            "compatible_edges": {
                "ground": ["ground", "bank", "overlay"],
                "joint": ["joint", "bank", "overlay"],
                "bank": ["ground", "bank", "joint", "overlay"],
                "overlay": ["ground", "joint", "bank", "overlay"],
            },
            "edge_rules": "Test opposite edges. Joint connects to a wall arm or door jamb and can terminate at a bank. Ground is continuous across all other edges including the exposed stone bank. Props do not consume edges.",
            "modules": self.modules,
        }
        (folder / "xian8_atlas.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False, default=lambda v: v.item())
            + "\n"
        )
        print(
            "Packed", width, height, len(self.modules), "canonical modules", flush=True
        )
