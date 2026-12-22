"""Use the unmodified libnh build in a disposable tree, keeping level1 read-only."""

import json
import shutil
import subprocess
import tempfile
from collections import defaultdict
from hashlib import blake2s
from math import hypot
from pathlib import Path
from random import Random

from atlas_v8 import CROP, DOORS, ROOT, SEED, SIDES, SOIL, H, W, project


def level(whole):
    if not whole:
        return json.loads((ROOT / "level1.json").read_text())
    with tempfile.TemporaryDirectory(prefix="xian8_") as tmp:
        root = Path(tmp)
        work = root / "shots" / "nh-map"
        work.mkdir(parents=True)
        (root / "repos").symlink_to(ROOT.parents[1] / "repos", target_is_directory=True)
        for name in ("build.sh", "driver.c", "export.py"):
            shutil.copyfile(ROOT / name, work / name)
        subprocess.run(["bash", "build.sh", str(SEED)], cwd=work, check=True)
        data = json.loads((work / "level1.json").read_text())
        assert data["seed"] == SEED and len(data["cells"]) == 80 * 21
        return data


def roll(seed, x, y, stream):
    value = blake2s(f"{seed}/{x}/{y}/{stream}".encode(), digest_size=4)
    return int.from_bytes(value.digest(), "little")


def finish(meta, cell):
    materials = meta["room_materials"]
    if "room" not in cell:
        return materials["default"]
    return materials["room_modulo_3"][cell["room"] % 3]


def choose(meta, cell, seed):
    key = cell["terrain"]
    group = meta["terrain_map"][key]
    option = (
        finish(meta, cell)
        if key.startswith("room_")
        else cell.get("orientation", "default")
    )
    choices = group[option]
    return choices[roll(seed, cell["x"], cell["y"], "variant") % len(choices)]


class Layout:
    def __init__(self, meta, data, whole):
        self.meta = meta
        self.seed = data["seed"]
        self.whole = whole
        l, t, r, b = (0, 0, 79, 20) if whole else CROP
        self.cells = {
            (c["x"] - l, c["y"] - t): c
            for c in data["cells"]
            if l <= c["x"] <= r and t <= c["y"] <= b
        }
        self.terrain = {}
        self.items = []
        self.lights = []
        self.rooms = defaultdict(list)
        self.lanterns = []
        if not whole:
            # Extend the rock bank beyond the camera, including offscreen casters.
            for y in range(-9, 26):
                for x in range(-9, 26):
                    u, v = project(x, y)
                    if -165 < u < 965 and -140 < v < 690:
                        self.cells.setdefault(
                            (x, y), {"x": x + l, "y": y + t, "terrain": "stone"}
                        )
        for (x, y), c in self.cells.items():
            uid = choose(meta, c, self.seed)
            self.terrain[x, y] = uid
            m = meta["modules"][uid]
            if "underlay" in m:
                self.put(choose(meta, dict(c, terrain=m["underlay"]), self.seed), x, y)
            self.put(uid, x, y)
            if "attachment" in m:
                self.put(m["attachment"], x, y)
            if c["terrain"] == "room_lit":
                self.rooms[c.get("room")].append((x, y))
        self.garden()
        self.decorate()
        self.lamps()

    def put(self, uid, x, y, z=0):
        m = self.meta["modules"][uid]
        phase = 0
        if "wind" in m.get("animation", []):
            jitter = roll(self.seed, x, y, "wind") % 5 - 2
            phase = round(-project(x, y)[0] * 36 / 312) + jitter
        self.items.append((uid, x, y, z, phase))
        if "light" in m:
            lamp = m["light"]
            pos = [a + b for a, b in zip((x, y, z), lamp["offset"])]
            self.lights.append(dict(lamp, position=pos))

    def kind(self, x, y):
        return self.cells.get((x, y), {}).get("terrain", "stone")

    def rear(self, x, y, axis):
        dx, dy = (0, 1) if axis == "EW" else (1, 0)
        # Follow the connected arms, stopping at doors and corners. V7
        # uses low parapets on short masonry runs and on the near side.
        points = [(x, y)]
        for sign in (-1, 1):
            a, b = x, y
            side = axis[int(sign < 0)] if axis == "EW" else axis[int(sign > 0)]
            while side in self.cells[a, b].get("orientation", ""):
                a, b = a + sign * dy, b + sign * dx
                if self.kind(a, b) != "wall":
                    break
                points.append((a, b))
        length = (
            sum(len(set(axis) & set(self.cells[pt]["orientation"])) for pt in points)
            / 2
        )
        if length <= 2.51 and finish(self.meta, self.cells[x, y]) != "timber":
            return False
        return any(
            self.kind(a + dx, b + dy) not in ("stone", "corridor", "wall", *DOORS)
            for a, b in points
        )

    def lantern(self, x, y, z):
        u, v = project(x, y, z)
        if all(hypot(u - a, v - b) > 105 for a, b in self.lanterns):
            self.put("stone_lamp", x, y, z)
            self.lanterns.append((u, v))

    def decorate(self):
        cabinets = set()
        for (x, y), c in self.cells.items():
            rng = Random(roll(self.seed, x, y, "room"))
            kind = c["terrain"]
            timber = finish(self.meta, c) == "timber"
            if kind == "wall":
                axes = [
                    axis
                    for axis in ("EW", "NS")
                    if set(axis).intersection(c["orientation"])
                    and self.rear(x, y, axis)
                ]
                if len(axes) == 2 and c["orientation"] == "ES":
                    self.put("corner_timber" if timber else "corner_plaster", x, y)
                    continue
                for axis in ("EW", "NS"):
                    if not set(axis).intersection(c["orientation"]):
                        continue
                    if axis in axes:
                        style = "timber" if timber else "plaster"
                        self.put(f"facade_{style}_{axis.lower()}", x, y)
                        if (
                            axis == "EW"
                            and timber
                            and c["orientation"] == axis
                            and self.kind(x + 1, y) == "wall"
                            and c.get("room") not in cabinets
                        ):
                            self.put("apothecary", x + 0.48, y + 0.426)
                            cabinets.add(c.get("room"))
                    elif timber and axis == c["orientation"]:
                        self.put("rail_" + axis.lower(), x, y)
                if (
                    not timber
                    and c["orientation"] in ("EW", "NS")
                    and not self.rear(x, y, c["orientation"])
                    and rng.random() < 0.15
                ):
                    self.lantern(x, y, 0.448)
            if kind.startswith("room"):
                if c.get("trap_glyph"):
                    self.put("flagstone", x, y)
                if c.get("object_glyph"):
                    height = 0.071 if c.get("trap_glyph") else 0
                    item = ("crate", "jar_clay", "basket")[(x + 2 * y) % 3]
                    self.put(item, x - 0.07, y - 0.04, height)
                    if item == "jar_clay":
                        self.put("jar_jade", x + 0.21, y + 0.17, height)
                elif rng.random() < 0.04:
                    self.put("litter", x, y)
                elif (
                    not timber
                    and (self.kind(x - 1, y) == "wall" or self.kind(x, y - 1) == "wall")
                    and rng.random() < 0.36
                ):
                    self.put(
                        rng.choice(["flowers_pink", "flowers_white", "fern"]),
                        x - 0.22,
                        y - 0.23,
                    )
            if kind == "corridor" and rng.random() < 0.32:
                self.put("litter", x + 0.32, y - 0.29, 0.018)

    def grove(self):
        # Use projected walkable centers to protect paths and stair landings
        # from tall foreground crowns. Ground scatter remains in world units.
        walk = [
            project(x, y)
            for x, y in self.cells
            if self.kind(x, y) not in ("stone", "wall")
        ]
        sites = []
        for x, y in self.cells:
            if self.kind(x, y) != "stone":
                continue
            u, v = project(x, y, SOIL)
            if not self.whole and not (-80 < u < W + 80 and 0 < v < H + 150):
                continue
            if any(abs(u - a) < 51 and -14 < v - b < 101 for a, b in walk):
                continue
            sites.append((x, y, u, v))
        plants = {}
        occupied = []

        def reserve(site, name):
            x, y, u, v = site
            plants[x, y] = name
            occupied.append((u, v, name))

        if not self.whole and sites:
            # Favor a solitary red crown low in the view, in the clearing
            # below the trail. The score depends only on viewport and terrain.
            focal = min(sites, key=lambda p: hypot(p[2] - W * 0.46, p[3] - H * 0.97))
            reserve(focal, "maple")
        # Slender canes fit into gaps along the corridor banks.
        banks = []
        for x, y in self.cells:
            if self.kind(x, y) != "stone":
                continue
            if not any(
                self.kind(x + dx, y + dy) == "corridor" for dx, dy in SIDES.values()
            ):
                continue
            u, v = project(x, y, SOIL)
            if any(abs(u - a) < 33 and -1 < v - b < 98 for a, b in walk):
                continue
            banks.append((x, y, u, v))

        def bank_score(p):
            x, y = p[:2]
            bend = sum(self.kind(x + a, y + b) == "corridor" for a, b in SIDES.values())
            return -bend, roll(self.seed, x, y, "reeds")

        for site in sorted(banks, key=bank_score):
            _, _, u, v = site
            if all(
                hypot(u - a, v - b) > (221 if k == "bamboo" else 93)
                for a, b, k in occupied
            ):
                reserve(site, "bamboo")
        for site in sorted(sites, key=lambda p: roll(self.seed, *p[:2], "grove")):
            x, y, u, v = site
            if any(
                abs(a - u) < (76 if k == "bamboo" else 108) and abs(b - v) < 111
                for a, b, k in occupied
            ):
                continue
            rng = Random(roll(self.seed, x, y, "species"))
            if rng.random() > 0.38:
                continue
            name = rng.choice(["pine", "pine", "pine_small", "ginkgo", "maple"])
            if name == "maple" and any(
                k == "maple" and abs(a - u) < 420 for a, b, k in occupied
            ):
                name = "pine_small"
            if name in ("pine", "maple", "pine_small") and any(
                abs(u - a) < 77 and 0 < v - b < 143 for a, b in walk
            ):
                name = "ginkgo"
            if name == "ginkgo" and any(
                k == "ginkgo" and hypot(a - u, b - v) < 165 for a, b, k in occupied
            ):
                continue
            reserve(site, name)
        for site in sorted(sites, key=lambda p: roll(self.seed, *p[:2], "canes")):
            x, y, u, v = site
            if any(
                hypot(u - a, v - b) < (240 if k == "bamboo" else 82)
                for a, b, k in occupied
            ):
                continue
            reserve(site, "bamboo")
        return plants

    def tree_site(self, x, y, tree):
        # Keep the full animated canopy clear of nearby walls and doors.
        # Prefer the cell center, then move the root within its own bank.
        w, h = self.meta["modules"][tree]["footprint"]
        near = [
            (i, j)
            for i in range(-2, 3)
            for j in range(-2, 3)
            if self.kind(x + i, y + j) in ("wall", *DOORS)
        ]
        for dx, dy in ((0, 0), (-0.45, 0), (0.45, 0), (0, -0.45), (0, 0.45)):
            if all(
                abs(dx - i) >= w / 2 + 0.32 or abs(dy - j) >= h / 2 + 0.32
                for i, j in near
            ):
                return x + dx, y + dy
        return None

    def garden(self):
        trees = self.grove()
        for (x, y), c in self.cells.items():
            if c["terrain"] != "stone":
                continue
            rng = Random(roll(self.seed, x, y, "garden"))
            variant = self.terrain[x, y]
            site = self.tree_site(x, y, trees[x, y]) if (x, y) in trees else None
            if site:
                # Let the trunk emerge from the outcrop instead of burying its forks.
                height = {"stone_2": 0.11, "stone_3": 0.24}.get(variant, 0)
                self.put(trees[x, y], *site, SOIL + (height if site == (x, y) else 0))
            elif variant in ("stone_0", "stone_1"):
                if (
                    any(self.kind(x + a, y + b) == "wall" for a, b in SIDES.values())
                    and rng.random() < 0.14
                ):
                    self.lantern(x, y, SOIL)
                elif rng.random() < 0.69:
                    self.put(
                        rng.choice(["jade", "box", "garden_rock", "box"]),
                        x + 0.06,
                        y + 0.04,
                        SOIL,
                    )
            for dx, dy in [(-0.32, 0.25), (0.27, 0.28), (0.28, -0.29), (-0.24, -0.285)]:
                if rng.random() < 0.61:
                    item = rng.choice(
                        [
                            "grass",
                            "grass_small",
                            "grass",
                            "fern",
                            "herb",
                            "fern",
                            "grass_small",
                            "gravel",
                            "herb",
                            "fern",
                            "grass",
                            "grass",
                            "herb",
                            "flowers_lily",
                            "flowers_red",
                            "flowers_pink",
                            "flowers_white",
                        ]
                    )
                    self.put(
                        item,
                        x + dx + rng.uniform(-0.09, 0.09),
                        y + dy + rng.uniform(-0.08, 0.08),
                        SOIL,
                    )

    def lamps(self):
        if not self.whole:
            # Only the prescribed validation rig has fixed positions.
            self.put("paper_lamp_ew", 3, 7, -0.042)
            self.put("paper_lamp_ns", 11, 2)
            self.put("candle", 6, 11, 0.448)
        for cells in self.rooms.values():
            top = min(y for x, y in cells)
            left = min(x for x, y in cells)
            mid = sum(x for x, y in cells) / len(cells)
            if self.whole:
                mounts = {
                    (x, y): uid
                    for uid, x, y, _, _ in self.items
                    if uid.startswith("facade_")
                }
                candidates = [
                    (x, y - 1)
                    for x, y in cells
                    if mounts.get((x, y - 1), "").endswith("_ew")
                ]
                if candidates:
                    x, y = min(candidates, key=lambda p: abs(p[0] - mid))
                    offset = -0.042 if "timber" in mounts[x, y] else -0.448
                    self.put("paper_lamp_ew", x, y, offset)
                else:
                    west = [
                        (x - 1, y)
                        for x, y in cells
                        if mounts.get((x - 1, y), "").endswith("_ns")
                    ]
                    if west:
                        self.put("paper_lamp_ns", *west[len(west) // 2])
                    else:
                        self.put("candle", *cells[0])
            if not self.whole and finish(self.meta, self.cells[cells[0]]) == "earth":
                # Match the cloud height in v7 while anchoring it to the room.
                self.put("mist", max(left, mid) + 1.50, top + 1.96)
