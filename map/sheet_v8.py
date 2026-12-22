"""Contact sheet of the first pose of every module, with native bitmap labels."""

from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atlas_v8 import coverage, frames

WIDTH = 2250
MARGIN = 16
GAP = 6
FONT = "/System/Library/Fonts/Menlo.ttc"
GROUPS = [
    "Doors, stairs & spring",
    "Scenery & lamps",
    "Trees, bamboo & mist",
    "Wall joints, facades & rails",
    "Room floors & corridors",
    "Shrubs & flowers",
    "Ground cover",
    "Rock & soil",
]


def category(m):
    kind = m.get("terrain")
    if kind:
        return {"stone": 7, "wall": 3, "corridor": 4, "room_lit": 4}.get(kind, 0)
    prop = m["prop"]
    if prop.startswith(("facade_", "corner_", "rail_")):
        return 3
    if prop in ("pine", "maple", "ginkgo", "bamboo", "mist"):
        return 2
    if prop.startswith("flowers") or prop in ("jade", "box"):
        return 5
    if prop in ("grass", "fern", "herb", "gravel", "litter"):
        return 6
    return 1


def layout(manifest):
    groups = defaultdict(list)
    for m in manifest["modules"].values():
        groups[category(m)].append(m)
    y = 64
    for number, title in enumerate(GROUPS):
        row = sorted(groups[number], key=lambda m: (-m["rects"][0][3], m["id"]))
        yield MARGIN, y, 0, 0, f"{number + 1:02}   {title.upper()}    /    {len(row)}"
        x, y, bottom = MARGIN, y + 24, y + 24
        for m in row:
            _, _, w, h = m["rects"][0]
            pitch = max(w + 2, 25, (len(m["id"]) * 6 + 27 + 3) // 4)
            width = 4 * pitch + 4
            if x + width > WIDTH - MARGIN:
                x, y = MARGIN, bottom + GAP
            yield x, y, pitch, h, m
            bottom = max(bottom, y + h + 26)
            x += width + GAP
        y = bottom + 10


def draw_sheet(manifest, atlas):
    boxes = list(layout(manifest))
    height = max(y + h + 26 for _, y, _, h, _ in boxes) + MARGIN
    image = Image.new("RGB", (WIDTH, height), "#0e1622")
    draw = ImageDraw.Draw(image)
    draw.fontmode = "1"
    tiny = ImageFont.truetype(FONT, 9)
    sub = ImageFont.truetype(FONT, 11)
    heading = ImageFont.truetype(FONT, 18)
    draw.text(
        (MARGIN, 8), "XIAN 08    /    MATERIAL ATLAS", font=heading, fill="#f2e9d6"
    )
    draw.text(
        (MARGIN, 36),
        f"{len(manifest['modules'])} MODULES    FRAME 00    2X NEAREST    A / ALBEDO    N / WORLD NORMAL    Z / HEIGHT -1.5 TO +3.5 CELLS    E / ADDITIVE EMISSION",
        font=sub,
        fill="#97afbf",
    )
    for x, y, pitch, h, m in boxes:
        if not pitch:
            draw.line((x, y, WIDTH - MARGIN, y), fill="#385062")
            draw.text((x, y + 5), m, font=sub, fill="#8bdabf")
            continue
        w = 4 * pitch + 4
        draw.rectangle((x, y, x + w - 1, y + h + 25), fill="#1d2a39")
        draw.text((x + 4, y + 1), m["id"], font=tiny, fill="#f5efda")
        if m["frame_count"] > 1:
            draw.text((x + w - 20, y + 1), "36f", font=tiny, fill="#f6bb78")
        frame = next(frames(atlas, m))
        z = (frame["height"].astype(float) - manifest["height_zero"]) * manifest[
            "height_scale"
        ]
        shade = np.clip((z + 1.5) * 255 / 5, 0, 255).astype(np.uint8)
        channels = [
            frame["albedo"][..., :3],
            frame["normal"],
            np.repeat(shade[..., None], 3, axis=2),
            frame["emission"],
        ]
        rows, cols = np.indices((h, pitch - 2))
        board = np.where(
            ((rows // 5 + cols // 5) % 2)[..., None], [40, 56, 71], [47, 63, 78]
        ).astype(np.uint8)
        pad = (pitch - 2 - frame.shape[1]) // 2
        live = coverage(frame)
        for i, (label, channel) in enumerate(
            zip(("ALBEDO", "NORMAL", "HEIGHT", "EMIT"), channels)
        ):
            tile = board.copy()
            tile[:, pad : pad + frame.shape[1]][live] = channel[live]
            left = x + 3 + i * pitch
            image.paste(Image.fromarray(tile), (left, y + 12))
            draw.text(
                (left + pitch // 2 - 1, y + h + 18),
                label if pitch >= 38 else "ANZE"[i],
                font=tiny,
                anchor="mm",
                fill="#adc2d1",
            )
    return image.resize((2 * WIDTH, 2 * height), Image.Resampling.NEAREST)
