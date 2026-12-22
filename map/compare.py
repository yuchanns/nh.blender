"""A literal terminal view of the crop opposite the native color frame."""

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "arch"
STAGE = ROOT / "build/output"
FONT = "/System/Library/Fonts/Menlo.ttc"
COLORS = {
    "wall": "acbbc9",
    "corridor": "e0b887",
    "room_lit": "738190",
    "room_dark": "566775",
    "stairs_up": "f8e3be",
    "stairs_down": "f8e3be",
    "open_door": "e39364",
    "closed_door": "e39364",
    "doorway": "e39364",
    "monster": "9fd276",
    "player": "ffffff",
    "object": "eca377",
    "fountain": "68dfdc",
}


def main():
    rows = (STAGE / "xian3_chunk.txt").read_text().splitlines()
    dump = json.loads((ROOT / "level1.json").read_text())
    assert len(rows) == 13 and all(len(r) == 19 for r in rows)
    draw = []
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            c = dump["cells"][(3 + y) * 80 + 59 + x]
            assert c["ttychar"] == ch
            if ch != " ":
                color = COLORS.get(c["category"], "dce5ee")
                draw.append(f"fill '#{color}' text {39 + 21 * x},{55 + y * 30} '{ch}'")
    subprocess.run(
        [
            "magick",
            "-size",
            "472x450",
            "xc:#101b25",
            "-font",
            FONT,
            "-pointsize",
            "29",
            "-draw",
            " ".join(draw),
            str(ROOT / "build/first.png"),
            "+append",
            "+repage",
            "-strip",
            "-define",
            "png:exclude-chunks=date,time",
            "-depth",
            "8",
            str(STAGE / "xian3_compare.png"),
        ],
        check=True,
    )
    for suffix in (
        "lit.png",
        "base.png",
        "mat_1x.png",
        "chunk.txt",
        "fx_loop.mp4",
        "fx_zoom.mp4",
        "compare.png",
    ):
        src = STAGE / f"xian3_{suffix}"
        assert src.stat().st_size > 0
        shutil.copyfile(src, OUT / src.name)


if __name__ == "__main__":
    main()
