"""Check the unchanged level, paired native masters, crop coordinates and streams."""

import subprocess
import sys
from collections import Counter

from verify import OUT, check_level, verify_movie

REF = OUT.parents[1] / "references/xianxia/user_ref_bridge.jpg"
COMPARE = OUT / "xian4_veg_compare.png"
# The supplied 700x500 example is the lower-left corner of the 1600x900 still.
# Retain its full height and the 532 pixels containing both the pine and maple.
CROP = "532x500+168+400"


def compare():
    pieces = []
    for version in ("xian3", "xian4"):
        pieces += ["(", OUT / f"{version}_lit.png", "-crop", CROP, "+repage", ")"]
    pieces += ["(", REF, "-crop", "266x250+0+6", "+repage", "-sample", "200%", ")"]
    subprocess.run(["magick", *pieces, "+append", "-strip", "-depth", "8", COMPARE], check=True)


def pixels(path, w, h, mode="rgb"):
    size = subprocess.check_output(["magick", "identify", "-format", "%wx%h", path])
    assert size.decode() == f"{w}x{h}", (path, size)
    return subprocess.check_output(["magick", path, "-depth", "8", mode + ":-"])


def check_stills():
    for name in ("base", "lit"):
        raw = pixels(OUT / f"xian4_{name}.png", 1600, 900)
        assert len(raw) == 1600 * 900 * 3
        for y in range(0, 900, 2):
            i = y * 4800
            row = raw[i : i + 4800]
            assert row == raw[i + 4800 : i + 9600]
            assert all(row[k::6] == row[k + 3 :: 6] for k in range(3))
    old, tags = [pixels(OUT / f"xian{v}_mat_1x.png", 800, 450, "gray") for v in (3, 4)]
    assert set(tags) == set(range(5))
    # The mist excludes the new ink, so compare the water and fire IDs separately.
    assert old.replace(b"\x04", b"\0") == tags.replace(b"\x04", b"\0")
    print("Nearest 2x; identical water, spray and fire masks", dict(Counter(tags)))
    original = pixels(OUT / "xian3_lit.png", 1600, 900)
    reference = pixels(REF, 506, 285)
    sheet = pixels(COMPARE, 1596, 500)
    for y in range(500):
        row = sheet[y * 4788 : (y + 1) * 4788]
        off = ((400 + y) * 1600 + 168) * 3
        assert row[:1596] == original[off : off + 1596]
        assert row[1596:3192] == raw[off : off + 1596]
        start = (6 + y // 2) * 506 * 3
        for k in range(3):
            assert (
                row[3192 + k :: 6] == row[3195 + k :: 6] == reference[start + k : start + 798 : 3]
            )
    print("1:1 comparison and nearest reference verified", COMPARE.name)


if __name__ == "__main__":
    if "--compare" in sys.argv:
        compare()
    check_level()
    check_stills()
    for label in ("loop", "zoom"):
        verify_movie(OUT / f"xian4_fx_{label}.mp4")
