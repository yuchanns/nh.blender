"""Independent checks on the shipped dump, crop, stills and encoded files."""

import json
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "arch"


def check_level():
    dump = json.loads((ROOT / "level1.json").read_text())
    rows = (ROOT / "level1.txt").read_text().splitlines()
    cells = dump["cells"]
    assert len(rows) == 21 and all(len(r) == 80 for r in rows)
    assert len(cells) == 1680 and dump["seed"] == 2452
    trace = {(phase, x, y): record for phase, x, y, *record in dump["print_glyph"]}
    for i, c in enumerate(cells):
        y, x = divmod(i, 80)
        assert (x, y, rows[y][x]) == (c["x"], c["y"], c["ttychar"])
        if x:
            assert trace[1, x, y] == [
                c["terrain_glyph"],
                c["terrain_flags"],
                ord(c["terrain_ttychar"]),
            ]
            assert trace[2, x, y] == [c["glyph"], c["glyphflags"], ord(c["ttychar"])]
        else:
            assert c["reserved"] and rows[y][0] == " "
    chunk = (OUT / "xian3_chunk.txt").read_text().splitlines()
    assert chunk == [r[59:78] for r in rows[3:16]]
    crop = {(c["x"], c["y"]): c for c in cells if 59 <= c["x"] <= 77 and 3 <= c["y"] <= 15}
    counts = Counter(c["terrain"] for c in crop.values())
    assert counts["stairs_up"] == counts["stairs_down"] == counts["fountain"] == 1
    assert counts["closed_door"] and counts["open_door"] and counts["doorway"]
    assert all("orientation" in c for c in crop.values() if c["terrain"] == "wall")
    walk = {p for p, c in crop.items() if c["terrain"] not in ("wall", "stone")}
    pending = [p for p in walk if crop[p]["category"] == "player"]
    visited = set()
    while pending:
        x, y = pending.pop()
        if (x, y) in visited:
            continue
        visited.add((x, y))
        pending.extend({(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)} & walk - visited)
    assert walk == visited
    road = {p for p in walk if crop[p]["terrain"] == "corridor"}
    assert any(
        ({(x + 1, y), (x - 1, y)} & road) and ({(x, y - 1), (x, y + 1)} & road) for x, y in road
    )
    print("Crop", len(crop), "connected including gates", len(visited), dict(counts))


def verify_movie(path):
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_streams",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    actual = [
        stream[k]
        for k in ("codec_name", "pix_fmt", "width", "height", "avg_frame_rate", "nb_read_frames")
    ]
    assert actual == ["h264", "yuv420p", 1600, 900, "12/1", "36"], actual
    data = path.read_bytes()
    assert 0 < data.index(b"moov") < data.index(b"mdat")
    assert b"crf=16.0" in data
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"], check=True
    )
    print(path.name, actual, "faststart, CRF 16", len(data), flush=True)


def check_media():
    def pixels(name, w, h, mode):
        path = OUT / f"xian3_{name}.png"
        size = subprocess.check_output(["magick", "identify", "-format", "%wx%h", str(path)])
        assert size.decode() == f"{w}x{h}"
        return subprocess.check_output(["magick", str(path), "-depth", "8", mode + ":-"])

    for name in ("base", "lit"):
        raw = pixels(name, 1600, 900, "rgb")
        assert len(raw) == 1600 * 900 * 3
        for y in range(0, 900, 2):
            row = raw[y * 4800 : (y + 1) * 4800]
            assert row == raw[(y + 1) * 4800 : (y + 2) * 4800]
            assert all(row[k::6] == row[k + 3 :: 6] for k in range(3))
    tags = pixels("mat_1x", 800, 450, "gray")
    assert set(tags) == set(range(5))
    print("Nearest 2x stills, material counts", dict(Counter(tags)))
    image = pixels("compare", 1272, 450, "rgb")
    for y in range(450):
        a = image[(y * 1272 + 472) * 3 : (y + 1) * 1272 * 3]
        b = raw[y * 9600 : y * 9600 + 4800]
        assert all(a[k::3] == b[k::6] for k in range(3))
    for suffix in ("loop", "zoom"):
        path = OUT / f"xian3_fx_{suffix}.mp4"
        verify_movie(path)


if __name__ == "__main__":
    check_level()
    check_media()
