"""Validate both redraws against the port trace before publishing any cells."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def export(seed):
    lines = (ROOT / "run/cells.tsv").read_text("ascii").splitlines()
    actual, width, height, px, py = map(int, lines.pop(0).split())
    assert (actual, width, height, len(lines)) == (seed, 80, 21, 1680)
    events = [
        list(map(int, row.split()))
        for row in (ROOT / "run/glyphs.tsv").read_text("ascii").splitlines()
    ]
    draws = {(stage, x, y): entry for stage, x, y, *entry in events}
    assert any(stage == 0 for stage, *_ in events)
    cells = []
    for index, line in enumerate(lines):
        x, y, g, f, char, kind, bg, bf, bchar, terrain, direction, room, obj, trap, hidden = (
            line.split()
        )
        x, y, g, f, char, bg, bf, bchar = map(int, (x, y, g, f, char, bg, bf, bchar))
        assert (y, x) == divmod(index, width)
        if x:
            assert draws[1, x, y] == [bg, bf, bchar]
            assert draws[2, x, y] == [g, f, char]
        assert 32 <= char <= 126 and 32 <= bchar <= 126
        cell = {
            "x": x,
            "y": y,
            "glyph": g,
            "glyphflags": f,
            "ttychar": chr(char),
            "category": kind,
            "terrain": terrain,
            "terrain_glyph": bg,
            "terrain_flags": bf,
            "terrain_ttychar": chr(bchar),
        }
        if x == 0:
            cell["reserved"] = True
        if direction != "-":
            cell["orientation"] = direction
        if int(room) >= 0:
            cell["room"] = int(room)
        if int(obj):
            cell["object_glyph"] = int(obj)
        if int(trap):
            cell["trap_glyph"] = int(trap)
        if int(hidden):
            cell["secret"] = True
        cells.append(cell)
    assert cells[py * width + px]["category"] == "player"
    assert cells[py * width + px]["terrain"] == "stairs_up"
    data = {
        "core": "NetHack 5.0 libnh",
        "width": width,
        "height": height,
        "depth": 1,
        "seed": seed,
        "display_seed": seed + 1,
        "arguments": "-D -u wizard -p Valkyrie -r human",
        "options": "gender:female,align:lawful,!legacy,!perm_invent,!news,!tutorial",
        "cells": cells,
        "event_fields": ["phase", "x", "y", "glyph", "glyphflags", "ttychar_code"],
        "phases": ["initial", "terrain", "full", "quit"],
        "print_glyph": events,
    }
    rows = [
        "".join(c["ttychar"] for c in cells[i : i + width]) for i in range(0, len(cells), width)
    ]
    (ROOT / "level1.txt").write_text("\n".join(rows) + "\n", "ascii")
    (ROOT / "level1.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", "ascii")
    print(f"Seed {seed}, {len(events)} glyph events, {len(cells)} cells")


if __name__ == "__main__":
    export(int(sys.argv[1]))
