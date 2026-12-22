"""Pure-stdlib + numpy PNG reader/writer for headless Blender without Pillow."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np


def _chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def write_png(path: str | Path, arr: np.ndarray, *, compress_level: int = 6) -> None:
    """Write a uint8 2D (L) or 3D (RGB / RGBA) numpy array as PNG."""
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    if a.ndim == 2:
        h, w = a.shape
        color_type = 0
        row_bytes = a
    elif a.ndim == 3 and a.shape[2] == 3:
        h, w, _ = a.shape
        color_type = 2
        row_bytes = a.reshape(h, w * 3)
    elif a.ndim == 3 and a.shape[2] == 4:
        h, w, _ = a.shape
        color_type = 6
        row_bytes = a.reshape(h, w * 4)
    else:
        raise ValueError(f"Unsupported PNG array shape: {a.shape}")

    # Filter type 1 (Sub) for compact compression on sprite strips, or 0 (None)
    # Vectorized filter=0 is extremely fast in numpy and zlib compresses well.
    pad = np.zeros((h, 1), dtype=np.uint8)
    raw = np.concatenate([pad, row_bytes], axis=1).tobytes()
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, compress_level))
        + _chunk(b"IEND", b"")
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def read_png(path: str | Path) -> np.ndarray:
    """Read an 8-bit non-interlaced L / RGB / RGBA PNG into a uint8 numpy array."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")
    pos = 8
    idat = bytearray()
    w = h = bd = ct = 0
    while pos < len(data):
        ln, typ = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if typ == b"IHDR":
            w, h, bd, ct, _cm, _fm, im = struct.unpack(">IIBBBBB", chunk)
            if bd != 8 or im != 0 or ct not in (0, 2, 6):
                raise ValueError(f"Unsupported PNG format bd={bd} ct={ct} im={im} in {path}")
        elif typ == b"IDAT":
            idat.extend(chunk)
        elif typ == b"IEND":
            break
    ch = {0: 1, 2: 3, 6: 4}[ct]
    bpp = ch
    stride = w * bpp
    raw = zlib.decompress(bytes(idat))
    out = np.zeros((h, stride), dtype=np.uint8)
    idx = 0
    for y in range(h):
        ft = raw[idx]
        idx += 1
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=idx).copy()
        idx += stride
        if ft == 0:
            pass
        elif ft == 1:
            for i in range(bpp, stride):
                row[i] = (int(row[i]) + int(row[i - bpp])) & 0xFF
        elif ft == 2:
            if y > 0:
                row = ((row.astype(np.uint16) + out[y - 1].astype(np.uint16)) & 0xFF).astype(np.uint8)
        elif ft == 3:
            prev = out[y - 1] if y > 0 else np.zeros(stride, dtype=np.uint8)
            for i in range(stride):
                a = int(row[i - bpp]) if i >= bpp else 0
                row[i] = (int(row[i]) + ((a + int(prev[i])) >> 1)) & 0xFF
        elif ft == 4:
            prev = out[y - 1] if y > 0 else np.zeros(stride, dtype=np.uint8)
            for i in range(stride):
                a = int(row[i - bpp]) if i >= bpp else 0
                b = int(prev[i])
                c = int(prev[i - bpp]) if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (int(row[i]) + pr) & 0xFF
        else:
            raise ValueError(f"Unknown PNG filter {ft}")
        out[y] = row
    if ch == 1:
        return out.reshape(h, w)
    return out.reshape(h, w, ch)
