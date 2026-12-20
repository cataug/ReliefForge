"""Generate an offline inspection sheet. Native patches use an independent per-patch colour scale."""

import base64, struct, zlib
import numpy as np


def png(data, ext):
    a = data[np.isfinite(data)]
    lo, hi = np.percentile(a, [2, 98]) if len(a) else (0.0, 0.0)
    rescaled = np.clip((data - lo) / max(1e-9, hi - lo), 0.0, 1.0)
    lut = np.array([[24, 41, 71], [41, 98, 125], [60, 160, 151], [182, 211, 154], [255, 234, 159]])
    rgb = np.stack([np.interp(rescaled, np.linspace(0, 1, len(lut)), ch) for ch in lut.T], -1)
    rgb[~np.isfinite(data)] = (211, 69, 105)

    def block(k, b):
        return struct.pack(">I", len(b)) + k + b + struct.pack(">I", zlib.crc32(k + b))

    h, w = data.shape
    packed = b"".join(b"\0" + v.tobytes() for v in rgb.astype("uint8")[::-1])
    img = (
        b"\x89PNG\r\n\x1a\n"
        + block(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0))
        + block(b"IDAT", zlib.compress(packed, 4))
        + block(b"IEND", b"")
    )
    return dict(png=base64.b64encode(img).decode("ascii"), lo=lo, hi=hi, extent=ext)
