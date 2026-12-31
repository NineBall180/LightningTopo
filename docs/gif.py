# SPDX-License-Identifier: GPL-3.0-or-later
"""A small animated GIF writer that needs nothing but numpy."""
import struct
import numpy as np


def palette_of(frames, colours=255):
    """Median cut: split the box of colours with the widest spread until there are enough."""
    pixels = np.concatenate([f[::3, ::3].reshape(-1, 3) for f in frames[::max(1, len(frames) // 16)]]).astype(np.int32)
    pixels, count = np.unique(pixels, axis=0, return_counts=True)
    boxes = [(pixels, count)]
    while len(boxes) < colours:
        spread = [np.ptp(p, axis=0).max() * np.sqrt(n.sum()) if len(p) > 1 else 0 for p, n in boxes]
        i = int(np.argmax(spread))
        if not spread[i]:
            break
        p, n = boxes.pop(i)
        order = np.argsort(p[:, np.ptp(p, axis=0).argmax()], kind='stable')
        p, n = p[order], n[order]
        cut = int(np.clip(np.searchsorted(np.cumsum(n), n.sum() / 2), 1, len(p) - 1))
        boxes += [(p[:cut], n[:cut]), (p[cut:], n[cut:])]
    return np.array([np.average(p, axis=0, weights=n) for p, n in boxes]).round().astype(np.int32)


def nearest(frame, palette, known):
    """Index of the closest palette colour for every pixel. Colours seen before are remembered."""
    code = frame.astype(np.int64) @ (65536, 256, 1)
    new = np.unique(code[known[code] < 0])
    for part in np.array_split(new, len(new) // 20000 + 1):
        rgb = np.stack([part >> 16, part >> 8 & 255, part & 255], 1)
        known[part] = ((rgb[:, None] - palette[None]) ** 2).sum(2).argmin(1)
    return known[code]


def lzw(indices):
    """GIF's compression, with 8-bit starting codes."""
    out, table, size, bits, held = bytearray(), {}, 9, 256, 9         # begins with a clear code
    following, prefix = 258, None
    def flush():
        nonlocal bits, held
        while held >= 8:
            out.append(bits & 255)
            bits >>= 8
            held -= 8
    for value in indices:
        if prefix is None:
            prefix = value
            continue
        key = prefix << 8 | value
        code = table.get(key)
        if code is not None:
            prefix = code
            continue
        bits |= prefix << held
        held += size
        flush()
        if following < 4096:
            table[key] = following
            size += following == 1 << size
            following += 1
        else:
            bits |= 256 << held
            held += size
            flush()
            table, size, following = {}, 9, 258
        prefix = value
    bits |= prefix << held
    held += size
    bits |= 257 << held
    held += size + 7
    flush()
    return bytes(out)


def save_gif(path, frames, times):
    """frames: (h, w, 3) byte arrays; times: how long each one shows, in hundredths of a second."""
    h, w, _ = frames[0].shape
    palette, known = palette_of(frames), np.full(1 << 24, -1, np.int16)
    table = np.zeros((256, 3), np.uint8)
    table[:len(palette)] = palette
    data = bytearray(b"GIF89a" + struct.pack("<HHBBB", w, h, 0xF7, 0, 0) + table.tobytes())
    data += b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00"          # loop for ever
    before = None
    for frame, pause in zip(frames, times):
        now = nearest(frame, palette, known)
        shown, x, y = now, 0, 0
        if before is not None:                                      # only what changed; 255 = as it was
            changed = now != before
            rows, cols = np.flatnonzero(changed.any(1)), np.flatnonzero(changed.any(0))
            if len(rows):
                y, x = rows[0], cols[0]
                box = slice(y, rows[-1] + 1), slice(x, cols[-1] + 1)
                shown = np.where(changed, now, 255)[box]
            else:
                shown = np.full((1, 1), 255)
        data += b"\x21\xF9\x04" + struct.pack("<BHBB", 0x05, pause, 255, 0)
        data += b"\x2C" + struct.pack("<HHHHB", x, y, shown.shape[1], shown.shape[0], 0) + b"\x08"
        packed = lzw(shown.ravel().tolist())
        for i in range(0, len(packed), 255):
            data += bytes([len(packed[i:i + 255])]) + packed[i:i + 255]
        data += b"\x00"
        before = now
    with open(path, "wb") as f:
        f.write(data + b"\x3B")
    return len(data)
