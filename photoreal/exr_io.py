"""Minimal OpenEXR reader (numpy + zlib only), so render passes can be read inside Blender's own Python and in the
tools venv (neither has OpenEXR bindings; OpenCV 5.0 has no EXR codec).

  channels, (w, h) = read_exr(path)          # {channel name: float32 array (h, w)}, rows top to bottom
  passes = blender_passes(path)               # {'Combined': (h, w, 4), 'Depth': (h, w), 'Object Index': (h, w), ...}

Supports scanline files, single-part or multi-part, compression NONE, ZIPS and ZIP, channel types HALF, FLOAT and
UINT. That covers what photostyle writes (multilayer EXR, ZIP, float32). Tiled and deep files and the PIZ/DWA/B44
codecs raise ValueError.
"""
import struct
import zlib

import numpy as np

_COMPRESSION = {0: 'NONE', 1: 'RLE', 2: 'ZIPS', 3: 'ZIP', 4: 'PIZ', 5: 'PXR24', 6: 'B44', 7: 'B44A', 8: 'DWAA',
                9: 'DWAB', 10: 'HTJ2K'}
_LINES = {'NONE': 1, 'RLE': 1, 'ZIPS': 1, 'ZIP': 16}
_DTYPE = {0: np.dtype('<u4'), 1: np.dtype('<f2'), 2: np.dtype('<f4')}


def _cstr(buf, pos):
    end = buf.index(b'\0', pos)
    return buf[pos:end].decode('latin-1'), end + 1


def _header(buf, pos):
    """One header (attributes until an empty name). Returns (dict, new position)."""
    h = {}
    while True:
        name, pos = _cstr(buf, pos)
        if not name:
            return h, pos
        typ, pos = _cstr(buf, pos)
        size = struct.unpack_from('<i', buf, pos)[0]
        pos += 4
        val = buf[pos:pos + size]
        pos += size
        if typ == 'chlist':
            ch, p = [], 0
            while val[p:p + 1] != b'\0':
                cname, p = _cstr(val, p)
                ptype, _plin, xs, ys = struct.unpack_from('<iB3xii', val, p)
                p += 16
                ch.append((cname, ptype, xs, ys))
            h[name] = ch
        elif typ == 'compression':
            h[name] = _COMPRESSION.get(val[0], str(val[0]))
        elif typ == 'box2i':
            h[name] = struct.unpack('<4i', val)
        elif typ == 'lineOrder':
            h[name] = val[0]
        elif typ == 'int':
            h[name] = struct.unpack('<i', val)[0]
        elif typ == 'string':
            h[name] = val.decode('latin-1')
        else:
            h[name] = (typ, bytes(val))


def _unzip(data, n):
    """OpenEXR ZIP/ZIPS block: zlib, then undo the byte predictor, then re-interleave the two halves."""
    d = np.frombuffer(zlib.decompress(data), np.uint8).astype(np.int64)
    if len(d) != n:
        raise ValueError(f'ZIP block: {len(d)} bytes, expected {n}')
    d[1:] -= 128
    t = (np.cumsum(d) % 256).astype(np.uint8)
    out = np.empty(n, np.uint8)
    half = (n + 1) // 2
    out[0::2] = t[:half]
    out[1::2] = t[half:]
    return out.tobytes()


def read_exr(path):
    buf = open(path, 'rb').read()
    magic, ver = struct.unpack_from('<iI', buf, 0)
    if magic != 20000630:
        raise ValueError(f'{path}: not an OpenEXR file')
    if ver & 0x200 or ver & 0x800:
        raise ValueError(f'{path}: tiled or deep EXR files are not supported')
    multipart = bool(ver & 0x1000)
    pos = 8
    headers = []
    while True:
        h, pos = _header(buf, pos)
        if not h:                                   # an empty header ends the multi-part header list
            break
        headers.append(h)
        if not multipart:
            break
    tables = []
    for h in headers:
        x0, y0, x1, y1 = h['dataWindow']
        comp = h['compression']
        if comp not in _LINES:
            raise ValueError(f'{path}: compression {comp} is not supported (use NONE, ZIPS or ZIP)')
        if h.get('type', 'scanlineimage') != 'scanlineimage':
            raise ValueError(f'{path}: part type {h.get("type")} is not supported')
        n = h.get('chunkCount') or -(-(y1 - y0 + 1) // _LINES[comp])
        tables.append(struct.unpack_from(f'<{n}Q', buf, pos))
        pos += 8 * n
    out, size = {}, None
    for part, (h, table) in enumerate(zip(headers, tables)):
        x0, y0, x1, y1 = h['dataWindow']
        w, hh = x1 - x0 + 1, y1 - y0 + 1
        size = (w, hh)
        chans = sorted(h['channels'], key=lambda c: c[0])
        if any(xs != 1 or ys != 1 for _, _, xs, ys in chans):
            raise ValueError(f'{path}: subsampled channels are not supported')
        comp = h['compression']
        lines = _LINES[comp]
        arrs = {c[0]: np.empty((hh, w), np.float32) for c in chans}
        row_bytes = sum(w * _DTYPE[c[1]].itemsize for c in chans)
        for off in table:
            p = off
            if multipart:
                p += 4                                  # part number
            yb, nbytes = struct.unpack_from('<ii', buf, p)
            p += 8
            nl = min(lines, y1 - yb + 1)
            raw = buf[p:p + nbytes]
            need = nl * row_bytes
            if comp != 'NONE' and nbytes < need:
                raw = _unzip(raw, need)
            q = 0
            for r in range(nl):
                for cname, ptype, _, _ in chans:
                    dt = _DTYPE[ptype]
                    arrs[cname][yb - y0 + r] = np.frombuffer(raw, dt, w, q).astype(np.float32)
                    q += w * dt.itemsize
        for k, v in arrs.items():
            name = k if not multipart or len(headers) == 1 else f"{h.get('name', part)}.{k}"
            out[name] = v
    return out, size


def blender_passes(path):
    """Passes of a Blender multilayer EXR by pass name, from channels named <view layer>.<pass>.<channel>.
    'Combined' is RGBA (h, w, 4); one-channel passes (Depth.Z, 'Object Index'.X, called IndexOB before Blender 5) are (h, w)."""
    ch, size = read_exr(path)
    groups = {}
    for name, arr in ch.items():
        parts = name.split('.')
        if len(parts) >= 2:
            groups.setdefault(parts[-2], {})[parts[-1]] = arr
        else:
            groups.setdefault('Combined', {})[name] = arr
    out = {}
    for pname, g in groups.items():
        if len(g) == 1:
            out[pname] = next(iter(g.values()))
        else:
            order = [c for c in 'RGBA' if c in g] or sorted(g)
            out[pname] = np.stack([g[c] for c in order], -1)
    return out


def write_exr(path, channels, compression='ZIP'):
    """Test helper: single-part scanline EXR from {name: float32 array (h, w)} (FLOAT channels)."""
    names = sorted(channels)
    hh, w = channels[names[0]].shape
    chl = b''.join(n.encode() + b'\0' + struct.pack('<iB3xii', 2, 0, 1, 1) for n in names) + b'\0'
    comp = {'NONE': 0, 'ZIPS': 2, 'ZIP': 3}[compression]

    def attr(name, typ, val):
        return name.encode() + b'\0' + typ.encode() + b'\0' + struct.pack('<i', len(val)) + val
    hdr = (attr('channels', 'chlist', chl) + attr('compression', 'compression', bytes([comp]))
           + attr('dataWindow', 'box2i', struct.pack('<4i', 0, 0, w - 1, hh - 1))
           + attr('displayWindow', 'box2i', struct.pack('<4i', 0, 0, w - 1, hh - 1))
           + attr('lineOrder', 'lineOrder', b'\0') + attr('pixelAspectRatio', 'float', struct.pack('<f', 1.0))
           + attr('screenWindowCenter', 'v2f', struct.pack('<2f', 0, 0))
           + attr('screenWindowWidth', 'float', struct.pack('<f', 1.0)) + b'\0')
    lines = _LINES[compression]
    blocks = []
    for y in range(0, hh, lines):
        raw = b''.join(channels[n][r].astype('<f4').tobytes() for r in range(y, min(hh, y + lines)) for n in names)
        if compression != 'NONE':
            b = np.frombuffer(raw, np.uint8)
            half = (len(b) + 1) // 2
            t = np.concatenate([b[0::2], b[1::2]]).astype(np.int64)
            d = t.copy()
            d[1:] = (t[1:] - t[:-1] + 128 + 256) % 256
            z = zlib.compress(d.astype(np.uint8).tobytes())
            if len(z) < len(raw):
                raw = z
            assert half >= 0
        blocks.append(struct.pack('<ii', y, len(raw)) + raw)
    pos = 8 + len(hdr) + 8 * len(blocks)
    table = []
    for b in blocks:
        table.append(pos)
        pos += len(b)
    with open(path, 'wb') as f:
        f.write(struct.pack('<iI', 20000630, 2) + hdr + struct.pack(f'<{len(table)}Q', *table) + b''.join(blocks))
