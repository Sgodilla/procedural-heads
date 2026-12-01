"""Metadata-free PNGs for everything the agent can read (P2a).

Blender writes text chunks into every render (File, Date, Camera, Scene, RenderTime, Memory, the Cycles times) plus an
eXIf chunk; on the pilot 200 the Memory and synchronization times alone predict the hair style at 0.34 against a
majority rate of 0.09 (rules_review1_checks/meta_leak.py). strip() keeps only what the pixels need:

  IHDR, PLTE (palette images), tRNS (transparency is pixel data), one IDAT and IEND.

The image data is RE-ENCODED: all IDAT chunks are joined, inflated and deflated again with fixed settings (zlib level 9,
one IDAT), so neither the chunk split nor the encoder's zlib stream carries anything. Pixels are not touched (the
filtered scanlines are byte-identical). Every other chunk (tEXt, zTXt, iTXt, eXIf, tIME, pHYs, gAMA, cHRM, iCCP, sRGB,
bKGD, sBIT, sPLT, hIST, private chunks) is dropped. Malformed input raises ValueError (refuse, never pass it through).

publish() writes a stripped copy under a random file name: no target id, task id or render id in any path.

publish_verbatim() (the 17 Nov ruling for mode 'r3a'): a reference stripped once on the laptop at render time
(P26a's r3a_render) is written as it is, never re-stripped or re-encoded, so another host's zlib cannot change the bytes
the target table names by sha256. It checks, without inflating or deflating anything, that the bytes hash to the
expected sha256 and that they are already stripped (strip()'s chunks only: IHDR, PLTE/tRNS, one IDAT, IEND; nothing
after IEND; the IDAT one complete zlib stream with nothing after it). Nothing is deflated or re-encoded: the IDAT is
inflated read-only for that last check.
"""
import hashlib
import os
import secrets
import struct
import zlib

SIG = b'\x89PNG\r\n\x1a\n'
KEEP = (b'IHDR', b'PLTE', b'tRNS')
MAX_BYTES = 64 * 1024 * 1024


def chunks(data):
    """[(type, body)] of a PNG; ValueError if it is not one (signature, lengths, CRCs, IHDR first, IEND last)."""
    if not isinstance(data, (bytes, bytearray)) or data[:8] != SIG:
        raise ValueError('not a PNG file')
    if len(data) > MAX_BYTES:
        raise ValueError('PNG too large')
    i, out = 8, []
    while i < len(data):
        if i + 12 > len(data):
            raise ValueError('truncated chunk')
        (n,) = struct.unpack('>I', data[i:i + 4])
        typ, body = bytes(data[i + 4:i + 8]), bytes(data[i + 8:i + 8 + n])
        if len(body) != n or i + 12 + n > len(data):
            raise ValueError('truncated chunk body')
        (crc,) = struct.unpack('>I', data[i + 8 + n:i + 12 + n])
        if zlib.crc32(typ + body) & 0xffffffff != crc:
            raise ValueError(f'bad CRC in {typ!r}')
        out.append((typ, body))
        i += 12 + n
        if typ == b'IEND':
            break
    if not out or out[0][0] != b'IHDR' or out[-1][0] != b'IEND':
        raise ValueError('PNG without IHDR first and IEND last')
    return out


def _chunk(typ, body):
    return struct.pack('>I', len(body)) + typ + body + struct.pack('>I', zlib.crc32(typ + body) & 0xffffffff)


def strip(data):
    """A PNG with only IHDR, PLTE, tRNS, one re-deflated IDAT and IEND."""
    cs = chunks(data)
    idat = b''.join(b for t, b in cs if t == b'IDAT')
    if not idat:
        raise ValueError('PNG without image data')
    d = zlib.decompressobj()
    try:
        raw = d.decompress(idat, MAX_BYTES * 4)
    except zlib.error as e:
        raise ValueError(f'bad image data ({e})')
    if d.unconsumed_tail or not d.eof:
        raise ValueError('image data truncated or too large')
    out = [SIG] + [_chunk(t, b) for t, b in cs if t in KEEP]
    out += [_chunk(b'IDAT', zlib.compress(raw, 9)), _chunk(b'IEND', b'')]
    return b''.join(out)


def write_rgb(width, height, rgb):
    """A plain 8-bit RGB PNG (no metadata) from width*height*3 bytes."""
    if len(rgb) != width * height * 3:
        raise ValueError('rgb size')
    rows = b''.join(b'\x00' + rgb[y * width * 3:(y + 1) * width * 3] for y in range(height))
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return SIG + _chunk(b'IHDR', ihdr) + _chunk(b'IDAT', zlib.compress(rows, 9)) + _chunk(b'IEND', b'')


def synthetic(salt, image_id, w=48, h=64):
    """A small stand-in image for a synthetic render: grey noise from a per-episode random salt. Carries no target
    data (the prototype's renders have no pixels)."""
    seed = zlib.crc32(f'{salt}/{image_id}'.encode())
    b, x = bytearray(), seed or 1
    for _ in range(w * h):
        x = (1103515245 * x + 12345) & 0x7fffffff
        v = 96 + (x >> 16) % 64
        b += bytes((v, v, v))
    return write_rgb(w, h, bytes(b))


class VerbatimRefused(ValueError):
    """A reference that cannot be published verbatim: its bytes are not its image_sha256, or not a stripped PNG."""


def stripped_problem(data):
    """None when data is a PNG with strip()'s chunks only (IHDR, PLTE and tRNS when present, exactly one IDAT, IEND),
    nothing after IEND, and an IDAT that is exactly one complete zlib stream; else why not. Bytes after IEND or after
    the stream would be published as they are, where strip() drops them (P24c review SHOULD 1). Nothing is deflated or
    re-encoded: the IDAT is inflated read-only, and the bytes are never changed."""
    try:
        cs = chunks(data)
    except ValueError as e:
        return str(e)
    if 8 + sum(12 + len(b) for _, b in cs) != len(data):
        return 'it has bytes after IEND'
    types = [t for t, _ in cs]
    extra = sorted({t.decode('latin-1') for t in types if t not in KEEP + (b'IDAT', b'IEND')})
    if extra:
        return f'it carries chunks strip() drops ({", ".join(extra)[:60]})'
    if types.count(b'IDAT') != 1:
        return 'its image data is not one IDAT chunk'
    d = zlib.decompressobj()
    try:
        d.decompress(next(b for t, b in cs if t == b'IDAT'), MAX_BYTES * 4)
    except zlib.error:
        return 'its image data is not a zlib stream'
    if d.unconsumed_tail or not d.eof:
        return 'its image data is truncated or too large'
    if d.unused_data:
        return 'its image data has bytes after its zlib stream'
    return None


def publish_verbatim(data, directory, sha256):
    """Write a stripped reference's bytes as they are under a random name; returns the path. Refused (VerbatimRefused,
    nothing written) unless they hash to sha256 and are already stripped (stripped_problem)."""
    if not isinstance(data, (bytes, bytearray)) or hashlib.sha256(data).hexdigest() != sha256:
        raise VerbatimRefused("a reference's bytes are not its image_sha256 (published verbatim)")
    why = stripped_problem(data)
    if why:
        raise VerbatimRefused(f'a reference is not a stripped PNG ({why})')
    path = os.path.join(directory, secrets.token_hex(8) + '.png')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
    with os.fdopen(fd, 'wb') as f:
        f.write(bytes(data))
    return path


def publish(data, directory):
    """Strip data and write it to directory under a random name; returns the path."""
    clean = strip(data)
    path = os.path.join(directory, secrets.token_hex(8) + '.png')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o444)
    with os.fdopen(fd, 'wb') as f:
        f.write(clean)
    return path
