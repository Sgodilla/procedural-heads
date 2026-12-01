"""Session objects of the agent's library: images, measure results, render / show / zoom / find / budget, and the
connection to the scene server (prototype).

The agent's code runs in an isolated process (proto/sandbox.py); its only way out is one socket to the harness, which
passes each call to the scene server. Wire is that connection: length-prefixed JSON frames (4-byte big-endian length,
UTF-8 JSON, at most 1 MiB). LocalClient is the same contract in-process, for trusted harness code only (skill
expansion counts, the tool-call fallback).

Measured numbers are Stamped floats: they remember the document version they were measured on, and arithmetic keeps
that stamp (the older one when two meet). The server refuses a stamped value from a state that was undone, and a
measured face delta once its feature changed after the measurement (it would count twice). The stamp is a guard
against honest mistakes, not a security boundary: float(x) drops it.
"""
import json
import struct

from . import _rpc

MAX_FRAME = 1 << 20


# ------------------------------------------------------------------------------------------- stamped numbers
class Stamped(float):
    """A measured number. Behaves as a float; remembers the version it was measured on (x.basis)."""
    __slots__ = ('basis',)

    def __new__(cls, value, basis):
        o = float.__new__(cls, value)
        o.basis = basis
        return o

    def __reduce__(self):
        return (float, (float(self),))

    __repr__ = float.__repr__
    __str__ = float.__repr__


def _op(name):
    f = getattr(float, name)

    def op(self, *args):
        r = f(self, *args)
        if type(r) is not float:            # NotImplemented, bools of comparisons, ints of round(x)
            return r
        b = self.basis
        for a in args:
            if isinstance(a, Stamped):
                b = min(b, a.basis)
        return Stamped(r, b)
    op.__name__ = name
    return op


for _n in ('__add__', '__radd__', '__sub__', '__rsub__', '__mul__', '__rmul__', '__truediv__', '__rtruediv__',
           '__floordiv__', '__rfloordiv__', '__mod__', '__rmod__', '__pow__', '__rpow__', '__neg__', '__pos__',
           '__abs__', '__round__'):
    setattr(Stamped, _n, _op(_n))


def _stamp(v, basis):
    if isinstance(v, float) and not isinstance(v, Stamped):
        return Stamped(v, basis)
    if isinstance(v, dict):
        return {k: _stamp(x, basis) for k, x in v.items()}
    if isinstance(v, list):
        return [_stamp(x, basis) for x in v]
    return v


def _split(kw):
    """Plain arguments for the wire, and {argument: [version]} for the stamped ones."""
    plain, basis = {}, {}
    for k, v in kw.items():
        if isinstance(v, Stamped):
            plain[k], basis[k] = float(v), [v.basis]
        elif isinstance(v, list):
            stamps = [x.basis for x in v if isinstance(x, Stamped)]
            plain[k] = [float(x) if isinstance(x, Stamped) else x for x in v]
            if stamps:
                basis[k] = [min(stamps)]
        else:
            plain[k] = v
    return plain, basis


def _reply(reply):
    if not isinstance(reply, dict) or ('ok' not in reply and 'error' not in reply):
        return {'error': 'the scene server sent no answer'}
    if 'ok' in reply and isinstance(reply.get('basis'), int):
        reply = dict(reply, ok=_stamp(reply['ok'], reply['basis']))
    return reply


# ------------------------------------------------------------------------------------------- transports
class Wire:
    """The agent process's end of its one socket to the harness (frames of JSON)."""

    def __init__(self, sock):
        self._sock = sock

    def send(self, obj):
        data = json.dumps(obj, separators=(',', ':')).encode('utf-8', 'surrogatepass')
        if len(data) > MAX_FRAME:
            raise _rpc.ChargenError('message too large for the scene server (1 MiB at most)')
        self._sock.sendall(struct.pack('>I', len(data)) + data)

    def _read(self, n):
        buf = b''
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise EOFError('the harness closed the connection')
            buf += chunk
        return buf

    def recv(self):
        (n,) = struct.unpack('>I', self._read(4))
        if n > MAX_FRAME:
            raise EOFError('frame too large')
        return json.loads(self._read(n).decode('utf-8', 'surrogatepass'))

    def handle(self, name, kw):
        plain, basis = _split(kw)
        try:
            self.send({'op': 'call', 'name': name, 'kw': plain, 'basis': basis})
        except (TypeError, ValueError, OverflowError) as e:
            return {'error': f'{name}: arguments are numbers, names, booleans and short lists ({type(e).__name__})'}
        return _reply(self.recv())


class LocalClient:
    """In-process client for trusted harness code (never for the agent's code)."""

    def __init__(self, server, token):
        self.server, self.token = server, token

    def handle(self, name, kw):
        plain, basis = _split(kw)
        return _reply(self.server.handle(name, plain, client=self.token, basis=basis))


# ------------------------------------------------------------------------------------------- session objects
class Image:
    """A reference photo or one of your renders. Pass it to cg.measure.*, cg.show() or cg.zoom().
    img.array() gives its pixels as a numpy array for your own measurements; no call takes pixels back.
    img.version is the document version it shows (renders); measures of an undone state are refused."""

    def __init__(self, image_id, view='', size=(384, 512), path='', version=None, tier=None, **_):
        self.image_id, self.view, self.size, self.path = image_id, view, tuple(size), path
        self.version, self.tier = version, tier

    def __repr__(self):
        return f'<{self.image_id} {self.view} {self.size[0]}x{self.size[1]}>'

    def array(self):
        """Float32 array (H, W, 3), display RGB 0..1, read from the image file (metadata-free PNG). Prototype: a
        synthetic stand-in at 1/8 of the stated size."""
        import numpy as np
        from PIL import Image as _P
        if not self.path:
            self.path = _rpc.call('image_file', image=self.image_id)
        with _P.open(self.path) as im:
            return np.asarray(im.convert('RGB'), dtype=np.float32) / 255.0


class Measured(dict):
    """A measure result: a dict of numbers (units in the keys); print() shows the text form, whose labels are the
    dict keys. Numbers are stamped with the version they were measured on."""

    def __init__(self, value, text):
        super().__init__(value)
        self.text = text

    def __str__(self):
        return self.text

    __repr__ = __str__


class ShapeDiff(Measured):
    """compare_shape result: {feature: {'delta_mm': reference minus render, 'floor_mm': ..., 'r2': cross-face validity,
    'weak': r2 below 0.5, 'beyond': beyond the floor and not weak}}."""

    def beyond(self):
        """{feature: delta_mm} for the features beyond their floor and valid across faces (weak ones are left out);
        cg.face.adjust(**diff.beyond()) applies them. Apply a diff once: after an edit, measure again."""
        return {f: v['delta_mm'] for f, v in self.items() if isinstance(v, dict) and v.get('beyond')}


def _wrap(reply):
    cls = ShapeDiff if reply.get('kind') == 'shape' else Measured
    return cls(reply.get('value') or {}, reply.get('text') or '')


refs = []        # filled when the session connects: [ref1, ref2, ...]


def _connect(server):
    """Trusted in-process connection (harness code only). Returns the client."""
    client = LocalClient(server, server.attach('library'))
    _rpc._connect(client)
    refs[:] = [Image(**d) for d in server.connect_info(client.token)['refs']]
    return client


def _attach(wire, ref_dicts):
    """The agent process's connection: its socket, and the references the harness sent at start."""
    _rpc._connect(wire)
    refs[:] = [Image(**d) for d in ref_dicts]


def render(*, views=('front',), tier='P1', expression='neutral'):
    """Render the current head. Returns images (not shown: pass them to show()).

    views: front left34 right34 left90 right90 match:<ref id> close:<part>
    tier: P0 grey clay, no hair (0.25 budget each); P1 preview 384x512 (1 each); P2 final 768x1024 (4 each)
    """
    return [Image(**d) for d in _rpc.call('render', views=list(views), tier=tier, expression=expression)]


def show(*images):
    """Show images to yourself: they appear in this cell's output (at most 8). In a script they are saved to /work/out/."""
    _rpc.call('show', images=list(images))


def zoom(*, image, part):
    """Crop one part of an image (no render, no budget; at most 8 per cell). Returns an image; show() it.

    part: eyes eye_left eye_right brows nose mouth ear hairline parting beard cheek hair_ends
    """
    return Image(**_rpc.call('zoom', image=image, part=part))


class Listing(list):
    def __str__(self):
        return '\n'.join(f'{i}: {d}' for i, d in self)

    __repr__ = __str__


def find(*, kind, query=''):
    """List assets: [(id, description)]. kind: hair_style hdri skin iris_pattern makeup_colour top_colour preset expression"""
    return Listing(tuple(x) for x in _rpc.call('find', kind=kind, query=query))


def budget():
    """Renders used and left: {'used': n, 'left': n, 'budget': n}."""
    return _rpc.call('budget')
