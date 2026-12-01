"""Client side of the scene-server connection (prototype).

Prototype: the server is an object in the same process (proto/server.py). Design (SPEC D9): a Unix socket into this
container from the Blender scene server, which runs in another process; bpy is not importable here. The server
re-validates every call, keeps the call log and the character document, and enforces the render budget. Nothing in
this package is trusted; its checks only make errors arrive early and readable.
"""


class ChargenError(Exception):
    """The scene server refused a call. The message says why and how to fix it."""


ChargenError.__module__ = 'chargen'     # tracebacks show chargen.ChargenError


class _Keep:
    def __repr__(self):
        return 'KEEP'


KEEP = _Keep()   # an optional argument you leave out keeps its current value (its default if it was never set)

_server = None


def _connect(server):
    global _server
    _server = server


def _wire(v):
    """Values as they cross the socket: images become their ids; numpy scalars become numbers; arrays are refused."""
    if hasattr(v, 'image_id'):
        return v.image_id
    if isinstance(v, (list, tuple)):
        return [_wire(x) for x in v]
    shape = getattr(v, 'shape', None)
    if shape is not None:
        if shape == ():
            return v.item()
        raise ChargenError('no call takes pixel or vertex arrays: pass region-level parameters (numbers and names)')
    return v


def call(_name, /, **kw):          # positional-only: primitives have arguments called `name`
    if _server is None:
        raise ChargenError('no scene server connected')
    reply = _server.handle(_name, {k: _wire(v) for k, v in kw.items() if v is not KEEP})
    if 'error' in reply:
        raise ChargenError(reply['error'])
    return reply.get('ok')
