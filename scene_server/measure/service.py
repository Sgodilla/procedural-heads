"""The measure service (BUILD_PLAN 1.1 and 1.5; M2 exits 3-5): one process per episode, venv_tools
(Python 3.12, mediapipe 1.2.2, OpenCV), CPU only, no network, trusted side.

    python -I -B -X pycache_prefix=<empty dir> scene_server/measure/service.py --sock <0700 dir> [--assets <dir>]
        [--warm] [--accept-timeout S] [--parent PID]

It listens once on <sock>/measure.sock (wire.py frames: strict JSON, no NaN), accepts ONE connection from its own uid
and its parent's pid, and serves requests until 'close'; it exits (and removes a client-made socket directory) when
nobody connects in time or when its parent process goes away:
  hello                          versions, pins, specs_digest, the built list, face_id_blocked
  measure {name, args, images, trusted}
                                 -> {kind, value, log} | {error, refused} (agent text) | {error, defect, detail}
  probe {image}                  the shared TTA9 detection on one image, aggregates only (tests; never agent-facing)
  close

At start (fail closed: any problem exits with status 3 and one line on stderr, before the socket exists):
  pins.problems()                WP3's ten frozen files at 5b13647, byte for byte
  --assets                       repoints measure.FROZEN's three data paths (paths only), then pins.asset_problems()
                                 checks names, sha constants and file contents
  measure.block_face_id()        no onnxruntime / insightface, now or later (S41)
  registry                       spec_problems(), the MEASURE_MODULES import, bind_problems()
Not a start check: measure.light's tone curve, Blender's AgX LUT from the user's own Blender install
($CHARGEN_AGX_LUT, else beside $CHARGEN_BLENDER; the client passes both). Without it every measure.light call is
refused (a defect whose detail says what to install or set, light.TEXT_NO_LUT) and the other measures are served.

A request's images carry {id, kind, tier, view, version, size [w, h], shot, path, sha256}; a shot's fields arrive
as the client's keyed tokens, all but the version, the camera group and rules.CLEAR_VARIES (no-leak ruling, 16 Nov;
review MUST 2: a body never sees an env, EV, slot or face value). Every image
file is read once and its sha256 checked BEFORE the body runs (a changed file refuses the call); the body decodes the
same bytes.
The rules (rules.pre_check, rules.check_result) run here too, whatever the client checked.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SS = os.path.dirname(_HERE)                                 # scene_server/
if __name__ == '__main__':
    # run as a script: drop this directory from the path (lab.py, mp.py and colour.py must not shadow anything) and
    # import the package as measure.* from scene_server/
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
    if _SS not in sys.path:
        sys.path.insert(0, _SS)
    for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[_k] = '1'

import collections  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

import measure as M  # noqa: E402  (the frozen package __init__: FROZEN, block_face_id)
from measure import pins, registry, rules  # noqa: E402

SERVICE_VERSION = 'measure_service_p12_v1'
MAX_IMAGE_BYTES = 64 * 1024 * 1024
CACHE_IMAGES = 32


class StartRefused(RuntimeError):
    pass


class _Refuse(Exception):
    pass


class Image:
    """One image of a request, as a body sees it."""

    def __init__(self, d, data):
        self.id, self.kind, self.tier, self.view = d['id'], d['kind'], d.get('tier'), d.get('view')
        self.version, self.size, self.shot = d.get('version'), d.get('size'), d.get('shot')
        self.sha256 = d['sha256']
        self._data = data


class Ctx:
    """What a body sees: its images' pixels and detections (cached by file sha256 per process), the authority's
    trusted inputs, a server-only log and the agent-facing refusal."""

    def __init__(self, service, trusted):
        self._s = service
        self.trusted = trusted
        self.logged = {}

    @property
    def mp(self):
        return self._s.mediapipe()

    def rgb(self, img):
        c = self._s.cache(img.sha256)
        if 'rgb' not in c:
            import cv2
            import numpy as np
            arr = cv2.imdecode(np.frombuffer(img._data, np.uint8), cv2.IMREAD_COLOR)
            if arr is None or arr.ndim != 3 or arr.shape[2] != 3:
                raise rules.Defect('an input could not be read', f'{img.id}: not a decodable colour image')
            if img.size is not None and [int(arr.shape[1]), int(arr.shape[0])] != list(img.size):
                raise rules.Defect('an input could not be read',
                                   f'{img.id}: decoded {arr.shape[1]}x{arr.shape[0]} is not the record size {img.size}')
            c['rgb'] = np.ascontiguousarray(arr[:, :, ::-1])
        return c['rgb']

    def det(self, img):
        c = self._s.cache(img.sha256)
        if 'det' not in c:
            c['det'] = self.mp.detect_tta9(self.rgb(img))
        return c['det']

    def seg(self, img):
        c = self._s.cache(img.sha256)
        if 'seg' not in c:
            c['seg'] = self.mp.segment(self.rgb(img))
        return c['seg']

    def log(self, key, value):
        """A server-only value (never printed; the client keeps it in its priv_log), e.g. compare_edit's whole-edit
        test (S15, T3-6)."""
        if not isinstance(key, str) or not key:
            raise rules.Defect('a malformed result', 'log key')
        self.logged[key] = value

    def refuse(self, text):
        raise _Refuse(rules.clean_text(text))


class Dispatcher:
    """Request dict -> reply dict. The process loop and the tests' LocalTransport both use it."""

    def __init__(self, specs=None, bodies=None, mp_factory=None, guard=True):
        self.specs = specs                                  # None: registry.SPECS
        self.guard = guard                                  # the run-time S41 check (guard_problem) after each op
        self.bodies = registry.BODIES if bodies is None else bodies
        self._mp_factory = mp_factory
        self._mp = None
        self._cache = collections.OrderedDict()
        self.n = {'measure': 0, 'refused': 0, 'defect': 0}

    # ---- shared state
    def mediapipe(self):
        if self._mp is None:
            if self._mp_factory is None:
                from measure import mp as MPmod
                self._mp = MPmod.MediaPipe()
            else:
                self._mp = self._mp_factory()
        return self._mp

    def cache(self, sha):
        c = self._cache.get(sha)
        if c is None:
            c = self._cache[sha] = {}
            while len(self._cache) > CACHE_IMAGES:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(sha)
        return c

    # ---- ops
    def hello(self):
        out = {'service': SERVICE_VERSION, 'specs_digest': registry.specs_digest(self.specs),
               'built': registry.built(self.specs), 'frozen_commit': pins.FROZEN_COMMIT,
               'pins_ok': not pins.problems(), 'face_id_blocked': guard_problem() is None, 'pid': os.getpid(),
               'python': sys.version.split()[0]}
        try:
            import numpy
            out['numpy'] = numpy.__version__
        except ImportError:
            out['numpy'] = None
        return out

    def handle(self, msg):
        """The reply to one request. After every measure or probe (served, refused or a defect) and at close, the
        run-time S41 check (review round 2, SHOULD B): a failure turns the reply into a fatal one (the client takes
        the service down as an infra fault) and serve() exits after sending it."""
        rep = self._handle(msg)
        if self.guard and msg.get('op') in GUARDED_OPS:
            p = guard_problem()
            if p:
                return {'id': msg.get('id'), 'error': 'the service stopped', 'fatal': True,
                        'detail': f'face-ID guard: {p}'}
        return rep

    def _handle(self, msg):
        op = msg.get('op')
        mid = msg.get('id')
        try:
            if op == 'hello':
                return {'id': mid, 'ok': self.hello()}
            if op == 'measure':
                return {'id': mid, 'ok': self.measure(msg)}
            if op == 'probe':
                return {'id': mid, 'ok': self.probe(msg)}
            if op == 'close':
                return {'id': mid, 'ok': {'bye': True}}
            raise rules.Defect('a malformed result', f'unknown op {str(op)[:32]!r}')
        except (rules.AgentRefusal, _Refuse) as e:
            self.n['refused'] += 1
            return {'id': mid, 'error': str(e)[:600], 'refused': True}
        except rules.Defect as e:
            self.n['defect'] += 1
            return {'id': mid, 'error': e.reason, 'defect': True, 'detail': e.detail[:2000]}
        except Exception as e:                               # a body's bug: a defect, never a traceback to the agent
            self.n['defect'] += 1
            return {'id': mid, 'error': 'a malformed result', 'defect': True,
                    'detail': f'{type(e).__name__}: {str(e)[:1500]}'}

    def _images(self, spec, raw):
        if not isinstance(raw, dict) or set(raw) != set(spec['images']):
            raise rules.Defect('a missing input', f'image roles {sorted(raw) if isinstance(raw, dict) else raw}')
        out, data = {}, {}
        for role, how in spec['images'].items():
            lst = raw[role]
            if not isinstance(lst, list) or not lst or (how == 'one' and len(lst) != 1) or len(lst) > 5:
                raise rules.Defect('a missing input', f'{role}: {len(lst) if isinstance(lst, list) else lst!r} images')
            for d in lst:
                if not isinstance(d, dict) or not all(isinstance(d.get(k), str) for k in ('id', 'kind', 'path',
                                                                                          'sha256')):
                    raise rules.Defect('a missing input', f'{role}: malformed image entry')
                if d['kind'] not in ('reference', 'render'):
                    raise rules.Defect('a missing input', f'{d["id"]}: kind {d["kind"]!r}')
                size = d.get('size')
                if size is not None or d['kind'] == 'render':  # a render's size is required (the decode check)
                    if not (isinstance(size, list) and len(size) == 2 and
                            all(isinstance(x, int) and not isinstance(x, bool) and 0 < x <= 65536 for x in size)):
                        raise rules.Defect('a missing input', f'{d["id"]}: size')
                data[d['id']] = read_checked(d)
            out[role] = lst
        return out, data

    def measure(self, msg):
        name = msg.get('name')
        sp = registry.spec(name, self.specs) if isinstance(name, str) else None
        if sp is None:
            raise rules.Defect('a malformed result', f'unknown measure {str(name)[:64]!r}')
        if sp['status'] != 'built' or name not in self.bodies:
            raise rules.AgentRefusal(registry.NOT_BUILT.format(name=name))
        images, data = self._images(sp, msg.get('images'))
        rules.pre_check(sp, images)
        args = msg.get('args') or {}
        if not isinstance(args, dict) or set(args) - set(sp['args']):
            raise rules.Defect('a missing input', f'args {sorted(args) if isinstance(args, dict) else args!r}')
        trusted = msg.get('trusted') or {}
        if not isinstance(trusted, dict) or set(trusted) != set(sp['trusted']):
            raise rules.Defect('a missing input', 'trusted inputs differ from the spec')
        ctx = Ctx(self, trusted)
        handles = {role: [Image(d, data[d['id']]) for d in lst] for role, lst in images.items()}
        kw = {role: (h[0] if sp['images'][role] == 'one' else h) for role, h in handles.items()}
        kw.update({k: args[k] for k in sp['args'] if k in args})
        self.n['measure'] += 1
        t0 = time.monotonic()
        value = self.bodies[name](ctx, **kw)
        rules.check_result(sp, value, ctx.logged, images)
        return {'kind': sp['kind'], 'value': value, 'log': ctx.logged, 'seconds': round(time.monotonic() - t0, 3)}

    def probe(self, msg):
        """The shared detection on one image: aggregates only (n_found, found, sd_px, pose), for tests."""
        d = msg.get('image')
        if not isinstance(d, dict):
            raise rules.Defect('a missing input', 'probe image')
        data = read_checked(d)
        img = Image(dict(d, kind=d.get('kind', 'render')), data)
        ctx = Ctx(self, {})
        det = ctx.det(img)
        if det is None:
            return {'found_plain': False}
        out = {'found_plain': True, 'n_found': int(det['n_found']), 'found': bool(det['found']),
               'sd_px': float(det['sd_px']), 'pose': det['pose'], 'n_points': int(len(det['pts']))}
        nf = rules.finite_problems(out)
        if nf:
            raise rules.Defect('a non-finite result', '; '.join(nf))
        return out


def read_checked(d):
    """The file's bytes, read once, after its sha256 equals the request's (fail closed: missing, a link, too large or
    changed refuses the call)."""
    p = d.get('path')
    if not isinstance(p, str) or os.path.islink(p) or not os.path.isfile(p):
        raise rules.Defect('an input could not be read', f'{d.get("id")}: no regular file')
    try:
        if os.path.getsize(p) > MAX_IMAGE_BYTES:
            raise rules.Defect('an input could not be read', f'{d.get("id")}: file too large')
        with open(p, 'rb') as f:
            data = f.read(MAX_IMAGE_BYTES + 1)
    except OSError as e:
        raise rules.Defect('an input could not be read', f'{d.get("id")}: {type(e).__name__}')
    if hashlib.sha256(data).hexdigest() != d.get('sha256'):
        raise rules.Defect('an input could not be read', f'{d.get("id")}: sha256 differs from the request')
    return data


def _face_id_blocked():
    return any(type(f).__name__ == '_Deny' for f in sys.meta_path) and \
        not any(m.split('.')[0] in M.DENY_MODULES for m in sys.modules)


GUARDED_OPS = ('measure', 'probe', 'close')


def _maps_text():
    with open('/proc/self/maps', encoding='utf-8', errors='replace') as f:
        return f.read()


def guard_problem():
    """S41 at run time (review round 2, SHOULD B): the _Deny finder still in sys.meta_path, no face-ID module
    imported, and no face-ID library mapped into this process (a ctypes or native route the import block cannot
    see). None when all hold; else one line (no path)."""
    if not _face_id_blocked():
        return 'the import block is gone or a face-ID module is imported'
    try:
        maps = _maps_text()
    except OSError as e:
        return f'the process maps cannot be read ({type(e).__name__})'
    for line in maps.splitlines():
        low = line.lower()
        if any(m in low for m in M.DENY_MODULES):
            return 'a face-ID library is mapped into the service'
    return None


def repoint_assets(assets):
    """Ruling Q2: point measure.FROZEN's three data files at <assets>/models/mediapipe/<file> and
    <assets>/calib/look_v1.json. Paths only: the sha256 constants stay, and asset_problems checks them after."""
    where = {'face_landmarker': ('models', 'mediapipe'), 'segmenter': ('models', 'mediapipe'),
             'look_v1': ('calib',)}
    for name, sub in where.items():
        base, sha = pins.FROZEN_MODELS[name]
        old_path, old_sha = M.FROZEN[name]
        M.FROZEN[name] = (os.path.join(assets, *sub, base), old_sha)


def prepare(assets=None, modules=None):
    """The start checks, in order; returns a Dispatcher or raises StartRefused (one line)."""
    p = pins.problems()
    if p:
        raise StartRefused('frozen measure files: ' + '; '.join(p[:4]))
    if assets is not None:
        repoint_assets(assets)
    p = pins.asset_problems(M.FROZEN)
    if p:
        raise StartRefused('frozen data files: ' + '; '.join(p[:4]))
    try:
        M.block_face_id()
    except RuntimeError as e:
        raise StartRefused(f'face-ID modules: {e}')
    p = registry.spec_problems()
    if p:
        raise StartRefused('spec table: ' + '; '.join(p[:4]))
    for mod in (registry.MEASURE_MODULES if modules is None else modules):
        if not isinstance(mod, str) or not re.fullmatch(r'measure\.[a-z][a-z0-9_]{0,40}', mod):
            raise StartRefused(f'body module name {str(mod)[:60]!r} is not measure.<name>')
        try:
            importlib.import_module(mod)
        except Exception as e:                               # any import failure refuses the start
            raise StartRefused(f'body module {mod}: {type(e).__name__}: {str(e)[:200]}')
    p = registry.bind_problems()
    if p:
        raise StartRefused('bodies: ' + '; '.join(p[:4]))
    return Dispatcher()


SOCK_PREFIX = 'cgm-sock-'                                    # client.ProcessTransport's socket directories
PARENT_POLL_S = 1.0


def _drop_sock_dir(sock_dir):
    """Remove a socket directory the client made for us (its prefix, ours at 0700), e.g. when nobody connected or the
    parent died; any other directory is left alone."""
    import shutil
    import wire
    if os.path.basename(os.path.normpath(sock_dir)).startswith(SOCK_PREFIX) and wire.private_dir_ok(sock_dir):
        shutil.rmtree(sock_dir, ignore_errors=True)


def _watch_parent(ppid, sock_dir, stop):
    """Review NIT e: the service never outlives the episode process that started it (start_new_session keeps the
    runner's signals away; a hung body would otherwise keep running): when the parent changes, clean up and exit."""
    while not stop.wait(PARENT_POLL_S):
        if os.getppid() != ppid:
            _drop_sock_dir(sock_dir)
            os._exit(70)


def serve(sock_dir, dispatcher, accept_timeout=120.0, parent=None):
    """parent: the pid of the process that started us (the client passes --parent); it must still be our parent
    (a parent that died while we started is caught here, not missed), and only it may connect."""
    import socket
    import threading
    import wire
    if not wire.private_dir_ok(sock_dir):
        raise StartRefused('the socket directory is not ours at mode 0700')
    ppid = os.getppid() if parent is None else parent
    if os.getppid() != ppid:
        _drop_sock_dir(sock_dir)
        raise StartRefused('the parent process is gone')
    stop = threading.Event()
    threading.Thread(target=_watch_parent, args=(ppid, sock_dir, stop), daemon=True).start()
    try:
        _serve(sock_dir, dispatcher, accept_timeout, ppid, socket, wire)
    finally:
        stop.set()


def _serve(sock_dir, dispatcher, accept_timeout, ppid, socket, wire):
    lsock, path = wire.listen_unix(sock_dir, 'measure.sock')
    print('@@MEASURE_LISTEN@@', flush=True)
    lsock.settimeout(accept_timeout)
    try:
        s, _ = lsock.accept()
    except socket.timeout:
        lsock.close()
        _drop_sock_dir(sock_dir)                             # review NIT e: nothing left behind
        raise StartRefused(f'no connection within {accept_timeout:.0f} s')
    finally:
        lsock.close()
        try:
            os.unlink(path)                                  # no second connection, ever
        except OSError:
            pass
    s.settimeout(None)
    uid = wire.peer_uid(s)
    if uid is None or uid != os.getuid():                    # P22's form: an unknown uid is refused too
        s.close()
        raise StartRefused('the peer is not our uid')
    pid = wire.peer_pid(s)
    if pid is None or pid != ppid:                           # review NIT f: only the process that started us
        s.close()
        raise StartRefused('the peer is not our parent')
    conn = wire.Conn(s)
    closing = False
    while not closing:
        try:
            msg, _ = conn.recv()
        except EOFError:
            break
        except wire.WireError as e:
            try:
                conn.send({'id': None, 'error': 'a malformed result', 'defect': True, 'wire': True,
                           'detail': f'bad frame: {str(e)[:200]}'})
            except wire.WireError:
                break
            if e.framing:
                break
            continue
        reply = dispatcher.handle(msg)
        closing = msg.get('op') == 'close' or reply.get('fatal') is True      # a failed guard: reply, then exit
        try:
            conn.send(reply)
        except wire.WireError as e:                          # e.g. a value wire.py cannot encode: say so, go on
            try:
                conn.send({'id': reply.get('id'), 'error': 'a malformed result', 'defect': True,
                           'detail': f'the reply could not be sent ({str(e)[:200]})'})
            except wire.WireError:
                break
    conn.close()
    print('@@MEASURE_EXIT@@', json.dumps(dispatcher.n), flush=True)


def main(argv):
    def opt(name, default=None):
        return argv[argv.index(name) + 1] if name in argv and argv.index(name) + 1 < len(argv) else default
    sock = opt('--sock')
    if not sock:
        print('measure service: --sock <0700 dir> is required', file=sys.stderr, flush=True)
        return 2
    try:
        at = float(opt('--accept-timeout', '120'))
        parent = int(opt('--parent')) if opt('--parent') is not None else None
    except ValueError:
        at, parent = -1.0, None
    if not 1.0 <= at <= 600.0:
        print('measure service: --accept-timeout is 1-600 s', file=sys.stderr, flush=True)
        return 2
    try:
        disp = prepare(assets=opt('--assets'))
        if '--warm' in argv:
            disp.mediapipe()
        serve(sock, disp, accept_timeout=at, parent=parent)
    except StartRefused as e:
        print(f'measure service refused to start: {e}', file=sys.stderr, flush=True)
        return 3
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
