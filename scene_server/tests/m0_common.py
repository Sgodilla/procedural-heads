"""Shared pieces of the scene server's M0 tests.

Run every M0 test (plain Python; the Blender tests need M0_BLENDER=1 and a free laptop Blender slot):
    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m0_run.py [-k SUBSTR]
One file: ... python -I -B scene_server/tests/m0_face_test.py (each file puts this directory on sys.path).
Data: the MetaHuman library and E2 files on D: (MetaHuman-derived, read only, never copied into git).
"""
import atexit
import os
import sys
import tempfile

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):      # one BLAS thread, ALWAYS, before
    os.environ[_k] = '1'                                                          # numpy loads (S55; M0 review)
os.environ['CHARGEN_LAPTOP'] = '1'


def _drop_session_base(d):
    """Review NOTE 4: at exit, remove the session base this process made, when it is empty (the workers remove
    what they put there at close); a non-empty one stays, for diagnosis. A base from the environment is the
    parent's: never removed here."""
    try:
        os.rmdir(d)
    except OSError:
        pass


if not os.environ.get('CHARGEN_SESSION_BASE'):
    OWN_SESSION_BASE = os.environ['CHARGEN_SESSION_BASE'] = tempfile.mkdtemp(prefix='cgm0-')
    atexit.register(_drop_session_base, OWN_SESSION_BASE)
else:
    OWN_SESSION_BASE = None

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)                                  # procedural-heads/scene_server
ROOT = os.path.dirname(SS)
if SS not in sys.path:
    sys.path.insert(0, SS)
sys.dont_write_bytecode = True

import backend as B  # noqa: E402
import cache as C  # noqa: E402,F401  (re-exported to the m0 tests)
import digest as DG  # noqa: E402,F401
import wire  # noqa: E402,F401
import scene_doc as SD  # noqa: E402
import server as S  # noqa: E402

PILOT = '/data/chargen_data/metahuman/pilot_v2_2026-11-11'
SMOKE_FACES = ('L2_0887', 'L2_0528', 'L2_0835')              # pilot v2 p001, p021, p108 (assemble.txt): exit test 3
TEMPLATE_FACE = 'L2_1048'                                    # pilot v2 p052: the template face (laptop and box)
BLENDER_OK = os.environ.get('M0_BLENDER') == '1'
_FACE = {}


def face_authority():
    """One FaceAuthority per test process (the model loads once). v1_starts: the M0/M1 tests drive the v1 machinery
    (face.start_from's registered v1 start, then mixes and fits on it; flagged "v1 (R55, flag-only)"); the v2.1 start
    has its own tests (m1_start_v21_test), on a default FaceAuthority. unplaced_mix: those tests mix
    on v1 faces, which a default authority refuses since R2 ruling (f) (P1); its backends' self_test() names
    it, so no Episode serves it."""
    if 'fa' not in _FACE:
        _FACE['fa'] = B.FaceAuthority(v1_starts=True, unplaced_mix=True)
    return _FACE['fa']


def data_ok():
    return os.path.isfile(os.path.join(B.MH_LIB, 'face_model_presets.npz')) and \
        os.path.isfile(os.path.join(B.E2_OUT, 'controls_anchored.npz'))


class FakeWorker:
    """A WorkerClient stand-in for authority-side tests: records calls; refuse(part) makes materialize refuse
    when that part's key changes, as the real worker's checks would."""

    def __init__(self, refuse=()):
        self.calls, self.refuse, self.keys, self.closed = [], set(refuse), {}, False
        self.pid = None
        self.hello = {'worker': 'fake'}

    def call(self, op, blobs=(), timeout=None, **kw):
        self.calls.append((op, kw, [len(b) for b in blobs]))
        if op == 'materialize':
            built = []
            for s in kw['specs']:
                p = s['part']
                if self.keys.get(p) == s['key']:
                    continue
                if p in self.refuse:
                    raise B.WorkerRefused(f'materialize: part {p} refused by the fake worker (light check)')
                self.keys[p] = s['key']
                built.append(p)
            return {'built': built}
        if op == 'digests':
            return {'meshes': 'fake', 'parts': {p: {'key': k} for p, k in self.keys.items()}}
        if op == 'stats':
            return {'rss_kb': 0}
        return {}

    def close(self):
        self.closed = True


def new_server(worker=None, built=('face',), budget=24, mode='agent', gen=None, patterns_dir=None, template=None):
    b = B.BlenderBackend(worker=worker, face=face_authority(), built=built, mode=mode, gen=gen,
                         patterns_dir=patterns_dir, template=template or {'kind': 'topo', 'face': TEMPLATE_FACE,
                                                                          'id': f'topo:{TEMPLATE_FACE}'})
    s = S.Server(b, budget=budget)
    b.bind(s)
    return s, b


def snapshot(srv):
    """Everything a refused call must leave as it was (proto/tests/common.snapshot)."""
    t = srv.tx
    return (srv.doc.key(), srv.scene.key(), list(srv.line), srv.max_id, srv._used_q, sorted(srv.images),
            srv.n_render, srv.n_zoom, sorted(srv.checkpoints), [u[0] for u in srv.undo_stack], srv.n_logged,
            len(srv.log), None if t is None else (len(t['calls']), len(t['notes']), len(t['shown']),
                                                  t['n_measures'], t['n_zooms'], t['n_finds']))


def valid_kwargs(name, srv):
    """Arguments that pass the server's own checks for one primitive: every argument without a default gets a
    value inside its range (a catalogued one: a name from the server's catalogue)."""
    import catalogue
    out = {}
    for k, a in SD.LANG.prims[name].items():
        if a.get('default') is not None or (name, k) in S.OPTIONAL_DESPITE_NO_DEFAULT:
            continue
        r, t = a.get('range'), a.get('type')
        kind = catalogue.ARG_KIND.get((name, k))
        if kind:
            out[k] = sorted(srv.catalogue.get(kind, ()))[0]
        elif t in ('float', 'int') and isinstance(r, list):
            v = (r[0] + r[1]) / 2.0
            out[k] = int(round(v)) if t == 'int' else round(v, 3)
        elif t == 'enum' and isinstance(r, list):
            out[k] = r[-1] if len(r) > 1 else r[0]
        elif t == 'bool':
            out[k] = True
        elif t == 'list[float]' and isinstance(r, list):
            out[k] = [round((r[0] + r[1]) / 2.0, 3)] * 3
        elif t == 'list[enum]' and isinstance(r, list):
            out[k] = [r[0]]
        else:
            out[k] = 'x'
    return out


class Driver:
    """Trusted in-process driver: one client token; cells are transactions."""

    def __init__(self, srv):
        self.srv = srv
        self.tok = srv.attach('test')

    def cell(self, calls, ok=True, label='cell'):
        self.srv.begin(label, client=self.tok)
        out = [self.srv.handle(n, dict(kw), client=self.tok) for n, kw in calls]
        return out, self.srv.end(ok)

    def one(self, name, /, **kw):                        # positional-only: primitives take an argument called name
        r, _ = self.cell([(name, kw)])
        return r[0]
