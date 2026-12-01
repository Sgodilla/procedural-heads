"""Shared pieces of the prototype's regression tests (graphics review 1).

PROTO_DIR (environment) picks the prototype under test, so the mutation runner (tests/mutate.py) can run these tests
against a planted-bug copy; the default is the proto directory that holds this file. Nothing here reads the design
folder's example files, a model's code or any secret; the synthetic world below is self-contained.
"""
import copy
import json
import os
import random
import sys
import tempfile
import unittest

os.environ['CHARGEN_LAPTOP'] = '1'          # S66: tests and laptop scripts that import this run as a laptop harness
PROTO = os.path.realpath(os.environ.get('PROTO_DIR') or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(PROTO)
for _p in (PROTO, HERE):
    while _p in sys.path:
        sys.path.remove(_p)
sys.path[:0] = [PROTO, HERE]
sys.dont_write_bytecode = True

if not os.environ.get('CHARGEN_SESSION_BASE'):
    os.environ['CHARGEN_SESSION_BASE'] = tempfile.mkdtemp(prefix='cgtest-')

import server as S          # noqa: E402
import scene_doc as SD      # noqa: E402
import textguard            # noqa: E402

LANG = S.LANG
with open(os.path.join(HERE, 'api.json')) as _f:
    API = json.load(_f)


def api_doc(name):
    for sec in ('primitives', 'measures', 'state'):
        for p in API.get(sec, []):
            if isinstance(p, dict) and p.get('name') == name:
                return p.get('doc', '')
    return ''

FEATURES = [n[len('face.adjust_'):] for n in SD.FACE_ADJUST]
FIT_ARGS = LANG.prims.get('face.fit_measured', {})
SECRET = 'cgk-' + 'f00dfeed' * 4           # a fake key the tests put in the harness environment


class TestSim:
    """PRIVILEGED synthetic world for the tests (server side only): a target, three references, every measure
    computed from the rendered state. fork() gives the replay server its own copy."""

    def __init__(self, seed=11):
        rng = random.Random(seed)
        self.target = {f: round(rng.uniform(-2.0, 2.0), 2) for f in FEATURES}
        self.secret = 'TARGET-' + ''.join(rng.choice('abcdef0123456789') for _ in range(16))

    def fork(self):
        return copy.deepcopy(self)

    @staticmethod
    def refs():
        return [{'image_id': 'ref1', 'view': 'front, studio', 'size': [384, 512]},
                {'image_id': 'ref2', 'view': 'three-quarter left, studio', 'size': [384, 512]},
                {'image_id': 'ref3', 'view': 'right 12 deg, studio', 'size': [384, 512]}]

    def fit_args(self):
        out = {}
        for k, a in FIT_ARGS.items():
            lo, hi = a['range']
            out[k] = round(lo + (hi - lo) * (0.35 if k.endswith('_se_mm') else 0.5), 3)
        return out

    def measure(self, name, kw, server):
        m = name.split('.', 1)[1]
        img = lambda k: server.images[kw[k]]  # noqa: E731
        if m == 'compare_shape':
            st = server.images[kw['renders'][0]]['state']
            fd = st['face_delta']
            val = {}
            for f in FEATURES[:8]:
                d = round(self.target[f] - fd.get('face.adjust_' + f, 0.0), 3)
                val[f] = {'delta_mm': d, 'floor_mm': 0.5, 'r2': 0.8, 'weak': False, 'beyond': abs(d) > 0.5}
            if FIT_ARGS:
                val['fit_args'] = self.fit_args()
            return {'kind': 'shape', 'value': val}
        if m == 'compare_edit':
            fa, fb = img('image_a')['state']['face_delta'], img('image_b')['state']['face_delta']
            val = {}
            for f in FEATURES[:8]:
                asked = round(fb.get('face.adjust_' + f, 0.0) - fa.get('face.adjust_' + f, 0.0), 3)
                val[f] = {'change_mm': asked, 'mdc_mm': 0.4, 'asked_mm': asked, 'beyond': abs(asked) > 0.4}
            return {'kind': 'edit', 'value': val}
        if m == 'hair':
            return {'kind': 'hair', 'value': {'melanin': 0.66, 'below_chin_mm': 58, 'width_ratio': [1.41, 1.38, 1.3],
                                              'curl_class': '2b', 'grey': False}}
        if m in ('skin_colour', 'compare_colour', 'iris_colour'):
            return {'kind': 'colour', 'value': {'L': 66.8, 'a': 11.9, 'b': 15.2, 'dE2000': 1.4}}
        return {'kind': m, 'value': {'n': 1.0}}

    @staticmethod
    def on_prim(name, kw, server):
        return None

    @staticmethod
    def face_note(server):
        return None

    @staticmethod
    def default_for(call, sel, server):
        return None

    @staticmethod
    def find(kind, query):
        return [[f'{kind}_{i:03d}', f'synthetic {kind} entry {i}'] for i in range(1, 4)]


def new_server(budget=12, sim=None):
    return S.Server(sim or TestSim(), budget=budget)


class Local:
    """Trusted in-process driver for server-only tests: one client token; cells are transactions."""

    def __init__(self, srv):
        self.srv = srv
        self.tok = srv.attach('test')

    def begin(self, label='cell', source=None, script=False):
        self.srv.begin(label, script=script, client=self.tok, source=source)

    def h(self, _call, /, basis=None, **kw):
        return self.srv.handle(_call, kw, client=self.tok, basis=basis)

    def cell(self, calls, ok=True, label='cell', source=None, script=False):
        """calls: [(name, kwargs)]; the cell ends ok unless ok=False. Returns (replies, end result)."""
        self.begin(label, source=source, script=script)
        out = [self.srv.handle(n, dict(kw), client=self.tok) for n, kw in calls]
        return out, self.srv.end(ok)

    def one(self, _call, /, **kw):
        r, _ = self.cell([(_call, kw)])
        return r[0]


def snapshot(srv):
    """Everything a refused call must leave as it was."""
    t = srv.tx
    return (srv.doc.key(), srv.scene.key(), list(srv.line), srv.max_id, srv._used_q, sorted(srv.images),
            srv.n_render, srv.n_zoom, sorted(srv.checkpoints), [u[0] for u in srv.undo_stack], srv.n_logged,
            len(srv.log), None if t is None else (len(t['calls']), len(t['notes']), len(t['shown']),
                                                  t['n_measures'], t['n_zooms'], t['n_finds']))


def png_chunk_types(data):
    out, i = [], 8
    while i + 8 <= len(data):
        n = int.from_bytes(data[i:i + 4], 'big')
        out.append(data[i + 4:i + 8].decode('latin-1'))
        i += 12 + n
    return out


class SandboxCase(unittest.TestCase):
    """Tests that start agent processes: each test gets its own server; everything is closed after it."""

    def setUp(self):
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            try:
                s.close()
            except Exception:
                pass

    def server(self, budget=12, sim=None):
        s = new_server(budget, sim)
        self.servers.append(s)
        return s

    def kernel(self, srv=None, timeout=20.0, start=True):
        from kernel import Kernel
        srv = srv or self.server()
        k = Kernel(srv, timeout=timeout)
        if start:
            r = k.run('cg.face.start_from()')
            self.assertTrue(r['ok'], r['text'])
        return srv, k
