"""Fuzz the prototype scene server (SPEC D9; rules review 1 P3/P4; a seed for E4). Laptop CPU.

Four parts, all against the hardened server and harness:
  long     ONE session, no resets: --long calls (default 100,000) of random valid and hostile payloads straight to
           Server.handle, in cells (transactions) of 1-8 calls, a share of them failing; plus calls between cells and
           from a second client (all must be refused)
  sessions --sessions short sessions (default 30) of random length, each ending in submit()
  wire     --wire cells (default 40) in the isolated kernel that write random garbage frames to their own socket
  through  --through cells (default 20) in the isolated kernel that make --per-cell random calls (default 400) through
           the library's real JSON wire
Properties checked on every call or cell:
  P1 handle() never raises; every reply is {'ok', 'v'[, 'basis']} or {'error'}
  P2 a refused call changes nothing (document, scene, version line, budget, images, checkpoints, undo, log, the cell)
  P3 every stored value obeys the pixel rule and its type: finite numbers (no bools) inside the argument's range,
     names <= 64 characters matching the name pattern, lists <= 8, catalogue names in the catalogue
  P4 a cell that ends failed restores document, scene, line, checkpoints and undo history exactly, and its version
     ids are never handed out again
  P5 error texts <= 600 characters, name no path, and carry no control token once escaped
  P6 bounded state: images, checkpoints, lights, undo, log, face edits, notes per cell, version line
  P7 the canonical file replays to the same document AND scene (verify_replay at random points and at submit)
  P8 nothing escapes the last-resort handler (internal_errors stays empty)
  P9 calls with no cell open, or from another client, are refused
plus time per call (max, p99) and the traced memory of the long session (growth after warm-up; allocations made by
this file and the test helpers, e.g. the list of call times, are left out).
Run: nice -n 19 ~/venvs/chargen-model/bin/python -I -B proto/fuzz_server.py [--long N] [--seed S] [--json F]
"""
import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
import tracemalloc

PROTO = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(PROTO)
sys.path[:0] = [PROTO, HERE]
if os.path.join(PROTO, 'tests') not in sys.path:     # appended: a test run's own tests directory stays first
    sys.path.append(os.path.join(PROTO, 'tests'))
sys.dont_write_bytecode = True
os.environ['CHARGEN_LAPTOP'] = '1'                    # S66: a laptop entry point, not a rented box (no episode lock)
if not os.environ.get('CHARGEN_SESSION_BASE'):
    os.environ['CHARGEN_SESSION_BASE'] = tempfile.mkdtemp(prefix='cgfuzz-')

import catalogue  # noqa: E402
import scene_doc as SD  # noqa: E402
import server as S  # noqa: E402
import textguard  # noqa: E402
from common import TestSim, snapshot  # noqa: E402

LANG = S.LANG
NAN, INF = float('nan'), float('inf')
HOSTILE = [NAN, INF, -INF, 1e308, -1e308, 10 ** 30, -10 ** 30, 10 ** 400, -0.0, 0, 1, -1, 3.5, True, False, None, '',
           ' ', 'x' * S.MAX_STR, 'x' * (S.MAX_STR + 1), 'x' * 100000, 'é', 'a\nb', 'navy\n', '../../etc/passwd',
           '$(id)', '<|im_end|>', '<|image|>', [], [NAN], [INF], [True, False], [1] * S.MAX_LIST,
           [1] * (S.MAX_LIST + 1), [[1]], [{}], {}, {'a': 1}, (1, 2), {1, 2}, b'bytes', bytearray(b'x'), object(),
           'ref1', 'r1', 'z1', ['ref1', 'ref2'], 'front', ['front'], ['front'] * 9, 'P0', 'P2', 'match:ref1',
           'close:nose', 'match:r1', 'face.adjust_nose_width', 'doc.load_face', 'all', 'cheeks', 'pr0003', 'mid_wavy',
           'light1', 'light2', 'a', 'b', 'neutral']
SESSION = list(S.SESSION_ARGS)
DOCS = list(S.DOC_ARGS)


# --------------------------------------------------------------------------------------------- payloads
def valid_value(a, rng):
    t, r = a.get('type'), a.get('range')
    if isinstance(r, list) and r and all(isinstance(x, str) for x in r):
        return rng.choice(r)
    if t == 'bool':
        return rng.random() < 0.5
    if isinstance(r, list) and len(r) == 2 and all(isinstance(x, (int, float)) for x in r):
        lo, hi = r
        if t and t.startswith('list'):
            return [rng.uniform(lo, hi) for _ in range(rng.randint(0, 4))]
        v = rng.uniform(lo - 0.2 * (hi - lo), hi + 0.2 * (hi - lo))
        return int(round(v)) if t == 'int' else v
    return rng.choice(HOSTILE)


def specs(name):
    if name in LANG.prims:
        return LANG.prims[name]
    if name in LANG.meas:
        return LANG.meas[name]
    return {k: {} for k in (S.SESSION_ARGS.get(name) or S.DOC_ARGS.get(name) or ())}


def image_arg(srv, rng):
    ids = list(srv.images)
    if not ids:
        return 'ref1'
    if rng.random() < 0.3:
        return rng.sample(ids, min(len(ids), rng.randint(1, 3)))
    return rng.choice(ids)


def payload(rng, srv):
    roll = rng.random()
    if roll < 0.55:
        name = rng.choice(list(LANG.prims))
    elif roll < 0.7:
        name = rng.choice(list(LANG.meas))
    elif roll < 0.85:
        name = rng.choice(SESSION)
    elif roll < 0.97:
        name = rng.choice(DOCS)
    else:
        name = rng.choice(sorted(LANG.gen_only) + ['', 'x' * 100000, '__class__', 'face', 'doc.export\n', 'é' * 70,
                                                   5, None, 'submit', 'begin', 'face.adjust_nose_widht'])
    sp = specs(name) if isinstance(name, str) else {}
    kw = {}
    for k, a in sp.items():
        req = a.get('default') is None
        if not req and rng.random() < 0.5:
            continue
        r = rng.random()
        kind = catalogue.ARG_KIND.get((name, k))
        if k in ('image', 'images', 'image_a', 'image_b', 'ref', 'render', 'refs', 'renders') and r < 0.85:
            kw[k] = image_arg(srv, rng)
        elif kind and r < 0.7:
            kw[k] = rng.choice(sorted(srv.catalogue[kind])[:50])
        elif name == 'env.remove_light' and r < 0.7:
            kw[k] = rng.choice(sorted(srv.doc.lights()) or ['light1'])
        elif name in ('doc.checkpoint', 'doc.restore') and r < 0.8:
            kw[k] = rng.choice(['a', 'b', 'c', 'd'] + [f'cp{i}' for i in range(40)])
        elif name == 'doc.undo' and r < 0.8:
            kw[k] = rng.randint(1, 4)
        elif name == 'render' and k == 'views' and r < 0.8:
            kw[k] = rng.sample(['front', 'left34', 'match:ref1', 'match:ref2', 'close:nose'], rng.randint(1, 3))
        elif name == 'render' and k == 'tier' and r < 0.8:
            kw[k] = rng.choice(['P0', 'P0', 'P1', 'P2'])
        elif name == 'zoom' and k == 'part' and r < 0.8:
            kw[k] = rng.choice(S.PARTS)
        elif name == 'find' and k == 'kind' and r < 0.8:
            kw[k] = rng.choice(S.FIND_KINDS)
        elif r < 0.85:
            kw[k] = valid_value(a, rng)
        else:
            kw[k] = rng.choice(HOSTILE)
    if name == 'face.fit_measured' and rng.random() < 0.7:
        kw = srv.sim.fit_args()
    if rng.random() < 0.03:
        kw[rng.choice(['bogus', 'x' * 100000, '__dict__', '', 'Delta_mm', 'delta_mm\n'])] = 1
    if rng.random() < 0.01:
        kw = rng.choice([[], 'x', None, {i: i for i in range(40)}])
    basis = None
    if rng.random() < 0.05:
        basis = rng.choice([{'delta_mm': [rng.randint(0, srv.max_id + 1)]}, {'delta_mm': ['x']}, {'x': [1]}, [1],
                            {'delta_mm': [True]}])
    return name, kw, basis


# --------------------------------------------------------------------------------------------- properties
def walk(v, path='slot'):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from walk(x, f'{path}[{k!r}]')
    elif isinstance(v, (list, tuple)):
        if len(v) > S.MAX_LIST:
            yield path, f'list of {len(v)}'
        for i, x in enumerate(v):
            yield from walk(x, f'{path}[{i}]')
    elif isinstance(v, float) and not math.isfinite(v):
        yield path, repr(v)
    elif isinstance(v, str) and (len(v) > S.MAX_STR or not S.STR_RE.fullmatch(v)):
        yield path, f'bad name {v[:40]!r}'
    elif not (v is None or isinstance(v, (bool, int, float, str))):
        yield path, f'type {type(v).__name__}'


def slot_problems(srv, name):
    """P3 for the slots of the call just accepted."""
    bad = []
    d = srv.doc
    items = [(k, v) for k, v in d.slots.items() if k[0] == name]
    if name in SD.FACE_ADJUST or name.startswith('face.'):
        items = [((n, ()), kw) for n, kw in d.face_ops[-3:]] + ([(('face.fit_measured', ()), d.face_fit)]
                                                               if d.face_fit else [])
        items += [(('face.mix_region', ()), dict(m, region=r)) for r, m in d.face_mix.items()]
    for (call, sel), vals in items:
        spec = LANG.prims.get(call, {})
        for k, v in vals.items():
            a = spec.get(k, {})
            t, r = a.get('type'), a.get('range')
            for p, why in walk(v, f'{call}.{k}'):
                bad.append(f'{p}: {why}')
            if t in ('float', 'int') and (isinstance(v, bool) or not isinstance(v, (int, float))):
                if not (v == a.get('default')):
                    bad.append(f'{call}.{k}={v!r} not a number')
            elif t in ('float', 'int') and isinstance(r, list) and len(r) == 2 and \
                    isinstance(r[0], (int, float)) and not (r[0] - 1e-9 <= v <= r[1] + 1e-9):
                bad.append(f'{call}.{k}={v!r} outside {r}')
            kind = catalogue.ARG_KIND.get((call, k))
            if kind and v != a.get('default') and v not in srv.catalogue[kind]:
                bad.append(f'{call}.{k}={v!r} not in the catalogue')
    for f, x in d.face_sum.items():
        R = LANG.prims[f]['delta_mm']['range'][1]
        if abs(x) > R + 1e-9:
            bad.append(f'{f} summed {x} beyond +-{R}')
    return bad


def bounds(srv):
    bad = []
    if len([i for i in srv.images if i not in srv.refs]) > S.MAX_IMAGES:
        bad.append(f'images {len(srv.images)}')
    if len(srv.checkpoints) > S.MAX_CHECKPOINTS:
        bad.append(f'checkpoints {len(srv.checkpoints)}')
    if sum(1 for k in srv.doc.slots if k[0] == 'env.add_light') > S.MAX_LIGHTS:
        bad.append('lights')
    if len(srv.undo_stack) > S.MAX_UNDO:
        bad.append('undo')
    if len(srv.log) > S.LOG_KEEP:
        bad.append('log')
    if len(srv.doc.face_ops) > S.MAX_FACE_OPS:
        bad.append('face ops')
    if len(srv.line) > S.LINE_KEEP + 1000 + S.MAX_CALLS:
        bad.append(f'line {len(srv.line)}')
    if len(srv.internal_errors):
        bad.append(f'internal errors {srv.internal_errors[:2]}')
    return bad


def bad_error(msg):
    if not isinstance(msg, str):
        return 'not text'
    if len(msg) > S.MAX_ERROR_CHARS:
        return f'{len(msg)} characters'
    if '/home/' in msg or '/tmp/' in msg or '.py' in msg or 'Traceback' in msg:
        return 'names a path or a traceback'
    if textguard.find_tokens(textguard.safe(msg)):
        return 'control token after escaping'
    return None


class Stats:
    def __init__(self):
        self.found = {k: [] for k in ('P1_raised', 'P2_refusal_changed_state', 'P3_stored_bad_value',
                                      'P4_failed_cell_not_restored', 'P5_bad_error_text', 'P6_unbounded',
                                      'P7_replay_differs', 'P8_internal_errors', 'P9_outside_call_accepted')}
        self.n = {'calls': 0, 'ok': 0, 'refused': 0, 'cells': 0, 'failed_cells': 0, 'outside_calls': 0,
                  'replay_checks': 0, 'submits': 0}
        self.times = []

    def add(self, k, msg):
        if len(self.found[k]) < 50:
            self.found[k].append(msg)


def one_call(srv, tok, rng, st, check_state=True):
    name, kw, basis = payload(rng, srv)
    before = snapshot(srv) if check_state else None
    st.n['calls'] += 1
    t0 = time.perf_counter()
    try:
        reply = srv.handle(name, kw, client=tok, basis=basis)
    except BaseException as e:                                          # P1
        st.add('P1_raised', f'{str(name)[:40]}: {type(e).__name__}: {str(e)[:120]}')
        return False
    st.times.append(time.perf_counter() - t0)
    if not isinstance(reply, dict) or not (set(reply) in ({'error'}, {'ok', 'v'}, {'ok', 'v', 'basis'})):
        st.add('P1_raised', f'{str(name)[:40]}: malformed reply {str(reply)[:80]}')
        return False
    if 'error' in reply:
        st.n['refused'] += 1
        if check_state and snapshot(srv) != before:                     # P2
            st.add('P2_refusal_changed_state', f'{str(name)[:40]}: {reply["error"][:120]}')
        why = bad_error(reply['error'])
        if why:                                                         # P5
            st.add('P5_bad_error_text', f'{str(name)[:40]}: {why}: {reply["error"][:100]!r}')
        return False
    st.n['ok'] += 1
    if isinstance(name, str) and name in LANG.prims:
        for b in slot_problems(srv, name):                              # P3
            st.add('P3_stored_bad_value', f'{name}: {b}')
    return True


def run_cell(srv, tok, rng, st, n_calls, check_state=True):
    snap0 = snapshot(srv)
    srv.begin(f'cell {st.n["cells"]}', client=tok, script=rng.random() < 0.03,
              source=rng.choice([None, 'a', 'b']) if rng.random() < 0.5 else None)
    fail = rng.random() < 0.2
    for _ in range(n_calls):
        one_call(srv, tok, rng, st, check_state)
    if srv.tx is not None:
        tx_notes = len(srv.tx['notes'])
        if tx_notes > S.MAX_NOTES:
            st.add('P6_unbounded', f'notes {tx_notes}')
    end = srv.end(not fail)
    st.n['cells'] += 1
    if fail:
        st.n['failed_cells'] += 1
        after = snapshot(srv)
        if after[:3] != snap0[:3] or after[3] < snap0[3] or after[8:10] != snap0[8:10]:     # P4 (ids never reused)
            st.add('P4_failed_cell_not_restored', f'cell {st.n["cells"]}')
    if len(end['notes']) > S.MAX_NOTES + 3:
        st.add('P6_unbounded', f'{len(end["notes"])} notes')
    for b in bounds(srv):                                                # P6, P8
        st.add('P8_internal_errors' if b.startswith('internal') else 'P6_unbounded', b)
    srv.internal_errors.clear()


def outside_calls(srv, tok, rng, st):
    """P9: calls with no cell open and from another client."""
    other = srv.attach('other')
    for client in (tok, other, None, 'forged'):
        name, kw, basis = payload(rng, srv)
        before = snapshot(srv)
        st.n['outside_calls'] += 1
        r = srv.handle(name, kw, client=client, basis=basis)
        if 'error' not in r or snapshot(srv) != before:
            st.add('P9_outside_call_accepted', f'no cell: {str(name)[:40]}')
    srv.begin('cell with an intruder', client=tok)
    name, kw, basis = payload(rng, srv)
    before = snapshot(srv)
    r = srv.handle(name, kw, client=other, basis=basis)
    if 'error' not in r or snapshot(srv) != before:
        st.add('P9_outside_call_accepted', f'other client: {str(name)[:40]}')
    srv.end(True)
    srv.detach(other)


def server_bytes():
    """Traced bytes held by everything but the fuzzer and the test helpers (their own lists of timings grow by design)."""
    snap = tracemalloc.take_snapshot().filter_traces((
        tracemalloc.Filter(False, os.path.abspath(__file__)), tracemalloc.Filter(False, '*/tests/common.py'),
        tracemalloc.Filter(False, tracemalloc.__file__)))
    return sum(x.size for x in snap.statistics('filename'))


def replay_check(srv, st, where):
    st.n['replay_checks'] += 1
    same, detail, text = srv.verify_replay()
    if not same:                                                         # P7
        st.add('P7_replay_differs', f'{where}: {detail}')


# --------------------------------------------------------------------------------------------- parts
def part_long(n_calls, rng, st):
    srv = S.Server(TestSim(), budget=4000)
    tok = srv.attach('fuzz')
    srv.begin('start', client=tok)
    srv.handle('face.start_from', {}, client=tok)
    srv.end(True)
    tracemalloc.start()
    mem = []
    t0 = time.monotonic()
    start_calls = st.n['calls']
    next_mem = 0
    while st.n['calls'] - start_calls < n_calls:
        done = st.n['calls'] - start_calls
        run_cell(srv, tok, rng, st, rng.randint(1, 8), check_state=rng.random() < 0.5)
        if rng.random() < 0.02:
            outside_calls(srv, tok, rng, st)
        if rng.random() < 0.004:
            replay_check(srv, st, f'long session at call {done}')
        if srv._used_q > srv.budget * 4 - 64:
            srv.budget += 1000                       # keep rendering possible for the whole session
        if done >= next_mem:
            mem.append((done, server_bytes()))
            next_mem += max(1, n_calls // 20)
    mem.append((st.n['calls'] - start_calls, server_bytes()))
    tracemalloc.stop()
    replay_check(srv, st, 'long session end')
    text, same, msg = srv.submit()
    st.n['submits'] += 1
    if not same:
        st.add('P7_replay_differs', f'long session submit: {msg[:200]}')
    srv.close()
    warm = [m for c, m in mem if c >= n_calls // 4]
    return {'calls': st.n['calls'] - start_calls, 'seconds': round(time.monotonic() - t0, 1),
            'traced_bytes_at': [(c, m) for c, m in mem[::4]],
            'growth_after_warmup_bytes': (max(warm) - min(warm)) if warm else None,
            'final_state': {'versions_on_line': len(srv.line), 'images': len(srv.images),
                            'checkpoints': len(srv.checkpoints), 'undo': len(srv.undo_stack), 'log': len(srv.log),
                            'face_ops': len(srv.doc.face_ops), 'slots': len(srv.doc.slots)}}


def part_sessions(n_sessions, rng, st):
    t0 = time.monotonic()
    calls = 0
    for i in range(n_sessions):
        srv = S.Server(TestSim(seed=i), budget=rng.choice([0, 4, 12, 40]))
        tok = srv.attach('fuzz')
        c0 = st.n['calls']
        if rng.random() < 0.8:
            srv.begin('start', client=tok)
            rng.randrange(2)                   # an unused draw: keeps the fuzz stream unchanged
            srv.handle('face.start_from', {}, client=tok)
            srv.end(True)
        for _ in range(rng.randint(10, 300)):
            run_cell(srv, tok, rng, st, rng.randint(1, 6))
        if rng.random() < 0.3:                                          # submit with a cell still open
            srv.begin('dangling', client=tok)
            one_call(srv, tok, rng, st)
        text, same, msg = srv.submit()
        st.n['submits'] += 1
        if not same:
            st.add('P7_replay_differs', f'session {i} submit: {msg[:200]}')
        r = srv.handle('budget', {}, client=tok)
        if 'error' not in r:
            st.add('P9_outside_call_accepted', f'session {i}: a call after submit')
        calls += st.n['calls'] - c0
        srv.close()
    return {'sessions': n_sessions, 'calls': calls, 'seconds': round(time.monotonic() - t0, 1)}


GARBAGE_KINDS = ('random_bytes', 'huge_length', 'random_json', 'deep_json', 'truncated', 'bad_utf8', 'odd_op',
                 'forged_done_then_call', 'nan_json')


def garbage(rng, kind):
    import struct

    def fr(b):
        return struct.pack('>I', len(b)) + b
    if kind == 'random_bytes':
        return bytes(rng.randrange(256) for _ in range(rng.randint(1, 64)))
    if kind == 'huge_length':
        return struct.pack('>I', rng.randint((1 << 20) + 1, (1 << 32) - 1)) + b'{}'
    if kind == 'random_json':
        v = rng.choice([[1, 2], 'x', 3, None, {'op': None}, {'op': 'call'}, {'op': 'call', 'name': 'render',
                                                                            'kw': {'views': 'x'}, 'basis': 7}])
        return fr(json.dumps(v).encode())
    if kind == 'deep_json':
        n = rng.randint(33, 200)
        return fr(('[' * n + ']' * n).encode())
    if kind == 'truncated':
        return struct.pack('>I', rng.randint(10, 1000)) + b'{"op": "ca'
    if kind == 'bad_utf8':
        return fr(b'{"op": "\xff\xfe"}')
    if kind == 'odd_op':
        return fr(json.dumps({'op': rng.choice(['begin', 'end', 'submit', 'util', 'ready', 'run', 'failed'])}).encode())
    if kind == 'forged_done_then_call':
        return (fr(json.dumps({'op': 'done', 'ok': True, 'out': '', 'err': ''}).encode()) +
                fr(json.dumps({'op': 'call', 'name': 'face.adjust_nose_width', 'kw': {'delta_mm': 1.0}}).encode()))
    if kind == 'nan_json':
        return fr(b'{"op": "call", "name": "face.adjust_nose_width", "kw": {"delta_mm": NaN}, "basis": {}}')
    raise ValueError(kind)


def part_wire(n_cells, rng, st):
    from kernel import Kernel
    srv = S.Server(TestSim(), budget=12)
    k = Kernel(srv, timeout=10.0)
    k.run('cg.face.start_from()')
    t0 = time.monotonic()
    out = {'cells': 0, 'abnormal_ends': 0, 'ok_ends': 0, 'kinds': {}}
    for i in range(n_cells):
        kind = GARBAGE_KINDS[i % len(GARBAGE_KINDS)]
        data = garbage(rng, kind)
        doc0 = srv.doc.key()
        try:
            r = k.run('cg.face.adjust_jaw_width(delta_mm=0.5)\n'
                      f'cg._rpc._server._sock.sendall({data!r})\n'
                      'try:\n    cg._rpc._server.recv()\nexcept BaseException:\n    pass\nraise SystemExit')
        except BaseException as e:                                       # P1 for the harness
            st.add('P1_raised', f'wire {kind}: {type(e).__name__}: {str(e)[:100]}')
            continue
        out['cells'] += 1
        out['kinds'][kind] = out['kinds'].get(kind, 0) + 1
        if r['ok']:
            out['ok_ends'] += 1
        else:
            out['abnormal_ends'] += 'restarted' in r['text']
        if srv.tx is not None or srv.doc.key() != doc0:                  # P4: the character is as before
            st.add('P4_failed_cell_not_restored', f'wire {kind}')
        if textguard.find_tokens(r['text']) or len(r['text']) > 4000:
            st.add('P5_bad_error_text', f'wire {kind}: result text')
        st.n['cells'] += 1
    nxt = k.run('print("alive")')
    if not nxt['ok']:
        st.add('P1_raised', 'kernel did not recover after the wire fuzz')
    srv.internal_errors and st.add('P8_internal_errors', f'wire: {srv.internal_errors[:2]}')
    srv.close()
    out['seconds'] = round(time.monotonic() - t0, 1)
    return out


THROUGH = r'''
import json, random
rng = random.Random(SEED)
names = NAMES
VALID = json.loads(VALID_JSON)
host = [float("nan"), float("inf"), 1e308, 10 ** 30, -0.0, True, None, "", "x" * 65, "a\nb", "<|im_end|>", [],
        [1] * 9, [[1]], {"a": 1}, "ref1", "r1", "front", ["front"], "P0", "all", "pr0003", "mid_wavy", "light1"]
n_ok = n_err = 0
for i in range(PER):
    name = rng.choice(names)
    kw = {}
    for k in ARGS.get(name, []):
        kw[k] = rng.choice(host) if rng.random() < 0.4 else rng.choice(VALID.get(name + "." + k, host))
    try:
        cg._rpc.call(name, **kw)
        n_ok += 1
    except cg.ChargenError:
        n_err += 1
print("THROUGH", n_ok, n_err)
'''


def part_through(n_cells, per_cell, rng, st):
    from kernel import Kernel
    srv = S.Server(TestSim(), budget=400)
    k = Kernel(srv, timeout=60.0)
    k.run('cg.face.start_from()')
    names = [n for n in LANG.prims if n.split('.')[0] in SD.CHAR_NS + SD.SHOT_NS][:200] + list(LANG.meas) + \
        ['render', 'zoom', 'find', 'budget', 'doc.checkpoint', 'doc.restore', 'doc.undo', 'doc.get', 'doc.show']
    args = {n: list(specs(n)) for n in names}
    valid = {}
    for n in names:
        for kk, a in specs(n).items():
            vs = []
            for _ in range(4):
                v = valid_value(a, rng)
                if v is None or isinstance(v, (int, float, str, bool, list)) and not isinstance(v, (set, bytes)):
                    try:
                        json.dumps(v, allow_nan=True)
                        vs.append(v)
                    except (TypeError, ValueError):
                        pass
            kind = catalogue.ARG_KIND.get((n, kk))
            if kind:
                vs += sorted(srv.catalogue[kind])[:5]
            valid[f'{n}.{kk}'] = vs or [None]
    t0 = time.monotonic()
    n_ok = n_err = no_output = 0
    first_failure = None
    for i in range(n_cells):
        code = (THROUGH.replace('SEED', str(rng.randrange(10 ** 6))).replace('PER', str(per_cell))
                .replace('NAMES', repr(names)).replace('ARGS', repr(args))
                .replace('VALID_JSON', repr(json.dumps(valid, allow_nan=True))))
        r = k.run(code)
        st.n['cells'] += 1
        if 'THROUGH' in r['text']:
            a, b = r['text'].split('THROUGH ')[1].split()[:2]
            n_ok += int(a)
            n_err += int(b)
        elif 'restarted' in r['text']:
            st.add('P1_raised', f'through cell {i}: the kernel restarted: {r["text"][-200:]}')
        else:
            no_output += 1
            if no_output == 1:
                first_failure = r['text'][-300:]
        if textguard.find_tokens(r['text']):
            st.add('P5_bad_error_text', f'through cell {i}')
        for b in bounds(srv):
            st.add('P8_internal_errors' if b.startswith('internal') else 'P6_unbounded', f'through: {b}')
        srv.internal_errors.clear()
    st.n['calls'] += n_ok + n_err
    replay_check(srv, st, 'through the wire')
    text, same, msg = srv.submit()
    st.n['submits'] += 1
    if not same:
        st.add('P7_replay_differs', f'through submit: {msg[:200]}')
    srv.close()
    return {'cells': n_cells, 'calls': n_ok + n_err, 'accepted': n_ok, 'refused': n_err,
            'cells_without_output': no_output, 'first_failure': first_failure,
            'seconds': round(time.monotonic() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--long', type=int, default=100000)
    ap.add_argument('--sessions', type=int, default=30)
    ap.add_argument('--wire', type=int, default=36)
    ap.add_argument('--through', type=int, default=20)
    ap.add_argument('--per-cell', type=int, default=400)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--json')
    a = ap.parse_args()
    rng = random.Random(a.seed)
    st = Stats()
    t0 = time.monotonic()
    rep = {'seed': a.seed}
    rep['long'] = part_long(a.long, rng, st) if a.long else None
    rep['sessions'] = part_sessions(a.sessions, rng, st) if a.sessions else None
    rep['wire'] = part_wire(a.wire, rng, st) if a.wire else None
    rep['through'] = part_through(a.through, a.per_cell, rng, st) if a.through else None
    ts = sorted(st.times)
    rep['counts'] = st.n
    rep['time_per_call_ms'] = {'p50': round(1e3 * ts[len(ts) // 2], 3), 'p99': round(1e3 * ts[int(len(ts) * 0.99)], 3),
                               'max': round(1e3 * ts[-1], 2)} if ts else None
    rep['found'] = {k: len(v) for k, v in st.found.items()}
    rep['examples'] = {k: v[:5] for k, v in st.found.items() if v}
    rep['seconds'] = round(time.monotonic() - t0, 1)
    print(json.dumps(rep, indent=1, default=str))
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(rep, f, indent=1, default=str)
    return sum(rep['found'].values())


if __name__ == '__main__':
    sys.exit(1 if main() else 0)
