"""The wire (S35) and M0 exit 6: 10,000 malformed frames give errors and no crash (M1 item 8).

Plain Python: the worker's real request loop (worker.serve, the same code Blender runs; it imports bpy only inside the
scene operations) and the episode's control loop (Episode.serve) run in a thread here. m0_worker_test repeats the
fuzz against a real Blender worker. Every frame goes through the real receiver (Conn.recv) and must get the class the
wire rule gives it. CONTENT errors (a body that decodes to a non-object, a blob whose hash differs, an unknown op,
wrong argument types) each get one error reply with the stream still in step, on one long-lived connection. FRAMING
errors end the connection and the loop returns without raising: a length over the limit, a bad blob list, a blob of
the wrong length, a stream that ends inside a frame, and (M0 review SHOULD, M1 item 8) every body that does not decode
(not UTF-8, not JSON, NaN, 1e400, too deep, a 5,000-digit integer): its blob list is inside it, so reading on could
take a blob for a message (kind 16, 'bad body with blobs', is that desync: its blob is a valid hello that must never
be answered). Each framing kind also runs through a fresh real loop (3 samples each).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import stat  # noqa: E402
import struct  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import unittest  # noqa: E402
from contextlib import redirect_stdout  # noqa: E402

from m0_common import SS, wire  # noqa: E402

N_FUZZ = int(os.environ.get('M0_FUZZ_N', '10000'))
H = struct.Struct('>I')


def frame(body):
    return H.pack(len(body)) + body


def private_dir():
    d = tempfile.mkdtemp(prefix='m0w-')
    os.chmod(d, 0o700)
    return d


CONTENT, FRAMING, WIRE_OK = 'content', 'framing', 'ok'
N_KINDS = 17
# the class the RECEIVER gives each kind: WIRE_OK (a well-formed message the loop then refuses), CONTENT (a wire
# content error: the stream stays in step) or FRAMING; None: 'random bytes', framing unless the bytes decode
KIND_CLASS = {'random bytes': None, 'empty': FRAMING, 'not utf-8': FRAMING, 'not json': FRAMING,
              'not an object': CONTENT, 'non-finite': FRAMING, 'too deep': FRAMING, 'unknown op': WIRE_OK,
              'bad begin argument': WIRE_OK, 'op before begin': WIRE_OK, 'unexpected argument': WIRE_OK,
              'blob hash differs': CONTENT, 'odd id': WIRE_OK, 'unicode op': WIRE_OK, 'huge integer': FRAMING,
              'whitespace': FRAMING, 'bad body with blobs': FRAMING}
DESYNC_BLOB = json.dumps({'op': 'hello', 'id': 99}).encode()


def desync_frame(rng=None):
    """Kind 16: a body that does not decode, announcing one blob, then the blob, which is itself a valid message.
    Read on after the body and the blob would be answered as a hello with id 99 (the M0 review's desync)."""
    bad = (rng.choice([b'NaN', b'Infinity', b'1e400', b'"\xff"']) if rng else b'NaN')
    meta = json.dumps([{'n': len(DESYNC_BLOB), 'sha256': hashlib.sha256(DESYNC_BLOB).hexdigest()}]).encode()
    return frame(b'{"op": "hello", "id": 5, "x": ' + bad + b', "blobs": ' + meta + b'}') + frame(DESYNC_BLOB)


def classify(raw):
    """The class the real receiver (Conn.recv) gives a raw frame and its blob frames: 'ok', CONTENT or FRAMING."""
    a, b = socket.socketpair()
    ca, cb = wire.Conn(a), wire.Conn(b)
    try:
        ca.send_raw(raw, 10)
        try:
            cb.recv(timeout=10)
            return 'ok'
        except wire.WireError as e:
            return FRAMING if e.framing else CONTENT
    finally:
        ca.close()
        cb.close()


def expected_class(raw, kind):
    want = KIND_CLASS[kind]
    if want is not None:
        return want
    (n,) = H.unpack(raw[:4])                         # random bytes: framing exactly when the body does not decode
    try:
        obj = wire.decode(raw[4:4 + n])
    except wire.WireError:
        return FRAMING
    return CONTENT if not isinstance(obj, dict) else WIRE_OK


def malformed(rng, i):
    """One malformed frame (raw bytes, possibly with its blob frames) and its kind (KIND_CLASS gives its class)."""
    k = i % N_KINDS
    if k == 16:
        return desync_frame(rng), 'bad body with blobs'
    if k == 0:
        return frame(bytes(rng.getrandbits(8) for _ in range(rng.randint(1, 300)))), 'random bytes'
    if k == 1:
        return frame(b''), 'empty'
    if k == 2:
        return frame(rng.choice([b'\xff\xfe', b'{"op": "\xc3"}', b'\xed\xa0\x80'])), 'not utf-8'
    if k == 3:
        return frame(rng.choice([b'{"op": "hello"', b'{op: 1}', b'{"a": 1}}', b"{'op': 'hello'}", b'hello',
                                 b'{"op":"hello",}', b'[1, 2'])), 'not json'
    if k == 4:
        return frame(rng.choice([b'[]', b'1', b'"hello"', b'null', b'true', b'[{"op": "hello"}]'])), 'not an object'
    if k == 5:
        return frame(rng.choice([b'{"op": "hello", "x": NaN}', b'{"x": Infinity}', b'{"x": -Infinity}',
                                 b'{"op": "begin", "episode": 1e400}', b'{"x": [-1e999]}'])), 'non-finite'
    if k == 6:
        d = rng.randint(33, 3000)
        return frame(b'{"op": "hello", "x": ' + b'[' * d + b']' * d + b'}'), 'too deep'
    if k == 7:
        return frame(json.dumps({'op': rng.choice(['nope', '', 'HELLO', 'load_template ', '__init__', 'ops', 7, None,
                                                   ['hello'], {'op': 'hello'}]), 'id': i}).encode()), 'unknown op'
    if k == 8:
        return frame(json.dumps({'op': 'begin', 'id': i, 'episode': rng.choice(
            [None, '', 'x' * 65, 3, [], {}])}).encode()), 'bad begin argument'
    if k == 9:
        return frame(json.dumps({'op': rng.choice(['materialize', 'render', 'eval_mesh', 'digests', 'load_template',
                                                   'configure', 'end']), 'id': i}).encode()), 'op before begin'
    if k == 10:
        return frame(json.dumps({'op': 'hello', 'id': i, 'zz': rng.randint(0, 9)}).encode()), 'unexpected argument'
    if k == 11:
        b = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 64)))
        meta = [{'n': len(b), 'sha256': hashlib.sha256(b + b'x').hexdigest()}]
        return frame(json.dumps({'op': 'hello', 'id': i, 'blobs': meta}).encode()) + frame(b), 'blob hash differs'
    if k == 12:
        return frame(json.dumps({'id': rng.choice([True, 'x', 1.5, None, [1], {'a': 1}]),
                                 'op': rng.choice(['nope', 'materialize'])}).encode()), 'odd id'
    if k == 13:
        return frame(('{"op": "' + 'é' * rng.randint(1, 5000) + '"}').encode()), 'unicode op'
    if k == 14:
        return frame(b'{"op": "hello", "id": 1' + b'0' * rng.randint(5000, 6000) + b'}'), 'huge integer'
    return frame(b' ' * rng.randint(1, 4096)), 'whitespace'


class Loop:
    """A request loop (worker.serve or Episode.serve) in a thread, with a client connection to it."""

    def __init__(self, kind):
        self.dir = private_dir()
        self.error = None
        self.out = io.StringIO()
        if kind == 'worker':
            import worker as WK
            target, args, name = WK.serve, (self.dir, {'device': 'CPU', 'lib': '/nonexistent', 'out': self.dir}), \
                'worker.sock'
        else:
            import episode as EP
            ep = EP.Episode.__new__(EP.Episode)
            ep.closed = False
            ep.n = 0

            def control(msg):                   # the real control's shape: two ops, ValueError on any other
                ep.n += 1
                op = msg.get('op')
                if op == 'info':
                    return {'op': 'info'}
                if op == 'close':
                    ep.close()
                    return {'bye': True}
                raise ValueError(f'unknown control op {str(op)[:40]!r}')

            def close():
                ep.closed = True
            ep.control, ep.close = control, close
            target, args, name = ep.serve, (self.dir,), 'control.sock'
            self.ep = ep

        def run():
            try:
                with redirect_stdout(self.out):
                    target(*args)
            except BaseException as e:          # noqa: BLE001 - the test reports it
                self.error = e
        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        self.conn = wire.Conn(wire.connect_unix(os.path.join(self.dir, name), timeout=20))

    def ask(self, raw=None, msg=None, timeout=20):
        if raw is not None:
            self.conn.send_raw(raw, timeout)
        else:
            self.conn.send(msg, timeout=timeout)
        return self.conn.recv(timeout=timeout)[0]

    def finish(self, timeout=20):
        self.t.join(timeout)
        self.conn.close()
        shutil.rmtree(self.dir, ignore_errors=True)
        return not self.t.is_alive()


class Wire(unittest.TestCase):
    def test_roundtrip_and_strictness(self):
        for obj in ({'op': 'hello', 'id': 1}, {'a': [1, 2.5, None, True, 'é']}, {'deep': [[[[0]]]]}):
            self.assertEqual(wire.decode(wire.encode(obj)), obj)
        for bad in ({'x': float('nan')}, {'x': float('inf')}, {'x': object()}, {'x': b'bytes'}):
            with self.assertRaises(wire.WireError):
                wire.encode(bad)
        for text in (b'{"x": NaN}', b'{"x": Infinity}', b'{"x": -Infinity}', b'{"x": 1e400}', b'{"x": -2e308}',
                     b'\xff', b'{"x": 1', b'{"x": ' + b'[' * 40 + b']' * 40 + b'}'):
            with self.assertRaises(wire.WireError) as cm:
                wire.decode(text)
            self.assertFalse(cm.exception.framing)
        self.assertEqual(wire.decode(b'{"x": 1.7976931348623157e308}')['x'], 1.7976931348623157e308)

    def test_depth_limit_is_32(self):
        def nest(d):
            o = 0
            for _ in range(d):
                o = [o]
            return o
        self.assertTrue(wire.depth_ok(nest(32)))
        self.assertFalse(wire.depth_ok(nest(33)))
        self.assertTrue(wire.depth_ok(nest(10 ** 5), limit=10 ** 6))     # iterative: no recursion limit
        with self.assertRaises(wire.WireError):
            wire.encode({'x': nest(32)})                                 # the message dict adds one level

    def test_frame_size_limit(self):
        ok = {'x': 'a' * (wire.MAX_FRAME - 10)}
        self.assertLessEqual(len(wire.encode(ok)), wire.MAX_FRAME)
        with self.assertRaises(wire.WireError):
            wire.encode({'x': 'a' * wire.MAX_FRAME})

    def test_blobs_roundtrip_and_hash_check_keeps_the_stream(self):
        a, b = socket.socketpair()
        ca, cb = wire.Conn(a), wire.Conn(b)
        rest = os.urandom(406140)
        t = threading.Thread(target=ca.send, args=({'op': 'materialize', 'id': 1}, [rest, b'']))
        t.start()                                    # 406 KB is more than a socket buffer: send from a thread
        msg, blobs = cb.recv(timeout=10)
        t.join(10)
        self.assertEqual(blobs, [rest, b''])
        self.assertEqual(msg['blobs'][0], {'n': len(rest), 'sha256': hashlib.sha256(rest).hexdigest()})
        meta = [{'n': 3, 'sha256': '0' * 64}]
        ca.send_raw(frame(json.dumps({'op': 'x', 'blobs': meta}).encode()) + frame(b'abc'))
        with self.assertRaises(wire.WireError) as cm:
            cb.recv(timeout=10)
        self.assertFalse(cm.exception.framing)
        ca.send({'op': 'after'})
        self.assertEqual(cb.recv(timeout=10)[0], {'op': 'after'})        # still in step
        with self.assertRaises(wire.WireError):
            ca.send({'op': 'x'}, [b''] * (wire.MAX_BLOBS + 1))
        ca.close()
        with self.assertRaises(EOFError):
            cb.recv(timeout=10)
        cb.close()

    def test_framing_errors(self):
        cases = [
            (H.pack(wire.MAX_FRAME + 1), 'over the'),
            (frame(json.dumps({'blobs': 'x'}).encode()), 'bad blob list'),
            (frame(json.dumps({'blobs': [{'n': 5, 'sha256': '0' * 64}]}).encode()) + frame(b'abc'), 'differs'),
            (frame(json.dumps({'blobs': [{'n': wire.MAX_BLOB + 1, 'sha256': '0' * 64}]}).encode()), 'bad blob list'),
            (frame(json.dumps({'blobs': [{'n': 1, 'sha256': '0' * 64}]}).encode()) + H.pack(wire.MAX_BLOB + 1),
             'over the'),
            # M1 item 8: every body that does not decode is framing (its blob count is unknowable)
            (frame(b'{"x": NaN}'), 'cannot be trusted'), (frame(b'{"x": 1e400}'), 'cannot be trusted'),
            (frame(b'\xff\xfe'), 'not UTF-8'), (frame(b'{"op": "hel'), 'not JSON'),
            (frame(b'{"x": ' + b'[' * 40 + b']' * 40 + b'}'), 'too deep'), (frame(b''), 'not JSON'),
            (desync_frame(), 'cannot be trusted'),
        ]
        for raw, want in cases:
            a, b = socket.socketpair()
            ca, cb = wire.Conn(a), wire.Conn(b)
            ca.send_raw(raw)
            with self.assertRaises(wire.WireError) as cm:
                cb.recv(timeout=5)
            self.assertTrue(cm.exception.framing, want)
            self.assertIn(want, str(cm.exception))
            ca.close()
            cb.close()
        a, b = socket.socketpair()
        ca, cb = wire.Conn(a), wire.Conn(b)
        ca.send_raw(H.pack(100) + b'{"op"')
        ca.close()
        with self.assertRaises(wire.WireError) as cm:
            cb.recv(timeout=5)
        self.assertTrue(cm.exception.framing)
        cb.close()

    def test_the_desync_blob_is_never_read_as_a_message(self):
        """The M0 review's wire_desync.py: before the fix the 2nd recv returned the blob as
        {'op': 'hello', 'id': 99}."""
        a, b = socket.socketpair()
        ca, cb = wire.Conn(a), wire.Conn(b)
        ca.send_raw(desync_frame())
        with self.assertRaises(wire.WireError) as cm:
            cb.recv(timeout=5)
        self.assertTrue(cm.exception.framing)
        ca.close()                                   # the receiver closes after a framing error; nothing else is read
        cb.close()

    def test_a_non_object_body_is_content_and_keeps_step(self):
        a, b = socket.socketpair()
        ca, cb = wire.Conn(a), wire.Conn(b)
        ca.send_raw(frame(b'[1, 2]') + frame(json.dumps({'op': 'after'}).encode()))
        with self.assertRaises(wire.WireError) as cm:
            cb.recv(timeout=5)
        self.assertFalse(cm.exception.framing)
        self.assertEqual(cb.recv(timeout=5)[0], {'op': 'after'})
        ca.close()
        cb.close()

    def test_timeout_is_framing(self):
        a, b = socket.socketpair()
        cb = wire.Conn(b)
        with self.assertRaises(wire.WireError) as cm:
            cb.recv(timeout=0.3)
        self.assertTrue(cm.exception.framing)
        a.close()
        cb.close()

    def test_private_directory_and_socket_mode(self):
        d = private_dir()
        self.addCleanup(shutil.rmtree, d, True)
        self.assertTrue(wire.private_dir_ok(d))
        s, p = wire.listen_unix(d, 'x.sock')
        self.assertEqual(stat.S_IMODE(os.stat(p).st_mode), 0o600)
        c = wire.connect_unix(p, timeout=5)
        peer, _ = s.accept()
        self.assertEqual(wire.peer_uid(peer), os.getuid())
        self.assertEqual(wire.peer_pid(peer), os.getpid())
        for x in (c, peer, s):
            x.close()
        os.chmod(d, 0o750)
        self.assertFalse(wire.private_dir_ok(d))
        with self.assertRaises(wire.WireError):
            wire.listen_unix(d, 'y.sock')
        self.assertFalse(wire.private_dir_ok(os.path.join(d, 'missing')))
        os.chmod(d, 0o700)
        link = d + '_link'
        os.symlink(d, link)
        self.addCleanup(os.unlink, link)
        self.assertFalse(wire.private_dir_ok(link))                      # lstat: a symlink is not the directory


class Fuzz(unittest.TestCase):
    """M0 exit 6 on the worker's request loop (plain Python), plus the episode's control loop."""

    def framing_in_a_fresh_loop(self, kind, raw, k):
        """One framing frame through a fresh real loop: one error reply marked framing, then the loop closes the
        connection (nothing else is ever answered: the desync's hello id 99 included) and returns cleanly."""
        L = Loop(kind)
        rep = L.ask(raw=raw)
        self.assertIn('error', rep, (k, rep))
        self.assertTrue(rep.get('framing'), (k, rep))
        self.assertIsNone(rep.get('id'))
        with self.assertRaises((EOFError, wire.WireError), msg=k):
            more = L.conn.recv(timeout=10)
            self.fail(f'{k}: the loop answered after a framing error: {more}')
        self.assertTrue(L.finish(), f'{k}: the loop did not return')
        self.assertIsNone(L.error, repr(L.error))
        if kind == 'worker':
            self.assertIn('@@WORKER_EXIT@@', L.out.getvalue())

    def fuzz(self, kind, n):
        L = Loop(kind)
        rng = random.Random(f'm0-fuzz-{kind}')
        kinds, classes, samples = {}, {}, {}
        for i in range(n):
            raw, k = malformed(rng, i)
            cls = classify(raw)                       # the real receiver, on its own socket pair
            self.assertEqual(cls, expected_class(raw, k), (i, k))
            kinds[k] = kinds.get(k, 0) + 1
            classes[cls] = classes.get(cls, 0) + 1
            if cls == FRAMING:
                if len(samples.setdefault(k, [])) < 3:
                    samples[k].append(raw)
                continue
            rep = L.ask(raw=raw)                      # content or a refused message: answered, stream in step
            self.assertIn('error', rep, (i, k, rep))
            self.assertNotIn('ok', rep)
            self.assertFalse(rep.get('framing'), (i, k, rep))
            if k == 'odd id':
                self.assertIsNone(rep['id'])
            if i % 997 == 0:                                              # still serving, in step
                ok = L.ask(msg={'op': 'hello' if kind == 'worker' else 'info', 'id': 10 ** 6 + i})
                self.assertIn('ok', ok, ok)
                self.assertEqual(ok['id'], 10 ** 6 + i)
        ok = L.ask(msg={'op': 'hello' if kind == 'worker' else 'info', 'id': 7})
        self.assertIn('ok', ok)
        L.conn.send({'op': 'close', 'id': 8})
        rep = L.conn.recv(timeout=10)[0]
        self.assertEqual(rep['ok'], {'bye': True})
        self.assertTrue(L.finish(), 'the loop did not return')
        self.assertIsNone(L.error, repr(L.error))
        for k, raws in sorted(samples.items()):
            for raw in raws:
                self.framing_in_a_fresh_loop(kind, raw, k)
        return kinds, classes, samples

    def test_worker_loop_10000_malformed_frames(self):
        kinds, classes, samples = self.fuzz('worker', N_FUZZ)
        self.assertEqual(sum(kinds.values()), N_FUZZ)
        self.assertEqual(len(kinds), N_KINDS)
        self.assertGreater(classes.get(CONTENT, 0) + classes.get(WIRE_OK, 0), N_FUZZ // 3)
        self.assertGreater(classes.get(FRAMING, 0), N_FUZZ // 3)
        self.assertEqual(sorted(samples), sorted({k for k, c in KIND_CLASS.items() if c == FRAMING} | {'random bytes'}))

    def test_episode_control_loop_malformed_frames(self):
        self.fuzz('episode', max(N_KINDS, N_FUZZ // 5))

    def test_arguments_after_begin(self):
        """M0 review NOTE: nothing fuzzed arguments after begin. 2,000 well-formed requests with random arguments to
        the scene ops get one reply each (an error: no template in plain Python), the stream stays in step."""
        L = Loop('worker')
        self.assertIn('ok', L.ask(msg={'op': 'begin', 'id': 1, 'episode': 'fuzz-args'}))
        rng = random.Random('m1-args')
        pool = [None, 0, -1, 1.5, 1e300, True, '', 'x', 'topo', 'mh', 'P0', 'P2', 'front', ['front'], ['front'] * 9,
                [], {}, [1, 2], {'a': 1}, '/tmp', '../x', 'é' * 50, {'face': 0}, [{'part': 'face'}]]
        names = {'materialize': ('specs', 'blob_of'), 'render': ('tier', 'views', 'out_dir'),
                 'load_template': ('kind', 'char', 'lib', 'shape_keys', 'ev', 'blob'), 'eval_mesh': ('armature',),
                 'digests': (), 'configure': ('persistent_data',)}
        for i in range(2000):
            op = rng.choice(sorted(names))
            keys = list(names[op]) + ['zz', 'out', 'blobs_x']
            kw = {kk: rng.choice(pool) for kk in rng.sample(keys, rng.randint(0, min(4, len(keys))))}
            rep = L.ask(msg=dict(kw, op=op, id=100 + i))
            self.assertEqual(rep.get('id'), 100 + i, (op, kw, rep))
            self.assertIn('error', rep, (op, kw, rep))
        self.assertEqual(L.ask(msg={'op': 'hello', 'id': 9})['ok']['episode'], 'fuzz-args')
        L.conn.send({'op': 'close', 'id': 10})
        L.conn.recv(timeout=10)
        self.assertTrue(L.finish())
        self.assertIsNone(L.error, repr(L.error))

    def test_framing_errors_end_the_worker_loop_cleanly(self):
        for raw, want in ((H.pack(wire.MAX_FRAME + 1), 'over the'),
                          (frame(json.dumps({'op': 'hello', 'blobs': [{'n': -1}]}).encode()), 'bad blob list'),
                          (frame(json.dumps({'op': 'hello', 'blobs': [{'n': 9, 'sha256': '0' * 64}]}).encode())
                           + frame(b'short'), 'differs')):
            L = Loop('worker')
            rep = L.ask(raw=raw)
            self.assertIn(want, rep.get('error', ''))
            with self.assertRaises((EOFError, wire.WireError)):
                L.conn.recv(timeout=10)                                  # the worker closed the connection
            self.assertTrue(L.finish(), 'the loop did not return')
            self.assertIsNone(L.error, repr(L.error))
            self.assertIn('@@WORKER_EXIT@@', L.out.getvalue())

    def test_stream_ending_inside_a_frame(self):
        L = Loop('worker')
        L.conn.send_raw(H.pack(50) + b'{"op": "hel')
        L.conn.sock.shutdown(socket.SHUT_WR)
        rep = L.conn.recv(timeout=10)[0]
        self.assertIn('inside', rep.get('error', ''))
        self.assertTrue(L.finish())
        self.assertIsNone(L.error, repr(L.error))

    def test_worker_refuses_a_second_begin(self):
        """M0 exit 5 on the loop (m0_worker_test repeats it in Blender)."""
        L = Loop('worker')
        self.assertEqual(L.ask(msg={'op': 'begin', 'id': 1, 'episode': 'e1'})['ok'], {'episode': 'e1'})
        r = L.ask(msg={'op': 'begin', 'id': 2, 'episode': 'e2'})
        self.assertTrue(r.get('refused'))
        self.assertIn('never reused', r['error'])
        self.assertEqual(L.ask(msg={'op': 'hello', 'id': 3})['ok']['episode'], 'e1')
        L.conn.send({'op': 'close', 'id': 4})
        L.conn.recv(timeout=10)
        self.assertTrue(L.finish())

    def test_one_connection_only(self):
        L = Loop('worker')
        self.assertIn('ok', L.ask(msg={'op': 'hello', 'id': 0}))         # the loop runs: accept and unlink are done
        self.assertFalse(os.path.exists(os.path.join(L.dir, 'worker.sock')))
        with self.assertRaises(wire.WireError):
            wire.connect_unix(os.path.join(L.dir, 'worker.sock'), timeout=0.5)
        L.conn.send({'op': 'close', 'id': 1})
        L.conn.recv(timeout=10)
        self.assertTrue(L.finish())


if __name__ == '__main__':
    print('scene_server:', SS)
    unittest.main()
