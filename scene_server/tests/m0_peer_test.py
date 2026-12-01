"""P22 (20:05): every peer-credential check in scene_server refuses a peer it cannot identify.

wire.peer_uid and wire.peer_pid return None when SO_PEERCRED cannot be read (wire.py:224-238). Before P22, episode.py
and worker.py read `if uid is not None and uid != os.getuid()`, so a None let the peer through (fail open). wire.py
stays unchanged; the refusal lives at each call site, and this file guards it:

  Static     every reference to peer_uid or peer_pid in scene_server (outside tests/ and wire.py's own definitions)
             is `name = <...>.peer_uid(sock)` (or peer_pid), followed at once by
             `if name is None or name != <expected>:` (or `not in`), with no else, whose body ends in a raise.
             No file reads SO_PEERCRED itself, except wire.py inside those two functions. New code under
             scene_server (box/) is covered when it lands; runner/ (link.py's pid and uid checks) is scanned too
             (P22 NIT 5).
  Behaviour  Episode.serve and worker.serve run for real on a 0700 socket directory: a peer whose uid reads as None,
             or as another uid, is refused (SystemExit, the connection closed, no request answered); our own uid is
             served.

    cd procedural-heads && nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m0_peer_test.py
(also in m0_run.py's plain list; no Blender).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ast  # noqa: E402
import io  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import tempfile  # noqa: E402
import threading  # noqa: E402
import unittest  # noqa: E402
from contextlib import redirect_stdout  # noqa: E402
from unittest import mock  # noqa: E402

from m0_common import SS, wire  # noqa: E402

PEER = ('peer_uid', 'peer_pid')
CRED = 'SO_PEERCRED'
ROOTS = (SS, os.path.join(os.path.dirname(SS), 'design', 'primitives', 'proto'),
         os.path.join(os.path.dirname(SS), 'design', 'primitives', 'r2'),    # proto and r2: no site today
         os.path.join(os.path.dirname(SS), 'runner'))                        # P24b (P22 NIT 5): link.py's two
SITES = {'episode.py': 1, 'worker.py': 1,          # the known call sites (at least these; new ones must be canonical);
         'link.py': 2}                             # runner/episode.py has none, so 'episode.py' stays scene_server's 1
# Reviewed named uids a peer_uid check may compare against, per file (path from its scan root). box/slots.py's
# keeper_uid is the slot record's uid: Session.spawn passes k.uid (test_box_t12 checks it by behaviour).
NAMED_UIDS = {'box/slots.py': ('keeper_uid',)}


# ------------------------------------------------------------------------------------------------- static scan
def _blocks(tree):
    """Every statement list in the tree (bodies, else branches, finally blocks, handlers, match cases)."""
    for node in ast.walk(tree):
        for field in ('body', 'orelse', 'finalbody'):
            seq = getattr(node, field, None)
            if isinstance(seq, list) and seq and isinstance(seq[0], ast.stmt):
                yield seq


def _is_peer_call(node):
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return (isinstance(f, ast.Attribute) and f.attr in PEER) or (isinstance(f, ast.Name) and f.id in PEER)


def _is_getuid(node):
    """`os.getuid()` with no argument."""
    return (isinstance(node, ast.Call) and not node.args and not node.keywords and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'getuid' and isinstance(node.func.value, ast.Name) and node.func.value.id == 'os')


def _one_uid(node, var, name):
    """`os.getuid()`, or a uid that file `name` may name (NAMED_UIDS, reviewed). Never the checked variable itself, a
    set, a constant, another call or any other name (v3 final review SHOULD)."""
    if _is_getuid(node):
        return True
    if not isinstance(node, ast.Name) or node.id == var:
        return False
    return node.id in NAMED_UIDS.get(name, ())


def _refuses_none(stmt, var, kind='peer_uid', name=''):
    """`if var is None or var != X:` (or `var not in X`), no else, body = plain expressions then a raise. For
    peer_uid the test is `!=` against one uid: `os.getuid()`, or a name that NAMED_UIDS lists for file `name` (v2
    review NIT 1 and the v3 SHOULD: a set such as (os.getuid(), 0), a constant, another call, the variable itself or
    an unlisted name is flagged); `not in` stays for peer_pid only."""
    if not isinstance(stmt, ast.If) or stmt.orelse:
        return False
    t = stmt.test
    if not (isinstance(t, ast.BoolOp) and isinstance(t.op, ast.Or) and len(t.values) == 2):
        return False
    a, b = t.values
    is_none = (isinstance(a, ast.Compare) and isinstance(a.left, ast.Name) and a.left.id == var and len(a.ops) == 1
               and isinstance(a.ops[0], ast.Is) and isinstance(a.comparators[0], ast.Constant)
               and a.comparators[0].value is None)
    differs = (isinstance(b, ast.Compare) and isinstance(b.left, ast.Name) and b.left.id == var and len(b.ops) == 1
               and isinstance(b.ops[0], (ast.NotEq, ast.NotIn)))
    if kind == 'peer_uid':
        differs = differs and isinstance(b.ops[0], ast.NotEq) and _one_uid(b.comparators[0], var, name)
    body = stmt.body
    ends = bool(body) and isinstance(body[-1], ast.Raise) and all(isinstance(s, ast.Expr) for s in body[:-1])
    return is_none and differs and ends


def check_source(src, name, allow_defs=False):
    """(sites, problems) for one file. sites: [(name, line)] of canonical checks. problems: [(name, line, why)].
    allow_defs: wire.py, where peer_uid and peer_pid are defined and may read SO_PEERCRED inside themselves."""
    tree = ast.parse(src, filename=name)
    sites, problems, ok_calls = [], [], set()
    for seq in _blocks(tree):
        for i, st in enumerate(seq):
            if not (isinstance(st, ast.Assign) and _is_peer_call(st.value)):
                continue
            tgt = st.targets[0] if len(st.targets) == 1 else None
            f = st.value.func
            kind = f.attr if isinstance(f, ast.Attribute) else f.id
            if isinstance(tgt, ast.Name) and i + 1 < len(seq) and _refuses_none(seq[i + 1], tgt.id, kind, name):
                ok_calls.add(id(st.value.func))
                sites.append((name, st.lineno))
    inside_defs = set()
    if allow_defs:
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in PEER:
                inside_defs.update(id(n) for n in ast.walk(node))
    for node in ast.walk(tree):
        line = getattr(node, 'lineno', 0)
        if isinstance(node, ast.Attribute) and node.attr in PEER or isinstance(node, ast.Name) and node.id in PEER:
            if id(node) not in ok_calls:
                problems.append((name, line, 'a peer_uid/peer_pid use that is not `x = peer_xxx(sock)` followed at '
                                             'once by `if x is None or x != ...: raise`'))
        elif isinstance(node, (ast.ImportFrom, ast.Import)):
            if any(a.name.split('.')[-1] in PEER or a.name.split('.')[-1] == CRED for a in node.names):
                problems.append((name, line, 'peer_uid/peer_pid/SO_PEERCRED imported by name'))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in PEER + (CRED,):
            problems.append((name, line, f'the name {node.value!r} as a string (getattr?)'))
        elif (isinstance(node, ast.Attribute) and node.attr == CRED or isinstance(node, ast.Name) and node.id == CRED) \
                and id(node) not in inside_defs:
            problems.append((name, line, 'SO_PEERCRED read outside wire.peer_uid/peer_pid'))
    return sites, problems


def scan(root):
    """Every .py file under root (scene_server), tests/ directories and __pycache__ aside."""
    sites, problems, n = [], [], 0
    for dirpath, dirnames, files in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in ('tests', '__pycache__'))
        for f in sorted(files):
            if not f.endswith('.py'):
                continue
            p = os.path.join(dirpath, f)
            rel = os.path.relpath(p, root)
            with open(p, encoding='utf-8') as fh:
                s, pr = check_source(fh.read(), rel, allow_defs=(rel == 'wire.py'))
            sites += s
            problems += pr
            n += 1
    return sites, problems, n


class Static(unittest.TestCase):
    def test_every_peer_check_in_scene_server_refuses_none(self):
        sites, problems, n = [], [], 0
        for r in ROOTS:
            s, p, k = scan(r)
            sites, problems, n = sites + s, problems + p, n + k
        self.assertGreater(n, 10, 'the scan read the scene_server tree')
        self.assertEqual(problems, [], 'a peer-credential check that does not refuse None')
        found = {}
        for f, _ in sites:
            found[f] = found.get(f, 0) + 1
        for f, k in SITES.items():
            self.assertEqual(found.get(f, 0), k, f'{f}: expected {k} canonical peer check(s), found {found}')

    def test_the_scanner_tells_the_forms_apart(self):
        good = ('uid = wire.peer_uid(s)\nif uid is None or uid != os.getuid():\n    s.close()\n'
                '    raise SystemExit("no")\n')
        self.assertEqual(check_source(good, 'g.py'), ([('g.py', 1)], []))
        named = 'uid = wire.peer_uid(s)\nif uid is None or uid != keeper_uid:\n    raise KeeperError("no")\n'
        self.assertEqual(check_source(named, 'box/slots.py')[1], [])        # box/slots.py's form (S33), listed
        for where in ('g.py', 'slots.py', 'box/keeper.py'):                  # the same name, unlisted there
            self.assertNotEqual(check_source(named, where)[1], [], f'keeper_uid in {where}: the scanner must flag it')
        good_pid = 'pid = wire.peer_pid(s)\nif pid is None or pid not in allowed:\n    raise SandboxError("no")\n'
        self.assertEqual(check_source(good_pid, 'g.py')[1], [])
        bad = {
            'fail_open': 'uid = wire.peer_uid(s)\nif uid is not None and uid != os.getuid():\n    raise X\n',
            'no_none_test': 'uid = wire.peer_uid(s)\nif uid != os.getuid():\n    raise X\n',
            'not_next': 'uid = wire.peer_uid(s)\nlog(uid)\nif uid is None or uid != 1:\n    raise X\n',
            'inline_call': 'if wire.peer_uid(s) != os.getuid():\n    raise X\n',
            'unchecked': 'uid = wire.peer_uid(s)\n',
            'else_branch': 'uid = wire.peer_uid(s)\nif uid is None or uid != 1:\n    raise X\nelse:\n    pass\n',
            'returns': 'def f(s):\n    uid = wire.peer_uid(s)\n    if uid is None or uid != 1:\n        return\n',
            'passes': 'uid = wire.peer_uid(s)\nif uid is None or uid != 1:\n    pass\n',
            'swapped_or': 'uid = wire.peer_uid(s)\nif uid != 1 or uid is None:\n    raise X\n',
            'and_op': 'uid = wire.peer_uid(s)\nif uid is None and uid != 1:\n    raise X\n',
            'try_in_body': 'uid = wire.peer_uid(s)\nif uid is None or uid != 1:\n    try:\n        x()\n'
                           '    finally:\n        y()\n    raise X\n',
            'alias': 'f = wire.peer_uid\nuid = f(s)\nif uid is None or uid != 1:\n    raise X\n',
            'from_import': 'from wire import peer_uid\n',
            'getattr': 'uid = getattr(wire, "peer_uid")(s)\nif uid is None or uid != 1:\n    raise X\n',
            'tuple_target': 'uid, = wire.peer_uid(s),\nif uid is None or uid != 1:\n    raise X\n',
            'own_peercred': 'c = s.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)\n',
            'peercred_import': 'from socket import SO_PEERCRED\n',
            'uid_set_with_root': 'uid = wire.peer_uid(s)\nif uid is None or uid not in (os.getuid(), 0):\n'
                                 '    raise X\n',                  # v2 review rv3 (NIT 1)
            'uid_constant': 'uid = wire.peer_uid(s)\nif uid is None or uid != 1000:\n    raise X\n',
            'uid_geteuid': 'uid = wire.peer_uid(s)\nif uid is None or uid != os.geteuid():\n    raise X\n',
            'uid_not_in_name': 'uid = wire.peer_uid(s)\nif uid is None or uid not in allowed:\n    raise X\n',
            'uid_attribute': 'uid = wire.peer_uid(s)\nif uid is None or uid != self.uid:\n    raise X\n',
            'uid_self': 'uid = wire.peer_uid(s)\nif uid is None or uid != uid:\n    raise X\n',     # v3 SHOULD
            'listed_name_self': 'keeper_uid = wire.peer_uid(s)\nif keeper_uid is None or keeper_uid != keeper_uid:\n'
                                '    raise X\n',
            'uid_unlisted_name': 'uid = wire.peer_uid(s)\nif uid is None or uid != owner_uid:\n    raise X\n',
            'uid_from_message': 'want = msg["uid"]\nuid = wire.peer_uid(s)\nif uid is None or uid != want:\n'
                                '    raise X\n',
        }
        for k, src in bad.items():
            for where in ('b.py', 'box/slots.py'):
                self.assertNotEqual(check_source(src, where)[1], [], f'{k} in {where}: the scanner must flag it')

    def test_wire_definitions_are_allowed_and_nothing_else_there(self):
        with open(os.path.join(SS, 'wire.py'), encoding='utf-8') as f:
            src = f.read()
        self.assertEqual(check_source(src, 'wire.py', allow_defs=True)[1], [])
        self.assertNotEqual(check_source(src + '\nx = socket.SO_PEERCRED\n', 'wire.py', allow_defs=True)[1], [])
        self.assertNotEqual(check_source(src, 'wire.py', allow_defs=False)[1], [], 'outside wire.py it is flagged')


# ------------------------------------------------------------------------------------------------- behaviour
class Serve:
    """A real request loop (worker.serve or Episode.serve) in a thread, and one client connection to it."""

    def __init__(self, kind):
        self.dir = tempfile.mkdtemp(prefix='cgpeer-')            # mode 0700
        self.error, self.handled, self.out = None, [], io.StringIO()
        if kind == 'worker':
            import worker as WK
            self.mod = WK
            target, args, name = WK.serve, (self.dir, {'device': 'CPU', 'lib': '/nonexistent', 'out': self.dir},
                                            30.0), 'worker.sock'
        else:
            import episode as EP
            self.mod = EP
            ep = EP.Episode.__new__(EP.Episode)
            ep.closed = False

            def control(msg):
                self.handled.append(msg.get('op'))
                if msg.get('op') == 'close':
                    ep.closed = True
                    return {'bye': True}
                return {'op': msg.get('op')}

            def close():
                ep.closed = True
            ep.control, ep.close = control, close
            target, args, name = ep.serve, (self.dir,), 'control.sock'

        def run():
            try:
                with redirect_stdout(self.out):
                    target(*args)
            except BaseException as e:          # noqa: BLE001 - the test reports it
                self.error = e
        self.t = threading.Thread(target=run, daemon=True)
        self.t.start()
        self.sock = wire.connect_unix(os.path.join(self.dir, name), timeout=20)

    def finish(self, timeout=20):
        self.t.join(timeout)
        self.sock.close()
        shutil.rmtree(self.dir, ignore_errors=True)
        return not self.t.is_alive()


class Behaviour(unittest.TestCase):
    def refused(self, kind, fake):
        with mock.patch.object(wire, 'peer_uid', return_value=fake):
            sv = Serve(kind)
            self.assertIs(sv.mod.wire, wire)
            self.assertTrue(sv.finish(), f'{kind}: the loop ended')
        self.assertIsInstance(sv.error, SystemExit, f'{kind}: peer uid {fake!r} must be refused, got {sv.error!r}')
        self.assertIn('is not ours', str(sv.error))
        self.assertEqual(sv.handled, [])
        self.assertNotIn('@@WORKER_EXIT@@', sv.out.getvalue(), 'no request loop ran')

    def test_episode_refuses_an_unreadable_peer_uid(self):
        self.refused('episode', None)

    def test_worker_refuses_an_unreadable_peer_uid(self):
        self.refused('worker', None)

    def test_episode_refuses_another_uid(self):
        self.refused('episode', os.getuid() + 1)

    def test_worker_refuses_another_uid(self):
        self.refused('worker', os.getuid() + 1)

    def test_the_refused_connection_is_closed(self):
        with mock.patch.object(wire, 'peer_uid', return_value=None):
            sv = Serve('episode')
            sv.t.join(20)
            sv.sock.settimeout(10)
            try:
                data = sv.sock.recv(16)
            except (ConnectionResetError, socket.timeout) as e:
                data = type(e).__name__
            self.assertTrue(sv.finish())
        self.assertIn(data, (b'', 'ConnectionResetError'), 'the server closed its end at once')

    def test_episode_serves_our_own_uid(self):
        sv = Serve('episode')
        c = wire.Conn(sv.sock)
        c.send({'op': 'info', 'id': 1}, timeout=20)
        self.assertEqual(c.recv(timeout=20)[0], {'id': 1, 'ok': {'op': 'info'}})
        c.send({'op': 'close', 'id': 2}, timeout=20)
        self.assertEqual(c.recv(timeout=20)[0], {'id': 2, 'ok': {'bye': True}})
        self.assertTrue(sv.finish())
        self.assertIsNone(sv.error)
        self.assertEqual(sv.handled, ['info', 'close'])

    def test_worker_serves_our_own_uid(self):
        sv = Serve('worker')
        c = wire.Conn(sv.sock)
        c.send({'op': 'hello', 'id': 1}, timeout=20)
        rep = c.recv(timeout=20)[0]
        self.assertEqual(rep['id'], 1)
        self.assertEqual(rep['ok']['worker'], sv.mod.VERSION)
        c.send({'op': 'close', 'id': 2}, timeout=20)
        self.assertEqual(c.recv(timeout=20)[0]['ok'], {'bye': True})
        self.assertTrue(sv.finish())
        self.assertIsNone(sv.error)
        self.assertIn('@@WORKER_EXIT@@', sv.out.getvalue())


if __name__ == '__main__':
    unittest.main()
