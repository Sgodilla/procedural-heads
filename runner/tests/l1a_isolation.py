"""Test isolation for L1a's test modules (L1a fix round 1, review SHOULD 7): a temp HOME for the whole module, the
module-level defaults of every loaded copy of runner/stops.py and runner/box_round.py patched to temp paths
(DEFAULT_HOME, DEFAULT_MIRROR, D_ROOT; DEFAULT_HOME, DEFAULT_DATA, D_ROOT, VASTBOX, SSH_KEY), and at the end an
assertion that the real stop folders (and box_round's real home and data folders) are byte-unchanged: the listing,
every file's size, mtime and sha256.

    ISO = l1a_isolation.Isolation(BASE)      # BASE: the module's temp folder
    def setUpModule(): ISO.start(BR, BR.ST)
    def tearDownModule(): ISO.stop()          # raises AssertionError when a real folder changed
"""
import hashlib
import os
import pwd
from unittest import mock

REAL_HOME = pwd.getpwuid(os.getuid()).pw_dir           # never from $HOME (a test may have changed it)
REAL_DIRS = (os.path.join(REAL_HOME, '.local', 'state', 'chargen', 'stops'), '/data/chargen_data/stops',
             os.path.join(REAL_HOME, '.local', 'state', 'chargen', 'box_round'))
REAL_TOP_ONLY = ('/data/chargen_data/box_round',)       # a listing of its top level only (it may grow large)


def _sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def snapshot(dirs=REAL_DIRS, tops=REAL_TOP_ONLY):
    """{folder: None (absent) | 'error: ...' | sorted [(relative path, size, mtime_ns, sha256 or None)]}."""
    out = {}
    for d in tuple(dirs) + tuple(tops):
        try:
            if not os.path.isdir(d):
                out[d] = None
                continue
            rows = []
            if d in tops:
                for n in sorted(os.listdir(d)):
                    st = os.lstat(os.path.join(d, n))
                    rows.append((n, st.st_size, st.st_mtime_ns, None))
            else:
                for dp, dns, fns in os.walk(d):
                    dns.sort()
                    for n in sorted(fns):
                        p = os.path.join(dp, n)
                        st = os.lstat(p)
                        rows.append((os.path.relpath(p, d), st.st_size, st.st_mtime_ns,
                                     _sha(p) if os.path.isfile(p) and not os.path.islink(p) else None))
            out[d] = rows
        except OSError as e:                                 # D: absent (ENODEV): recorded, compared as such
            out[d] = f'error: {type(e).__name__}'
    return out


class Isolation:
    def __init__(self, base):
        self.base = os.path.join(base, 'iso')
        self.patches, self.before, self.home0 = [], None, None

    def start(self, *mods):
        self.before = snapshot()
        home = os.path.join(self.base, 'home')
        os.makedirs(home, exist_ok=True)
        self.home0 = os.environ.get('HOME')
        os.environ['HOME'] = home
        for i, m in enumerate(mods):
            d = os.path.join(self.base, f'm{i}')
            want = {'DEFAULT_HOME': os.path.join(d, 'state_home'), 'DEFAULT_MIRROR': os.path.join(d, 'mirror'),
                    'D_ROOT': os.path.join(d, 'no_D'), 'DEFAULT_DATA': os.path.join(d, 'no_D', 'box_round'),
                    'VASTBOX': os.path.join(d, 'no_vastbox.py'), 'SSH_KEY': os.path.join(d, 'no_key')}
            for k, v in want.items():
                if hasattr(m, k):
                    p = mock.patch.object(m, k, v)
                    p.start()
                    self.patches.append(p)

    def stop(self):
        for p in reversed(self.patches):
            p.stop()
        self.patches = []
        if self.home0 is None:
            os.environ.pop('HOME', None)
        else:
            os.environ['HOME'] = self.home0
        after = snapshot()
        if after != self.before:
            changed = sorted(k for k in after if after[k] != self.before.get(k))
            raise AssertionError(f'a real stop or box_round folder changed during the tests: {changed}')
