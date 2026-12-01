"""The write-once stop record per run ID (must 6; L1a, 16 Nov 2026; the R3 launcher musts file item 6, ruled 15 Nov
08:45). Pure stdlib, loadable by path (runner/keep_time.py's stop_hook, runner/box_round.py's job wrapper).

A run ID that has a stop record can never start or resume: BoxRound.open() and every launcher ask refuse_if_stopped()
first. The record is <home>/<run_id>.json:
  - canonical JSON (sorted keys, no spaces, ASCII, no NaN) of the record as given, plus a newline;
  - crash-atomic (L1a fix round 1, review SHOULD 6; runner/keep_time.py's _write_once): the bytes go to a new temp
    file (mode 0444, fsynced), which is hard-linked to the record's name (refused when it exists) and removed, and
    the folder is fsynced before write() returns. The record's name never shows a partial file: a crash leaves no
    record, or the whole one (and at worst a hidden .<name>.<pid>.<hex>.tmp file, which nothing reads);
  - home is on ext4 under ~/.local/state (never /tmp, never D:, never the repository), and the same bytes are
    mirrored to D: (/data/chargen_data/stops) when D: is mounted. A mirror that cannot be written is reported, never
    a reason to lose the local record; the next write(), read(), refuse_if_stopped() or mirror_missing() of that run
    writes it (keep_reader.open_keep calls mirror_missing() at every open).
Write once: a second write() of the SAME bytes is accepted and changes nothing (the L1c review of keep_time: a crash
between keep_time's hook call and its 'stop_recorded' line calls the hook again with the identical record). A
second write() with other bytes raises StopConflict, and nothing is replaced, ever.

A record is a dict with 'run_id' equal to the run ID and 'kind' one of STOP_KINDS:
  planned      a PlannedStop (must 2: rollout_pump.PlannedStop and its subclass DroppedGroupsStop);
  crash        any other exception of the run's job (an EngineFailure is a RuntimeError: a crash);
  licence      a licence or bundle guard refusal of an upload (vastbox put exit 5; must 4);
  keep_window  G14's keep-window stop at k* (runner/keep_time.py, must 5 and PREREG section 5).

    store = StopStore()                      # the default ext4 home and D: mirror
    store.write(run_id, record)              # -> {'path', 'status': 'written' | 'repeat', 'mirror': ...}
    store.refuse_if_stopped(run_id)          # raises StopRecorded when a record exists (local or mirror)
    store.hook                               # stop_hook(run_id, record) for keep_time.KeepRun
"""
import json
import math
import os
import re
import sys

STOP_KINDS = ('planned', 'crash', 'licence', 'keep_window')
DEFAULT_HOME = os.path.join(os.path.expanduser('~'), '.local', 'state', 'chargen', 'stops')
DEFAULT_MIRROR = '/data/chargen_data/stops'
D_ROOT = '/data/chargen_data'                      # the mirror is written only while D: is mounted
RUN_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
MAX_BYTES = 1 << 20
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class StopConflict(RuntimeError):
    """A stop record exists for the run ID with other bytes: nothing is replaced."""


class StopRecorded(RuntimeError):
    """The run ID has a stop record: it never starts or resumes."""


class StopCorrupt(ValueError):
    """A stop record's file is empty or not a JSON object (patch 4, v2 review probe P4). The run still never starts:
    refuse_if_stopped counts the file; read() names it instead of a bare JSONDecodeError."""


def _inside(path, d):
    p, r = os.path.realpath(path), os.path.realpath(d)
    return p == r or p.startswith(r.rstrip('/') + '/')


def _finite(obj):
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(isinstance(k, str) and _finite(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return all(_finite(v) for v in obj)
    return obj is None or isinstance(obj, (str, int, bool))


def canonical(run_id, record):
    """The record's bytes, or ValueError."""
    if not (isinstance(run_id, str) and RUN_RE.fullmatch(run_id)):
        raise ValueError(f'run ID {str(run_id)[:40]!r} is not letters, digits and ._- (at most 128)')
    if not isinstance(record, dict):
        raise ValueError('a stop record is a dict')
    if record.get('run_id') != run_id:
        raise ValueError(f'the record names run {str(record.get("run_id"))[:40]!r}, not {run_id!r}')
    if record.get('kind') not in STOP_KINDS:
        raise ValueError(f'the record kind {str(record.get("kind"))[:20]!r} is not one of {STOP_KINDS}')
    if not _finite(record):
        raise ValueError('a stop record holds only JSON values (str keys, finite numbers)')
    data = (json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
            + '\n').encode('ascii')
    if len(data) > MAX_BYTES:
        raise ValueError(f'the record is over {MAX_BYTES} bytes')
    return data


def _fsync_dir(d):
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read(path):
    with open(path, 'rb') as f:
        return f.read(MAX_BYTES + 1)


def _existing(path, data):
    """'repeat' when path holds exactly data; StopConflict otherwise (another record, or not a regular file)."""
    if os.path.islink(path) or not os.path.isfile(path):
        raise StopConflict(f'{path} exists and is not a regular file: nothing is replaced')
    if _read(path) != data:
        raise StopConflict(f'{path} holds another stop record for this run: nothing is replaced (write once)')
    return 'repeat'


def write_once(path, data):
    """'written' (created, fsynced), 'repeat' (the same bytes are there) or StopConflict (other bytes). The bytes go
    to a temp file first (0444, fsynced), hard-linked to path: path is never seen half-written."""
    d, name = os.path.split(path)
    os.makedirs(d, mode=0o700, exist_ok=True)
    if os.path.lexists(path):
        return _existing(path, data)
    tmp = os.path.join(d, f'.{name}.{os.getpid()}.{os.urandom(4).hex()}.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        try:
            view = memoryview(data)
            while view:
                n = os.write(fd, view)
                view = view[n:]
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp, path)                              # FileExistsError when another writer was first
        except FileExistsError:
            return _existing(path, data)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
    _fsync_dir(d)
    return 'written'


class StopStore:
    def __init__(self, home=None, mirror=None, d_root=None):
        """home: the ext4 folder (default ~/.local/state/chargen/stops); mirror: the D: folder (default
        /data/chargen_data/stops), used only while d_root (default /data/chargen_data) is a folder; mirror=False:
        no mirror."""
        self.home = os.path.abspath(home or DEFAULT_HOME)
        self.mirror = None if mirror is False else os.path.abspath(mirror or DEFAULT_MIRROR)
        self.d_root = d_root or D_ROOT
        if _inside(self.home, REPO) or (self.mirror and _inside(self.mirror, REPO)):
            raise ValueError('stop records never live inside the repository')
        if self.mirror and _inside(self.home, self.mirror):
            raise ValueError('the stop home and its mirror are two folders')

    def path(self, run_id):
        if not (isinstance(run_id, str) and RUN_RE.fullmatch(run_id)):
            raise ValueError(f'run ID {str(run_id)[:40]!r} is not letters, digits and ._- (at most 128)')
        return os.path.join(self.home, f'{run_id}.json')

    def mirror_path(self, run_id):
        return None if self.mirror is None else os.path.join(self.mirror, f'{run_id}.json')

    def _d_up(self):
        return self.mirror is not None and os.path.isdir(self.d_root)

    def exists(self, run_id):
        p, m = self.path(run_id), self.mirror_path(run_id)
        return os.path.lexists(p) or bool(m and self._d_up() and os.path.lexists(m))

    def read(self, run_id):
        """The record (dict) from the local file, else the mirror; None when there is none. A local record whose D:
        mirror is missing gets it now (D: back after it was down)."""
        for p in (self.path(run_id), self.mirror_path(run_id) if self._d_up() else None):
            if p and os.path.isfile(p):
                if p == self.path(run_id):
                    self._mirror_quiet(run_id)
                raw = _read(p)
                try:
                    rec = json.loads(raw)
                except ValueError:
                    rec = None
                if not isinstance(rec, dict):
                    raise StopCorrupt(f'run {run_id}: the stop record {p} is {"empty" if not raw else "not a JSON object"}'
                                      ': the run stays stopped; read it by hand')
                return rec
        return None

    def refuse_if_stopped(self, run_id):
        if self.exists(run_id):
            if os.path.isfile(self.path(run_id)):
                self._mirror_quiet(run_id)
            raise StopRecorded(f'run {run_id} has a stop record ({self.path(run_id)}): it never starts or resumes; '
                               'a new run ID needs a dated ruling')

    def _mirror(self, run_id, data):
        m = self.mirror_path(run_id)
        if m is None:
            return 'off'
        if not self._d_up():
            return 'D: absent (mirror later)'
        try:
            return write_once(m, data)
        except StopConflict:
            raise
        except OSError as e:
            return f'not written ({type(e).__name__})'

    def write(self, run_id, record):
        """Write the run's stop record once (see the module text). The local file is written first; a mirror whose
        bytes differ raises StopConflict after the local record stands."""
        data = canonical(run_id, record)
        p = self.path(run_id)
        m = self.mirror_path(run_id)
        if m and self._d_up() and os.path.isfile(m) and not os.path.lexists(p) and _read(m) != data:
            raise StopConflict(f'the D: mirror {m} holds another stop record for this run: nothing is written')
        status = write_once(p, data)
        return {'path': p, 'status': status, 'mirror': self._mirror(run_id, data)}

    def mirror_missing(self, run_id):
        """Write the D: mirror of an existing local record (after D: came back): 'no local record', 'off', 'D: absent
        (mirror later)', 'written', 'repeat', 'not written (...)'; StopConflict when the mirror holds other bytes."""
        p = self.path(run_id)
        if not os.path.isfile(p):
            return 'no local record'
        return self._mirror(run_id, _read(p))

    def _mirror_quiet(self, run_id):
        """mirror_missing() on a read path: never raises; a conflict is reported on stderr (the local record stands
        and the run is stopped either way)."""
        m = self.mirror_path(run_id)
        if m is None or not self._d_up() or os.path.lexists(m):
            return 'nothing to do'
        try:
            return self.mirror_missing(run_id)
        except (StopConflict, OSError, ValueError) as e:
            print(f'!!! stop record of {run_id}: the D: mirror was not written ({type(e).__name__}: {e}) !!!',
                  file=sys.stderr, flush=True)
            return f'not written ({type(e).__name__})'

    @property
    def hook(self):
        """keep_time's stop_hook(run_id, record): write once; an identical repeat is accepted."""
        def stop_hook(run_id, record):
            return self.write(run_id, record)
        return stop_hook
