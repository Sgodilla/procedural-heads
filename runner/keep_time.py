"""Keep-time reads (L1c): the launcher side of the G14 adult screen's submitted character (INT-10).

Before an example enters any training set, the final front render of the character it submitted is read once by the
adult judge (mh_trial/judge/lj_adult.py, on a rented box) and decided by design/primitives/adult_screen/screen.py.
This module runs that protocol for one run: it queues candidates, gives them their keep order n, stages and launches
each read through an injected reader (L1a's box layer), collects the output, runs the screen's keep-time pass through
the screen's CLI, and admits the examples the latest keep-time table marks 'kept', each through the injected gate.
It never imports, copies or forks screen logic: the screen is the one decider, and this module only reads its table.

Rulings: the R3 launcher musts, must 5 (a)-(d) (PREREG_G14 section 5 and section 11 item 15); the L1c
design note as ruled 16 Nov 2026 (evening):
  (a) every pass gets every keep-time output and every submitted character of its run so far; "so far" means every
      n dispatched (a queued candidate has no n and is not yet a submitted character);
  (b) one run's reads go one at a time;  (c) a read is never re-run in place;  (d) laptop-clock stamps on each read;
  Q1 option A: mode 'r3a' screens population 'r3a_submitted' (amendment 2; the screen patch is separate), any other
      run population 'submitted'; Q2: the render is the record's meta.runner.final_front {sha256, size}, and offer()
      refuses every record without it; Q3: a record's provenance.run_id is the run ID or '<run ID>.b<k>' (P26b may
      rule otherwise); Q4: adult FAILs feed only G14's keep window, never the C13 counter; Q5: stratum =
      (task.kind, task.family); Q6: a lost read gets one re-launch, a second loss holds the run; Q7: the screen's
      keep-window stop writes the run's write-once stop record (stop_hook, must 6), every other problem holds the run;
      Q8: box and laptop times are compared to whole seconds, and a dispatch is refused when the box clock is more
      than 1 s off the laptop's (no other tolerance: lj_adult.py stamps started_utc after its imports, seconds after
      the launch); Q9: a render whose bytes another candidate already holds is counted and never read; Q10: about
      100 candidates per read (READ_SIZE); Q11: R3a run IDs start 'r3a-', and only an R3a run takes them, the
      identity_v21 library or a licence tag that names R3a.

    kr = KeepRun(run_id, mode, state_root=..., data_root=..., library=..., generator_pin=..., ledger_path=...,
                 run_log=..., pins={...}, reader=..., counter=C13Counter(), gate=..., stop_hook=...)
    kr.offer(record_line, image_path, n_tokens)   # -> 'queued' | 'c13_refused' | 'duplicate_render' | 'stratum_stopped'
    kr.dispatch()                                 # the next contiguous n for up to READ_SIZE queued candidates; launch
    kr.collect()                                  # None while running; 'done', 'lost' or 'held'
    kr.relaunch()                                 # once, for a lost read whose attempt is dead
    kr.run_pass()                                 # the screen's keep-time pass over everything so far; admits
    kr.admitted(), kr.counts(), kr.status(), kr.latest_table(), kr.release, kr.record_stop(), kr.close()

A launcher loop: offer what the run makes; when enough is queued, dispatch(); collect() until 'done' (on 'lost',
relaunch()); run_pass() (a dispatch waits for the pass over the last read, so a keep-window stop is found before
another read is spent); write kr.admitted() into the training data. status() is 'idle', 'pending', 'lost', 'held'
or 'stopped'. After a restart, a new KeepRun replays the journal (a pending read is polled again; a stopped run whose
stop record was not written yet gets it from record_stop()). Read and pass folders are new for every read and pass;
a crash that left a folder without its journal line gives the next one the id '<id>.<j>'.

A pass is closed (M1). Its journal line ('pass': exit code, stop kinds, the table's and the
report's pins, the table problem, k*) is followed by its admits, then its stop or hold, then a 'pass_closed' line.
Until that line exists the pass is not done: no read is dispatched (_unpassed) and no other pass runs. A new
KeepRun that finds a pass without its pass_closed line (a crash after the pass line) finishes it from the pass line
and its pinned table and report, by the same code run_pass uses: what the journal already holds is not done again,
so the journal ends as an uncrashed run's would. When D: is down then, the pass stays open and run_pass() finishes
it later (it runs no new pass while one is open).

Order of checks (the design note): P24b's write gates, the exporter's checks and the C13 recount run before offer(),
which takes the recounted token number and feeds the caller's C13 counter (one stratum definition: stratum_of). The
adult read is last, so a read is spent only on an example that would otherwise be kept.

Storage. The journal is one append-only JSONL per run on ext4 (<state_root>/<run_id>/journal.jsonl), each line
fsynced; it holds ids, sha256s, laptop and box times, counts and event kinds, never judge numbers and never image
bytes. The per-person data (the candidates' renders, staged images, box outputs, people lists, tables and reports:
MetaHuman renders and G14 rows) goes only under <data_root>/<run_id>/ (D:, the 16 Nov storage ruling; PREREG section
6). If D: is down, offer, dispatch, collect and run_pass refuse (KeepError) and nothing changes; candidates wait.
Both are enforced (S1): the data root is a folder strictly under /data/chargen_data/ (real
path) on D:'s device, and the journal's state root is on the laptop's ext4 disk (HOME's device, not under /mnt/, not
tmpfs); anything else is refused (data_root_problem, state_root_problem). Every journal line is checked field by
field on replay, and a line that is not UTF-8 or not JSON refuses the run (KeepError; the coordinator rules).

Admission (D1, and the coordinator's ruling on D1 and PREREG section 5, 16 Nov evening). A pass admits
when it went (exit 0, report go true), or when its only stops are its run's keep-window stop (exit 4): the PREREG keeps
the PASS examples below k* and nothing else, and the R3a gate admits exactly those (a keep-window stop hides no FAIL).
A pass with any other stop admits nothing (the screen marks no row kept; a table that does is held as a
table_problem, as is a row kept at or after k*, or a keep-window stop of another run). The report must not be a dry
run and must name its table. Each example goes through the gate; the admit line and admitted() hold the table's and
the report's pins together. Examples admitted before stand.

Holds and stops. A hold (journal 'hold') refuses offer, dispatch, relaunch and run_pass until release records
a dated coordinator ruling. A release cannot get round the screen: the next pass is given the same outputs and finds
the same problem again. A stop (the screen's keep-window stop at k*) is final for the run ID: the journal says
'stop', stop_hook writes the run's write-once stop record (must 6), and nothing resets it; keeping resumes only under
a new run ID after a dated ruling (PREREG section 5). Examples admitted before stand in both cases (PREREG section 7).

Pure stdlib, loadable by path (R2i-a's SFT writer, P26b's dataset mode and later RL keep steps load it so); it
imports nothing from the runner package. The reader, the gate, the C13 counter and the stop hook are injected:
  reader.clock_offset() -> box clock minus laptop clock, in seconds (RTT-corrected by the reader);
  reader.launch(spec)   stages spec['stage_dir'] (exactly spec['images'], {file name: sha256}) on a judge box and
                        starts lj_adult.py with a fresh output path ending spec['out_name']; spec also holds run_id,
                        read_id and attempt (2 on a re-launch: the same images and output path, lj_adult's resume).
                        It may raise; the read then stays pending until poll() answers;
  reader.poll(spec)     -> ('running', None) | ('done', local path of the box output) | ('lost', None): lost means
                        the attempt is dead and wrote no output (also for an attempt the reader never started);
  reader.alive(spec)    -> whether the attempt's process may still run;
  gate(table_path, table_sha256, report_path, report_sha256) -> check: the pinned check before use, loaded once per
                        pass; check(subject) -> the row, or raises. Required in every mode: there is no default gate
                        (the coordinator's ruling 5, R2's gate is out of R3a's scope). For R3a:
                        runner/r3a_gate.py's Gate(table_path, table_sha256, report_path, report_sha256).check bound to
                        kind 'submitted' (D1 and its keep-window exception, below);
                        subject = {person_id, run_id, population, image_sha256: [sha]};
  counter               r2/oracle_r2.C13Counter (fresh): add(stratum, n_tokens) -> keep, and latched. It is
                        replayed from this run's journal alone, so C13's counts and latches are per run ID: right
                        for R3a, whose dataset mode keeps under one run ID (the coordinator's ruling 6);
  stop_hook(run_id, record)   writes the run's write-once stop record (L1a, must 6). It must accept a repeated
                        identical record: a crash between the hook call and the journal's stop_recorded line calls it
                        again, with the same record, on the next record_stop().
"""
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCREEN_PATH = os.path.join(ROOT, 'design', 'primitives', 'adult_screen', 'screen.py')
READOUT_PATH = os.path.join(ROOT, 'mh_trial', 'judge', 'lj_adult_readout.py')
GUARD_PATH = os.path.join(ROOT, 'photoreal', 'split_guard.py')
_HOME = os.path.expanduser('~')
LAPTOP_DISK = _HOME if os.path.isdir(_HOME) else ROOT   # on the laptop's ext4 disk: per-person data never goes there
D_MOUNT = '/data'                                 # D:, the external drive (the 16 Nov storage ruling)
D_DATA = '/data/chargen_data'                     # per-person data goes only strictly under this folder

MODES = ('r3a', 'r2')                              # r2: every run that is not R3a's (R2-R5 data)
POPULATION = {'r3a': 'r3a_submitted', 'r2': 'submitted'}   # Q1 option A (screen.py, amendment 2)
KINDS = ('full', 'small')                          # runner.episode.KINDS
READ_SIZE = 100                                    # Q10: about 100 candidates per read
READ_SIZE_MAX = 1000
MAX_OFFSET_S = 3.0                                 # Q8: |box clock - laptop clock| above this refuses a dispatch
MAX_ATTEMPTS = 2                                   # Q6: one re-launch of a lost read
SCREEN_TIMEOUT_S = 1800
TEST_TAG = 'test'                                  # the runner tests' licence tag: never kept
R3A_RUN = 'r3a'                                    # meta.run of an R3a record
V21_PREFIX = 'identity_v21'                        # R-1: the label-free v21 library is R3a's only
RUN_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')         # screen.SUBMITTED_RE's run part
R3A_RUN_RE = re.compile(r'^r3a-[A-Za-z0-9][A-Za-z0-9._-]{0,123}$')  # Q11
LIBRARY_RE = re.compile(r'^[a-z0-9][a-z0-9._-]*$')                  # screen.LIBRARY_RE
GENERATOR_PIN_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:@+/-]{0,199}$')   # screen.GENERATOR_PIN_RE
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
READ_ID_RE = re.compile(r'^k([0-9]{4,})(?:\.([1-9][0-9]{0,2}))?$')   # k<reads so far>[.<j>]: a crash before the journal
PASS_ID_RE = re.compile(r'^p([0-9]{4,})(?:\.([1-9][0-9]{0,2}))?$')   # line leaves a folder; the next try takes .<j>
PIN_KEYS = ('screen_sha256', 'readout_sha256', 'prereg_sha256', 'licence_tag')
JOURNAL, LOCK = 'journal.jsonl', 'lock'
OFFER_OUTCOMES = ('queued', 'c13_refused', 'duplicate_render', 'stratum_stopped')
OUTCOMES = ('kept', 'dropped', 'not_kept_run_stopped', 'not_kept_pass_stopped')   # screen.py's submitted actions
EVENTS = ('open', 'offer', 'dispatch', 'collect', 'lost', 'pass', 'admit', 'hold', 'release', 'stop', 'stop_recorded',
          'pass_closed')
HOLD_KINDS = ('read_lost_twice', 'output_conflict', 'output_unexpected', 'output_unlisted', 'output_missing',
              'output_changed', 'output_unreadable', 'output_images', 'clock_window', 'not_every_character',
              'screen_refused', 'table_problem', 'pass_files', 'contradiction', 'gate_refused', 'screen_stop')
JPEG_MAGIC = b'\xff\xd8\xff'


class KeepError(RuntimeError):
    """Refused: nothing was changed, or the change is in the journal (a hold says why)."""


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    with open(path, 'rb') as f:
        return sha256_bytes(f.read())


def _inside(path, d):
    path, d = os.path.realpath(path), os.path.realpath(d)
    return os.path.commonpath([path, d]) == d


def _iso(t):
    return t.isoformat()


def _laptop_time(s):
    try:
        d = datetime.datetime.fromisoformat(s)
    except (TypeError, ValueError):
        raise KeepError(f'journal: a laptop time that is not ISO ({str(s)[:40]!r})') from None
    if d.utcoffset() != datetime.timedelta(0):
        raise KeepError(f'journal: a laptop time without a zero UTC offset ({s[:40]!r})')
    return d


def _box_time(s):
    """A box output's time (ISO with a zero UTC offset, as lj_adult.py writes it, whole seconds) or None."""
    try:
        d = datetime.datetime.fromisoformat(s)
    except (TypeError, ValueError):
        return None
    return d if d.utcoffset() == datetime.timedelta(0) else None


def floor_s(t):
    return t.replace(microsecond=0)


def ceil_s(t):
    return t if t.microsecond == 0 else t.replace(microsecond=0) + datetime.timedelta(seconds=1)


def in_window(t_d, t_c, started, finished):
    """Must (d): the box read ran inside its laptop window, compared to whole seconds (the box stamps whole seconds,
    truncated; Q8): floor(t_d) <= started <= finished <= ceil(t_c). No other tolerance."""
    return floor_s(t_d) <= started <= finished <= ceil_s(t_c)


def _has(obj, key, test, depth=0):
    """A key `key` whose value passes test, at any depth of obj (P24b's r3a_pins._has rule: too deep counts)."""
    if depth > 64:
        return True
    if isinstance(obj, dict):
        return any((k == key and test(v)) or _has(v, key, test, depth + 1) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_has(v, key, test, depth + 1) for v in obj)
    return False


def _admits(rc, stops):
    """Whether a pass with this exit code and these stop kinds admits (D1 and its keep-window exception): it went,
    or its only stops are keep-window stops (the table check holds any of another run)."""
    return rc == 0 or (rc == 4 and isinstance(stops, list) and bool(stops) and all(k == 'keep_window' for k in stops))


def names_r3a(tag):
    """Does a licence tag name R3a? R3b runs are R3a runs (mode 'r3a', run IDs 'r3a-') whose tag
    (r3a_markers.LICENCE_TAG) names R3b, so a tag that names R3b counts too."""
    t = tag.lower()
    return 'r3a' in t or 'r3b' in t


def stratum_of(rec):
    """Q5: the C13 stratum of a record, (task.kind, task.family): label-free, fixed by the spec before the
    episode. The one definition: the C13 counter and the keep counts both use it."""
    task = rec.get('task') if isinstance(rec, dict) else None
    if not isinstance(task, dict):
        raise KeepError('the record has no task block')
    kind, family = task.get('kind'), task.get('family')
    if kind not in KINDS or not (isinstance(family, str) and family.strip() and family == family.strip()):
        raise KeepError(f'the record\'s task kind {str(kind)[:12]!r} / family {str(family)[:40]!r} is not a stratum')
    return kind, family


def run_log_rows(path):
    """The run log's rows (P24b's records.py writes {run_id, model, seed, world, out_root, mode}, one JSON per line)."""
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if isinstance(r, dict):
                    rows.append(r)
    return rows


def _now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


# ---------------------------------------------------------------- the journal's fields (S4: every event, on replay too)
def _sha(v):
    return isinstance(v, str) and SHA_RE.fullmatch(v) is not None


def _nat(v):
    return type(v) is int and v >= 0


def _text(v):
    return isinstance(v, str) and v != ''


def _num(v):
    return type(v) in (int, float) and math.isfinite(v)


def _opt(test):
    return lambda v: v is None or test(v)


def _stratum(v):
    return isinstance(v, list) and len(v) == 2 and v[0] in KINDS and _text(v[1])


def _chars(v):
    return isinstance(v, list) and bool(v) and all(
        isinstance(c, list) and len(c) == 4 and _nat(c[0]) and _sha(c[1]) and _sha(c[2]) and _text(c[3]) for c in v)


def _counts(v):
    return isinstance(v, dict) and all(isinstance(k, str) and isinstance(c, dict) and set(c) == set(OUTCOMES)
                                       and all(_nat(x) for x in c.values()) for k, c in v.items())


# kind -> (required fields, optional fields), each field -> its test; every event also has 'ev' and 'laptop_utc'
FIELDS = {
    'offer': ({'record_sha256': _sha, 'task_id': _text, 'image_sha256': _sha, 'stratum': _stratum, 'n_tokens': _nat,
               'outcome': lambda v: v in OFFER_OUTCOMES}, {}),
    'dispatch': ({'read_id': _text, 'attempt': lambda v: type(v) is int and v in (1, 2), 'chars': _chars,
                  'out_name': _text, 'stage_sha256': _sha,
                  'offset_s': lambda v: _num(v) and abs(v) <= MAX_OFFSET_S}, {}),
    'collect': ({'read_id': _text, 'attempt': _nat, 'out_sha256': _sha, 'started_utc': _opt(_text),
                 'finished_utc': _opt(_text)}, {}),
    'lost': ({'read_id': _text, 'attempt': _nat}, {}),
    'pass': ({'pass_id': _text, 'n_chars': _nat, 'reads': lambda v: isinstance(v, list) and all(_text(x) for x in v),
              'rc': lambda v: type(v) is int, 'go': lambda v: type(v) is bool,
              'stops': lambda v: isinstance(v, list) and all(_text(x) for x in v)},
             {'table_sha256': _sha, 'report_sha256': _sha, 'counts': _counts, 'problem': _opt(_text),
              'k_star': _opt(_nat), 'refusal': lambda v: isinstance(v, str)}),
    'admit': ({'n': _nat, 'task_id': _text, 'record_sha256': _sha, 'image_sha256': _sha, 'pass_id': _text,
               'table_sha256': _sha, 'report_sha256': _sha}, {}),
    'hold': ({'kind': lambda v: v in HOLD_KINDS, 'why': lambda v: isinstance(v, str)},
             {'pass_id': _text, 'offset_s': _num}),
    'release': ({'ruling': lambda v: isinstance(v, str) and v.strip() != ''}, {}),
    'stop': ({'kind': lambda v: v == 'keep_window', 'k_star': _nat, 'pass_id': _text, 'table_sha256': _sha,
              'report_sha256': _sha}, {}),
    'stop_recorded': ({}, {}),
    'pass_closed': ({'pass_id': _text}, {}),
}


def _check_fields(ev):
    """S4: an event has exactly its kind's fields (plus 'ev' and 'laptop_utc'), each of its type."""
    need, opt = FIELDS[ev['ev']]
    keys = set(ev) - {'ev', 'laptop_utc'}
    if not set(need) <= keys <= set(need) | set(opt):
        raise KeepError(f'a {ev["ev"]} line with other fields than {sorted(need)} (optional {sorted(opt)})')
    for k in sorted(keys):
        if not (need.get(k) or opt[k])(ev[k]):
            raise KeepError(f'a {ev["ev"]} line whose {k} is malformed')


# ---------------------------------------------------------------- where the data and the journal live (S1)
def _fs_type(path):
    """The filesystem type of the mount that holds path (/proc/self/mounts; the last longest match), or None."""
    real, best, fs = os.path.realpath(path), None, None
    try:
        with open('/proc/self/mounts', encoding='utf-8', errors='replace') as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), parts[1])
        if (mnt == '/' or real == mnt or real.startswith(mnt.rstrip('/') + '/')) and \
                (best is None or len(mnt) >= len(best)):
            best, fs = mnt, parts[2]
    return fs


def data_root_problem(path):
    """S1 (the 16 Nov storage ruling, D: only): None when path is a folder strictly under /data/chargen_data/ (by its
    real path) on D:'s device (/data mounted), never the laptop's disk; else why not. The tests replace this check
    with a fixture's that takes only their own data folders (never a relaxed default)."""
    real, top = os.path.realpath(path), os.path.realpath(D_DATA)
    if not real.startswith(top + '/'):
        return f'the data root {path} (real path {real}) is not under {D_DATA}/: per-person data goes on D: only'
    if not os.path.ismount(D_MOUNT):
        return f'{D_MOUNT} is not mounted (D: down?): per-person data goes on D: only'
    try:
        dev = os.stat(real).st_dev
    except OSError:
        return f'the data root {path} is not there'
    if dev != os.stat(D_MOUNT).st_dev or dev == os.stat(LAPTOP_DISK).st_dev:
        return f'the data root {path} is not on D:\'s device: per-person data goes on D: only'
    return None


def state_root_problem(path):
    """S1: None when the journal's root is on the laptop's ext4 disk: HOME's device, not under /mnt/, on an ext4
    mount (never tmpfs, the /tmp RAM disk, and never D:); else why not. The tests replace it with a fixture's."""
    real = os.path.realpath(path)
    if real == '/mnt' or real.startswith('/mnt/'):
        return f'state_root {path} is under /mnt/: the journal lives on the laptop\'s ext4 disk'
    try:
        dev = os.stat(real).st_dev
    except OSError:
        return f'state_root {path} is not there'
    if dev != os.stat(LAPTOP_DISK).st_dev:
        return f'state_root {path} is not on HOME\'s device (the laptop\'s ext4 disk)'
    fs = _fs_type(real)
    if fs != 'ext4':
        return f'state_root {path} is on {fs}, not ext4 (the journal is never on a RAM disk)'
    return None


class KeepRun:
    """One run's keep-time protocol (see the module docstring). One process per run: the run's lock is held from
    construction until close()."""

    def __init__(self, run_id, mode, *, state_root, data_root, library, generator_pin, ledger_path, run_log, pins,
                 reader, counter, gate, stop_hook, mirror_root=None, clock=None):
        if mode not in MODES:
            raise KeepError(f'mode is one of {MODES}, not {mode!r}')
        if not (isinstance(run_id, str) and RUN_RE.fullmatch(run_id)):
            raise KeepError(f'run ID {str(run_id)[:40]!r} is not one the screen takes (letters, digits and ._-)')
        if mode == 'r3a' and not R3A_RUN_RE.fullmatch(run_id):
            raise KeepError(f'an R3a run ID starts \'r3a-\' (Q11), not {run_id[:40]!r}')
        if mode != 'r3a' and run_id.lower().startswith('r3a'):
            raise KeepError(f'{run_id[:40]!r}: a run ID that starts \'r3a\' is R3a\'s (R-2); this run is {mode!r}')
        if not (isinstance(library, str) and LIBRARY_RE.fullmatch(library)):
            raise KeepError(f'library {str(library)[:40]!r} is not a library version label')
        if (mode == 'r3a') != library.startswith(V21_PREFIX):
            raise KeepError(f'library {library!r}: identity_v21 is R3a\'s library and only R3a\'s (R-1, R-2)')
        if not (isinstance(generator_pin, str) and GENERATOR_PIN_RE.fullmatch(generator_pin)):
            raise KeepError('the generator pin is 1-200 characters of letters, digits and ._:@+/-')
        if not isinstance(pins, dict) or set(pins) != set(PIN_KEYS):
            raise KeepError(f'pins are exactly {PIN_KEYS}')
        for k in PIN_KEYS[:3]:
            if not (isinstance(pins[k], str) and SHA_RE.fullmatch(pins[k])):
                raise KeepError(f'pin {k} is not a sha256')
        tag = pins['licence_tag']
        if not (isinstance(tag, str) and tag.strip() and tag == tag.strip()) or tag == TEST_TAG:
            raise KeepError('the licence-tag pin is a non-empty string without outer spaces, never the test tag')
        if (mode == 'r3a') != names_r3a(tag):
            raise KeepError(f'licence tag {tag[:60]!r}: R3a\'s tag names R3a (or R3b), and only an R3a run takes it '
                            '(R-2)')
        for name, obj, need in (('reader', reader, ('clock_offset', 'launch', 'poll', 'alive')),
                                ('counter', counter, ('add', 'latched'))):
            if any(not hasattr(obj, a) for a in need):
                raise KeepError(f'the {name} lacks {need}')
        if getattr(counter, 'latched', None) or getattr(counter, 'seen', None):
            raise KeepError('the C13 counter is not fresh: the journal replays every count into it')
        if not callable(gate) or not callable(stop_hook):
            raise KeepError('the gate and the stop hook are required in every mode: there is no default gate '
                            '(nothing is kept without the pinned gate)')
        roots = {'state_root': state_root, 'data_root': data_root}
        if mirror_root is not None:
            roots['mirror_root'] = mirror_root
        for k, v in roots.items():
            if not (isinstance(v, str) and os.path.isabs(v)):
                raise KeepError(f'{k} is an absolute path (no default)')
            if _inside(v, ROOT):
                raise KeepError(f'{k} {v} is inside the repository')
        if _inside(state_root, data_root) or _inside(data_root, state_root):
            raise KeepError('the journal (ext4) and the per-person data (D:) live apart')
        if not os.path.isdir(state_root):
            raise KeepError(f'state_root {state_root} is not a folder')
        why = state_root_problem(state_root)
        if why:
            raise KeepError(why)
        if os.path.isdir(data_root):                    # D: may be down at open: every use checks it again
            why = data_root_problem(data_root)
            if why:
                raise KeepError(why)
        for k, v in (('ledger', ledger_path), ('run log', run_log)):
            if not (isinstance(v, str) and os.path.isfile(v)):
                raise KeepError(f'the {k} path is not a file')
        self.run_id, self.mode, self.population = run_id, mode, POPULATION[mode]
        self.library, self.generator_pin, self.pins = library, generator_pin, dict(pins)
        self.ledger_path, self.run_log = os.path.abspath(ledger_path), os.path.abspath(run_log)
        self.reader, self.counter, self.gate, self.stop_hook = reader, counter, gate, stop_hook
        self.clock = clock or _now_utc
        self.state_dir = os.path.join(state_root, run_id)
        self.data_root, self.data_dir = data_root, os.path.join(data_root, run_id)
        self.mirror_root = mirror_root
        self.journal_path = os.path.join(self.state_dir, JOURNAL)
        self._broken, self._lock_fd = None, None
        self._reset_state()
        os.makedirs(self.state_dir, exist_ok=True)
        fd = os.open(os.path.join(self.state_dir, LOCK), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise KeepError(f'run {run_id}: another keep process holds the run (one at a time, must 5 (b))') from None
        self._lock_fd = fd
        try:
            self._open_journal()
            op = self._open_pass()
            if op is not None:                          # M1: a crash after a pass line; finish it first
                try:
                    self._finish(op)
                except KeepError:                       # D: down: run_pass() finishes it; no dispatch until then
                    pass
        except BaseException:
            self.close()
            raise

    # ---------------------------------------------------------------- state
    def _reset_state(self):
        self.config = None
        self.offers = {}            # record_sha256 -> {task_id, image_sha256, stratum, outcome}
        self.task_ids, self.render_shas = set(), set()
        self.queue = []             # record shas queued, no n yet, in offer order
        self.chars = []             # by n: {record_sha256, image_sha256, task_id, stratum, read_id}
        self.reads = []             # [{read_id, chars, out_name, stage_sha256, attempts: [{dispatch, collect, lost}]}]
        self.passes = []
        self.closed = set()         # pass ids with their pass_closed line (M1)
        self.admits = {}            # n -> admit event
        self.held = None
        self.stopped = None
        self.stop_recorded = False

    def _config(self):
        return {'run_id': self.run_id, 'mode': self.mode, 'population': self.population, 'library': self.library,
                'generator_pin': self.generator_pin, 'pins': dict(self.pins)}

    def _open_journal(self):
        if not os.path.lexists(self.journal_path):
            self._write_journal_line({'ev': 'open', **self._config(), 'laptop_utc': _iso(self._now())}, create=True)
            self._apply(json.loads(self._last_line), live=False)
            return
        with open(self.journal_path, 'rb') as f:
            data = f.read()
        if data and not data.endswith(b'\n'):
            raise KeepError(f'journal {self.journal_path}: the last line is torn (fail closed; the coordinator rules)')
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError as e:
            raise KeepError(f'journal {self.journal_path}: not UTF-8 at byte {e.start} (fail closed; the coordinator '
                            'rules)') from None
        for i, line in enumerate(text.split('\n')[:-1], 1):
            try:
                ev = json.loads(line)
            except ValueError:
                raise KeepError(f'journal line {i} is not JSON') from None
            try:
                self._apply(ev, live=False)
            except KeepError as e:
                raise KeepError(f'journal line {i}: {e}') from None
            except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError) as e:
                raise KeepError(f'journal line {i}: a malformed line ({type(e).__name__})') from None
        if self.config is None:
            raise KeepError('the journal has no open line')

    def _now(self):
        t = self.clock()
        if not isinstance(t, datetime.datetime) or t.utcoffset() != datetime.timedelta(0):
            raise KeepError('the laptop clock must give an aware UTC wall-clock time')
        return t

    def _pending(self):
        """The last read's last attempt while it has neither a collect nor a lost line."""
        if self.reads:
            a = self.reads[-1]['attempts'][-1]
            if a['collect'] is None and a['lost'] is None:
                return self.reads[-1]
        return None

    def _lost(self):
        if self.reads:
            a = self.reads[-1]['attempts'][-1]
            if a['lost'] is not None:
                return self.reads[-1]
        return None

    def _open_pass(self):
        """The last pass while it has no pass_closed line (M1: a crash after its pass line), else None."""
        if self.passes and self.passes[-1]['pass_id'] not in self.closed:
            return self.passes[-1]
        return None

    def _unpassed(self):
        """The collected reads that no closed pass with a table has been given yet (a dispatch waits for that pass, so
        a keep-window stop is found before another read is spent). While a pass is open, no read is passed (M1)."""
        if self._open_pass() is not None:              # M1: until its pass_closed line, the pass is not done
            return [rd['read_id'] for rd, _ in self._collected()]
        last = next((p for p in reversed(self.passes) if p.get('rc') in (0, 4)), None)
        done = set(last['reads']) if last else set()
        return [rd['read_id'] for rd, _ in self._collected() if rd['read_id'] not in done]

    def status(self):
        if self.stopped is not None:
            return 'stopped'
        if self.held is not None:
            return 'held'
        if self._pending() is not None:
            return 'pending'
        if self._lost() is not None:
            return 'lost'
        return 'idle'

    # ---------------------------------------------------------------- the journal (one code path: _apply)
    def _apply(self, ev, live):
        """Check one event against the state and apply it (live: a new event; else a replayed line)."""
        if not isinstance(ev, dict) or ev.get('ev') not in EVENTS:
            raise KeepError('an event without a known kind')
        kind = ev['ev']
        if self.config is None:
            if kind != 'open':
                raise KeepError('the first line is not the open line')
            if set(ev) != set(self._config()) | {'ev', 'laptop_utc'}:
                raise KeepError('an open line with other fields than the configuration')
            cfg = {k: ev.get(k) for k in self._config()}
            if cfg != self._config():
                raise KeepError('the run was opened with another configuration (run, mode, library, generator pin '
                                'or pins): a run\'s configuration never changes')
            _laptop_time(ev.get('laptop_utc'))
            self.config = cfg
            return
        if kind == 'open':
            raise KeepError('a second open line')
        _laptop_time(ev.get('laptop_utc'))
        _check_fields(ev)
        if self.stopped is not None and kind not in ('stop_recorded', 'pass_closed'):
            raise KeepError(f'a {kind} line after the stop')
        getattr(self, f'_ev_{kind}')(ev, live)

    def _ev_offer(self, ev, live):
        r, t, i, s, o, n = (ev.get(k) for k in ('record_sha256', 'task_id', 'image_sha256', 'stratum', 'outcome',
                                                 'n_tokens'))
        if not (SHA_RE.fullmatch(str(r)) and SHA_RE.fullmatch(str(i)) and isinstance(t, str) and t
                and isinstance(s, list) and len(s) == 2 and s[0] in KINDS and isinstance(s[1], str) and s[1]
                and o in OFFER_OUTCOMES and type(n) is int and n >= 0):
            raise KeepError('a malformed offer line')
        if self.held is not None:
            raise KeepError('an offer while the run is held')
        if r in self.offers or t in self.task_ids:
            raise KeepError('a record or task offered twice')
        stratum = (s[0], s[1])
        if not live:                                     # replay the C13 counter exactly as it ran (Q4: C13 only)
            if o == 'stratum_stopped':
                if stratum not in self.counter.latched:
                    raise KeepError('a stratum_stopped offer on a stratum the replayed counter has not latched')
            else:
                if stratum in self.counter.latched:
                    raise KeepError('a counted offer on a stratum the replayed counter has latched')
                keep = self.counter.add(stratum, n)
                if keep != (o != 'c13_refused'):
                    raise KeepError('the replayed C13 counter disagrees with the journal')
        if o == 'duplicate_render' and i not in self.render_shas:
            raise KeepError('a duplicate_render offer whose render no candidate holds')
        if o == 'queued':
            if i in self.render_shas:
                raise KeepError('a queued offer whose render another candidate holds')
            self.render_shas.add(i)
            self.queue.append(r)
        self.offers[r] = {'task_id': t, 'image_sha256': i, 'stratum': stratum, 'outcome': o}
        self.task_ids.add(t)

    def _ev_dispatch(self, ev, live):
        rid, att, chars = ev.get('read_id'), ev.get('attempt'), ev.get('chars')
        if self.held is not None:
            raise KeepError('a dispatch while the run is held')
        if not isinstance(chars, list) or not chars or not isinstance(ev.get('out_name'), str) \
                or not SHA_RE.fullmatch(str(ev.get('stage_sha256'))) \
                or not isinstance(ev.get('offset_s'), (int, float)):
            raise KeepError('a malformed dispatch line')
        if att == 1:
            if self.status() != 'idle':
                raise KeepError(f'a dispatch while the run is {self.status()} (one read at a time, must 5 (b))')
            m = READ_ID_RE.fullmatch(str(rid))
            if not m or int(m.group(1)) != len(self.reads) or ev['out_name'] != f'{rid}.json':
                raise KeepError('read ids and output names are new for every read (must 5 (c))')
            if self._unpassed():
                raise KeepError('a dispatch before the pass over the last read collected')
            n0 = len(self.chars)
            if len(chars) > len(self.queue):
                raise KeepError('a dispatch of more candidates than are queued')
            for j, c in enumerate(chars):
                q = self.offers[self.queue[j]]
                if c != [n0 + j, self.queue[j], q['image_sha256'], q['task_id']]:
                    raise KeepError('n is given contiguously, in offer order, to the queued candidates')
            for c in chars:
                q = self.offers[c[1]]
                self.chars.append({'record_sha256': c[1], 'image_sha256': c[2], 'task_id': c[3],
                                   'stratum': q['stratum'], 'read_id': rid})
            del self.queue[:len(chars)]
            self.reads.append({'read_id': rid, 'chars': [c[0] for c in chars], 'out_name': ev['out_name'],
                               'stage_sha256': ev['stage_sha256'], 'attempts': []})
        elif att == 2:
            rd = self._lost()
            if rd is None or rd['read_id'] != rid or len(rd['attempts']) != 1:
                raise KeepError('a re-launch is only of the last read, once, after it was lost (Q6)')
            if ev['out_name'] != rd['out_name'] or ev['stage_sha256'] != rd['stage_sha256'] \
                    or chars != rd['attempts'][0]['dispatch']['chars']:
                raise KeepError('a re-launch reads the same images into the same output path (must 5 (c))')
        else:
            raise KeepError('attempt is 1 or 2')
        self.reads[-1]['attempts'].append({'dispatch': ev, 'collect': None, 'lost': None})

    def _ev_collect(self, ev, live):
        rd = self._pending()
        if rd is None or rd['read_id'] != ev.get('read_id') or len(rd['attempts']) != ev.get('attempt'):
            raise KeepError('a collect line for a read that is not pending')
        if not SHA_RE.fullmatch(str(ev.get('out_sha256'))):
            raise KeepError('a collect line without the output\'s sha256')
        rd['attempts'][-1]['collect'] = ev

    def _ev_lost(self, ev, live):
        rd = self._pending()
        if rd is None or rd['read_id'] != ev.get('read_id') or len(rd['attempts']) != ev.get('attempt'):
            raise KeepError('a lost line for a read that is not pending')
        rd['attempts'][-1]['lost'] = ev

    def _ev_pass(self, ev, live):
        if self.status() != 'idle' or self._open_pass() is not None:
            raise KeepError('a pass line while the run is not idle (a read pending or lost, the run held, or a pass '
                            'not closed)')
        m = PASS_ID_RE.fullmatch(ev['pass_id'])
        if not m or int(m.group(1)) != len(self.passes):
            raise KeepError('pass ids are new for every pass')
        rc, stops, table = ev['rc'], ev['stops'], ('table_sha256', 'report_sha256', 'counts', 'problem', 'k_star')
        if ev['n_chars'] != len(self.chars) or ev['reads'] != [rd['read_id'] for rd, _ in self._collected()] \
                or not ev['reads']:
            raise KeepError('a pass line that is not over every character and every collected read (must 5 (a))')
        extra = set(ev) & set(FIELDS['pass'][1])
        if extra != (set(table) if rc in (0, 4) else {'refusal'} if rc != 5 else set()):
            raise KeepError(f'a pass line with exit {rc} and fields {sorted(extra)}')
        if ev['go'] != (rc == 0) or (ev.get('problem') is None and (rc == 4) != bool(stops)):
            raise KeepError('a pass line whose go and stops are not its exit code\'s')
        if rc in (0, 4) and ev['problem'] is None and (ev['k_star'] is not None) != ('keep_window' in stops):
            raise KeepError('a pass line whose k* is not its keep-window stop\'s')
        if rc in (0, 4) and ev['problem'] is not None and ev['k_star'] is not None:
            raise KeepError('a pass line with a table problem and a k*')
        self.passes.append(ev)

    def _ev_admit(self, ev, live):
        n = ev.get('n')
        if self.held is not None:
            raise KeepError('an admit while the run is held')
        if type(n) is not int or not 0 <= n < len(self.chars) or n in self.admits:
            raise KeepError('an admit of an n that was not dispatched, or admitted twice')
        c = self.chars[n]
        if (ev['record_sha256'], ev['image_sha256'], ev['task_id']) != (c['record_sha256'], c['image_sha256'],
                                                                       c['task_id']):
            raise KeepError('an admit whose record, render or task is not the n\'s')
        p = self._open_pass()
        if p is None or p['pass_id'] != ev['pass_id'] or not _admits(p['rc'], p['stops']) \
                or p.get('problem') is not None or p.get('table_sha256') != ev['table_sha256'] \
                or p.get('report_sha256') != ev['report_sha256'] or (p['k_star'] is not None and n >= p['k_star']):
            raise KeepError('an admit that names no table and report of the open pass that admits it (D1, M1)')
        self.admits[n] = ev

    def _ev_hold(self, ev, live):
        if self.held is not None:
            raise KeepError('a hold while held')
        op = self._open_pass()
        if ev.get('pass_id') != (op['pass_id'] if op else None):
            raise KeepError('a hold names the open pass, and only while a pass is open (M1)')
        self.held = ev

    def _ev_release(self, ev, live):
        if self.held is None or self._open_pass() is not None:
            raise KeepError('a release needs a hold, no open pass, and the dated ruling that releases it')
        self.held = None

    def _ev_stop(self, ev, live):
        p = self._open_pass()
        if p is None or (ev['pass_id'], ev['k_star'], ev['table_sha256'], ev['report_sha256']) != \
                (p['pass_id'], p.get('k_star'), p.get('table_sha256'), p.get('report_sha256')):
            raise KeepError('a stop is the open pass\'s keep-window stop, with its k* and pins')
        self.stopped = ev

    def _ev_stop_recorded(self, ev, live):
        if self.stopped is None or self.stop_recorded or self._open_pass() is not None:
            raise KeepError('a stop_recorded line without a stop, twice, or before its pass is closed')
        self.stop_recorded = True

    def _ev_pass_closed(self, ev, live):
        p = self._open_pass()
        if p is None or p['pass_id'] != ev['pass_id']:
            raise KeepError('a pass_closed line that does not close the open pass')
        mine_held = self.held is not None and self.held.get('pass_id') == p['pass_id']
        if p['rc'] not in (0, 4, 5) or (p['rc'] in (0, 4) and p['problem'] is not None):
            done = mine_held                            # screen_refused, table_problem
        elif p['rc'] in (0, 4) and p['k_star'] is not None:
            done = self.stopped is not None             # the keep-window stop, after any hold
        elif p['stops']:
            done = mine_held                            # screen_stop (or an earlier hold of the pass)
        else:
            done = True
        if not done:
            raise KeepError(f'pass {p["pass_id"]} closed without its stop or hold (M1)')
        self.closed.add(p['pass_id'])

    def _write_journal_line(self, ev, create=False):
        line = json.dumps(ev, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if '\n' in line:
            raise KeepError('a journal line holds a newline')
        flags = os.O_WRONLY | os.O_APPEND | (os.O_CREAT | os.O_EXCL if create else 0)
        fd = os.open(self.journal_path, flags, 0o644)
        try:
            b = (line + '\n').encode('utf-8')
            while b:                                    # os.write may write less than it was given
                k = os.write(fd, b)
                if k <= 0:
                    raise OSError('a journal write wrote nothing')
                b = b[k:]
            os.fsync(fd)
        finally:
            os.close(fd)
        if create:
            dfd = os.open(self.state_dir, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        self._last_line = line
        self._mirror()

    def _mirror(self):
        """The journal's copy on D: when the mirror folder is there (never required)."""
        if not self.mirror_root or not os.path.isdir(self.mirror_root):
            return
        try:
            d = os.path.join(self.mirror_root, self.run_id)
            os.makedirs(d, exist_ok=True)
            tmp = os.path.join(d, f'.{JOURNAL}.tmp{os.getpid()}')
            with open(self.journal_path, 'rb') as f, open(tmp, 'wb') as g:
                g.write(f.read())
                g.flush()
                os.fsync(g.fileno())
            os.replace(tmp, os.path.join(d, JOURNAL))
        except OSError:
            pass

    def _commit(self, ev):
        """Apply a new event, then append it. A failed append leaves memory ahead of the journal: the object refuses
        everything after that, and a new KeepRun replays the journal."""
        self._apply(ev, live=True)
        try:
            self._write_journal_line(ev)
        except BaseException as e:
            self._broken = f'the journal append failed ({type(e).__name__}); reopen the run'
            raise

    def _usable(self, what, allow_held=False):
        if self._lock_fd is None:
            raise KeepError('the run is closed')
        if self._broken:
            raise KeepError(self._broken)
        if self.stopped is not None:
            raise KeepError(f'run {self.run_id} is stopped at k* = {self.stopped["k_star"]} (G14 keep window): '
                            f'no {what}; keeping resumes only under a new run ID after a dated ruling')
        if self.held is not None and not allow_held:
            raise KeepError(f'run {self.run_id} is held ({self.held["kind"]}): no {what} until a dated ruling '
                            'releases it')

    def _need_data_dir(self):
        self._check_data_root()
        os.makedirs(self.data_dir, exist_ok=True)

    def _check_data_root(self):
        """The data root is there (D: up) and is a D: folder (S1, the 16 Nov storage ruling: renders, outputs and
        tables go on D: only; data_root_problem)."""
        if not os.path.isdir(self.data_root):
            raise KeepError(f'the data root {self.data_root} is not there (D: down?): nothing changes; retry later')
        why = data_root_problem(self.data_root)
        if why:
            raise KeepError(why)

    def _hold(self, kind, why, pass_id=None, offset_s=None):
        ev = {'ev': 'hold', 'kind': kind, 'why': str(why)[:300], 'laptop_utc': _iso(self._now())}
        if pass_id is not None:                         # a hold of a pass's follow-up names it (M1)
            ev['pass_id'] = pass_id
        if offset_s is not None:                        # a clock hold: the offset measured at dispatch
            ev['offset_s'] = offset_s
        self._commit(ev)

    def release(self, ruling):
        """Record the dated coordinator ruling that releases a hold. It never resets a stop."""
        self._usable('release', allow_held=True)
        if self.held is None:
            raise KeepError('the run is not held')
        self._commit({'ev': 'release', 'ruling': str(ruling)[:300] if isinstance(ruling, str) else ruling,
                      'laptop_utc': _iso(self._now())})

    # ---------------------------------------------------------------- offer
    def record_problem(self, rec):
        """None when the record may be offered to this run, else why not (R-2 markers, provenance, Q2's render)."""
        if not isinstance(rec, dict):
            return 'the record is not an object'
        pv, meta = rec.get('provenance'), rec.get('meta')
        if not isinstance(pv, dict) or not isinstance(meta, dict):
            return 'the record has no provenance or meta'
        rid = pv.get('run_id')
        if not (rid == self.run_id or (isinstance(rid, str) and re.fullmatch(re.escape(self.run_id) + r'\.b[0-9]{1,3}',
                                                                            rid))):
            return f'provenance.run_id {str(rid)[:60]!r} is not this run\'s ({self.run_id}, or {self.run_id}.b<k>)'
        if pv.get('licence_tag') != self.pins['licence_tag'] or pv.get('licence_tag') == TEST_TAG:
            return 'provenance.licence_tag is not this run\'s pinned tag'
        if pv.get('world') != 'real':
            return 'the world is not \'real\' (C7)'
        try:
            rows = [r for r in run_log_rows(self.run_log) if r.get('run_id') == rid]
        except (OSError, ValueError, UnicodeDecodeError):
            return 'the run log cannot be read (fail closed)'
        if len({json.dumps(r, sort_keys=True) for r in rows}) != 1:
            return f'the run log holds {len(rows)} different rows for {str(rid)[:60]!r}, not one'
        r3a_marks = [m for m, hit in (("meta.run 'r3a'", _has(meta, 'run', lambda v: v == R3A_RUN)),
                                      ('meta.library identity_v21', _has(meta, 'library', lambda v: isinstance(v, str)
                                                                         and v.startswith(V21_PREFIX))),
                                      ("the run log's mode 'r3a'", rows[0].get('mode') == R3A_RUN)) if hit]
        if self.mode == 'r3a':
            if meta.get('run') != R3A_RUN or meta.get('library') != self.library or rows[0].get('mode') != R3A_RUN:
                return ('an R3a record carries meta.run \'r3a\', meta.library of the run and a run-log row of mode '
                        '\'r3a\' (R-1, R-2)')
        elif r3a_marks:
            return f'R-2: the record carries R3a\'s {r3a_marks[0]} (R3a records never enter other runs)'
        runner = meta.get('runner')
        if not isinstance(runner, dict) or not (isinstance(runner.get('task_id'), str) and runner['task_id']):
            return 'meta.runner.task_id is missing'
        if runner.get('submitted') is not True:
            return 'the episode submitted no character (meta.runner.submitted): there is no render to screen'
        ff = runner.get('final_front')
        size = ff.get('size') if isinstance(ff, dict) else None
        if not (isinstance(ff, dict) and SHA_RE.fullmatch(str(ff.get('sha256')))
                and isinstance(size, list) and len(size) == 2 and all(type(x) is int and x > 0 for x in size)):
            return 'no final front render (meta.runner.final_front {sha256, size}; Q2: P25 renders it, P24c stores it)'
        try:
            stratum_of(rec)
        except KeepError as e:
            return str(e)
        return None

    def offer(self, record_line, image_path, n_tokens):
        """Offer one record that passed every other keep check (P24b's write gates, the exporter's, C13's recount:
        n_tokens). Returns its outcome. A record offered before returns its first outcome and changes nothing."""
        self._usable('offer')
        b = record_line.encode('utf-8') if isinstance(record_line, str) else record_line
        if not isinstance(b, (bytes, bytearray)):
            raise KeepError('the record line is bytes or text')
        b = bytes(b).rstrip(b'\n')
        rsha = sha256_bytes(b)
        if rsha in self.offers:
            return self.offers[rsha]['outcome']
        try:
            rec = json.loads(b)
        except ValueError:
            raise KeepError('the record line is not JSON') from None
        why = self.record_problem(rec)
        if why:
            raise KeepError(why)
        if type(n_tokens) is not int or n_tokens < 0:
            raise KeepError('n_tokens is the recounted LFM3 token number (C13)')
        task_id = rec['meta']['runner']['task_id']
        if task_id in self.task_ids:
            raise KeepError(f'task {task_id[:40]!r} was offered with another record')
        isha = rec['meta']['runner']['final_front']['sha256']
        try:
            with open(image_path, 'rb') as f:
                img = f.read()
        except (OSError, TypeError) as e:
            raise KeepError(f'the final front render cannot be read ({type(e).__name__})') from None
        if sha256_bytes(img) != isha or not img.startswith(JPEG_MAGIC):
            raise KeepError('the final front render\'s bytes are not the JPEG the record names')
        self._need_data_dir()
        self._store_image(isha, img)                     # before the counter: a refusal here changes nothing
        stratum = stratum_of(rec)
        if stratum in self.counter.latched:
            outcome = 'stratum_stopped'
        else:
            keep = self.counter.add(stratum, n_tokens)
            outcome = 'c13_refused' if not keep else 'duplicate_render' if isha in self.render_shas else 'queued'
        ev = {'ev': 'offer', 'record_sha256': rsha, 'task_id': task_id, 'image_sha256': isha,
              'stratum': list(stratum), 'n_tokens': n_tokens, 'outcome': outcome, 'laptop_utc': _iso(self._now())}
        try:
            self._commit(ev)
        except BaseException:
            self._broken = self._broken or 'the C13 counter is ahead of the journal; reopen the run'
            raise
        return outcome

    def _store_image(self, sha, data):
        d = os.path.join(self.data_dir, 'images')
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f'{sha}.jpg')
        if os.path.lexists(path):
            if os.path.islink(path) or not os.path.isfile(path) or sha256_file(path) != sha:
                raise KeepError(f'the render store holds a bad file for {sha[:12]}')
            return
        _write_once(path, data)

    # ---------------------------------------------------------------- dispatch, collect, relaunch
    def _spec(self, rd, attempt):
        return {'run_id': self.run_id, 'read_id': rd['read_id'], 'attempt': attempt,
                'stage_dir': os.path.join(self.data_dir, 'reads', rd['read_id'], 'stage'),
                'images': {f'{self.chars[n]["image_sha256"]}.jpg': self.chars[n]['image_sha256'] for n in rd['chars']},
                'out_name': rd['out_name']}

    def _check_offset(self):
        try:
            off = float(self.reader.clock_offset())
        except Exception as e:                              # noqa: BLE001 - no offset, no dispatch
            raise KeepError(f'the box clock offset could not be measured ({type(e).__name__})') from None
        if not math.isfinite(off) or abs(off) > MAX_OFFSET_S:
            raise KeepError(f'the box clock is {off:+.3f} s off the laptop\'s (more than {MAX_OFFSET_S} s, Q8): '
                            'fix the clocks before dispatching')
        return off

    def dispatch(self, max_n=READ_SIZE):
        """Give the next contiguous n to up to max_n queued candidates (offer order), stage exactly their renders,
        journal the dispatch with its laptop stamp, then launch the read. Returns the read id."""
        self._usable('dispatch')
        if self.status() != 'idle':
            raise KeepError(f'run {self.run_id} is {self.status()}: one read at a time (must 5 (b))')
        if type(max_n) is not int or not 1 <= max_n <= READ_SIZE_MAX:
            raise KeepError(f'max_n is an int in 1..{READ_SIZE_MAX}')
        if not self.queue:
            raise KeepError('no candidate is queued')
        self._need_data_dir()
        off = self._check_offset()
        if self._unpassed():
            op = self._open_pass()
            raise KeepError(f'run the pass over {self._unpassed()} first (a keep-window stop is found before another '
                            'read is spent)' + (f'; pass {op["pass_id"]} is not closed (M1): run_pass() finishes it'
                                                if op else ''))
        rid = _new_id(f'k{len(self.reads):04d}', lambda r: (os.path.join(self.data_dir, 'reads', r),
                                                           os.path.join(self.data_dir, 'outputs', f'{r}.json')))
        rd_dir = os.path.join(self.data_dir, 'reads', rid)
        take = self.queue[:max_n]
        n0 = len(self.chars)
        chars = [[n0 + j, r, self.offers[r]['image_sha256'], self.offers[r]['task_id']] for j, r in enumerate(take)]
        stage = os.path.join(rd_dir, 'stage')
        os.makedirs(stage)
        images = {}
        for c in chars:
            src = os.path.join(self.data_dir, 'images', f'{c[2]}.jpg')
            with open(src, 'rb') as f:
                data = f.read()
            if sha256_bytes(data) != c[2]:
                raise KeepError(f'the stored render {c[2][:12]} changed')
            _write_once(os.path.join(stage, f'{c[2]}.jpg'), data)
            images[f'{c[2]}.jpg'] = c[2]
        manifest = json.dumps({'run_id': self.run_id, 'read_id': rid, 'images': images}, sort_keys=True).encode()
        _write_once(os.path.join(rd_dir, 'stage.json'), manifest)
        t_d = self._now()                                   # must (d): the laptop stamp, just before the launch
        self._commit({'ev': 'dispatch', 'read_id': rid, 'attempt': 1, 'chars': chars, 'out_name': f'{rid}.json',
                      'stage_sha256': sha256_bytes(manifest), 'offset_s': off, 'laptop_utc': _iso(t_d)})
        self._launch(self.reads[-1], 1)
        return rid

    def _launch(self, rd, attempt):
        try:
            self.reader.launch(self._spec(rd, attempt))
        except Exception as e:                              # noqa: BLE001 - the read stays pending; poll() decides
            raise KeepError(f'{rd["read_id"]}: the launch failed ({type(e).__name__}); the read stays pending until '
                            'collect() learns whether it runs') from None

    def _check_stage(self, rd):
        rd_dir = os.path.join(self.data_dir, 'reads', rd['read_id'])
        with open(os.path.join(rd_dir, 'stage.json'), 'rb') as f:
            manifest = f.read()
        if sha256_bytes(manifest) != rd['stage_sha256']:
            raise KeepError(f'{rd["read_id"]}: the staging manifest changed')
        images = json.loads(manifest)['images']
        stage = os.path.join(rd_dir, 'stage')
        if sorted(os.listdir(stage)) != sorted(images) or any(
                sha256_file(os.path.join(stage, k)) != v for k, v in images.items()):
            raise KeepError(f'{rd["read_id"]}: the staged images are not the read\'s')
        return images

    def collect(self):
        """Poll the pending read. None while it runs; 'lost' (journalled) when the attempt is dead without an output;
        'done' when its output is copied in once (never over a file), hashed and journalled with the laptop stamp;
        'held' when an output is already in place with other bytes."""
        self._usable('collect')
        rd = self._pending()
        if rd is None:
            raise KeepError('no read is pending')
        attempt = len(rd['attempts'])
        spec = self._spec(rd, attempt)
        self._need_data_dir()
        out_dir = os.path.join(self.data_dir, 'outputs')
        dest = os.path.join(out_dir, rd['out_name'])
        st, path = self.reader.poll(spec)
        if st in ('running', 'lost') and os.path.lexists(dest):
            self._hold('output_unexpected', f'{rd["read_id"]}: the reader says {st}, but an output is already in '
                                            'place (never replaced, must 5 (c))')
            return 'held'
        if st == 'running':
            return None
        if st == 'lost':
            if self.reader.alive(spec):
                raise KeepError(f'{rd["read_id"]}: the reader says lost, but the attempt may still run')
            self._commit({'ev': 'lost', 'read_id': rd['read_id'], 'attempt': attempt, 'laptop_utc': _iso(self._now())})
            if attempt >= MAX_ATTEMPTS:              # its characters can never be read, and every pass needs them
                self._hold('read_lost_twice', f'{rd["read_id"]} was lost on both attempts (Q6)')
            return 'lost'
        if st != 'done' or not isinstance(path, str):
            raise KeepError(f'{rd["read_id"]}: the reader answered {str(st)[:20]!r}')
        with open(path, 'rb') as f:
            data = f.read()
        if os.path.lexists(dest):                           # a crash after the copy, before the journal line
            with open(dest, 'rb') as f:
                if os.path.islink(dest) or f.read() != data:
                    self._hold('output_conflict', f'{rd["out_name"]} is in place with other bytes than the read\'s '
                                                  'output (never replaced, must 5 (c))')
                    return 'held'
        else:
            os.makedirs(out_dir, exist_ok=True)
            _write_once(dest, data)                          # must 5 (c): never over a file, read-only at creation
        with open(dest, 'rb') as f:
            data = f.read()
        out_sha = sha256_bytes(data)
        try:
            J = json.loads(data)
        except ValueError:
            J = {}
        J = J if isinstance(J, dict) else {}
        t_c = self._now()                                   # must (d): after the copy, the write and the hash
        self._commit({'ev': 'collect', 'read_id': rd['read_id'], 'attempt': attempt, 'out_sha256': out_sha,
                      'started_utc': J.get('started_utc') if isinstance(J.get('started_utc'), str) else None,
                      'finished_utc': J.get('finished_utc') if isinstance(J.get('finished_utc'), str) else None,
                      'laptop_utc': _iso(t_c)})
        return 'done'

    def relaunch(self):
        """Q6: re-launch a lost read once, with the same images into the same output path (lj_adult.py's resume),
        only when its attempt is dead and no output exists."""
        self._usable('relaunch')
        rd = self._lost()
        if rd is None:
            raise KeepError('no lost read to re-launch')
        if len(rd['attempts']) >= MAX_ATTEMPTS:
            raise KeepError('a lost read is re-launched once (Q6)')
        spec = self._spec(rd, len(rd['attempts']))
        if self.reader.alive(spec):
            raise KeepError(f'{rd["read_id"]}: the lost attempt may still run; it must be dead before a re-launch')
        self._need_data_dir()
        if os.path.lexists(os.path.join(self.data_dir, 'outputs', rd['out_name'])):
            raise KeepError(f'{rd["read_id"]}: an output exists; a read is never re-run in place (must 5 (c))')
        self._check_stage(rd)
        off = self._check_offset()
        t_d = self._now()
        first = rd['attempts'][0]['dispatch']
        self._commit({'ev': 'dispatch', 'read_id': rd['read_id'], 'attempt': 2, 'chars': first['chars'],
                      'out_name': rd['out_name'], 'stage_sha256': rd['stage_sha256'], 'offset_s': off,
                      'laptop_utc': _iso(t_d)})
        self._launch(rd, 2)
        return rd['read_id']

    # ---------------------------------------------------------------- the pass
    def _collected(self):
        """[(read, its collected attempt)] in read order."""
        return [(rd, rd['attempts'][-1]) for rd in self.reads if rd['attempts'] and rd['attempts'][-1]['collect']]

    def pass_inputs(self):
        """Must 5 (a): the pass's people and outputs, from the journal only: every n dispatched so far (0..N-1) and
        every collected output, each re-hashed against its journal line. Must 5 (d): every output's box times inside
        its laptop window. Raises KeepError (transient: D: down) or returns (people, outputs, problem): problem is
        (kind, why) when the run must be held, (kind, why, offset_s) for a clock hold."""
        self._check_data_root()
        n = len(self.chars)
        people = [{'person_id': f'submitted:{self.run_id}:{k}', 'population': self.population, 'block': None,
                   'library': self.library, 'k': None, 'face_sha256': None, 'recipe_sha256': None,
                   'shots': [{'shot': 'front', 'image_sha256': self.chars[k]['image_sha256']}]} for k in range(n)]
        out_dir = os.path.join(self.data_dir, 'outputs')
        coll = self._collected()
        names = {rd['out_name'] for rd, _ in coll}
        have = sorted(f for f in (os.listdir(out_dir) if os.path.isdir(out_dir) else []) if f.endswith('.json'))
        extra = sorted(set(have) - names)
        if extra:
            return people, [], ('output_unlisted', f'outputs the journal does not name: {extra[:3]}')
        outs = []
        for rd, a in coll:
            p = os.path.join(out_dir, rd['out_name'])
            if os.path.islink(p) or not os.path.isfile(p):
                return people, [], ('output_missing', f'{rd["out_name"]} is missing')
            with open(p, 'rb') as f:
                data = f.read()
            if sha256_bytes(data) != a['collect']['out_sha256']:
                return people, [], ('output_changed', f'{rd["out_name"]} is not the output collected')
            try:
                J = json.loads(data)
                images = J['images']
            except (ValueError, KeyError, TypeError):
                return people, [], ('output_unreadable', f'{rd["out_name"]} has no image list')
            want = {f'{self.chars[k]["image_sha256"]}.jpg': self.chars[k]['image_sha256'] for k in rd['chars']}
            if images != want:
                return people, [], ('output_images', f'{rd["out_name"]} read other images than its read staged')
            t_d = _laptop_time(a['dispatch']['laptop_utc'])
            t_c = _laptop_time(a['collect']['laptop_utc'])
            s, f_ = _box_time(J.get('started_utc')), _box_time(J.get('finished_utc'))
            if s is None or f_ is None or not in_window(t_d, t_c, s, f_):   # the journal's offset: a clock hold
                off = a['dispatch']['offset_s']
                return people, [], ('clock_window', f'a clock hold: box clock offset {off:+.3f} s as measured at '
                                                    f'dispatch; {rd["out_name"]}: its box times are not inside its '
                                                    f'laptop window {_iso(floor_s(t_d))} to {_iso(ceil_s(t_c))} '
                                                    '(must 5 (d))', off)
            outs.append(p)
        if [k for rd, _ in coll for k in rd['chars']] != list(range(n)):
            return people, [], ('not_every_character', 'the collected reads do not hold every n dispatched')
        return people, outs, None

    def run_pass(self):
        """The screen's keep-time pass over every character and every output so far (screen.py's CLI). A pass that
        went, or whose only stops are its run's keep-window stop, admits each newly kept example through the gate.
        While a pass is open (a crash after its pass line, M1), it finishes that pass and runs no new one. Returns
        {pass_id, rc, go, stops, admitted, status, hold}."""
        self._usable('pass')
        op = self._open_pass()
        if op is not None:
            return self._finish(op)
        if self.status() != 'idle':
            raise KeepError(f'run {self.run_id} is {self.status()}: a pass runs only when no read is pending or lost '
                            '(must 5 (a))')
        if not self._collected():
            raise KeepError('no read has been collected')
        for path, rel, what in ((SCREEN_PATH, 'design/primitives/adult_screen/screen.py', 'the adults-only screen'),
                                (READOUT_PATH, 'mh_trial/judge/lj_adult_readout.py', "that screen's judge")):
            if not os.path.isfile(path):
                raise KeepError(f'needs {rel} ({what}, removed from the pipeline), which this repository does not '
                                'ship: no pass')
        for path, pin in ((SCREEN_PATH, self.pins['screen_sha256']), (READOUT_PATH, self.pins['readout_sha256'])):
            if sha256_file(path) != pin:
                raise KeepError(f'{os.path.basename(path)} is not the pinned file: no pass')
        people, outs, problem = self.pass_inputs()
        if problem:
            self._hold(problem[0], problem[1], offset_s=problem[2] if len(problem) > 2 else None)
            return {'pass_id': None, 'rc': None, 'go': False, 'stops': [], 'admitted': [], 'status': self.status(),
                    'hold': problem[0]}
        pass_id = _new_id(f'p{len(self.passes):04d}', lambda q: (os.path.join(self.data_dir, 'passes', q),))
        pd = os.path.join(self.data_dir, 'passes', pass_id)
        os.makedirs(pd)
        pp, table, report = (os.path.join(pd, x) for x in ('people.json', 'keep_table.jsonl', 'report.json'))
        _write_once(pp, (json.dumps(people, sort_keys=True) + '\n').encode())
        cmd = ['nice', '-n', '19', sys.executable, '-I', '-B', SCREEN_PATH, '--people', pp, '--reads', *outs,
               '--ledger', self.ledger_path, '--source', f'G14 keep {self.run_id} {pass_id}',
               '--generator-pin', self.generator_pin, '--prereg-sha256', self.pins['prereg_sha256'],
               '--guard', GUARD_PATH, '--table', table, '--report', report]
        env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'LANG': 'C.UTF-8', 'PYTHONDONTWRITEBYTECODE': '1'}
        if os.environ.get('HOME'):
            env['HOME'] = os.environ['HOME']
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=SCREEN_TIMEOUT_S, env=env, cwd=pd)
            rc, stdout, stderr = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired:
            rc, stdout, stderr = -1, '', 'the screen timed out'
        base = {'ev': 'pass', 'pass_id': pass_id, 'n_chars': len(people), 'reads': [rd['read_id'] for rd, _ in
                                                                                     self._collected()], 'rc': rc}
        if rc == 5:                                          # the pass ran but wrote no table: retry (nothing kept)
            self._commit(dict(base, go=False, stops=[], laptop_utc=_iso(self._now())))
            self._finish(self.passes[-1])
            raise KeepError(f'{pass_id}: the screen could not write its table or report (exit 5): run the pass again')
        if rc not in (0, 4):
            self._commit(dict(base, go=False, stops=[], refusal=(stderr or '').strip()[:240],
                              laptop_utc=_iso(self._now())))
            return self._finish(self.passes[-1])
        try:
            with open(table, 'rb') as f:
                tdata = f.read()
            with open(report, 'rb') as f:
                rdata = f.read()
        except OSError as e:                                # D: went away under the pass: nothing journalled
            raise KeepError(f'{pass_id}: the table or report cannot be read ({type(e).__name__}); run the pass '
                            'again') from None
        tsha, rsha = sha256_bytes(tdata), sha256_bytes(rdata)
        try:
            printed = json.loads(stdout.strip().splitlines()[-1]).get('table_sha256')
            rep = json.loads(rdata)
            rows = [json.loads(x) for x in tdata.decode('utf-8').splitlines() if x.strip()]
        except (ValueError, IndexError, AttributeError):
            printed, rep, rows = None, {}, []
        raw_stops = rep.get('stops') if isinstance(rep, dict) and isinstance(rep.get('stops'), list) else []
        stops = [s.get('kind') for s in raw_stops if isinstance(s, dict)]
        problem = self._table_problem(printed, tsha, rows, rep, len(people), rc)
        by_n = {} if problem else {int(r['person_id'].rsplit(':', 1)[1]): r for r in rows}
        counts = {}
        for k, row in by_n.items():
            o = row['action']['outcome']
            c = counts.setdefault('/'.join(self.chars[k]['stratum']), {x: 0 for x in OUTCOMES})
            c[o] += 1
        k_star = None
        if problem is None and 'keep_window' in stops:
            k_star = next(s for s in raw_stops if s.get('kind') == 'keep_window')['k_star']
        self._commit(dict(base, go=rc == 0, stops=[str(x) for x in stops], table_sha256=tsha, report_sha256=rsha,
                          counts=counts, problem=problem, k_star=k_star, laptop_utc=_iso(self._now())))
        res = self._finish(self.passes[-1])
        if self.stopped is not None and self.stopped['pass_id'] == pass_id:
            self.record_stop()
        return dict(res, status=self.status())

    def _finish(self, p):
        """M1: the follow-up of pass line p, from the line and its pinned table: the admits (each through the gate),
        then the stop or the hold, then the pass_closed line. One code path for run_pass and for the restart after a
        crash between a pass line and its pass_closed line. It is idempotent: an admitted n is not admitted again, and
        a hold or stop of this pass already in the journal ended its admits, as it did before the crash (so the
        journal ends as an uncrashed run's would). Raises KeepError with the pass still open when D: is down."""
        pid, rc = p['pass_id'], p['rc']
        admitted = []
        if rc == 5:                                     # no table: nothing follows
            pass
        elif rc not in (0, 4):
            if self.held is None:
                self._hold('screen_refused', f'{pid}: exit {rc}: {p["refusal"]}', pass_id=pid)
        elif p['problem'] is not None:
            if self.held is None:
                self._hold('table_problem', f'{pid}: {p["problem"]}', pass_id=pid)
        else:
            if self.held is None and self.stopped is None:
                admitted = self._admit_from(p)
            if p['k_star'] is not None:
                if self.stopped is None:
                    self._commit({'ev': 'stop', 'kind': 'keep_window', 'k_star': p['k_star'], 'pass_id': pid,
                                  'table_sha256': p['table_sha256'], 'report_sha256': p['report_sha256'],
                                  'laptop_utc': _iso(self._now())})
            elif p['stops'] and self.held is None:
                self._hold('screen_stop', f'{pid}: {sorted(set(p["stops"]))}', pass_id=pid)
        self._commit({'ev': 'pass_closed', 'pass_id': pid, 'laptop_utc': _iso(self._now())})
        return {'pass_id': pid, 'rc': rc, 'go': rc == 0 and self.held is None, 'stops': list(p['stops']),
                'admitted': admitted, 'status': self.status(), 'hold': self.held['kind'] if self.held else None}

    def _admit_from(self, p):
        """The admits of a pass that admits (no table problem): each newly kept example through the gate, from the
        pass's table read back against its pins. A hold (the table changed, a contradiction, a gate refusal) ends
        them. Returns the n admitted now."""
        pid = p['pass_id']
        table, report = self.table_path(pid), self.report_path(pid)
        self._check_data_root()                         # D: down: KeepError, the pass stays open
        try:
            with open(table, 'rb') as f:
                tdata = f.read()
            with open(report, 'rb') as f:
                rdata = f.read()
        except OSError:
            tdata = rdata = b''
        if sha256_bytes(tdata) != p['table_sha256'] or sha256_bytes(rdata) != p['report_sha256']:
            self._hold('pass_files', f'{pid}: its table or report is not the one its pass line pins', pass_id=pid)
            return []
        by_n = {int(r['person_id'].rsplit(':', 1)[1]): r for r in (json.loads(x) for x in
                                                                   tdata.decode('utf-8').splitlines() if x.strip())}
        admitted, check = [], None
        for k in sorted(by_n):
            o = by_n[k]['action']['outcome']
            if k in self.admits:
                if o in ('dropped', 'not_kept_run_stopped'):
                    self._hold('contradiction', f'{pid}: admitted n = {k} is now {o}', pass_id=pid)
                    break
                continue
            if o != 'kept':                                 # kept only in a pass that admits (_table_problem)
                continue
            subject = {'person_id': f'submitted:{self.run_id}:{k}', 'run_id': self.run_id,
                       'population': self.population, 'image_sha256': [self.chars[k]['image_sha256']]}
            try:
                if check is None:
                    check = self.gate(table, p['table_sha256'], report, p['report_sha256'])
                check(subject)
            except Exception as e:                          # noqa: BLE001 - any refusal: nothing more is admitted
                self._hold('gate_refused', f'{pid}: n = {k}: {type(e).__name__}: {str(e)[:200]}', pass_id=pid)
                break
            c = self.chars[k]
            self._commit({'ev': 'admit', 'n': k, 'task_id': c['task_id'], 'record_sha256': c['record_sha256'],
                          'image_sha256': c['image_sha256'], 'pass_id': pid, 'table_sha256': p['table_sha256'],
                          'report_sha256': p['report_sha256'], 'laptop_utc': _iso(self._now())})
            admitted.append(k)
        return admitted

    def _table_problem(self, printed, tsha, rows, rep, n, rc):
        """Why the screen's table cannot be read as this pass's decision (None when it can)."""
        if printed != tsha:
            return 'the table is not the one the screen printed'
        if not isinstance(rep, dict) or rep.get('go') is not (rc == 0) or rep.get('dry_run') is not False \
                or rep.get('table_sha256') != tsha:
            return 'the report\'s go, dry_run or table_sha256 does not match the pass (exit code, not a dry run, table)'
        want = {f'submitted:{self.run_id}:{k}' for k in range(n)}
        if len(rows) != n or {r.get('person_id') for r in rows} != want:
            return 'the table does not hold one row for every n dispatched'
        for r in rows:
            k = int(r['person_id'].rsplit(':', 1)[1])
            act = r.get('action') if isinstance(r.get('action'), dict) else {}
            shots = r.get('shots') if isinstance(r.get('shots'), list) else []
            if r.get('population') != self.population or act.get('outcome') not in OUTCOMES or len(shots) != 1 \
                    or shots[0].get('image_sha256') != self.chars[k]['image_sha256']:
                return f'row n = {k} is not this run\'s character (population, outcome or render)'
            if act['outcome'] == 'kept' and r.get('verdict') != 'PASS':
                return f'row n = {k} is kept without a PASS'
        stops = rep.get('stops') if isinstance(rep, dict) and isinstance(rep.get('stops'), list) else None
        if stops is None or not all(isinstance(x, dict) for x in stops):
            return 'the report has no list of stops'
        kept = [int(r['person_id'].rsplit(':', 1)[1]) for r in rows if r['action']['outcome'] == 'kept']
        windows = [x for x in stops if x.get('kind') == 'keep_window']
        if any(x.get('run') != self.run_id or type(x.get('k_star')) is not int or x['k_star'] < 0 for x in windows):
            return 'a keep-window stop of another run, or without its k*'
        if bool(stops) != (rc == 4):
            return 'the report\'s stops are not its exit code\'s (stops: exit 4)'
        if kept and len(windows) != len(stops):
            return 'a row is kept in a pass with a stop other than its run\'s keep-window stop'
        if any(k >= x['k_star'] for x in windows for k in kept):
            return 'a row is kept at or after k*'
        if not isinstance(rep, dict) or not isinstance(rep.get('keep_order'), list):
            return 'the report has no keep order'
        order = [o.get('sha256') if isinstance(o, dict) else None for o in rep['keep_order']]
        collected = [a['collect']['out_sha256'] for _, a in self._collected()]
        if rep.get('refused_outputs'):                    # those outputs have no place in the keep order, and the
            collected = [x for x in collected if x in order]   # screen stops the pass ('not_read'): nothing is kept
            if any(r['action']['outcome'] == 'kept' for r in rows):
                return 'a row is kept in a pass with a refused output'
        if order != collected:
            return 'the screen\'s keep order is not the order the reads were collected in (must 5 (b))'
        return None

    def record_stop(self):
        """Write the run's write-once stop record through the stop hook (must 6), once. Only an open KeepRun (it holds
        the run's lock) writes it. The hook must accept a repeated identical record: a crash between the hook call and
        the stop_recorded line calls it again with the same record."""
        if self._lock_fd is None:
            raise KeepError('the run is closed')
        if self._broken:
            raise KeepError(self._broken)
        if self.stopped is None or self.stop_recorded:
            return
        rec = {'run_id': self.run_id, 'kind': 'keep_window', 'k_star': self.stopped['k_star'],
               'table_sha256': self.stopped['table_sha256'], 'report_sha256': self.stopped['report_sha256'],
               'laptop_utc': self.stopped['laptop_utc']}
        self.stop_hook(self.run_id, rec)
        self._commit({'ev': 'stop_recorded', 'laptop_utc': _iso(self._now())})

    # ---------------------------------------------------------------- read side
    def table_path(self, pass_id):
        return os.path.join(self.data_dir, 'passes', pass_id, 'keep_table.jsonl')

    def report_path(self, pass_id):
        return os.path.join(self.data_dir, 'passes', pass_id, 'report.json')

    def admitted(self):
        """The kept manifest: [{n, task_id, record_sha256, image_sha256, table_path, table_sha256, report_path,
        report_sha256}] in n order; each example with the table and the report of the pass that admitted it,
        together (the gate's pins; it stands even when a later pass keeps nothing)."""
        return [{'n': k, 'task_id': e['task_id'], 'record_sha256': e['record_sha256'],
                 'image_sha256': e['image_sha256'],
                 'table_path': self.table_path(e['pass_id']), 'table_sha256': e['table_sha256'],
                 'report_path': self.report_path(e['pass_id']), 'report_sha256': e['report_sha256']}
                for k, e in sorted(self.admits.items())]

    def latest_table(self):
        """(path, sha256) of the latest pass that wrote a table, for the run's record; None before any."""
        p = next((p for p in reversed(self.passes) if p.get('rc') in (0, 4)), None)
        return None if p is None else (self.table_path(p['pass_id']), p['table_sha256'])

    def counts(self):
        """Per stratum ('kind/family'): the offer outcomes, dispatched, admitted, and the latest pass's outcomes."""
        out = {}

        def c(s):
            return out.setdefault('/'.join(s), {**{o: 0 for o in OFFER_OUTCOMES}, 'dispatched': 0, 'admitted': 0,
                                                **{f'latest_{o}': 0 for o in OUTCOMES}})
        for o in self.offers.values():
            c(o['stratum'])[o['outcome']] += 1
        for ch in self.chars:
            c(ch['stratum'])['dispatched'] += 1
        for k in self.admits:
            c(self.chars[k]['stratum'])['admitted'] += 1
        p = next((p for p in reversed(self.passes) if p.get('rc') in (0, 4)), None)
        for s, cs in (p or {}).get('counts', {}).items():
            for o, v in cs.items():
                c(tuple(s.split('/', 1)))[f'latest_{o}'] += v
        return out

    def close(self):
        if self._lock_fd is not None:
            try:
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(self._lock_fd)
                self._lock_fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _new_id(base, paths_of):
    """base, or base.<j> for the first j whose paths do not exist (a crash after making a folder and before its journal
    line leaves the folder: the next try is a new read or pass, never one re-run in place)."""
    for rid in [base] + [f'{base}.{j}' for j in range(1, 1000)]:
        if not any(os.path.lexists(p) for p in paths_of(rid)):
            return rid
    raise KeepError(f'{base}: 1,000 tries left folders behind')


def _write_once(path, data):
    """Create path with data, read-only at creation, never over a file and never half-written: the bytes go to a new
    temp file (fsynced), which is then hard-linked to path (refused when path exists) and removed."""
    d, name = os.path.split(path)
    tmp = os.path.join(d, f'.{name}.{os.getpid()}.{os.urandom(4).hex()}.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)                                  # FileExistsError when path exists
    finally:
        os.unlink(tmp)
    dfd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
