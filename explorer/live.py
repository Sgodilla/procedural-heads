"""The explorer's Live page: what the data run and the training are doing right now, read from files that other
programs write while the page is open. Standard library (Pillow only for the small pictures); nothing is written
outside the cache folder; nothing leaves the machine.

The config file's "live" object names what is read (every path is optional; a missing file means "not started yet"):

  "live": {"root": <folder with run/ and train/>,
           "pull_refs": <photo folders: <block>/[<part>/]<person>/ref1.png ...>,
           "pull_out":  <build outputs: <block>/<batch>/{.pulled, <run>/records.jsonl, <run>/images/<sha256>.jpg},
                        or <block>/<batch>.tar (the same tree in one file) with <batch>.tar.sha256 beside it>,
           "draws": [<folders with <person>/target.json; a name ending in '*' takes every folder that starts so>],
           "people_detect": <people_detect.json: the place check>,
           "credit": [<command>...], "credit_cwd": <folder>,
           "planned": {"people", "photos", "full_builds", "short_tasks", "batches", "blocks": {<block>: <people>}},
           "stop_usd": 20, "sets": {<block>: <set key>}, "reference": {<metric>: {"value", "n", "label"}}}

Files read (written by the run's own programs):
  run/events.jsonl   {"t","who","stage","block","photos_done","photos_total","batches_done","batches_total",
                      "streams","usd_so_far","note"}
  run/machine.json   {"rented_at","usd_per_hour","deadline","state"}
  run/kept.json      per block {people, built, kept, dropped_by_reason, longest_tokens} and totals
  train/<run>/run.json, metrics.jsonl, eval.jsonl, events.jsonl, samples/step_<N>/<person>/{photo.jpg, build.jpg,
                      trace.txt, result.json}

Rules this module keeps:
  - A picture is shown only after the place check: the person's drawn place (target.json) and every place the build
    set itself must be in the people-detect file and not flagged there. Anything else is held back and counted.
  - No place id, machine id, address or path reaches the page: free text goes through mask().
  - A run whose run.json says "state": "fake" is marked FAKE and hidden as soon as a real run exists.
  - The credit command runs at most once in CREDIT_S seconds, in the background, and never fails the page.
"""
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import threading
import time
from datetime import datetime

from . import data as D
from . import r3b

STALE_S = 15 * 60
NO_MOVE_S = 10 * 60                 # reports arrive but the count does not move: "no progress" after this long
FIRST_BATCH_S = 30 * 60             # ... and this long for the builds while their first batch is not done yet
CREDIT_S = 300
SCAN_S = 10
SCAN_BUDGET_S = 8.0
STATE_S = 2.0
NEW_PHOTOS, NEW_BUILDS, LOG_MAX = 28, 16, 200
THUMB_W = {'s': 280, 'm': 560}
STAGES = (('setup', 'Set-up'), ('photos', 'Photos'), ('builds', 'Builds'), ('export', 'Export'))
PID_RE = re.compile(r'^[A-Za-z][A-Za-z0-9_]{2,40}$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
STEP_RE = re.compile(r'^step_(\d{1,9})$')
RUN_RE = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9_.-]{0,80}$')
_SET_HDRI_RAW = re.compile(r'''set_hdri\(\s*hdri_id\s*=\s*\\?["']([^"'\\\n]{1,80})''')
_ADDR = re.compile(r'(?:\b[\w-]+@)?(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{2,5})?(?![\d.])')
_HOST = re.compile(r'(?:\b[\w-]+@)?\b(?:ssh\d*|[a-z0-9-]+)\.(?:vast\.ai|runpod\.io|thundercompute\.com)(?::\d{2,5})?\b', re.I)
_FILE = re.compile(r'\S*(?:LAPTOP_ONLY|\.groups\.)\S*')
# a machine's id is masked where the words around it say it is one; a long number alone (tokens, rows) is left as it is
_CTX_ID = re.compile(r'''(?ix) ( (?<![a-z]) (?:machine|instance|box|host|contract|offer|vast(?:ai)?|rented|server|container|node|vm|
                                              label|ssh|id) s? (?:[ _-]? (?:id|no\.?|number|nr) )? ["']? \s* (?:is|was|=|:|\#)? \s* ["'(]? )
                         \d{6,12} (?!\d)''')
_CNAME = re.compile(r'(?<![A-Za-z0-9])C\.\d{4,12}(?!\d)')              # the provider's own name for a machine: "C." and its id
_PORT = re.compile(r'(?i)((?:^|[\s(])(?:-p|--port|port)[\s=]+)\d{2,5}(?!\d)')
_H = r'[0-9A-Fa-f]{1,4}'
_ADDR6 = re.compile(r'(?:\b[\w-]+@)?(?<![\w:.])\[?(?:(?:' + _H + r':){7}' + _H +                                        # written in full
                    r'|[0-9A-Fa-f]{3,4}(?::' + _H + r'){0,5}::(?:' + _H + r'(?::' + _H + r'){0,5})?' +      # "fe80::1"
                    r'|' + _H + r'(?::' + _H + r'){1,5}::(?:' + _H + r'(?::' + _H + r'){0,5})?' +           # "2001:db8::1"
                    r'|(?:' + _H + r')?::' + _H + r'(?::' + _H + r'){1,5}' +                                 # "::ffff:1:2"
                    r')(?:%\w+)?\]?(?::\d{2,5})?(?![\w:])')
_PROBLEM = re.compile(r'\b(fail|error|retr[yi]|stuck|stall|lost|time[d ]?out|problem|warn|crash|abort|killed|refus|'
                      r'missing|cannot|could not|stop line|over budget|nan\b|diverg|spike|corrupt|fault|broken|'
                      r'did not answer|out of memory|no space|deleted|never\b|replace|behind\b|again\b|too slow|'
                      r'hung\b|hang|dead\b|died|wrong|denied|rejected|gave up|not reach|unreachable)', re.I)
_BAD_LEVELS = ('warn', 'warning', 'fail', 'failed', 'failure', 'error', 'problem', 'critical', 'fatal')
_OK_LEVELS = ('info', 'ok', 'note', 'milestone', 'debug', 'good')
_MACHINE_GONE = re.compile(r'\bmachine\b[^.:;]*\b(?:deleted|replaced|destroyed)\b', re.I)
_MACHINE_OFF = ('released', 'deleted', 'done', 'finished', 'stopped', 'gone', 'destroyed', 'off')
TRAIN_RUNNING = ('preparing', 'training', 'evaluating', 'running', 'starting')   # the healthy states of a run at work
TRAIN_ENDED = {'done': 'done', 'finished': 'done', 'complete': 'done', 'completed': 'done', 'failed': 'failed',
               'stopped': 'stopped'}
LINK_DOWN_S = 5 * 60                # no good read from the training machine for this long: the link is down
MACHINE_WORDS = {'setting_up': 'setting up', 'setup': 'setting up', 'push': 'setting up', 'photos': 'making photos',
                 'builds': 'building', 'export': 'exporting the sets', 'running': 'running',
                 'replacing_machine': 'being replaced', 'released': 'released (no longer billed)',
                 'deleted': 'deleted (no longer billed)', 'done': 'done'}


def mkey(text):
    """A name reduced to lower-case words joined by '_': the form two spellings of one measure are compared in."""
    return re.sub(r'[^a-z0-9]+', '_', str(text or '').lower()).strip('_')


def log_kind(note, level=None):
    """'problem', 'milestone' or 'info' for one log line. A line that carries its own level ("warn", "fail",
    "info", ...) is taken at its word; a line without one is judged by its words."""
    lv = str(level or '').strip().lower()
    if lv in _BAD_LEVELS:
        return 'problem'
    if lv not in _OK_LEVELS and _PROBLEM.search(note):
        return 'problem'
    return 'milestone' if _MILESTONE.search(note) else 'info'

_MILESTONE = re.compile(r'\b(start|done|finish|complete|rented|ready|begin|began|export|checkpoint|saved|stopped|'
                        r'released|destroyed|pulled|arrived|checked)', re.I)
SET_WORDS = {'dev': 'development set', 'val': 'validation set', 'eval': 'evaluation set', 'heldout': 'held-out set',
             'held_out': 'held-out set', 'live': 'live builds', 'test_full': 'test set, full builds',
             'test_small': 'test set, short tasks', 'train': 'training set'}
BLOCK_WORDS = {'trn': 'Train', 'train': 'Train', 'dev': 'Development', 'development': 'Development',
               'eval': 'Evaluation', 'evaluation': 'Evaluation', 'test_full': 'Test, full builds',
               'test_small': 'Test, short tasks', 'test_short': 'Test, short tasks', 'start': 'Start heads',
               'pool_start': 'Start head (not a person)', 'pool': 'Start heads (not people)'}


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float('inf') else None


def when(t):
    """Seconds since 1970 of an event's time: a number (seconds or milliseconds) or an ISO date; None if neither."""
    if _num(t) is not None:
        return float(t) / 1000.0 if t > 1e11 else float(t) if t > 1e8 else None
    if isinstance(t, str) and t.strip():
        s = t.strip()
        try:
            return when(float(s))
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()
        except ValueError:
            return None
    return None


def clock(ts, now=None):
    """A time of day for a sentence: '10:20', with the day when it is not today."""
    if ts is None:
        return ''
    lt, ln = time.localtime(ts), time.localtime(time.time() if now is None else now)
    s = time.strftime('%H:%M', lt)
    return s if (lt.tm_year, lt.tm_yday) == (ln.tm_year, ln.tm_yday) else s + time.strftime(' on %a %-d %b', lt)


def span(seconds):
    """A length of time in words: '1 h 50 min', '12 min', 'under a minute'."""
    if seconds is None or seconds < 0:
        return ''
    m = int(round(seconds / 60.0))
    if m < 1:
        return 'under a minute'
    return f'{m} min' if m < 60 else f'{m // 60} h {m % 60:02d} min' if m % 60 else f'{m // 60} h'


def block_key(name):
    s = str(name or '').strip().lower()
    for pre in ('ra_', 'rb_', 'r3b_', 'r3a_'):
        if s.startswith(pre):
            s = s[len(pre):]
    return s[:-6] if s.endswith('_posed') else s


def block_words(name):
    k = block_key(name)
    return BLOCK_WORDS.get(k) or (k.replace('_', ' ').capitalize() if k else '')


def stage_key(name):
    s = str(name or '').strip().lower()
    if s in ('done', 'finished', 'complete', 'completed', 'end'):
        return 'done'
    if 'export' in s:
        return 'export'
    if 'build' in s or 'batch' in s or s in ('pull', 'chunk'):   # pulling and checking built batches
        return 'builds'
    if 'photo' in s or 'ref' in s:
        return 'photos'
    return 'setup'


def _read_whole(f, limit):
    """The file's bytes, or None when it is larger than the limit. (read(limit) would set aside the whole limit
    for every call, which is slow for a large limit and many small files.)"""
    return f.read() if os.fstat(f.fileno()).st_size <= limit else None


def _read_json(path, limit=8 << 20):
    try:
        with open(path, 'rb') as f:
            raw = _read_whole(f, limit)
            return json.loads(raw.decode('utf-8', 'replace')) if raw is not None else None
    except (OSError, ValueError):
        return None


def _and(words):
    words = [str(w) for w in words]
    return ', '.join(words[:-1]) + (' and ' if len(words) > 1 else '') + words[-1] if words else ''


_NAME_OK = re.compile(r'^[A-Za-z0-9_][A-Za-z0-9._-]{0,150}$')     # a folder or file name the page will write under


class Tail:
    """The parsed lines of a growing .jsonl file. Reads only what was added; a half-written last line waits for
    its end; a file that got shorter, was replaced, or was written again in place is read again from the start."""

    def __init__(self, path, keep=200000):
        self.path, self.keep, self.rows, self._off, self._ino = path, keep, [], 0, None
        self._mt, self._sig = None, b''                            # the file's time at the last read; the last bytes read

    def read(self):
        try:
            st = os.stat(self.path)
        except OSError:
            self.rows, self._off, self._ino = [], 0, None
            return self.rows
        if st.st_ino != self._ino or st.st_size < self._off:
            self.rows, self._off, self._ino, self._sig = [], 0, st.st_ino, b''
        if st.st_size > self._off or st.st_mtime_ns != self._mt:
            try:
                with open(self.path, 'rb') as f:
                    if self._sig:                                   # written again in place: what was read is not there any more
                        f.seek(self._off - len(self._sig))
                        if f.read(len(self._sig)) != self._sig:
                            self.rows, self._off, self._sig = [], 0, b''
                    f.seek(self._off)
                    raw = f.read(min(64 << 20, max(0, st.st_size - self._off)))
            except OSError:
                return self.rows
            self._mt = st.st_mtime_ns
            end = raw.rfind(b'\n')
            if end >= 0:
                for ln in raw[:end].split(b'\n'):
                    try:
                        r = json.loads(ln.decode('utf-8', 'replace')) if ln.strip() else None
                    except ValueError:
                        r = None
                    if isinstance(r, dict):
                        self.rows.append(r)
                self._off += end + 1
                self._sig = (self._sig + raw[:end + 1])[-64:]
                if len(self.rows) > self.keep:
                    self.rows = self.rows[-self.keep:]
        return self.rows

    def mtime(self):
        try:
            return os.stat(self.path).st_mtime
        except OSError:
            return None


class PlaceCheck:
    """The place check: a person's pictures are shown only when the place they were drawn in is known and not
    flagged by the people detector. A person without a place (built studio lights) passes."""

    def __init__(self, people_detect, draws):
        self.file, self.draws, self._sig, self._flag, self._dirs, self._dirs_at = people_detect, list(draws or ()), None, {}, [], 0.0
        self._person, self._lock = {}, threading.Lock()
        self._heads, self._heads_of = set(), ()

    def head_names(self):
        """MetaHuman's own names of the preset heads, read from the draw records (the first few people of each draw
        name the whole pool). They are only ever used to take those names out of text."""
        dirs = tuple(self._draw_dirs())
        if dirs != self._heads_of:
            names = set()
            for d in dirs:
                try:
                    people = sorted(n for n in os.listdir(d) if PID_RE.match(n))[:3]
                except OSError:
                    continue
                for pid in people:
                    st = _read_json(os.path.join(d, pid, 'state.json'))
                    if not isinstance(st, dict):
                        continue
                    for part, key in (('offset', 'basis_presets'), ('base', 'presets')):
                        got = st[part].get(key) if isinstance(st.get(part), dict) else None
                        names.update(x for x in got or [] if isinstance(x, str))
                    if isinstance(st.get('nearest_preset'), str):
                        names.add(st['nearest_preset'])
            self._heads, self._heads_of = {n for n in names if len(n) >= 3}, dirs
        return self._heads

    def flags(self):
        sig = D._sig(self.file) if self.file else None
        if sig != self._sig:
            d = _read_json(self.file, 64 << 20) if self.file else None
            rows = d.get('hdris') if isinstance(d, dict) else None
            self._flag = {str(h.get('hdri_id')): bool(h.get('people_detected')) for h in rows or [] if isinstance(h, dict)
                          and isinstance(h.get('hdri_id'), str) and isinstance(h.get('people_detected'), bool)}
            self._sig = sig
            self._person = {}
        return self._flag

    def ids(self):
        return list(self.flags())

    def place_ok(self, env_id):
        """True only for a place the detector looked at and did not flag."""
        return self.flags().get(env_id) is False

    def _draw_dirs(self):
        now = time.time()
        if now - self._dirs_at > 60:
            out = []
            for d in self.draws:
                if d.endswith('*'):
                    base, pre = os.path.dirname(d), os.path.basename(d)[:-1]
                    try:
                        names = sorted(os.listdir(base))
                    except OSError:
                        names = []
                    out += [os.path.join(base, n) for n in names
                            if n.startswith(pre) and 'LAPTOP_ONLY' not in n and os.path.isdir(os.path.join(base, n))]
                else:
                    out.append(d)
            self._dirs, self._dirs_at = [x for x in out if not D.denied(x)], now
        return self._dirs

    def block_of(self, pid):
        """The block whose draw holds this person (the draw folder's name), or None."""
        if not isinstance(pid, str) or not PID_RE.match(pid):
            return None
        for d in self._draw_dirs():
            if os.path.isfile(os.path.join(d, pid, 'target.json')):
                return block_key(os.path.basename(d)) or None
        return None

    def person(self, pid):
        """(ok, why): may this person's photos be shown. why is 'ok', 'flagged', 'unknown place' or 'no draw'."""
        if not isinstance(pid, str) or not PID_RE.match(pid):
            return False, 'no draw'
        with self._lock:
            flags = self.flags()
            got = self._person.get(pid)
            if got is not None and (got[0] or time.time() - got[2] < 120):
                return got[0], got[1]
            res = (False, 'no draw')
            for d in self._draw_dirs():
                t = _read_json(os.path.join(d, pid, 'target.json'))
                if not isinstance(t, dict):
                    continue
                rec = (t.get('env') or {}).get('record') if isinstance(t.get('env'), dict) else None
                env = rec.get('hdri_id') if isinstance(rec, dict) else None
                if env is None and isinstance(t.get('env'), dict):
                    res = (True, 'ok')                         # built studio lights: no photographed place
                elif isinstance(env, str):
                    res = (True, 'ok') if flags.get(env) is False else \
                        (False, 'flagged' if flags.get(env) else 'unknown place')
                break
            self._person[pid] = (res[0], res[1], time.time())
            return res


class Live:
    def __init__(self, cfg, cache_root=None):
        cfg = cfg if isinstance(cfg, dict) else {}
        p = lambda v: os.path.abspath(os.path.expanduser(v)) if isinstance(v, str) and v else None
        self.cfg = cfg
        self.root = p(cfg.get('root'))
        self.pull_refs, self.pull_out = p(cfg.get('pull_refs')), p(cfg.get('pull_out'))
        self.cache = os.path.join(cache_root, 'thumbs_live') if cache_root else None
        self.batch_cache = os.path.join(cache_root, 'live_batches') if cache_root else None
        self.places = PlaceCheck(p(cfg.get('people_detect')), [p(x) for x in cfg.get('draws') or [] if isinstance(x, str)])
        self.planned = cfg.get('planned') if isinstance(cfg.get('planned'), dict) else {}
        self.stop_usd = _num(cfg.get('stop_usd'))
        self.sets = {block_key(k): str(v) for k, v in (cfg.get('sets') or {}).items()} if isinstance(cfg.get('sets'), dict) else {}
        self.reference = cfg.get('reference') if isinstance(cfg.get('reference'), dict) else {}
        self.credit_cmd = [str(x) for x in cfg.get('credit') or []] if isinstance(cfg.get('credit'), list) else []
        self.credit_cwd = p(cfg.get('credit_cwd'))
        self._ev = Tail(os.path.join(self.root, 'run', 'events.jsonl')) if self.root else None
        self._lock, self._state, self._state_at = threading.Lock(), None, 0.0
        self._pics, self._plock = {}, threading.Lock()       # token -> source path of a picture that passed the check
        self._mask, self._mask_sig, self._heads_rx = None, None, None
        # what the scanner found on disk
        self._scan_lock = threading.Lock()
        self._people, self._parts, self._batches = {}, {}, {}  # pid -> {...}; part dir -> mtime; batch dir -> {...}
        self._pool = {}                                        # people found in a start-head folder
        self._builds, self._held, self._scan_at = [], {}, 0.0
        self._runs = {}                                       # run name -> the run as the page shows it
        self._train, self._samples = {}, {}                   # run name -> tails; (run, step) -> listing
        self._credit, self._credit_at, self._credit_busy = None, 0.0, False
        self._stop = threading.Event()
        self._thread = None

    # ------------------------------------------------------------------ text that may be shown
    def mask(self, text, limit=600):
        """Free text for the page: no path, run id, place id, machine address or id, and no word for a group."""
        if not isinstance(text, str):
            return ''
        ids = self.places.ids()
        heads = self.places.head_names()
        sig = (len(ids), self.places._sig, len(heads))
        if sig != self._mask_sig:
            self._mask, self._mask_sig = r3b.Places(ids), sig
            self._heads_rx = re.compile(r'(?<![A-Za-z])(?:' + '|'.join(map(re.escape, sorted(heads, key=len, reverse=True))) +
                                        r')(?![A-Za-z])') if heads else None
        s = D.scrub(text, limit * 4)
        s = self._mask.mask(s)
        if self._heads_rx is not None:
            s = self._heads_rx.sub('[head]', s)
        s = _FILE.sub('[file]', s)
        s = _HOST.sub('[machine]', _ADDR6.sub('[address]', _ADDR.sub('[address]', s)))
        s = _PORT.sub(r'\1[port]', _CNAME.sub('[id]', _CTX_ID.sub(r'\1[id]', s)))
        return s[:limit]

    # ------------------------------------------------------------------ pictures
    def _token(self, path):
        try:
            st = os.stat(path)
        except OSError:
            return None
        tok = hashlib.sha256(f'live-pic/1|{path}|{st.st_mtime_ns}|{st.st_size}'.encode()).hexdigest()[:32]
        with self._plock:
            self._pics[tok] = path
            if len(self._pics) > 20000:
                for k in list(self._pics)[:5000]:
                    del self._pics[k]
        return tok

    def picture(self, token, size):
        """(bytes, content type) of a picture the state named, as a small JPEG ('s', 'm') or as it is ('f')."""
        with self._plock:
            path = self._pics.get(token) if isinstance(token, str) else None
        if not path or D.denied(path):
            return None
        # a training sample's picture is checked again as it is served: its result may have named a flagged place
        # after the picture was first shown
        sd = os.path.dirname(path)
        if self.root and STEP_RE.match(os.path.basename(os.path.dirname(sd))) and \
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(sd)))) == os.path.join(self.root, 'train'):
            if not self._sample_ok(os.path.basename(sd), _read_json(os.path.join(sd, 'result.json')))[0]:
                return None
        if size == 'f' or not self.cache:
            try:
                with open(path, 'rb') as f:
                    raw = _read_whole(f, 64 << 20)
            except OSError:
                return None
            if raw is None:
                return None
            return (raw, 'image/jpeg') if raw.startswith(b'\xff\xd8') else \
                (raw, 'image/png') if raw.startswith(b'\x89PNG\r\n\x1a\n') else None
        if size not in THUMB_W:
            return None
        dst = os.path.join(self.cache, f'{size}_{token}.jpg')
        try:
            with open(dst, 'rb') as f:
                return f.read(), 'image/jpeg'
        except OSError:
            pass
        try:
            from PIL import Image
            with Image.open(path) as im:
                im = im.convert('RGB')
                w = THUMB_W[size]
                if im.width > w:
                    im = im.resize((w, max(1, round(im.height * w / im.width))), Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, 'JPEG', quality=86)
            raw = buf.getvalue()
            os.makedirs(self.cache, exist_ok=True)
            tmp = f'{dst}.{os.getpid()}.{threading.get_ident()}.tmp'
            with open(tmp, 'wb') as f:
                f.write(raw)
            os.replace(tmp, dst)
            return raw, 'image/jpeg'
        except Exception:                          # noqa: BLE001 - no Pillow, a half-written file: the full picture
            return self.picture(token, 'f')

    # ------------------------------------------------------------------ the scanner (photos and builds on disk)
    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.scan(SCAN_BUDGET_S)
            except Exception:                      # noqa: BLE001 - the page works without the pictures
                pass
            try:
                self._credit_tick()
            except Exception:                      # noqa: BLE001
                pass
            self._stop.wait(SCAN_S)

    def scan(self, budget=None):
        """Look for new photo folders and new finished batches. Only folders that changed are read again. With a
        budget (seconds) one pass reads the NEWEST unread batches and photo folders first and leaves the rest to the
        next pass, so that after a restart in the middle of a big run the latest pictures are there in seconds and
        the counts of what is on this laptop fill in behind them."""
        people, parts, batches = self._people, self._parts, self._batches
        t_end = time.time() + budget if budget is not None else None
        over = lambda share=1.0: t_end is not None and time.time() > t_end - (1.0 - share) * (budget or 0)
        if self.pull_out and not D.denied(self.pull_out):
            found = []
            for block in self._dirs(self.pull_out):
                if block_key(block).startswith('pool'):           # the start heads: not people of the run
                    continue
                bdir = os.path.join(self.pull_out, block)
                if os.path.isfile(os.path.join(bdir, '.pulled')) or self._has_records(bdir):
                    found.append((bdir, '', block))                # a batch folder right under pull_out
                    continue
                folders = self._dirs(bdir)
                found += [(os.path.join(bdir, batch), block, batch) for batch in folders]
                found += [(os.path.join(bdir, batch + '.tar'), block, batch) for batch in self._tars(bdir)
                          if batch not in folders]                 # a batch that arrived as one checked file
            todo = []
            for path, block, batch in found:
                got = batches.get(path)
                if got is not None and got.get('read'):
                    continue
                try:
                    done_t = os.stat(path + '.sha256' if path.endswith('.tar') else os.path.join(path, '.pulled')).st_mtime
                except OSError:
                    batches[path] = {'done': False, 'read': False, 'builds': [], 'block': block}
                    continue
                batches[path] = {'done': True, 'read': False, 'builds': [], 'block': block, 't': done_t,
                                 'tries': (got or {}).get('tries', 0)}
                todo.append((done_t, path, block, batch))
            for done_t, path, block, batch in sorted(todo, reverse=True):
                if over(0.6):                                     # the photos get the rest of the pass
                    break
                if path.endswith('.tar'):
                    self._scan_tar(path, block, batch, batches, done_t)
                else:
                    self._scan_batch(path, block, batch, batches, done_t)
            builds = [x for b in batches.values() for x in b.get('builds') or []]
            builds.sort(key=lambda x: (x['t'], x['pid']))
            with self._scan_lock:
                self._builds = builds
        if self.pull_refs and not D.denied(self.pull_refs):
            for block in self._dirs(self.pull_refs):
                bdir = os.path.join(self.pull_refs, block)
                # the start heads are no people of the run; but the start-head job also made the photos of a block's
                # own person, and those lie in its folder
                self._scan_people(bdir, block, parts, self._pool if block_key(block).startswith('pool') else people, 0, over)
            for pid, p in self._pool.items():
                if pid in people and not people[pid].get('pool'):
                    continue                                      # the block's own folder has this person
                own = self.places.block_of(pid)
                if own and not own.startswith('pool'):
                    people[pid] = dict(p, block=own, pool=True)
        with self._scan_lock:
            self._scan_at = time.time()

    @staticmethod
    def _dirs(path):
        try:
            with os.scandir(path) as it:
                return sorted(e.name for e in it if e.is_dir(follow_symlinks=False) and not e.name.startswith('.')
                              and 'LAPTOP_ONLY' not in e.name)
        except OSError:
            return []

    @staticmethod
    def _tars(path):
        """The batches that arrived as one file: <batch>.tar, counted once its <batch>.tar.sha256 is beside it."""
        try:
            names = set(os.listdir(path))
        except OSError:
            return []
        return sorted(n[:-4] for n in names if n.endswith('.tar') and n + '.sha256' in names and _NAME_OK.match(n[:-4])
                      and 'LAPTOP_ONLY' not in n)

    def _scan_tar(self, path, block, batch, batches, done_t):
        """Read one finished batch that is a tar file: its records, and only the pictures the page shows, are copied
        into the page's own cache folder (beside the thumbnails) and read there like a batch folder."""
        was = batches.get(path) or {}
        blank = {'done': True, 'read': False, 'builds': [], 'block': block, 't': done_t, 'tries': was.get('tries', 0) + 1}
        if not self.batch_cache or not _NAME_OK.match(block) or not _NAME_OK.match(batch):
            batches[path] = dict(blank, read=True)
            return
        dest = os.path.join(self.batch_cache, block, batch)
        try:
            with tarfile.open(path, 'r:') as tf:
                recs, pics = {}, {}
                for m in tf:
                    parts = m.name.split('/')
                    if not m.isfile() or any(not _NAME_OK.match(x) for x in parts):
                        continue
                    if len(parts) >= 2 and parts[-1] == 'records.jsonl' and m.size <= 512 << 20:
                        recs[parts[-2]] = m
                    elif len(parts) >= 3 and parts[-2] == 'images' and parts[-1].endswith('.jpg') \
                            and SHA_RE.match(parts[-1][:-4]) and m.size <= 64 << 20:
                        pics[(parts[-3], parts[-1])] = m
                for run, m in recs.items():
                    self._untar(tf, m, os.path.join(dest, run, 'records.jsonl'))
                self._scan_batch(dest, block, batch, batches, done_t)
                got = batches.pop(dest)
                for b in got['builds']:
                    m = pics.get((os.path.basename(os.path.dirname(os.path.dirname(b['img']))), os.path.basename(b['img'])))
                    if m is not None:
                        self._untar(tf, m, b['img'])
                batches[path] = got
        except (OSError, tarfile.TarError, KeyError):             # half-written or unreadable: tried again, three times
            batches.pop(dest, None)
            batches[path] = dict(blank, read=blank['tries'] >= 3)

    @staticmethod
    def _untar(tf, member, dst):
        try:
            if os.stat(dst).st_size == member.size:
                return
        except OSError:
            pass
        src = tf.extractfile(member)
        if src is None:
            raise OSError('not a file')
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = f'{dst}.{os.getpid()}.{threading.get_ident()}.tmp'
        with open(tmp, 'wb') as f:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp, dst)

    @staticmethod
    def _has_records(path):
        try:
            return any(os.path.isfile(os.path.join(path, n, 'records.jsonl')) for n in os.listdir(path))
        except OSError:
            return False

    def _scan_people(self, path, block, parts, people, depth, over=None):
        """<path>/<person>/ref*.png, or one level of part folders above the people. The newest part folders are
        read first; when the pass is out of time the rest waits for the next one. A part folder that did not change
        (and waits for nothing) is not read again; the block folder itself is always listed, because a part that
        gains people does not change it."""
        try:
            mt = os.stat(path).st_mtime_ns
        except OSError:
            return
        known = parts.get(path)
        if depth > 0 and known is not None and known[0] == mt and not known[1]:
            return
        waiting = False
        for name in reversed(self._dirs(path)):
            sub = os.path.join(path, name)
            if over is not None and over():
                waiting = True                                   # out of time: this folder is read again next pass
                break
            is_pid = bool(PID_RE.match(name))
            if is_pid and name in people and people[name]['n'] >= people[name].get('want', 1) \
                    and time.time() - people[name]['t'] > 120:
                continue
            if depth == 0 and not is_pid:                        # a part folder
                self._scan_people(sub, block, parts, people, depth + 1, over)
                waiting = waiting or bool(parts.get(sub, (0, True))[1])
                continue
            try:
                with os.scandir(sub) as it:
                    ents = [(e.name, e.stat().st_mtime) for e in it if e.is_file(follow_symlinks=False)
                            and re.match(r'^ref\d\.(png|jpg)$', e.name)]
            except OSError:
                continue
            if ents:
                if is_pid:
                    ents.sort()
                    people[name] = {'pid': name, 'block': block, 'dir': sub, 'refs': [n for n, _ in ents],
                                    'n': len(ents), 't': max(t for _, t in ents)}
                    if time.time() - people[name]['t'] < 120:
                        waiting = True                           # more photos of this person may still arrive
            elif depth == 0 and self._dirs(sub):                 # a part folder named like a person
                self._scan_people(sub, block, parts, people, depth + 1, over)
                waiting = waiting or bool(parts.get(sub, (0, True))[1])
            else:
                waiting = True                                   # an empty person folder: its photos are on the way
        parts[path] = (mt, waiting)

    def _scan_batch(self, path, block, batch, batches, done_t):
        """Read one finished batch (its .pulled marker is there): its records and the picture of each full build."""
        builds, n_rec, n_full = [], 0, 0
        for run in self._dirs(path):
            rfile = os.path.join(path, run, 'records.jsonl')
            if not os.path.isfile(rfile):
                continue
            try:
                with open(rfile, 'rb') as f:
                    lines = (_read_whole(f, 512 << 20) or b'').split(b'\n')
            except OSError:
                continue
            for ln in lines:
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln.decode('utf-8', 'replace'))
                except ValueError:
                    continue
                if not isinstance(r, dict):
                    continue
                n_rec += 1
                task = r.get('task') if isinstance(r.get('task'), dict) else {}
                if task.get('kind') != 'full':
                    continue
                n_full += 1
                pid = (r.get('meta') or {}).get('person_id') if isinstance(r.get('meta'), dict) else None
                own, n_pics, ok_calls = None, 0, True
                for t in r.get('turns') or []:
                    for c in (t.get('calls') or []) if isinstance(t, dict) else []:
                        res = c.get('result') if isinstance(c, dict) and isinstance(c.get('result'), dict) else {}
                        ok_calls = ok_calls and res.get('ok') is True
                        for im in res.get('images') or []:
                            if isinstance(im, dict) and SHA_RE.match(str(im.get('sha256'))):
                                n_pics += 1
                                if not str(im.get('view')).startswith('match:'):
                                    own = im['sha256']
                if not isinstance(pid, str) or not PID_RE.match(pid) or own is None:
                    continue
                envs = set(_SET_HDRI_RAW.findall(ln.decode('utf-8', 'replace')))
                builds.append({'pid': pid, 'block': block, 'batch': batch, 't': done_t, 'pictures': n_pics,
                               'img': os.path.join(path, run, 'images', own + '.jpg'), 'envs': sorted(envs),
                               'cells_ok': ok_calls})
        batches[path] = {'done': True, 'read': True, 'builds': builds, 'records': n_rec, 'full': n_full, 't': done_t,
                         'block': block}

    # ------------------------------------------------------------------ money
    def _credit_tick(self):
        if not self.credit_cmd or self._credit_busy or time.time() - self._credit_at < CREDIT_S:
            return
        self._credit_busy, self._credit_at = True, time.time()
        try:
            r = subprocess.run(self.credit_cmd, cwd=self.credit_cwd, capture_output=True, timeout=90)
            out = r.stdout.decode('utf-8', 'replace') if r.returncode == 0 else ''
            got = parse_credit(out)
            if got is not None:
                got['at'] = time.time()
                self._credit = got
            elif self._credit is not None:
                self._credit['failed_at'] = time.time()
            else:
                self._credit = {'error': True, 'failed_at': time.time()}
        except Exception:                          # noqa: BLE001 - the page never fails for the credit read
            self._credit = dict(self._credit or {'error': True}, failed_at=time.time())
        finally:
            self._credit_busy = False

    # ------------------------------------------------------------------ the state the page polls
    def state(self, run=None):
        """The page's state. 'run' names another training run of the list to show in place of the newest one; the
        sentence at the top stays the newest run's."""
        with self._lock:
            now = time.time()
            if self._state is None or now - self._state_at > STATE_S:
                self._state, self._state_at = self._build(now), now
            st = self._state
            other = self._runs.get(run) if isinstance(run, str) else None
            if other is None or (st['train'].get('current') or {}).get('name') == run:
                return st
            return dict(st, train=dict(st['train'], current=other, chosen=run,
                                       reference=other.get('reference') or st['train']['reference']))

    def _build(self, now):
        run = self._run(now)
        train = self._training(now)
        cur = train.get('current')
        real = cur if cur and not cur.get('fake') else None       # a fake run never drives the top of the page
        alarm = None
        if real and real.get('running'):
            sentence, sub, last, phase, busy = real['sentence'], real.get('sub') or '', real.get('last'), 'train', True
            alarm = real.get('alarm')
        elif run['started'] and not (real and real.get('last') and real['last'] > (run.get('last') or 0)):
            sentence, sub, phase, busy = run['sentence'], run.get('sub') or '', 'run', run['stage'] != 'done'
            last = run.get('last')
            stuck = run.get('stuck')
            if busy and last is not None and now - last > STALE_S:
                alarm = {'kind': 'stale', 'since': last, 'label': 'Stale: no report from the data run for'}
                sentence, sub = f'No report from the data run for {span(now - last)}.', \
                    f'The last report came at {clock(last, now)} and said: {run["sentence"]}'
            elif busy and stuck:
                alarm = {'kind': 'stuck', 'since': stuck['since'], 'label': 'No progress for'}
                still = ' and '.join(f'{int(x["done"]):,} of {int(x["total"]):,} {x["unit"]}' for x in stuck['also'] + [stuck])
                sentence = f'No progress for {span(now - stuck["since"])}: still {still}.'
                sub = f'Reports keep arriving (the last at {clock(run.get("last_event"), now)}), but the count has not ' \
                      f'moved since {clock(stuck["since"], now)}. No end can be measured while it stands still. ' + \
                      ('' if (run.get('ends') or '').startswith('No end') else run.get('ends') or '')
        elif real:
            sentence, sub, phase, busy, last = real['sentence'], real.get('sub') or '', 'train', False, real.get('last')
            alarm = real.get('alarm')
        else:
            sentence, sub, phase, busy, last = run['sentence'], run.get('sub') or '', 'idle', False, run.get('last')
        return {'now': now, 'sentence': sentence, 'sub': sub, 'phase': phase, 'busy': busy, 'last': last,
                'stale': bool(alarm), 'alarm': alarm, 'stale_after_s': STALE_S, 'run': run, 'train': train,
                'money': self._money(now), 'sets': self.sets, 'clock': time.strftime('%H:%M:%S', time.localtime(now)),
                'zone': time.strftime('%Z', time.localtime(now))}

    def _money(self, now):
        c = self._credit
        if not c:
            return {'known': False, 'asked': bool(self.credit_cmd)}
        return {'known': 'credit_usd' in c, 'asked': True, 'credit_usd': c.get('credit_usd'), 'at': c.get('at'),
                'failed_at': c.get('failed_at'), 'machines': c.get('machines') or [], 'others': c.get('others') or 0,
                'every_s': CREDIT_S}

    def _run(self, now):
        rows = self._ev.read() if self._ev else []
        machine = _read_json(os.path.join(self.root, 'run', 'machine.json')) if self.root else None
        machine = machine if isinstance(machine, dict) else {}
        kept = _read_json(os.path.join(self.root, 'run', 'kept.json')) if self.root else None
        plan = self.planned
        per, series, log, stage, streams, usd, last_t, first_t = {}, [], [], None, None, None, None, None
        usd_t, by_people = None, False
        made = self._plan(now)
        skip = set(made.get('deferred') or [])
        n_all = len(plan.get('blocks')) if isinstance(plan.get('blocks'), dict) else 0
        blank = lambda k, t, sk: {'key': k, 'label': block_words(k), 'photos_done': None, 'photos_total': None,
                                  'batches_done': None, 'batches_total': None, 't': t, 'stage': sk}
        order = {k: i for i, (k, _) in enumerate(STAGES)}
        order['done'] = len(STAGES)
        reached = -1
        for r in rows:
            t = when(r.get('t'))
            if t is None:
                continue
            first_t = t if first_t is None else min(first_t, t)
            last_t = t if last_t is None else max(last_t, t)
            sk = stage_key(r.get('stage'))
            stage = sk
            reached = max(reached, order[sk])
            bk = block_key(r.get('block')) if r.get('block') not in (None, '', 'all', '*') else ''
            b = per.setdefault(bk, blank(bk, t, sk))
            for k in ('photos_done', 'photos_total', 'batches_done', 'batches_total'):
                if _num(r.get(k)) is not None:
                    b[k] = int(r[k])
            b['t'], b['stage'] = t, sk
            # a report for all blocks may carry the blocks' own counts: "people" (photographed) and "batches",
            # each {block: {done, total, on_laptop}}
            for field, pre in (('people', 'photos'), ('batches', 'batches')):
                each = r.get(field)
                for name, v in (each.items() if isinstance(each, dict) else []):
                    k2 = block_key(name)
                    if not k2 or not isinstance(v, dict):
                        continue
                    b2 = per.setdefault(k2, blank(k2, t, sk))
                    for a, kk in (('done', pre + '_done'), ('total', pre + '_total')):
                        if _num(v.get(a)) is not None:
                            b2[kk] = int(v[a])
                    if isinstance(v.get('on_laptop'), bool):
                        b2[pre + '_on_laptop'] = v['on_laptop']
                    if isinstance(v.get('total_is_final'), bool):  # a total the run does not yet know is no total
                        b2[pre + '_open'] = not v['total_is_final']
                        if not v['total_is_final']:                # ... but what it has counted of it so far is known
                            b2[pre + '_known'], b2[pre + '_total'] = b2.get(pre + '_total'), None
                    b2['t'] = t
                    by_people = by_people or field == 'people'
            if _num(r.get('streams')) is not None:
                streams = int(r['streams'])
            if _num(r.get('usd_so_far')) is not None:
                usd, usd_t = float(r['usd_so_far']), t
            pd, bd = self._sum(per, 'photos_done', skip, n_all), self._sum(per, 'batches_done', skip, n_all)
            series.append((t, pd, bd, usd, order[sk]))
            note = self.mask(r.get('note')) if isinstance(r.get('note'), str) else ''
            if note:
                who = 'machine' if str(r.get('who')) == 'box' else 'laptop' if r.get('who') else ''
                if log and (log[-1]['note'], log[-1]['who']) == (note, who):     # the same line again: one entry, counted
                    log[-1].update(t=t, n=log[-1]['n'] + 1)
                else:
                    log.append({'t': t, 'first': t, 'n': 1, 'who': who, 'stage': sk, 'block': block_words(bk) if bk else '',
                                'note': note, 'kind': log_kind(note, r.get('level'))})
        if reached >= 0:
            stage = next(k for k, i in order.items() if i == reached)
        blocks = self._blocks(per, plan)
        for b in blocks:
            b['deferred'] = b['key'] in skip
        pb = plan.get('blocks') if isinstance(plan.get('blocks'), dict) else {}
        nb = len([k for k in pb if block_key(k) not in skip])
        off_people = sum(v for k, v in pb.items() if block_key(k) in skip and _num(v) is not None)
        want_people = plan['people'] - off_people if _num(plan.get('people')) is not None else None
        # the reports count photos in the unit they choose: people when they say so per block, or when their total
        # is the planned number of people
        raw_total = self._total(per, 'photos_total', plan.get('photos'), nb, skip)
        ppl = by_people or (_num(plan.get('people')) is not None and raw_total in (plan['people'], want_people)
                            and raw_total != plan.get('photos'))
        photos = {'done': self._sum(per, 'photos_done', skip, n_all), 'unit': 'people' if ppl else 'photos',
                  'total': self._total(per, 'photos_total', want_people if ppl else plan.get('photos'), nb, skip)}
        batches = {'done': self._sum(per, 'batches_done', skip, n_all),
                   'total': self._total(per, 'batches_total', plan.get('batches'), nb, skip)}
        # with blocks deferred, a total that only an all-blocks report gives still holds their share
        batches['with_deferred'] = bool(skip) and not (nb and all(b.get('batches_total') is not None for b in blocks if not b['deferred']))
        # the run says of some blocks that it has not counted their batches yet: the total is then "known so far"
        # (the blocks that are counted), and no end is measured from it
        open_b = [b['label'] for b in blocks if not b['deferred'] and b.get('batches_open')]
        # an open block's batches counted so far are part of the known total, as its done batches are part of the done
        known = [b['batches_total'] if b.get('batches_total') is not None else b.get('batches_known') if b.get('batches_open') else None
                 for b in blocks if not b['deferred']]
        known = [k for k in known if k is not None]
        batches['open'] = open_b if open_b and known else []
        if batches['open']:
            batches['total'], batches['with_deferred'] = sum(known), False
        deferred = [{'key': b['key'], 'label': b['label'], 'people': b.get('people')} for b in blocks if b['deferred']]
        # one block's export is not the run's: the run is exporting only once its photos and builds are all in
        whole = lambda c: bool(c['total']) and c['done'] >= c['total'] and not c.get('open')
        if stage == 'export' and (photos['total'] or batches['total']) and not (whole(photos) and whole(batches)):
            stage = 'builds' if batches['done'] > 0 or any(x[4] == order['builds'] for x in series) else 'photos'
            reached = order[stage]
        pace = self._pace(series, order)
        if stage is None:
            stage = 'setup'
        with self._scan_lock:
            builds_all, scan_at = list(self._builds), self._scan_at
        people = list(self._people.values())
        disk_last = max([x['t'] for x in people] + [x['t'] for x in builds_all], default=None)
        # no progress: reports keep arriving and NO count of a stage at work moves (photos and builds can run side by
        # side). A stage whose first batch is not done yet gets FIRST_BATCH_S before its standstill counts.
        stuck, moves = None, []
        building = stage == 'builds' or batches['done'] > 0
        if stage in ('photos', 'builds') and not (photos['total'] and photos['done'] >= photos['total']):
            moves.append(('photos', pace.get('photos_per_min_moved_at'), people, photos, 0))
        if building and not (batches['total'] and batches['done'] >= batches['total'] and not batches['open']):
            moves.append(('builds', pace.get('batches_per_hour_moved_at'), builds_all, batches,
                          FIRST_BATCH_S - NO_MOVE_S if not batches['done'] else 0))
        moves = [m for m in moves if m[1] is not None]
        if moves and last_t is not None:
            def moved_at(m):
                arrived = max([x['t'] for x in m[2]], default=None)   # pictures arriving on the laptop are progress too
                return max(m[1], arrived) if arrived is not None and (first_t is None or arrived >= first_t) else m[1]
            real = max(moved_at(m) for m in moves)
            since = max(moved_at(m) + m[4] for m in moves)
            if last_t > real and now - since >= NO_MOVE_S:
                what, _, _, cnt, _ = moves[-1]                        # the furthest stage at work names the standstill
                unit = lambda w: (('people photographed' if photos['unit'] == 'people' else 'photos') if w == 'photos'
                                  else 'batches of builds')
                stuck = {'since': real, 'what': what, 'done': cnt['done'], 'total': cnt['total'] or 0, 'unit': unit(what),
                         'also': [{'done': m[3]['done'], 'total': m[3]['total'] or 0, 'unit': unit(m[0])} for m in moves[:-1]]}
        eta_p = eta_b = None                                    # measured: only once the count rose at two reports
        if pace.get('photos_per_min') and pace.get('photos_per_min_rising', 0) >= 2 and photos['total'] \
                and photos['done'] < photos['total'] and not stuck:
            eta_p = series[-1][0] + (photos['total'] - photos['done']) / pace['photos_per_min'] * 60.0
        if pace.get('batches_per_hour') and pace.get('batches_per_hour_rising', 0) >= 2 and batches['total'] \
                and batches['done'] < batches['total'] and not stuck and not batches['open']:
            eta_b = series[-1][0] + (batches['total'] - batches['done']) / pace['batches_per_hour'] * 3600.0
        started = bool(rows) or bool(machine)
        p_done = bool(photos['total']) and photos['done'] >= photos['total']
        b_done = bool(batches['total']) and batches['done'] >= batches['total'] and not batches['open']
        stages = []
        for k, lab in STAGES:
            cnt = photos if k == 'photos' else batches if k == 'builds' else None
            part = cnt is not None and bool(cnt.get('open'))     # not every block is counted: never "done" by the count
            st = 'done' if (stage == 'done' or order[stage] > order[k] and (cnt is None or cnt['done'] >= (cnt['total'] or 0))
                            or cnt is not None and cnt['total'] and cnt['done'] >= cnt['total'] and not part) else \
                'now' if started and (k == stage or cnt is not None and cnt['done'] > 0 and reached >= order[k]) else 'todo'
            stages.append({'key': k, 'label': lab, 'state': st, 'done': cnt['done'] if cnt else None,
                           'total': cnt['total'] if cnt else None, 'open': list(cnt.get('open') or []) if cnt else [],
                           'measured_end': eta_p if k == 'photos' else eta_b if k == 'builds' else None,
                           'planned_end': made.get('photos_end') if k == 'photos' else made.get('builds_end') if k == 'builds'
                           else made.get('run_end') if k == 'export' else None,
                           'unit': ('people photographed' if photos['unit'] == 'people' else 'photos') if k == 'photos' else 'batches' if k == 'builds' else None})
        sentence, sub, ends = self._run_sentence(started, stage, photos, batches, p_done, b_done, eta_p, eta_b, made, log, now,
                                                 bool(stuck))
        held = {}
        photos_new = self._newest_photos(people, held)
        builds_new = self._newest_builds(builds_all, held)
        done_batches = [b for b in self._batches.values() if b.get('done')]
        on_disk = {'people': len(people), 'photos': sum(x['n'] for x in people), 'batches': len(done_batches),
                   'batches_read': sum(1 for b in done_batches if b.get('read')),
                   'full_builds': len(builds_all), 'records': sum(b.get('records') or 0 for b in done_batches),
                   'scanned_at': scan_at or None,
                   'by_block': self._disk_blocks(people, done_batches, builds_all)}
        last = max([x for x in (last_t, disk_last if disk_last is not None and first_t is not None and disk_last >= first_t
                                else None) if x is not None], default=None)
        probs = [x for x in log if x['kind'] == 'problem']
        behind = None
        if _num(made.get('behind_min')) is not None and made['behind_min'] > 0:
            behind = {'min': made['behind_min'], 'why': made.get('why') or '', 'from': 'plan'}
        late = None                                             # the measured end against the planned one
        for got, want in ((eta_b, made.get('builds_end')), (eta_p, made.get('photos_end'))):
            if got is not None and want is not None:
                late = int(round((got - want) / 60.0))
                break
        return {'started': started, 'stage': stage, 'stages': stages, 'blocks': blocks, 'photos': photos,
                'batches': batches, 'streams': streams, 'pace': pace, 'eta': {'photos_end': eta_p, 'builds_end': eta_b},
                'plan': made, 'behind': behind, 'late_min': late, 'stuck': stuck, 'ends': ends, 'deferred': deferred,
                'note': {'t': log[-1]['t'], 'text': log[-1]['note']} if log else None,
                'cost': self._cost(machine, usd, usd_t, log, stage, now),
                'kept': self._kept(kept), 'series': self._thin(series), 'photos_new': photos_new,
                'builds_new': builds_new, 'on_disk': on_disk, 'held_back': held, 'log': log[-LOG_MAX:][::-1],
                'log_total': len(log), 'problems': len(probs),
                'last_problem': {'t': probs[-1]['t'], 'note': probs[-1]['note']} if probs else None,
                'planned': {k: plan.get(k) for k in ('people', 'photos', 'full_builds', 'short_tasks', 'batches')},
                'first': first_t, 'last': last, 'last_event': last_t, 'sentence': sentence, 'sub': sub}

    def _plan(self, now):
        """run/plan.json, written by the coordinator: the planned times of the day ("HH:MM" or a full time), how far
        behind the run is and why. {} when there is none."""
        p = _read_json(os.path.join(self.root, 'run', 'plan.json')) if self.root else None
        if not isinstance(p, dict):
            return {}
        base = when(p.get('written_at')) or now

        def at(v):
            t = when(v)
            if t is not None:
                return t
            m = re.match(r'^\s*(\d{1,2}):(\d{2})\s*$', v) if isinstance(v, str) else None
            if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
                return None
            lt = time.localtime(base)
            t = time.mktime((lt.tm_year, lt.tm_mon, lt.tm_mday, int(m.group(1)), int(m.group(2)), 0, 0, 0, -1))
            return t + 86400 if t < base - 12 * 3600 else t
        out = {k: at(p.get(k)) for k in ('photos_end', 'builds_start', 'train_builds_start', 'builds_end', 'run_end')}
        out = {k: v for k, v in out.items() if v is not None}
        rng = p.get('builds_end_range')
        rng = [at(x) for x in rng] if isinstance(rng, list) and len(rng) == 2 else []
        if len(rng) == 2 and None not in rng and rng[0] <= rng[1]:
            out['builds_end_range'] = rng
        if isinstance(p.get('deferred_blocks'), list):
            out['deferred'] = sorted({block_key(x) for x in p['deferred_blocks'] if isinstance(x, str) and block_key(x)})
        if _num(p.get('behind_min')) is not None:
            out['behind_min'] = int(p['behind_min'])
        if isinstance(p.get('why'), str) and p['why'].strip():
            out['why'] = self.mask(p['why'].strip(), 600)
        out['written_at'] = when(p.get('written_at'))
        return out

    def _cost(self, machine, usd, usd_t, log, stage, now):
        """The data run's cost up to NOW: what the earlier machines cost, plus the present machine's price times
        the time since it was rented. The reports' own figure is only as new as the last report, so it is used for
        the part before the present machine (unless machine.json states it as spent_before_usd) and as the whole
        figure only when there is no price to multiply."""
        rented, per_hour = when(machine.get('rented_at')), _num(machine.get('usd_per_hour'))
        deadline, raw = when(machine.get('deadline')), str(machine.get('state') or '').strip().lower()[:40]
        off = raw in _MACHINE_OFF or stage == 'done'
        gone = _num(machine.get('machines_before'))
        gone = int(gone) if gone is not None else sum(1 for x in log if _MACHINE_GONE.search(x['note']))
        before, before_from = _num(machine.get('spent_before_usd')), 'machine.json'
        if before is None:
            before_from = 'reports'
            # the last reported figure less this machine's part of it; a figure from before this machine was rented
            # is all of it "before"
            before = max(0.0, usd - max(0.0, usd_t - rented) / 3600.0 * per_hour) \
                if None not in (usd, usd_t, rented, per_hour) else None
        out = {'stop': self.stop_usd, 'per_hour': per_hour, 'rented_at': rented, 'deadline': deadline,
               'state': self.mask(MACHINE_WORDS.get(raw, raw.replace('_', ' ')), 40), 'off': off,
               'reported_usd': usd, 'reported_at': usd_t, 'machines_before': gone,
               'before_usd': round(before, 2) if before is not None else None, 'before_from': before_from if before is not None else None}
        if rented is not None and per_hour is not None and not off:
            end = min(now, deadline) if deadline is not None else now
            out.update(usd=round((before or 0.0) + max(0.0, end - rented) / 3600.0 * per_hour, 2), as_of=end, basis='computed')
        else:
            out.update(usd=usd, as_of=usd_t, basis='reported' if usd is not None else None)
        return out

    @staticmethod
    def _sum(per, k, skip=(), n_blocks=0):
        """A count over the blocks that are not deferred. A report for all blocks at once (no block name) counts
        while no block has reported that number by itself; and while only some of the blocks have, the larger of the
        two counts stands, so that the count does not fall when the two kinds of report mix."""
        named = [b[k] for key, b in per.items() if key and key not in skip and b.get(k) is not None]
        allv = (per.get('') or {}).get(k)
        if not named:
            return allv or 0
        if skip or allv is None or len(named) >= n_blocks:
            return sum(named)
        return max(sum(named), allv)

    @staticmethod
    def _total(per, k, planned, n_blocks=0, skip=()):
        """The total the reports give: the blocks' sum once every planned block that is not deferred has one; else
        the all-blocks report's (when no block is deferred: it would count the deferred ones too); the planned
        total until then."""
        named = [b[k] for key, b in per.items() if key and key not in skip and b.get(k) is not None]
        allb = (per.get('') or {}).get(k)
        if skip:
            if named and len(named) >= n_blocks:
                return sum(named)
            return int(planned) if _num(planned) is not None else int(allb) if allb is not None else sum(named)
        if allb is not None and (not named or sum(named) <= allb):
            return int(allb)
        if named and (len(named) >= n_blocks or _num(planned) is None or sum(named) > planned):
            return sum(named)
        return int(planned) if _num(planned) is not None else sum(named)

    @staticmethod
    def _blocks(per, plan):
        pb = plan.get('blocks') if isinstance(plan.get('blocks'), dict) else {}
        keys = [block_key(k) for k in pb] + [k for k in per if k and k not in {block_key(x) for x in pb}]
        out = []
        for k in keys:
            b = dict(per.get(k) or {'key': k, 'label': block_words(k), 'photos_done': None, 'photos_total': None,
                                    'batches_done': None, 'batches_total': None, 't': None, 'stage': None})
            b['people'] = next((v for kk, v in pb.items() if block_key(kk) == k and _num(v) is not None), None)
            out.append(b)
        return out

    @staticmethod
    def _pace(series, order, window=20 * 60):
        """Photos per minute and batches per hour over the last 20 minutes of the reports of that stage (all of them
        when there are fewer). A pace of zero is a pace: it is given as soon as two reports of the stage exist.
        Also, per count: at how many reports it rose, and when it last moved."""
        out = {}
        if not series:
            return out
        t1 = series[-1][0]
        for idx, key, per, stage in ((1, 'photos_per_min', 60.0, 'photos'), (2, 'batches_per_hour', 3600.0, 'builds')):
            rows = [s for s in series if s[4] >= order[stage] or s[idx] > 0]
            if not rows:
                continue
            at = 0                                                # the report at which the count last changed
            for i in range(1, len(rows)):
                if rows[i][idx] != rows[i - 1][idx]:
                    at = i
            moved = rows[at][0]
            out[key + '_moved_at'] = moved
            if len(rows) < 2:
                continue
            base = next((s for s in rows if t1 - s[0] <= window), rows[0])
            if base[0] >= rows[-1][0]:
                base = rows[-2]
            if rows[-1][0] - moved >= NO_MOVE_S:                   # it has stood still that long: that is the pace now
                base = rows[at]
            dt, dn = rows[-1][0] - base[0], rows[-1][idx] - base[idx]
            if dt >= 60:
                out[key] = round(max(0, dn) / dt * per, 2)
                out[key + '_over_s'] = round(dt)
                out[key + '_rising'] = sum(1 for a, b in zip(series, series[1:]) if b[idx] > a[idx])
        return out

    @staticmethod
    def _thin(series, n=240):
        if len(series) <= n:
            return [[round(x[0]), x[1], x[2], x[3]] for x in series]
        step = len(series) / float(n)
        pick = sorted({int(i * step) for i in range(n)} | {len(series) - 1})
        return [[round(series[i][0]), series[i][1], series[i][2], series[i][3]] for i in pick]

    def _run_sentence(self, started, stage, photos, batches, p_done, b_done, eta_p, eta_b, made, log, now, stuck=False):
        """(sentence, line under it, every end time in words). The sentence says what the run does and when ALL of
        it ends; the line under it gives the stages' ends. An end is "measured" (from the pace of the reports) or
        "planned" (run/plan.json); when there is neither, the sentence says that there is no end time yet."""
        f = lambda n: f'{int(n):,}'
        c = lambda t: clock(t, now)
        if not started:
            return 'The data run has not written anything yet.', 'This page fills in by itself when it starts.', ''
        if stage == 'done':
            return 'The data run is finished.', (f'{f(photos["done"])} photos, {f(batches["done"])} batches of builds.'
                                                 if photos['done'] or batches['done'] else ''), ''
        run_end, rng = made.get('run_end'), made.get('builds_end_range')
        whole = f'The data run is planned to end {c(run_end)}.' if run_end else ''
        are = 'were' if stuck else 'are'

        def end(name, got, want, between=None):
            if got is not None:
                return f'{name} end about {c(got)} (measured' + (f'; planned {c(want)}' if want else '') + ').'
            if want:
                return f'{name} {are} planned to end {c(want)}' + (f' (between {c(between[0])} and {c(between[1])})' if between else '') + '.'
            return ''
        bs, tbs = made.get('builds_start'), made.get('train_builds_start')
        b_start = (f'Builds {are} planned to start {c(bs)}' + (f' (those of the training set {c(tbs)})' if tbs and tbs != bs else '') + '.') if bs else ''
        p_end, b_end = end('Photos', eta_p, made.get('photos_end')), end('Builds', eta_b, made.get('builds_end'), rng)
        if stage == 'export':
            return ('Exporting the sets. ' + whole).strip(), f'{f(batches["done"])} of {f(batches["total"])} batches of builds are in.' \
                if batches['total'] else '', whole
        building = stage == 'builds' or batches['done'] > 0
        parts = []
        if photos['total'] and (not p_done or not building) and not (stage == 'setup' and not photos['done']):
            ppl = photos.get('unit') == 'people'
            parts.append((f'Making photos: {f(photos["done"])} of {f(photos["total"])}' + (' people done.' if ppl else '.')) if not p_done
                         else f'Photos of all {f(photos["total"])} people are made.' if ppl else f'All {f(photos["total"])} photos are made.')
        if building and batches['total']:
            parts.append(f'Building: {f(batches["done"])} of {f(batches["total"])} batches' + (
                f' known so far (more batches of {_and(batches["open"])} are still to come).' if batches.get('open') else '.'))
        if not parts:
            parts.append('Setting up the machine.')
        if building:
            lead = b_end or whole
            under = [p_end if not p_done else '', whole if b_end else '']
        else:
            lead = whole or p_end
            under = [p_end if whole else '', b_start, b_end]
        ends = ' '.join(x for x in (p_end if not p_done else '', b_start if not building else '', b_end, whole) if x)
        return ' '.join(parts + [lead or 'No end time yet.']), ' '.join(x for x in under if x), ends or 'No end time yet.'

    def _kept(self, kept):
        if not isinstance(kept, dict):
            return None
        src = kept.get('blocks') if isinstance(kept.get('blocks'), (dict, list)) else \
            {k: v for k, v in kept.items() if isinstance(v, dict) and k not in ('totals', 'total', 'meta')}
        items = src.items() if isinstance(src, dict) else [((b.get('block') or b.get('key') or ''), b) for b in src if isinstance(b, dict)]
        words = lambda k: r3b.DROPPED_WHY[k][0] if k in r3b.DROPPED_WHY else self.mask(str(k).replace('_', ' '), 80)

        def one(b):
            dr = b.get('dropped_by_reason') if isinstance(b.get('dropped_by_reason'), dict) else {}
            return {'people': _num(b.get('people')), 'built': _num(b.get('built')), 'kept': _num(b.get('kept')),
                    'checked': _num(b.get('checked')),               # put through the export so far (when the file says)
                    'longest_tokens': _num(b.get('longest_tokens')),
                    'dropped': sorted(([words(k), int(v)] for k, v in dr.items() if _num(v)), key=lambda x: -x[1])}
        blocks = [dict(one(b), key=block_key(k), label=block_words(k)) for k, b in items if isinstance(b, dict)]
        tot = kept.get('totals') if isinstance(kept.get('totals'), dict) else kept.get('total') if isinstance(kept.get('total'), dict) else None
        if tot is None:
            agg = {}
            for b in blocks:
                for w, n in b['dropped']:
                    agg[w] = agg.get(w, 0) + n
            totals = {'people': sum(b['people'] or 0 for b in blocks), 'built': sum(b['built'] or 0 for b in blocks),
                      'checked': sum(b['checked'] or 0 for b in blocks) if any(b['checked'] is not None for b in blocks) else None,
                      'kept': sum(b['kept'] or 0 for b in blocks),
                      'longest_tokens': max([b['longest_tokens'] or 0 for b in blocks], default=0) or None,
                      'dropped': sorted(([w, n] for w, n in agg.items()), key=lambda x: -x[1])}
        else:
            totals = one(tot)
        return {'blocks': blocks, 'totals': totals}

    def _set_of(self, block):
        return self.sets.get(block_key(block))

    def _newest_photos(self, people, held):
        out = []
        for p in sorted(people, key=lambda x: (-x['t'], x['pid'])):
            if len(out) >= NEW_PHOTOS:
                break
            ok, why = self.places.person(p['pid'])
            if not ok:
                held[why] = held.get(why, 0) + 1
                continue
            toks = [self._token(os.path.join(p['dir'], n)) for n in p['refs']]
            toks = [t for t in toks if t]
            if toks:
                out.append({'pid': p['pid'], 'block': block_words(p['block']), 'set': self._set_of(p['block']),
                            't': p['t'], 'pics': toks})
        return out

    def _newest_builds(self, builds, held):
        out, seen = [], set()
        for b in sorted(builds, key=lambda x: (-x['t'], x['pid'])):
            if len(out) >= NEW_BUILDS:
                break
            if b['pid'] in seen:
                continue
            seen.add(b['pid'])
            ok, why = self.places.person(b['pid'])
            if ok and not all(self.places.place_ok(e) for e in b['envs']):
                ok, why = False, 'flagged'
            if not ok:
                held[why] = held.get(why, 0) + 1
                continue
            p = self._people.get(b['pid'])
            photo = self._token(os.path.join(p['dir'], p['refs'][0])) if p and p['refs'] else None
            build = self._token(b['img'])
            if build:
                out.append({'pid': b['pid'], 'block': block_words(b['block']), 'set': self._set_of(b['block']),
                            't': b['t'], 'photo': photo, 'build': build, 'pictures': b['pictures'],
                            'cells_ok': b['cells_ok'], 'batch': b['batch'] if re.match(r'^[A-Za-z0-9_.-]{1,24}$', b['batch']) else ''})
        return out

    @staticmethod
    def _disk_blocks(people, batches, builds):
        out = {}
        for p in people:
            b = out.setdefault(block_key(p['block']), {'people': 0, 'photos': 0, 'batches': 0, 'full_builds': 0})
            b['people'] += 1
            b['photos'] += p['n']
        for x in batches:
            out.setdefault(block_key(x.get('block')), {'people': 0, 'photos': 0, 'batches': 0, 'full_builds': 0})['batches'] += 1
        for x in builds:
            out.setdefault(block_key(x['block']), {'people': 0, 'photos': 0, 'batches': 0, 'full_builds': 0})['full_builds'] += 1
        return out

    # ------------------------------------------------------------------ training
    def _training(self, now):
        base = os.path.join(self.root, 'train') if self.root else None
        runs = []
        for name in (self._dirs(base) if base else []):
            if not RUN_RE.match(name):
                continue
            r = self._train_run(os.path.join(base, name), name, now)
            if r is not None:
                runs.append(r)
        real = [r for r in runs if not r['fake']]
        shown = real or runs                                       # a fake run is hidden once a real one exists
        shown.sort(key=lambda r: (r.get('last') or 0, r['name']))
        cur = shown[-1] if shown else None
        self._runs = {r['name']: r for r in shown}
        return {'runs': [{'name': r['name'], 'fake': r['fake'], 'state': r['state'], 'last': r.get('last'),
                          'step': r.get('step'), 'steps': r.get('steps')} for r in shown],
                'current': cur, 'reference': (cur or {}).get('reference') or self._reference()}

    def _reference(self, own=None):
        """The earlier run's figures to compare with: {metric key: {value, n, label}} from the config and from the
        run's own run.json ("80 of 81" or a number per key; its 'name' labels them, its 'note' is passed on)."""
        out = {}
        for k, v in self.reference.items():
            if isinstance(v, dict) and _num(v.get('value')) is not None:
                out[str(k)] = {'value': v['value'], 'n': _num(v.get('n')), 'label': self.mask(str(v.get('label') or ''), 80)}
        if isinstance(own, dict):
            label = self.mask(str(own.get('name') or 'the earlier run'), 80)
            for k, v in own.items():
                m = re.match(r'^\s*(\d+)\s+of\s+(\d+)\s*$', v) if isinstance(v, str) else None
                if m:
                    out[str(k)[:60]] = {'value': int(m.group(1)), 'n': int(m.group(2)), 'label': label}
                elif _num(v) is not None and k not in ('step',):
                    out[str(k)[:60]] = {'value': v, 'n': None, 'label': label}
            if isinstance(own.get('note'), str):
                out['_note'] = {'value': 0, 'n': None, 'label': self.mask(own['note'], 300)}
        return out

    def _run_info(self, info, plan, mach):
        """The few facts of run.json a reader wants beside the curves, in fixed names."""
        data_train = (info.get('data') or {}).get('train') if isinstance(info.get('data'), dict) else None
        data_train = data_train if isinstance(data_train, dict) else {}
        first = lambda *vals: next((v for v in vals if isinstance(v, (str, int, float)) and not isinstance(v, bool) and v != ''), None)
        txt = lambda v, n=200: self.mask(v, n) if isinstance(v, str) else v
        best = info.get('best') if isinstance(info.get('best'), dict) else {}
        return {'model': txt(first(info.get('base_model'), info.get('model')), 80),
                'rows': first(data_train.get('rows'), info.get('train_examples'), info.get('examples')),
                'full_builds': _num(data_train.get('full_builds')), 'short_tasks': _num(data_train.get('short_tasks')),
                'epochs': first(plan.get('epochs'), info.get('epochs')), 'gpu': txt(first(mach.get('gpu'), info.get('gpu')), 60),
                'usd_per_hour': _num(first(mach.get('usd_per_hour'), info.get('usd_per_hour'))),
                'usd_stop': _num(plan.get('usd_stop_line')), 'doing': txt(info.get('doing'), 80), 'note': txt(info.get('note'), 300),
                'start_weights': txt(info.get('start_weights'), 120), 'lr': _num(first(plan.get('lr'), info.get('lr'))),
                'best_loss': _num(best.get('held_out_loss')), 'best_step': _num(best.get('step')),
                'started': when(info.get('started_at'))}

    @staticmethod
    def _sync(sync, now):
        """run.json's "sync" block (the laptop's reads from the training machine): when the last good read was, how
        many failed in a row, and whether the link counts as down."""
        if not sync:
            return None
        at = when(sync.get('last_good_pull_at')) or (when(sync.get('last_pull_at')) if sync.get('last_pull_ok') is not False else None)
        tried = when(sync.get('last_try_at')) or when(sync.get('last_pull_at'))
        failed = int(_num(sync.get('pulls_failed_in_a_row')) or 0)
        every = _num(sync.get('every_s')) or 60
        limit = max(LINK_DOWN_S, 10 * every)
        down = 'failing' if failed >= 3 or (failed >= 1 and at is not None and now - at > limit) else \
            'reader stopped' if tried is not None and now - tried > limit else \
            'failing' if at is not None and now - at > limit else None
        return {'at': at, 'tried': tried, 'failed': failed, 'every_s': every, 'down': down}

    def _refs(self, d, share):
        """The comparison figures a result row carries in its own detail: "reference": {name: number} and
        "reference_<who>": "37 of 38 (words)". Returns [{label, y, text}], y as a share (0 to 1) for a share."""
        out = []
        if not isinstance(d, dict):
            return out
        ref = d.get('reference')
        for name, v in (ref.items() if isinstance(ref, dict) else [('reference', ref)] if _num(ref) is not None else []):
            if _num(v) is not None:
                out.append({'label': self.mask(str(name), 60), 'y': float(v), 'text': ''})
        for k, v in d.items():
            if not (isinstance(k, str) and k.startswith('reference_')):
                continue
            who = self.mask(k[len('reference_'):].replace('_', ' '), 30)
            if _num(v) is not None:
                out.append({'label': who, 'y': float(v), 'text': ''})
            elif isinstance(v, str):
                m = re.search(r'(\d[\d,]*)\s+(of|in)\s+(\d[\d,]*)', v)
                a, b = (int(m.group(1).replace(',', '')), int(m.group(3).replace(',', ''))) if m else (None, None)
                if m and b and share:
                    out.append({'label': f'{who}: {a:,} {m.group(2)} {b:,}', 'y': a / b, 'text': self.mask(v, 200)})
                elif not share and re.match(r'^\s*-?\d+(\.\d+)?\b', v):
                    out.append({'label': who, 'y': float(re.match(r'^\s*(-?\d+(?:\.\d+)?)', v).group(1)), 'text': self.mask(v, 200)})
                else:
                    out.append({'label': who, 'y': None, 'text': self.mask(v, 200)})
        return out[:6]

    def _measures(self, ev, named):
        """One entry per measure (its name on one set): the points over the checkpoints, the unit, which way is
        better, the trainer's own sentence about it, and the comparison figures: from the newest row that carries
        any, else from a figure named exactly like the measure (run.json's or the config's "reference"). No guess by
        the start of a name. 'lead' ranks the few measures that answer "is it learning"."""
        groups, order = {}, []
        for e in ev:
            k = (e['set'], e['metric'])
            if k not in groups:
                groups[k] = []
                order.append(k)
            groups[k].append(e)
        exact = {mkey(k): v for k, v in named.items() if k != '_note'}
        out = []
        for st, metric in order:
            rows = groups[(st, metric)]
            low = metric.lower()
            unit = next((r['unit'] for r in reversed(rows) if r['unit']), '') or ('loss' if 'loss' in low else '')
            vals = [r['value'] for r in rows if r['value'] is not None]
            if not unit and vals and all(0 <= v <= 1 for v in vals) and any((r['n'] or 0) > 1 for r in rows):
                unit = 'share'
            better = next((r['better'] for r in reversed(rows) if r['better'] in ('higher', 'lower')), '') or \
                ('lower' if unit in ('loss', 'mm') else '')
            refs = next((r['refs'] for r in reversed(rows) if r['refs']), None)
            if refs is None:
                v = exact.get(mkey(metric)) or exact.get(mkey(f'{st} {metric}'))
                refs = []
                if v and unit == 'share' and v.get('n'):
                    refs = [{'label': f'{v["label"]}: {int(v["value"]):,} of {int(v["n"]):,}', 'y': v['value'] / v['n'], 'text': ''}]
                elif v and unit != 'share' and not v.get('n'):
                    refs = [{'label': v['label'], 'y': float(v['value']), 'text': ''}]
            lead = None
            if unit == 'loss':
                lead = 1 if 'all rows' in low and st == 'dev' else None
            elif re.match(r'^live builds handed in\b', low):
                lead = 2
            elif 'gap to the true head' in low and 'seen face' in low:
                lead = 3 if 'front' in low else 3.5
            elif re.match(r'^look.and.fix: fault repaired', low):
                lead = 4
            out.append({'key': f'{st}|{metric}', 'set': st, 'metric': metric, 'unit': unit, 'better': better,
                        'what': next((r['what'] for r in reversed(rows) if r['what']), ''), 'refs': refs, 'lead': lead,
                        'points': [[r['step'], r['value'], r['n']] for r in rows],
                        'model': next((r['model'] for r in reversed(rows) if r['model']), '')})
        if not any(m['lead'] == 1 for m in out):                  # no development all-rows loss: the first loss measure leads
            for m in out:
                if m['unit'] == 'loss':
                    m['lead'] = 1
                    break
        if not any(m['lead'] in (3, 3.5) for m in out):            # before the seen-face gap existed: the front-view gap
            for m in out:
                if 'gap to the true head' in m['metric'].lower():
                    m['lead'] = 3
                    break
        return out

    def _train_run(self, path, name, now):
        tails = self._train.setdefault(path, {'metrics': Tail(os.path.join(path, 'metrics.jsonl')),
                                              'eval': Tail(os.path.join(path, 'eval.jsonl'), 20000),
                                              'events': Tail(os.path.join(path, 'events.jsonl'), 5000)})
        info = _read_json(os.path.join(path, 'run.json'))
        if isinstance(info, dict):
            tails['info'] = info
        elif os.path.isfile(os.path.join(path, 'run.json')):         # caught half-written: the last good one stands
            info = tails.get('info')
        metrics, evals, events = tails['metrics'].read(), tails['eval'].read(), tails['events'].read()
        if not isinstance(info, dict) and not metrics and not evals:
            return None
        info = info if isinstance(info, dict) else {}
        state = str(info.get('state') or '').strip().lower()[:24]
        fake = info.get('fake') is True or state == 'fake' or name.startswith('_')
        part = lambda k: info[k] if isinstance(info.get(k), dict) else {}
        plan, prog, mach, sync = part('plan'), part('progress'), part('machine'), part('sync')
        steps = next((int(d[k]) for d in (info, plan, prog) for k in ('total_steps', 'steps_total', 'max_steps', 'steps')
                      if _num(d.get(k))), None)
        pts = []
        for m in metrics:
            st = _num(m.get('step'))
            if st is None:
                continue
            pts.append({'step': int(st), 't': when(m.get('t')), 'epoch': _num(m.get('epoch')), 'loss': _num(m.get('loss')),
                        'lr': _num(m.get('lr')), 'grad_norm': _num(m.get('grad_norm')), 'tokens_per_s': _num(m.get('tokens_per_s')),
                        'gpu_mem_gb': _num(m.get('gpu_mem_gb')), 'elapsed_s': _num(m.get('elapsed_s')),
                        'eta_s': _num(m.get('eta_s')), 'usd': _num(m.get('usd_so_far')),
                        'loss_full': _num(m.get('loss_full_builds')), 'loss_short': _num(m.get('loss_short_tasks')),
                        'step_s': _num(m.get('step_seconds')), 'shared': m.get('sharing_card') is True})
        lastm = dict(pts[-1]) if pts else {}
        if not pts and _num(prog.get('step')) is not None:           # no step line yet: what run.json says
            lastm = {'step': int(prog['step']), 't': when(prog.get('last_step_at')), 'epoch': _num(prog.get('epoch')),
                     'eta_s': _num(prog.get('eta_s')), 'usd': _num(prog.get('usd_so_far'))}
        ev = []
        for e in evals:
            if _num(e.get('step')) is None or not isinstance(e.get('metric'), str):
                continue
            d = e.get('detail')
            unit = str(e.get('unit') or '')[:12].lower()
            ev.append({'step': int(e['step']), 't': when(e.get('t')), 'set': self.mask(str(e.get('set') or ''), 40),
                       'metric': self.mask(e['metric'], 90), 'value': _num(e.get('value')), 'n': _num(e.get('n')),
                       'unit': unit, 'better': str(e.get('better') or '')[:8].lower(),
                       'model': self.mask(str(e.get('model') or ''), 30),
                       'bad': e.get('ok') is False or bool(e.get('error')) or
                       isinstance(d, str) and bool(re.search(r'\b(fail|error|crash)', d, re.I)),
                       'what': self.mask(d if isinstance(d, str) else d.get('what') if isinstance(d, dict) and isinstance(d.get('what'), str) else '', 500),
                       'refs': self._refs(d, unit == 'share') or None})
        log = []
        for e in events:
            t = when(e.get('t'))
            note = e.get('note') if isinstance(e.get('note'), str) else e.get('msg') if isinstance(e.get('msg'), str) else \
                e.get('event') if isinstance(e.get('event'), str) else ''
            note = self.mask(note)
            if t is None or not note:
                continue
            log.append({'t': t, 'step': _num(e.get('step')), 'note': note,
                        'kind': log_kind(note, e.get('level') or e.get('kind'))})
        # when the run itself last said something: times INSIDE the files, never a file's own time (each read from
        # the training machine writes the files again)
        last = max([x for x in ([lastm.get('t'), when(info.get('updated_at')), when(prog.get('last_step_at'))] +
                                [e['t'] for e in ev[-3:]] + [x['t'] for x in log[-3:]]) if x is not None], default=None)
        kind = 'fake' if state == 'fake' else 'run' if state in TRAIN_RUNNING else TRAIN_ENDED.get(state, 'unknown')
        running, done = kind == 'run', kind in ('done', 'failed', 'stopped')
        link = self._sync(sync, now)
        step, f = lastm.get('step'), lambda n: f'{int(n):,}'
        eta = lastm.get('eta_s')
        if eta is not None and lastm.get('t') is not None and lastm['t'] + eta < now - 60:
            eta = None                                            # the promised end has passed: no promise
        at_step = (f'step {f(step)}' + (f' of {f(steps)}' if steps else '')) if step is not None else 'no step yet'
        seen = f'Last seen: {at_step}' + (f' at {clock(last, now)}' if last is not None else '') + '.'
        problems = self._train_problems(pts, ev, log)
        alarm = None
        doing = self.mask(info.get('doing'), 80) if isinstance(info.get('doing'), str) else ''
        if kind == 'done':
            sentence = 'Training is finished' + (f' at step {f(step)}.' if step is not None else '.')
        elif kind == 'failed':
            sentence = 'Training failed' + (f' at step {f(step)}' if step is not None else '') + (f' of {f(steps)}.' if steps and step is not None else '.')
        elif kind == 'stopped':
            sentence = 'Training was stopped' + (f' at step {f(step)}' if step is not None else '') + \
                (f' of {f(steps)}' if steps and step is not None else '') + ': it did not finish.'
        elif kind == 'unknown':
            sentence = (f'Training is not running: the run reports the state "{self.mask(state, 24)}".' if state
                        else 'Training: the run does not say what state it is in.')
        elif step is not None and steps and step >= steps:
            sentence = f'Training: all {f(steps)} steps are done' + (f'; now: {doing}.' if doing else '.')
        elif state == 'evaluating':
            sentence = 'Training is paused for a check of the model' + (f' after step {f(step)}' + (f' of {f(steps)}' if steps else '')
                                                                         if step is not None else '') + (f': {doing}.' if doing else '.')
        elif state == 'preparing':
            sentence = 'Training is being prepared' + (f': {doing}.' if doing else '.')
        elif step is not None:
            sentence = f'Training: step {f(step)}' + (f' of {f(steps)}' if steps else '') + \
                (f', about {span(eta)} left.' if eta and eta >= 60 else ', under a minute left.' if eta else '.')
        else:
            sentence = 'Training is starting.'
        measures = self._measures(ev, self._reference(part('reference')))
        lead_loss = next((m for m in measures if m['lead'] == 1 and any(p[1] is not None for p in m['points'])), None)
        sub = ''
        if lastm.get('loss') is not None:
            sub = f'Training loss {lastm["loss"]:.3f} at the last step'
            if lead_loss:
                p = [x for x in lead_loss['points'] if x[1] is not None][-1]
                sub += f'; {lead_loss["metric"]} ({SET_WORDS.get(lead_loss["set"], lead_loss["set"])}) {p[1]:.3f} at step {f(p[0])}'
            sub += '.'
        if kind in ('failed', 'stopped', 'unknown') and not fake:
            what = sentence + ' ' + seen
            problems.insert(0, {'t': last or now, 'step': step, 'what': what})
            alarm = {'kind': 'state', 'since': None,
                     'label': 'Training failed' if kind == 'failed' else 'Training was stopped before the end' if kind == 'stopped'
                     else f'Training reports the state "{self.mask(state, 24)}": not a healthy state' if state
                     else 'Training gives no state'}
            if kind == 'unknown':
                sub = seen
        elif running:
            if link and link['down']:
                since = link['at'] or link['tried'] or now
                stopped = link['down'] == 'reader stopped'
                alarm = {'kind': 'link', 'since': (link['tried'] or since) if stopped else since,
                         'label': "The laptop's reader of the training machine has not run for"
                         if stopped else 'The laptop cannot reach the training machine for'}
                text = (f"The laptop's reader of the training machine has not run for {span(now - (link['tried'] or since))}."
                        if stopped else f'The laptop has not reached the training machine for {span(now - since)}'
                        + (f' ({link["failed"]} tries failed in a row).' if link['failed'] else '.'))
                problems.insert(0, {'t': since, 'step': step, 'what': text + ' What is shown is from before that; the training '
                                    'itself may be going on.'})
                sentence, sub = text, 'What is shown is from before that; the training itself may be going on. ' + seen
            elif last is not None and now - last > STALE_S:
                alarm = {'kind': 'silent', 'since': last, 'label': 'Training machine silent for'}
                text = f'The training machine has reported nothing for {span(now - last)}.'
                problems.insert(0, {'t': now, 'step': step, 'what': text + ' ' + seen})
                sentence = text
                sub = (f'The laptop still reads it (last good read {clock(link["at"], now)}), but no new step or event came. '
                       if link and link['at'] else '') + seen
        if link and link['failed'] and not link['down']:
            problems.insert(0, {'t': link['tried'] or now, 'step': step,
                                'what': f'The last {link["failed"]} read{"s" if link["failed"] != 1 else ""} from the training '
                                        'machine failed: what is shown may be older than the training itself.'})
        if pts and pts[-1]['shared'] and running:
            problems.insert(0, {'t': pts[-1]['t'], 'step': pts[-1]['step'], 'what': 'The graphics card is shared with another '
                                'job at the newest step: steps take longer.'})
        problems.sort(key=lambda x: -(x['t'] or 0))
        # the cost up to now while the machine works. Once the run has ended, up to the machine's end: its deletion, else
        # the run's own end (the machine billed 8.6 h after the last step, for the final tests and live builds, so
        # the trainer's own figure from its last step was USD 5.3 short); that figure only when no end is known
        per_hour, bill = _num(mach.get('usd_per_hour')), when(mach.get('billing_started_at'))
        rep_usd = lastm.get('usd') if lastm.get('usd') is not None else _num(prog.get('usd_so_far'))
        end = when(mach.get('deleted_at')) or when(info.get('ended_at'))
        if kind in ('run', 'unknown') and per_hour is not None and bill is not None:   # not known to have ended: it may still bill
            cost = {'usd': round(max(0.0, now - bill) / 3600.0 * per_hour, 2), 'as_of': now, 'basis': 'computed'}
        elif per_hour is not None and bill is not None and end is not None and end >= bill:
            cost = {'usd': round((end - bill) / 3600.0 * per_hour, 2), 'as_of': end, 'basis': 'computed'}
        else:
            cost = {'usd': rep_usd, 'as_of': lastm.get('t') or last, 'basis': 'reported' if rep_usd is not None else None}
        cost.update(reported_usd=rep_usd, per_hour=per_hour, stop=_num(plan.get('usd_stop_line')), since=bill)
        # earlier machines of the same run that failed or were replaced: the machine's own files know only the machine
        # they come from, so the laptop writes what those cost in cost_before.json ({"usd": 2.89, "machines": 3})
        cb = _read_json(os.path.join(path, 'cost_before.json'))
        before = _num(cb.get('usd')) if isinstance(cb, dict) else None
        if before is not None and before > 0:
            nb = _num(cb.get('machines'))
            cost.update(machine_usd=cost['usd'], before_usd=round(before, 2), machines_before=int(nb) if nb else None)
            if cost['usd'] is not None:
                cost['usd'] = round(cost['usd'] + before, 2)
        return {'name': name, 'fake': fake, 'state': state or 'none', 'state_kind': kind, 'running': running,
                'done': done, 'steps': steps, 'step': step, 'last': last, 'sentence': sentence, 'sub': sub,
                'alarm': alarm, 'seen': seen, 'cost': cost,
                'info': self._run_info(info, plan, mach), 'reference': self._reference(part('reference')),
                'sync': link, 'measures': measures,
                'metrics': self._thin_pts(pts), 'metric_last': lastm, 'log': log[-LOG_MAX:][::-1],
                'problems': problems[:60], 'samples': self._sample_steps(path, name)}

    @staticmethod
    def _thin_pts(pts, n=600):
        if len(pts) <= n:
            return pts
        step = len(pts) / float(n)
        pick = sorted({int(i * step) for i in range(n)} | {len(pts) - 1})
        return [pts[i] for i in pick]

    @staticmethod
    def _train_problems(pts, ev, log):
        out = [{'t': x['t'], 'step': x.get('step'), 'what': x['note']} for x in log if x['kind'] == 'problem']
        # a loss spike: well above the run of the last steps. 26 Nov: a step's loss mixes the kinds of rows it holds
        # (full builds about 0.06, short tasks about 0.004), so a step with full builds after some steps of short tasks
        # only is no spike. Where the trainer reports each kind's loss, each kind is compared with its own run. A step
        # of 8 rows is noisy (the 26 Nov run had steps of full builds at 2x the run before them and nothing wrong), so
        # a spike is over 2.5x the run of the last 8 steps and over 0.1 above it.
        series, words = {}, {'loss_full': ' (full builds)', 'loss_short': ' (short tasks)', 'loss': ''}
        for p in pts:
            parts = [(k, p.get(k)) for k in ('loss_full', 'loss_short') if p.get(k) is not None]
            if not parts and p['loss'] is not None:
                parts = [('loss', p['loss'])]
            for k, v in parts:
                series.setdefault(k, []).append((p['step'], v, p['t']))
        for k, vals in series.items():
            for i in range(8, len(vals)):
                prev = sorted(v for _, v, _ in vals[i - 8:i])
                med = prev[len(prev) // 2]
                if med > 0 and vals[i][1] > 2.5 * med and vals[i][1] - med > 0.1:
                    out.append({'t': vals[i][2], 'step': vals[i][0],
                                'what': f'Loss spike{words[k]}: {vals[i][1]:.3f} at step {vals[i][0]:,}, against about {med:.3f} just before.'})
        for p in pts:
            if p['loss'] is None and p['step'] is not None and (p.get('lr') is not None or p.get('tokens_per_s') is not None):
                out.append({'t': p['t'], 'step': p['step'], 'what': f'No loss value at step {p["step"]:,} (not a number).'})
                break
        for e in ev:
            if e['value'] is None or e.get('bad'):
                out.append({'t': e['t'], 'step': e['step'], 'what': f'Evaluation "{e["metric"]}" at step {e["step"]:,} '
                            + ('gave no value' if e['value'] is None else 'reported a failure') + (f': {e["what"][:160]}' if e['what'] else '.')})
        return out

    def _sample_ok(self, pid, res):
        """(ok, why) for one sample's pictures: the person's place check, and every place the sample's own result
        lists must be a checked, unflagged one as well."""
        ok, why = self.places.person(pid)
        envs = res.get('places') if isinstance(res, dict) and isinstance(res.get('places'), list) else []
        if ok and not all(self.places.place_ok(e) for e in envs if isinstance(e, str)):
            ok, why = False, 'flagged'
        return ok, why

    def _no_picture(self, res, ok, why, has_build):
        """Why a sample has no picture of a build, in words; '' when it has one."""
        if not ok:
            return 'Held back by the place check: ' + {'flagged': 'the place is flagged', 'unknown place': 'the place was never checked',
                                                       'no draw': 'no draw record for this person'}.get(why, why) + '.'
        if has_build:
            return ''
        res = res if isinstance(res, dict) else {}
        for k in ('ended', 'failure', 'error', 'reason'):
            if isinstance(res.get(k), str) and res[k].strip() and not (k == 'ended' and res.get('finished') is True):
                return self.mask(res[k].strip(), 160)
        return 'No picture of a build was written for this sample.' if res else 'Nothing was written for this sample yet.'

    def _sample_steps(self, path, name):
        """{steps: [N...], people: [pid...], cells: {pid: {step: {photo, build, ok, numbers}}}}: the same held-out
        people at every checkpoint. A person's pictures are named only after the place check."""
        sdir = os.path.join(path, 'samples')
        steps = sorted(int(STEP_RE.match(n).group(1)) for n in self._dirs(sdir) if STEP_RE.match(n))
        cells, people, held = {}, [], {}
        for st in steps:
            key = (path, st)
            d = os.path.join(sdir, f'step_{st}')
            try:
                mt = os.stat(d).st_mtime_ns
            except OSError:
                continue
            got = self._samples.get(key)
            if got is None or got[0] != mt or time.time() - got[2] < 120:
                listing = {}
                for pid in self._dirs(d):
                    if not PID_RE.match(pid):
                        continue
                    pd = os.path.join(d, pid)
                    res = _read_json(os.path.join(pd, 'result.json'))
                    listing[pid] = {'photo': os.path.join(pd, 'photo.jpg') if os.path.isfile(os.path.join(pd, 'photo.jpg')) else None,
                                    'build': os.path.join(pd, 'build.jpg') if os.path.isfile(os.path.join(pd, 'build.jpg')) else None,
                                    'trace': os.path.isfile(os.path.join(pd, 'trace.txt')),
                                    'result': res if isinstance(res, dict) else None}
                got = (mt, listing, time.time())
                self._samples[key] = got
            for pid, x in got[1].items():
                ok, why = self._sample_ok(pid, x['result'])
                if pid not in cells:
                    cells[pid] = {}
                    people.append(pid)
                if not ok:
                    held[why] = held.get(why, 0) + 1
                cells[pid][str(st)] = {'photo': self._token(x['photo']) if ok and x['photo'] else None,
                                       'build': self._token(x['build']) if ok and x['build'] else None,
                                       'held': None if ok else why, 'trace': x['trace'],
                                       'why': self._no_picture(x['result'], ok, why, bool(x['build'])),
                                       'ended': self.mask((x['result'] or {}).get('ended'), 120)
                                       if isinstance((x['result'] or {}).get('ended'), str) else ''}
        # 26 Nov: the final model is also built, once, on evaluation people. samples/sets.json ({pid: 'dev' | 'eval'})
        # says which set each person is from, so the page can show the two apart; no file keeps one list
        sj = _read_json(os.path.join(sdir, 'sets.json'))
        sets = {p: s for p, s in sj.items() if p in cells and s in ('dev', 'eval')} if isinstance(sj, dict) else {}
        return {'steps': steps, 'people': sorted(people), 'cells': cells, 'held_back': held, 'sets': sets}

    def _numbers(self, res):
        """A sample's result.json for the page: [{k, v, what}], scalars as they are, a small group of scalars as
        one line ("start 0.74, end 0.66") with its own explanation ('what'). Names and texts are masked."""
        if not isinstance(res, dict):
            return None
        word = lambda v: 'yes' if v is True else 'no' if v is False else f'{v:,}' if isinstance(v, int) else \
            f'{v:.3g}' if isinstance(v, float) else self.mask(v, 80)
        ok = lambda v: isinstance(v, (bool, int, float)) and (isinstance(v, bool) or _num(v) is not None) or isinstance(v, str) and len(v) <= 80
        out = []
        for k, v in res.items():
            if len(out) >= 28 or k in ('places', 'person', 'person_id', 'fake', 'step'):
                continue
            name = self.mask(str(k).replace('_', ' '), 40)
            if ok(v):
                out.append({'k': name, 'v': word(v), 'what': ''})
            elif isinstance(v, dict):
                parts = [f'{self.mask(str(a).replace("_", " "), 30)} {word(b)}' for a, b in v.items() if a != 'what' and ok(b)][:6]
                if parts:
                    out.append({'k': name, 'v': ', '.join(parts), 'what': self.mask(v['what'], 240) if isinstance(v.get('what'), str) else ''})
        return out

    def sample(self, run, step, pid):
        """The trace a model wrote for one sample and its numbers, masked; None when there is no such sample."""
        if not (self.root and isinstance(run, str) and RUN_RE.match(run) and isinstance(pid, str) and PID_RE.match(pid)
                and isinstance(step, str) and step.isdigit() and len(step) < 10):
            return None
        d = os.path.join(self.root, 'train', run, 'samples', f'step_{int(step)}', pid)
        if D.denied(d) or not os.path.isdir(d):
            return None
        try:
            with open(os.path.join(d, 'trace.txt'), 'rb') as f:
                trace = f.read(400000).decode('utf-8', 'replace')
        except OSError:
            trace = None
        res = _read_json(os.path.join(d, 'result.json'))
        ok, why = self._sample_ok(pid, res)
        has_build = os.path.isfile(os.path.join(d, 'build.jpg'))
        return {'run': run, 'step': int(step), 'person': pid, 'trace': self.mask(trace, 200000) if trace is not None else None,
                'numbers': self._numbers(res), 'held': None if ok else why,
                'why': self._no_picture(res, ok, why, has_build),
                'photo': self._token(os.path.join(d, 'photo.jpg')) if ok and os.path.isfile(os.path.join(d, 'photo.jpg')) else None,
                'build': self._token(os.path.join(d, 'build.jpg')) if ok and os.path.isfile(os.path.join(d, 'build.jpg')) else None}


def parse_credit(text):
    """{'credit_usd', 'machines': [{'gpu', 'usd_per_hour', 'state', 'age_h'}], 'others': n} from the credit tool's
    lines ('credit_usd 106.86', then '<id> <name> <gpu...> dph <price> <state> age_h <hours>'). The id and the name
    are never kept; a machine whose name starts with 'otherproj' is another project's and is only counted."""
    if not isinstance(text, str):
        return None
    m = re.search(r'^credit_usd\s+(-?[\d.]+)\s*$', text, re.M)
    if not m:
        return None
    out = {'credit_usd': float(m.group(1)), 'machines': [], 'others': 0}
    for ln in text.split('\n'):
        mm = re.match(r'^\s*\d+\s+(\S+)\s+(.*?)\s+dph\s+([\d.]+)\s+(\S+)(?:\s+age_h\s+([\d.]+))?', ln)
        if not mm:
            continue
        if mm.group(1).lower().startswith('otherproj'):
            out['others'] += 1
            continue
        out['machines'].append({'gpu': re.sub(r'[^A-Za-z0-9 +x-]', '', mm.group(2))[:40], 'usd_per_hour': float(mm.group(3)),
                                'state': re.sub(r'[^a-z_ -]', '', mm.group(4).lower())[:20],
                                'age_h': float(mm.group(5)) if mm.group(5) else None})
    return out


def load(config_path, cache_root=None):
    """The Live reader of a config file, or None when the file has no "live" object."""
    cfg = _read_json(config_path)
    live = cfg.get('live') if isinstance(cfg, dict) else None
    if not isinstance(live, dict):
        return None
    root = cache_root or (cfg.get('cache_root') if isinstance(cfg.get('cache_root'), str) else None)
    return Live(live, os.path.abspath(os.path.expanduser(root)) if root else None)
