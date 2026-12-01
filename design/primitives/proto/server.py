"""Prototype scene server (SPEC D2, D9): the authority behind the agent's library, without Blender. Hardened after
rules review 1 (P1-P4), graphics review 1 (problem 1) and training review 1 (problem 3).

The design: Blender runs here, in its own process; the agent's code runs in an isolated child process (proto/sandbox.py,
Landlock + seccomp + rlimits, optionally bwrap) that reaches this server only through one socket the harness holds.
  - handle(name, kwargs, client, basis) is the AGENT endpoint. It never raises, and a refused call changes nothing.
    It refuses every call when no cell is running (a thread or process that outlives its cell), and every call from
    a connection other than the running cell's (one client per episode). It re-validates every call: names, required
    arguments, types, ranges (clamp-and-report), enums and catalogue names (nearest names), the pixel rule (numbers,
    names of at most 64 characters matched whole, booleans, lists of at most 8; nothing else).
  - begin()/end(), attach(), submit() and verify_replay() are the CONTROL endpoint: only the harness calls them.
  - Transactions: a cell (python cell, script run or tool call) is one transaction. A cell that fails for any reason
    (an exception of any kind, SystemExit, a timeout, a killed process) changes nothing in the character: the
    document, the live scene, the checkpoints and the undo history return to the cell's start. Renders stay charged.
  - Versions: every change of the document makes a new version on the current line. Images and measure results carry
    the version they were made on. An image or a measured value from a state that is no longer on the line (a failed
    cell, doc.undo, doc.restore) is refused, and a measured face delta is refused once its feature (or the face as a
    whole) changed after the measurement: it would be applied twice.
  - Undo is a stack of the cells that changed the character; an undo cell pushes nothing. A cell is never skipped:
    re-running the previous cell runs it again (spec v2 S19), so its face.adjust_* calls add again, and the result
    says so in one line (adjust_* adds; set_* replaces); start_from with the start the face already has, fit_measured
    with the same arguments and mix_region are absolute, so re-running them changes nothing.
  - The document (scene_doc.Document) keeps every face edit in call order and one slot per other parameter; the live
    scene (scene_doc.Scene) is built call by call. submit() kills the agent's processes, exports the canonical file,
    parses it as literal calls (never exec), replays it in a FRESH server through this endpoint and compares the
    replayed document AND scene with the live ones.
  - The server-mode gate (R2 ruling 2 of 15 Nov 2026; real_backend): on the real server's path (a back end with
    rebuild(), or its rebuild pair's replay server, Server(replay=True)) the file writes each face feature's summed
    delta as the generator-only face.set_delta(feature, total_mm) (SPEC S2), which only a replay server applies, and
    the sum clamp's note names no pool box (ruling 3). Sim2 and the test worlds keep the v3.3 file (every
    face.adjust_* call in call order) and the v3.3 note, byte for byte (E7's pinned files and records).
  - Bounded state: 32 checkpoints, 64 images (the oldest are dropped), 8 lights, 256 face edits per start, 20 notes
    per cell, 8 shown images, 8 zooms, 16 measures and 16 finds per cell, 4,096 calls per cell, an undo stack of 32,
    a call log of the last 4,096 calls; every message is clipped and every name search scans a bounded list.
  - The render budget lives here: P0 0.25, P1 1, P2 4 per view.
Measures, renders and timings are SYNTHETIC: a privileged `sim` object (make_example.py) answers them. It never
crosses into the agent's process. Images the agent can read are metadata-free stand-in PNGs under random names.
"""
import atexit
import bisect
import collections
import hashlib
import math
import os
import re
import secrets
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # design/primitives
PROTO = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, PROTO):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import dsl  # noqa: E402
import scene_doc as SD  # noqa: E402
import catalogue  # noqa: E402
import pngstrip  # noqa: E402
import textguard  # noqa: E402

LANG = SD.LANG
MAX_LIST, MAX_STR, MAX_ARGS = 8, 64, 32
STR_RE = re.compile(r'[A-Za-z0-9_.:\- ]*')             # used with fullmatch: no trailing newline
NAME_RE = re.compile(r'[a-z][a-z0-9_.]{0,63}')         # call names, checked before any nearest-name search
KEY_RE = re.compile(r'[a-z][a-z0-9_]{0,63}')           # argument names
# face.fit_measured's 6 iris arguments: all 6 or none. None given: the fit holds the 3 iris
# features at the start face's values (scene_server/backend.py IRIS_HOLD_SE_MM; Sim2's per-feature fit leaves them
# there too), so compare_shape's fit_args (the 20 named-feature arguments, no iris row in R3a) is a whole call
FIT_IRIS_ARGS = tuple(f + s for f in ('iris_spacing', 'iris_drop_nasion', 'iris_rise_menton')
                      for s in ('_mm', '_se_mm'))
FIT_IRIS_PARTIAL = ('face.fit_measured: give all 6 iris arguments (iris_spacing, iris_drop_nasion and '
                    'iris_rise_menton, each _mm and _se_mm) or none of them; with none, the fit keeps the iris '
                    "features at the start face's values; the call changed nothing")
OPTIONAL_DESPITE_NO_DEFAULT = {('env.add_light', 'reference_k')} | {('face.fit_measured', k) for k in FIT_IRIS_ARGS}
FIND_ROWS_SKIN = 49
FIND_ROWS_HAIR = 15                    # fit.4: a texture class's styles in one listing (loose: 15, tight: 12)
LIGHT_NOT_NOTED_TEXT = ('compare_colour: the light of {ref} was not noted, so its colours cannot be compared with a '
                        'render; nothing was measured')
FIND_ROWS = 8                          # the rows of one find of any other kind
FIND_MORE = '...'                      # the name of a place listing's last row when more rows match (Round A)
FIND_PAGED = ('hdri',)                 # Round A: a place look-up lists every match, FIND_ROWS a page


def find_page(rows, kind, query, page=1):
    """(the rows of this page, the 'more' row in a list or []). A place look-up (FIND_PAGED) is paged: page 1 is the
    first FIND_ROWS rows as before; when more match, a last row says how many and the call that lists the next ones.
    Every other kind: the rows as given and page 1 only (its own cap follows)."""
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise Refused('find: page is a whole number from 1, e.g. page=2')
    if kind not in FIND_PAGED:
        if page != 1:
            raise Refused(f'find: kind {kind} lists one page only')
        return rows, []
    n = len(rows)
    pages = max(1, -(-n // FIND_ROWS))
    if page > pages:
        raise Refused(f'find: page {page} is past the last page ({pages}) of this look-up')
    left = n - page * FIND_ROWS
    more = [[FIND_MORE, f'{left} more; the next ones: cg.find(kind="{kind}", query="{textguard.clip(query, 60)}", '
                        f'page={page + 1})']] if left > 0 else []
    return rows[(page - 1) * FIND_ROWS:page * FIND_ROWS], more
FIND_KINDS = ('hair_style', 'hdri', 'skin', 'iris_pattern', 'makeup_colour', 'top_colour', 'preset', 'expression')
SHOW_DOMAINS = ('face_edits', 'eyes', 'skin', 'hair', 'brows', 'lashes', 'beard', 'makeup', 'top', 'env', 'camera')
SELECTORS = ('region', 'part', 'product', 'kind')
VIEWS = ('front', 'left34', 'right34', 'left90', 'right90')
PARTS = ('eyes', 'eye_left', 'eye_right', 'brows', 'nose', 'mouth', 'ear', 'hairline', 'parting', 'beard', 'cheek',
         'hair_ends')
TIER_Q = {'P0': 1, 'P1': 4, 'P2': 16}                  # budget in quarter renders: P0 0.25, P1 1, P2 4 per view
TIER_COST = {k: v / 4 for k, v in TIER_Q.items()}
TIER_S = {'P0': 0.3, 'P1': 0.9, 'P2': 4.05}            # nominal seconds (P0/P1 estimated (E8), P2 pilot median)
# nominal seconds to re-derive a namespace (pilot medians, SPEC D2 table); FACE_DEP: dependents re-placed after a face edit
REDERIVE_S = {'face': 0.16, 'hair': 2.27, 'brows': 1.96, 'beard': 2.78, 'lashes': 0.77, 'top': 1.12, 'makeup': 1.26,
              'skin': 0.30, 'eyes': 0.23, 'expr': 0.17, 'env': 0.01, 'camera': 0.01}
FACE_DEP = {'hair': 2.14, 'brows': 1.96, 'beard': 2.78, 'lashes': 0.77, 'top': 1.12}
SESSION_ARGS = {'render': {'views', 'tier', 'expression'}, 'show': {'images'}, 'zoom': {'image', 'part'},
                'find': {'kind', 'query', 'page'}, 'budget': set(), 'refs': set(), 'image_file': {'image'}}
SESSION_REQUIRED = {'zoom': ('image', 'part'), 'find': ('kind',), 'image_file': ('image',)}
DOC_ARGS = {'doc.checkpoint': {'name'}, 'doc.restore': {'name'}, 'doc.undo': {'cells'}, 'doc.show': {'domain'},
            'doc.get': {'call', 'region', 'part', 'product', 'kind'}, 'doc.export': set()}
COLOUR_MEASURES = ('measure.skin_colour', 'measure.iris_colour', 'measure.hair', 'measure.compare_colour')
ADDING = ('env.add_light',)                 # calls that add an entry each time (besides face.adjust_*): S19 note
REPLAY_CALLS = (SD.SET_DELTA, 'world.set_eye_occlusion')   # generator-only calls a replay server applies (S2: the
#                                                exported sums; P5 phase 2 Q1: the lid-shadow strengths from gen)
REPLAY_ARGS = {g['name']: {a['name']: a for a in g['args']} for g in LANG.api['generator_only']
               if g['name'] in REPLAY_CALLS}
SUM_SLACK_MM = 1e-9                         # a clamped float sum may pass +-R by an ulp (3.6e-15 mm seen): not a clamp
BOX_WORDS = ' (stand-in for the pool p1-p99 box)'      # the sum clamp note's v3.3 words: Sim2 only (R2 ruling 3)
SUM_MARK = '  # the sum of its edits since the start or fit'     # doc.show's mark on a summed delta
P0_REFUSED = COLOUR_MEASURES + ('measure.compare_shape',)        # api.json v2: compare_shape takes P1 or P2
# compare_shape shows the model only the rows worth acting on (22 Nov 2026, coordinator's ruling: "a model must never
# be shown a number it is trained to ignore"). On 232 R3b box builds the first table's gap predicted the edit fitted to
# the true mesh for these four (corr 0.59-0.84, same sign 91-99 %, slope 0.3-0.56) and not for jaw_width, nose_length,
# eye_spacing, eye_width, eye_height, brow_height (corr -0.19..0.42; nose and brow the opposite sign in 88 %). The
# hidden rows stay in the reply ('value_all') and in Session.shape_all for our own reading; the model's value and
# text hold the shown rows only. SHAPE_STEP is the share of a printed gap the one edit of a row takes (the slope
# above). One edit only: on the same builds half the gap for the rows over 1 se left the four rows 1.03 mm (mean) off
# the fitted edit (2.32 with no edit, 2.38 with the whole gap); a second half step on a second read made it 1.22-1.46.
SHAPE_SHOWN = ('chin_height', 'philtrum_length', 'upper_lip_height', 'lower_lip_height')
SHAPE_STEP = 0.5
SHAPE_STEP_LINE = f'one edit per row whose gap is over its se_mm: {SHAPE_STEP} * (target_mm - current_mm)'
# Round A: a reference photo may show an expression. The measure service reads the PICTURE (never its
# record: a real photo has none) and gives no row for a feature that photo cannot give, with a 'pose' row of what it
# saw (measure/expr_signal.py). The model is told which shown rows are missing and why, in these words.
SHAPE_POSE_WORDS = {'lips_apart': 'the lips are apart', 'smile': 'the lips are stretched',
                    'lids': 'the lids are lowered'}    # 'smile' also fires on lips pressed in anger: say what is seen
SHAPE_POSE_LINE = 'not measured on this reference ({why}): {rows}; these rows need a reference with the mouth at rest'
EXPRESSIONS = LANG.prims.get('expr.set_preset', {}).get('name', {}).get('range')

# caps (P4)
MAX_CHECKPOINTS, MAX_IMAGES, MAX_LIGHTS = 32, 64, 8
MAX_NOTES, MAX_NOTE_CHARS, MAX_ERROR_CHARS = 20, 300, 600
MAX_SHOW, MAX_ZOOMS, MAX_MEASURES, MAX_FINDS, MAX_CALLS = 8, 8, 16, 16, 4096
MAX_FACE_OPS, MAX_UNDO, LOG_KEEP, MAX_INTERNAL, MAX_CLIENTS = 256, 32, 4096, 32, 16
LINE_KEEP = 50000                                      # versions kept on the line; older ones count as stale
NEAREST_SCAN = 64                                      # names a nearest-name search scans at most


class Refused(Exception):
    pass


def real_backend(sim):
    """The server-mode gate (R2 ruling 2): True for a real back end, a sim with rebuild() (BUILD_PLAN 1.2
    edit 3: verify_replay then replays the file in the back end's own fresh rebuild pair). Sim2 and the test sims have
    no rebuild()."""
    return callable(getattr(sim, 'rebuild', None))


def _label(n, kw):
    """A program record's call as the agent knows it: an exported sum (face.set_delta) by its feature's adjust_*."""
    return 'face.adjust_' + kw['feature'] if n == SD.SET_DELTA else n


def _grams(s):
    s = s[:32].lower()
    return frozenset(s[i:i + 2] for i in range(len(s) - 1)) or frozenset((s,))


def nearest(x, names, k=3):
    """Up to k close names for an error message: at most NEAREST_SCAN candidates (pre-sorted by first letter and
    length), ranked by shared character pairs of the first 32 characters. No edit distance: dsl.nearest's quadratic
    Levenshtein took 141 ms for one 64-character bad name against 64 candidates (a refusal must stay cheap)."""
    x = str(x)[:MAX_STR]
    names = [n for n in names if isinstance(n, str)]
    if len(names) > NEAREST_SCAN:
        names = sorted(names, key=lambda n: (n[:1] != x[:1], abs(len(n) - len(x)), n))[:NEAREST_SCAN]
    gx = _grams(x)

    def score(n):
        g = _grams(n)
        return (-len(gx & g) / len(gx | g), abs(len(n) - len(x)), n)
    best = [n[:MAX_STR] for n in sorted(names, key=score)[:k]]
    return f' (nearest: {", ".join(best)})' if best else ''


dsl.nearest = nearest          # dsl.check_value's enum errors use the same bounded search


def fmt(x):
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return str(x)
    if isinstance(x, float):
        t = format(x, '.4g')
        return '0' if t == '-0' else t
    if isinstance(x, (list, tuple)):
        return '[' + ', '.join(fmt(y) for y in x) + ']'
    return str(x)


def _pairs(v):
    """key=value pairs; a boolean prints as its bare key when True and not at all when False."""
    return ' '.join((k if x else '') if isinstance(x, bool) else f'{k}={fmt(x)}' for k, x in v.items()).split()


def measure_text(head, value):
    """A measure result as text whose every label is a dict key (problem 3). A flat result prints
    key=value; a per-feature result prints a header naming the keys, then one row per feature: the numbers in the
    header's order and the True flags by name."""
    if not isinstance(value, dict) or not value:
        return f'{head}: (no values)'
    rows = list(value.values())
    if all(isinstance(v, dict) for v in rows):
        keys = list(rows[0])
        if all(list(v) == keys for v in rows):
            nums = [k for k in keys if not isinstance(rows[0][k], bool)]
            flags = [k for k in keys if isinstance(rows[0][k], bool)]
            if all(isinstance(v[k], bool) for v in rows for k in flags) and \
                    not any(isinstance(v[k], bool) for v in rows for k in nums):
                lines = [f'{head}: d[name][key]; numbers: {" ".join(nums)}' +
                         (f'; flags shown when True: {" ".join(flags)}' if flags else '')]
                lines += [f'{f}: ' + ' '.join([fmt(v[k]) for k in nums] + [k for k in flags if v[k]])
                          for f, v in value.items()]
                return '\n'.join(lines)
        keys = list(dict.fromkeys(k for v in rows for k in v))
        lines = [f'{head}: d[name][key] for key in {", ".join(keys)} (a True flag shows as its key)']
        lines += [f'{f}: ' + ' '.join(_pairs(v)) for f, v in value.items()]
        return '\n'.join(lines)
    return f'{head}: ' + ' '.join(_pairs(value))


FIT_PLAIN = ('reads', 'mouth', 'call')       # the photo row's own read: printed as one plain line, not pairs


def fit_note(v):
    """One plain line per photo from its row: what the picture shows (the tool's own read), what the fit did with it,
    and when the call's rest / exclude said otherwise."""
    iid, reads = v.get('image', '?'), str(v.get('reads', ''))
    if reads == 'rest':
        line = f'{iid}: at rest, held at rest'
    else:
        what = reads.split(':', 1)[1].strip() if ':' in reads else reads
        expr = v.get('expression')
        name = f'; fitted as {str(expr).split("@")[0]}' if expr and expr != 'rest' else ''
        line = f'{iid}: shows an expression ({what}{name}), ' + \
            ('mouth left out' if v.get('mouth') == 'left out' else 'mouth used, expression fitted')
    if v.get('call') == 'overruled':
        line += '; the call said otherwise (rest / exclude): the photo\'s own read is used'
    return line


def fit_text(head, value):
    """measure.face_fit's text: the shape row as its size and how to use it (never 405 numbers), the photo rows,
    then the controls' fit_mm in one line."""
    w = (value.get('shape') or {}).get('weights') or []
    lines = [f'{head}: shape weights=[{len(w)} numbers] (cg.face.set_shape(weights=f["shape"]["weights"]))']
    notes = []
    for row, v in value.items():
        if row.startswith('photo') and isinstance(v, dict):
            lines.append(f'{row}: ' + ' '.join(_pairs({k: x for k, x in v.items() if k not in FIT_PLAIN})))
            if 'reads' in v:
                notes.append(fit_note(v))
    lines += notes
    ctl = [(k, v['fit_mm']) for k, v in value.items() if isinstance(v, dict) and 'fit_mm' in v]
    if ctl:
        lines.append('fit_mm (d[control]["fit_mm"], from the start head): ' +
                     ' '.join(f'{k}={fmt(x)}' for k, x in ctl))
    return '\n'.join(lines)


def shape_text(head, value):
    """compare_shape's text for the model: the shown rows as a table and the step line; when the reference's own pose
    took shown rows away (Round A; the service's 'pose' row), which rows and why, and 'no row' when none is left."""
    shown = {f: v for f, v in value.items() if f in SHAPE_SHOWN}
    printed = dict(shown, fit_args=value['fit_args']) if shown and isinstance(value.get('fit_args'), dict) else shown
    text = measure_text(head, printed) + '\n' + SHAPE_STEP_LINE        # fit_args, when served, is printed too
    gone = [f for f in SHAPE_SHOWN if f not in shown]
    if not gone:
        return text
    pose = value.get('pose') if isinstance(value.get('pose'), dict) else {}
    why = ', '.join(w for k, w in SHAPE_POSE_WORDS.items() if pose.get(k) is True) or 'not at rest'
    line = SHAPE_POSE_LINE.format(why=why, rows=', '.join(gone))
    return (text + '\n' + line) if shown else f'{head}: no row\n{line}'


def changed_ns(a, b):
    """Namespaces whose part of the document differs between documents a and b."""
    ns = set()
    if a.face_start != b.face_start or a.face_fit != b.face_fit or a.face_mix != b.face_mix or \
            a.face_ops != b.face_ops or a.face_shape != b.face_shape:
        ns.add('face')
    if a.slots is not b.slots:
        for k in set(a.slots) | set(b.slots):
            if a.slots.get(k) != b.slots.get(k):
                ns.add(k[0].split('.')[0])
    return ns


_SESSION_DIRS = []
# R2g-a's R3a help overlay (approved 17 Nov): the tree an episode's lib/chargen is copied from, by library view.
# 'full' is proto/chargen, as before (every other mode, byte for byte); 'r3a' is proto/chargen_r3a, R2g-a's generated
# package with only what R3a serves and R-1-clean help texts. The package keeps the name 'chargen' in lib/. Only
# runner/scene_proc.py in mode 'r3a' sets 'r3a' (Server.set_library_view, before the session directories exist).
LIBRARY_VIEWS = {'full': os.path.join(PROTO, 'chargen'), 'r3a': os.path.join(PROTO, 'chargen_r3a')}
# P24c (17 Nov ruling, P9's F-1): calls a library view refuses, with a fixed text, before their arguments are read. On
# the real backend session.zoom is a synthetic grey stand-in (_s_zoom's image has no backend file; _ensure_file
# publishes pngstrip.synthetic), so an R3a agent that zooms would see a fake image: zoom is out of 'r3a'.
VIEW_REFUSED = {'r3a': {'zoom': 'session.zoom is not available in R3a; the call changed nothing'}}
# p24c_f1 (17 Nov ruling, SHOULD 3 (a)): a library view that takes python cells only refuses every call of a build
# script (a script transaction: python <file>) with one fixed text, before its arguments are read. So the script's
# first primitive call never starts its fresh Document, and the script changes nothing (R2g-a: no R3a oracle, family
# or system text uses build scripts; the runner's agent has python cells only).
SCRIPT_REFUSED = {'r3a': 'build scripts are not available in R3a, which takes python cells only; the call changed '
                         'nothing'}


# P24c (the 17 Nov ruling): how references are published. 'strip' (every mode but r3a, as before): pngstrip.publish
# re-strips and re-encodes them; 'verbatim' (mode 'r3a', set by runner/scene_proc.py): pngstrip.publish_verbatim writes
# the laptop's stripped bytes as they are, after checking them against the reference's image_sha256.
REFERENCE_PUBLISH = ('strip', 'verbatim')


def library_view_problem(view):
    """None when view names a library tree that exists (LIBRARY_VIEWS), else why not."""
    if not (isinstance(view, str) and view in LIBRARY_VIEWS):
        return f'library_view is one of {", ".join(LIBRARY_VIEWS)}, not {str(view)[:20]!r}'
    if not os.path.isdir(LIBRARY_VIEWS[view]):
        return f'library_view {view!r}: its tree {os.path.basename(LIBRARY_VIEWS[view])} is missing'
    return None


@atexit.register
def _cleanup_dirs():
    for d in _SESSION_DIRS:
        shutil.rmtree(d, ignore_errors=True)


class Server:
    def __init__(self, sim, budget=12, publish=True, replay=False, library_view='full'):
        if not (isinstance(library_view, str) and library_view in LIBRARY_VIEWS):
            raise ValueError(f'Server: library_view is one of {", ".join(LIBRARY_VIEWS)}')
        self.library_view = library_view   # the tree dirs() copies into lib/chargen (LIBRARY_VIEWS)
        self.reference_publish = 'strip'   # P24c: 'verbatim' in mode 'r3a' (set_reference_publish)
        self.sim, self.budget = sim, budget
        self.replay = bool(replay)         # a trusted replay of a real back end's file (its rebuild pair): it also
        #                                    applies face.set_delta (REPLAY_CALLS); never an agent's server
        self.real = self.replay or real_backend(sim)     # the server-mode gate (R2 ruling 2): the real server's path
        self._used_q = 0
        self.doc, self.scene = SD.Document(sums=self.real), SD.Scene()
        self.max_id = 0
        self.line = [0]                    # version ids on the current line (root .. head), increasing
        self.log = collections.deque(maxlen=LOG_KEEP)    # recent calls: {'tx', 'name', 'kwargs'}
        self.n_logged = 0
        self.refs = {r['image_id']: dict(r, kind='reference', tier='ref', version=None, state=None)
                     for r in sim.refs()}
        self.images = dict(self.refs)
        self.n_render = self.n_zoom = 0
        self._dropped = {'r': 0, 'z': 0}
        self.checkpoints = {}              # name -> (version, doc, scene); replaced, never mutated
        self.undo_stack = []               # [(version, doc, scene, label)]; replaced, never mutated
        self.tx = None
        self.last_change = None            # {'hash', 'version'}: the last python cell that moved the face with
        #                                    face.adjust_* calls, if nothing changed since (the repeat warning)
        self.clients, self.default_client = {}, None
        self.internal_errors = []          # validation gaps caught by the last-resort handler (capped)
        self.closed = False
        self.publish = publish
        self.salt = secrets.token_hex(8)
        self.root = None                   # session directories, made on first need
        self.catalogue = catalogue.build(LANG, sim)
        self._closers = []                 # the harness's agent processes: killed at submit
        self.closer_failure = None         # P22: the first closer failure; every later submit raises it again
        self._basis = None

    # ------------------------------------------------------------------------------------------- session dirs
    def set_library_view(self, view):
        """Choose the library tree (LIBRARY_VIEWS) before the session directories exist: the library is copied once,
        at the first dirs(). Raises ValueError for an unknown view or a missing tree, RuntimeError once they exist."""
        if self.root is not None:
            raise RuntimeError('Server.set_library_view: the session directories exist; the view is set before them')
        why = library_view_problem(view)
        if why:
            raise ValueError(f'Server.set_library_view: {why}')
        self.library_view = view

    def set_reference_publish(self, how):
        """'strip' or 'verbatim' (REFERENCE_PUBLISH), before the session directories exist (references are published
        at the first dirs()). Raises ValueError for another value, RuntimeError once they exist."""
        if self.root is not None:
            raise RuntimeError('Server.set_reference_publish: the session directories exist; it is set before them')
        if not (isinstance(how, str) and how in REFERENCE_PUBLISH):
            raise ValueError(f'Server.set_reference_publish: one of {", ".join(REFERENCE_PUBLISH)}')
        self.reference_publish = how

    def _verbatim_problems(self):
        """Verbatim publish: every reference file's bytes against its image_sha256 and strip()'s chunks, read
        before any session directory is made; raises pngstrip.VerbatimRefused naming the reference."""
        for r in self.refs.values():
            if not (r.get('file') and self.publish):
                continue
            with open(r['file'], 'rb') as f:
                data = f.read(pngstrip.MAX_BYTES + 1)
            if hashlib.sha256(data).hexdigest() != r.get('image_sha256'):
                raise pngstrip.VerbatimRefused(f"reference {str(r['image_id'])[:40]}: its bytes are not its "
                                               f"image_sha256 (published verbatim)")
            why = pngstrip.stripped_problem(data)
            if why:
                raise pngstrip.VerbatimRefused(f"reference {str(r['image_id'])[:40]} is not a stripped PNG ({why})")

    def dirs(self):
        """The episode's directories (random names, mode 0700): lib (the library: the library view's tree as
        lib/chargen), task (references), renders, work. One set per server; nothing is shared between episodes."""
        if self.root is None:
            why = library_view_problem(self.library_view)
            if why:                        # before any directory is made: fail closed, never a partial session
                raise RuntimeError(f'Server.dirs: {why}')
            if self.reference_publish == 'verbatim':
                self._verbatim_problems()
            base = os.environ.get('CHARGEN_SESSION_BASE') or tempfile.gettempdir()
            os.makedirs(base, exist_ok=True)
            self.root = tempfile.mkdtemp(prefix='cgs-', dir=base)
            _SESSION_DIRS.append(self.root)
            for d in ('task', 'renders', 'work', 'lib'):
                os.makedirs(os.path.join(self.root, d), mode=0o700, exist_ok=True)
            os.makedirs(os.path.join(self.root, 'work', 'out'), exist_ok=True)
            shutil.copytree(LIBRARY_VIEWS[self.library_view], os.path.join(self.root, 'lib', 'chargen'),
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            for r in self.refs.values():
                self._ensure_file(r)
        return {d: os.path.join(self.root, d) for d in ('task', 'renders', 'work', 'lib')} | {'root': self.root}

    def _run_closers(self):
        """Run every closer (each agent process's kill), then return the first failure, or None (P22, ruling of 15 Nov
        20:35): one closer's failure never stops the others, and none is silent."""
        first = None
        for c in list(self._closers):
            try:
                c()
            except Exception as e:
                if first is None:
                    first = e
                else:
                    try:
                        first.add_note(f'another closer failed too: {type(e).__name__}: {str(e)[:300]}')
                    except Exception:  # noqa: BLE001 - a first failure that refuses notes still stops no closer
                        pass
        self._closers.clear()
        if first is not None and self.closer_failure is None:
            self.closer_failure = first
        return first

    def close(self):
        """Kill the agent's processes and remove the episode's directories. A closer that failed (a kill the kernel
        refused) is raised after every closer has run and the directories are gone (fail closed, never silent)."""
        first = self._run_closers()
        if self.root:
            shutil.rmtree(self.root, ignore_errors=True)
            if self.root in _SESSION_DIRS:
                _SESSION_DIRS.remove(self.root)
            self.root = None
        if first is not None:
            raise first

    def add_closer(self, fn):
        self._closers.append(fn)

    def remove_closer(self, fn):
        try:
            self._closers.remove(fn)
        except ValueError:
            pass

    def _ensure_file(self, rec):
        if rec.get('path') or not self.publish:
            return rec.get('path')
        sub = 'task' if rec['kind'] == 'reference' else 'renders'
        d = self.dirs()[sub]
        if rec.get('file'):              # a real back end's file (BUILD_PLAN 1.2 edit 2): it still goes through
            with open(rec['file'], 'rb') as f:              # pngstrip (stripped, re-encoded, random name)
                data = f.read(pngstrip.MAX_BYTES + 1)
            if rec['kind'] == 'reference' and self.reference_publish == 'verbatim':     # P24c: mode 'r3a'
                rec['path'] = pngstrip.publish_verbatim(data, d, rec.get('image_sha256'))
            else:
                rec['path'] = pngstrip.publish(data, d)
            return rec['path']
        w, h = rec['size']
        data = pngstrip.synthetic(self.salt, rec['image_id'], max(8, int(w) // 8), max(8, int(h) // 8))
        rec['path'] = pngstrip.publish(data, d)
        return rec['path']

    # ------------------------------------------------------------------------------------------- clients
    def attach(self, kind='client'):
        """A new client connection (one per agent process); the latest one is the default for begin()."""
        token = secrets.token_hex(8)
        if len(self.clients) >= MAX_CLIENTS:
            self.clients.pop(next(iter(self.clients)))
        self.clients[token] = kind
        self.default_client = token
        return token

    def detach(self, token):
        self.clients.pop(token, None)
        if self.default_client == token:
            self.default_client = None

    def connect_info(self, token=None):
        """Control endpoint: what a client gets at connect (the references)."""
        return {'refs': [self._pub(r) for r in self.refs.values()]}

    def record_meta(self):
        """Control endpoint (the harness or the episode runner; no agent call reaches it): the world metadata a record
        of this session is to carry, outside every reply, note and text the model sees. A copy of the sim's
        record_meta() (Sim2: {'world': 'sim2', 'rules', 'reply'}; make_example.py), or None when the sim names none
        (the real backend and the test sims today). No runner writes it into a record's metadata yet, and G29 (not
        built yet) is to refuse Sim2-world records by its 'world' field (R2_RULINGS C7; a follow-up for the G29/R2b
        owner)."""
        meta = getattr(self.sim, 'record_meta', None)
        return dict(meta()) if callable(meta) else None

    # ------------------------------------------------------------------------------------------- versions
    @property
    def version(self):
        return self.line[-1]

    def _live(self, v):
        if isinstance(v, bool) or not isinstance(v, int):
            return False
        i = bisect.bisect_left(self.line, v)
        return i < len(self.line) and self.line[i] == v

    def _new_version(self):
        self.max_id += 1
        self.line.append(self.max_id)
        return self.max_id

    def _truncate(self, v):
        """Make v (on the line) the head; versions after it leave the line (they become stale)."""
        i = bisect.bisect_left(self.line, v)
        t = self.tx
        if t is not None and i + 1 < t['saved_from']:
            t['saved'] = self.line[i + 1:t['saved_from']] + t['saved']
            t['saved_from'] = i + 1
        del self.line[i + 1:]

    def _stale(self, what, v):
        return (f'{what} was made on a state that is no longer current (a failed cell, doc.undo or doc.restore '
                f'undid it): render and measure again')

    @property
    def used(self):
        q = self._used_q
        return q // 4 if q % 4 == 0 else q / 4

    # ------------------------------------------------------------------------------------------- agent endpoint
    def handle(self, name, kw, client=None, basis=None):
        """One call in, {'ok': value, 'v': version} or {'error': message} out. Never raises; a refused call changes
        nothing (document, scene, versions, log, budget, images, checkpoints, undo history, the open cell)."""
        try:
            return self._handle(name, kw, client, basis)
        except Exception as e:             # cannot happen: _handle catches; kept as the last line of defence
            self._internal(name, e)
            return {'error': 'internal error; the call changed nothing'}

    def _handle(self, name, kw, client, basis):
        if not isinstance(name, str) or not NAME_RE.fullmatch(name):
            return {'error': 'a call name is a dotted lower-case name of at most 64 characters, '
                             'e.g. face.adjust_nose_width'}
        if not isinstance(kw, dict) or len(kw) > MAX_ARGS or \
                not all(isinstance(k, str) and KEY_RE.fullmatch(k) for k in kw):
            return {'error': f'{name}: arguments are keyword arguments with lower-case names of at most 64 '
                             f'characters'}
        if self.closed:
            return {'error': f'{name}: the episode is over (submitted); no more calls'}
        t = self.tx
        if t is None:
            return {'error': f'{name}: no cell is running; calls come from a python cell, a script or a tool call '
                             f'(a thread or process that outlives its cell is refused)'}
        if client is None or client != t['client']:
            return {'error': f'{name}: this connection is not the running cell\'s (one client per episode)'}
        if t['n_calls'] >= MAX_CALLS:
            return {'error': f'{name}: {MAX_CALLS} calls in this cell, the most a cell makes; split the work'}
        t['n_calls'] += 1
        mark = self._mark()
        self._basis = None
        try:
            out = self._dispatch(name, dict(kw), basis if isinstance(basis, dict) else {})
            reply = {'ok': out, 'v': self.version}
            if self._basis is not None:
                reply['basis'] = self._basis
            return reply
        except (Refused, dsl.DSLError) as e:
            self._rollback(mark)
            return {'error': textguard.clip(str(e), MAX_ERROR_CHARS)}
        except Exception as e:             # a validation gap: refuse, change nothing, record it for the developers
            self._rollback(mark)
            self._internal(name, e)
            return {'error': f'{name}: these arguments could not be used ({type(e).__name__}); see help() for the '
                             f'argument types'}

    def _internal(self, name, e):
        if len(self.internal_errors) < MAX_INTERNAL:
            self.internal_errors.append(f'{str(name)[:64]}: {type(e).__name__}: {str(e)[:200]}')

    def _mark(self):
        t = self.tx
        return (self.doc, self.scene, len(self.line), self.max_id, self._used_q, set(self.images), self.n_render,
                self.n_zoom, self.checkpoints, self.undo_stack, self.n_logged, len(self.log),
                (len(t['calls']), len(t['prim_calls']), len(t['seq']), len(t['notes']), t['n_notes_dropped'], len(t['shown']),
                 t['render_s'], t['n_measures'], t['n_zooms'], t['n_finds'], t['fresh'], t['dropped'], t['base'],
                 t['undid'], t['saved_from'], t['saved']))

    def _rollback(self, m):
        (self.doc, self.scene, n_line, self.max_id, self._used_q, images, self.n_render, self.n_zoom,
         self.checkpoints, self.undo_stack, self.n_logged, n_log, tm) = m
        del self.line[n_line:]
        for i in set(self.images) - images:
            self._drop_image(i, record=False)
        while len(self.log) > n_log:
            self.log.pop()
        t = self.tx
        (n_calls, n_prim, n_seq, n_notes, t['n_notes_dropped'], n_shown, t['render_s'], t['n_measures'], t['n_zooms'],
         t['n_finds'], t['fresh'], t['dropped'], t['base'], t['undid'], t['saved_from'], t['saved']) = tm
        del t['calls'][n_calls:], t['prim_calls'][n_prim:], t['seq'][n_seq:], t['notes'][n_notes:]
        del t['shown'][n_shown:]

    def _dispatch(self, name, kw, basis):
        why = VIEW_REFUSED.get(self.library_view, {}).get(name)
        if why is not None:                # P24c: out of this library view (session.zoom in 'r3a'); a fixed text
            raise Refused(why)
        if self.tx['script'] and self.library_view in SCRIPT_REFUSED:     # p24c_f1: python cells only
            raise Refused(SCRIPT_REFUSED[self.library_view])
        if name in LANG.gen_only and not (self.replay and name in REPLAY_CALLS):
            raise Refused(f'{name} is not available to the agent')
        for k, v in kw.items():
            self._pixel_rule(name, k, v)
        if name in SESSION_ARGS:
            self._keys(name, kw, SESSION_ARGS[name])
            for k in SESSION_REQUIRED.get(name, ()):
                if k not in kw:
                    raise Refused(f'{name} needs {k}')
            return getattr(self, '_s_' + name)(**kw)
        if name in DOC_ARGS:
            self._keys(name, kw, DOC_ARGS[name])
            return self._doc(name, kw)
        if name in LANG.meas:
            return self._measure(name, kw)
        if name in LANG.prims or name in REPLAY_CALLS:     # a REPLAY_CALLS name gets here on a replay server only
            return self._prim(name, kw, basis)
        raise Refused(f'no call {name}{nearest(name, list(LANG.prims) + list(LANG.meas))}')

    @staticmethod
    def _keys(name, kw, allowed):
        for k in kw:
            if k not in allowed:
                raise Refused(f'{name} has no argument {k}; it takes {", ".join(sorted(allowed)) or "none"}')

    @staticmethod
    def _pixel_rule(name, k, v):
        def scalar(x):
            if x is None or isinstance(x, (bool, int, float)):
                return True
            if isinstance(x, str):
                if len(x) > MAX_STR or not STR_RE.fullmatch(x):
                    raise Refused(f'{name}: {k} must be a name of at most {MAX_STR} characters (letters, digits, '
                                  f'spaces, _ . : -); no call takes pixel data')
                return True
            return False
        if scalar(v):
            return
        if (name, k) == (SD.SET_SHAPE, 'weights') and isinstance(v, list) and len(v) == SD.SHAPE_N:
            # the one long list (the fitter round): face.set_shape's SHAPE_N weight-space numbers, the face's
            # identity in the frozen 405-number basis (not pixel or vertex data); finite numbers only
            if all(type(x) in (int, float) and math.isfinite(x) for x in v):
                return
            raise Refused(f'{name}: {k} holds {SD.SHAPE_N} finite numbers (measure.face_fit\'s shape row)')
        if isinstance(v, list):
            if len(v) > MAX_LIST:
                raise Refused(f'{name}: {k} has {len(v)} items; lists hold at most {MAX_LIST} numbers or names (no '
                              f'call takes pixel or vertex data: pass region-level parameters)')
            if all(scalar(x) for x in v):
                return
        raise Refused(f'{name}: {k} got {type(v).__name__}; calls take numbers, names, booleans and short lists only '
                      f'(no pixel or vertex data)')

    def _check_basis(self, name, basis, kw):
        """Measured values carry the version they were measured on (a stamp the library adds; it is a guard
        against honest mistakes, not a security boundary)."""
        for k, b in basis.items():
            if k not in kw:
                continue
            if not (isinstance(b, list) and b and isinstance(b[0], int) and not isinstance(b[0], bool)):
                raise Refused(f'{name}: {k} carries a malformed measure stamp')
            if not self._live(b[0]):
                raise Refused(f'{name}: {k} was measured on a state that is no longer current (a failed cell, '
                              f'doc.undo or doc.restore undid it): render and measure again')
            if name in SD.FACE_ADJUST and k == 'delta_mm':
                d = self.doc
                if d.face_epoch > b[0]:
                    raise Refused(f'{name}: delta_mm was measured before the face changed as a whole '
                                  f'(start_from, mix_region, reset_region, undo or restore after it): measure again')
                if d.feat_serial.get(name, -1) > b[0]:
                    f = name[len('face.adjust_'):]
                    raise Refused(f'{name}: delta_mm was measured before your last {f} edit; applying it now would '
                                  f'count that edit twice: render and measure again')

    # ------------------------------------------------------------------------------------------- primitives
    def _prim(self, name, kw, basis):
        A = LANG.prims[name] if name in LANG.prims else REPLAY_ARGS[name]
        t = self.tx
        for k in kw:
            if k not in A:
                raise Refused(f'{name} has no argument {k}; it takes {", ".join(A)}{nearest(k, list(A), 1)}')
        for k, a in A.items():
            if a.get('default') is None and k not in kw and (name, k) not in OPTIONAL_DESPITE_NO_DEFAULT:
                raise Refused(f'{name} needs {k}')
        if name == SD.FIT and len({kw.get(k) is None for k in FIT_IRIS_ARGS}) > 1:
            raise Refused(FIT_IRIS_PARTIAL)
        if name == SD.FIT:                # all 6 given as None is the call that leaves them out: one canonical file
            for k in FIT_IRIS_ARGS:
                if k in kw and kw[k] is None:
                    del kw[k]
        notes = []
        for k, v in list(kw.items()):
            if v is None and (name, k) in OPTIONAL_DESPITE_NO_DEFAULT:
                continue
            v2, msg = dsl.check_value(A[k], v, name)
            if msg:
                notes.append(f'{name}: {msg}')
            kind = catalogue.ARG_KIND.get((name, k))
            if kind and not (v2 == 'auto' == A[k].get('default')) and v2 not in self.catalogue.get(kind, ()):
                raise Refused(f'{name}: {k}={str(v2)[:MAX_STR]!r} is not in the catalogue (find(kind="{kind}") '
                              f'lists names){nearest(v2, self.catalogue.get(kind, ()))}')
            kw[k] = v2
        for k, a in A.items():            # no api default bypasses the catalogue (WP1 seam edit 5): an omitted
            kind, d = catalogue.ARG_KIND.get((name, k)), a.get('default')     # catalogued argument is checked too
            if kind and k not in kw and isinstance(d, str) and d != 'auto' and d not in self.catalogue.get(kind, ()):
                raise Refused(f'{name}: {k} defaults to {d!r}, which is not in the catalogue on this server: pass '
                              f'{k}= (find(kind="{kind}") lists names)')
        kw = SD.canon(name, kw)
        call = (name, dict(kw))
        self._check_basis(name, basis, kw)
        fresh = t['script'] and not t['fresh']
        # pre: the document this call applies to (sim.prim_reply's "before")
        pre = SD.Document(sums=self.real) if fresh else self.doc
        doc = SD.Document(sums=self.real) if fresh else self.doc.copy()
        scene = SD.Scene() if fresh else self.scene.copy()
        ns = name.split('.', 1)[0]
        if name == 'face.start_from':
            start = SD.canon_start(kw)
            n = doc.n_face_edits()
            if doc.face_start == start and n:
                notes.append(f'face.start_from: the face already starts from the start pool; your '
                             f'{n} face edits are kept (doc.undo, reset_region or a new fit drop edits)')
        elif name == SD.FIT:
            if doc.face_start is None:
                raise Refused(f'{name}: the fit is centred on the start face: call face.start_from() '
                              f'first')
            if doc.face_ops:
                notes.append(f'{name}: cleared {len(doc.face_ops)} face deltas (the fit replaces them; mixes stay; '
                             f'cg.doc.undo(cells=1) brings them back)')
            if doc.face_shape is not None:
                notes.append(f'{name}: replaced the set face shape (cg.doc.undo(cells=1) brings it back)')
        elif name == SD.SET_SHAPE:
            if len(kw['weights']) != SD.SHAPE_N:
                raise Refused(f'{name}: weights is a list of {SD.SHAPE_N} numbers (measure.face_fit\'s shape row), not '
                              f'{len(kw["weights"])}')
            gone = [w for w, on in (('the fit', doc.face_fit is not None), (f'{len(doc.face_ops)} face deltas',
                                                                             bool(doc.face_ops))) if on]
            if gone:
                notes.append(f'{name}: replaced {" and ".join(gone)} (the shape is absolute; mixes stay; '
                             f'cg.doc.undo(cells=1) brings them back)')
        elif name in SD.GROW:
            gone = sorted({k[0] for k in SD.strand_ops(doc.slots)})
            if gone:
                notes.append(f'{name}: a new groom clears the strand ops {", ".join(gone[:8])}'
                             f'{f" and {len(gone) - 8} more" if len(gone) > 8 else ""} (colour, scalp shade, part '
                             f'tone, fibre radius and the hairline calls stay); set them again after it')
        elif name in SD.FACE_ADJUST:
            if len(doc.face_ops) >= MAX_FACE_OPS:
                raise Refused(f'{name}: the face holds {MAX_FACE_OPS} edits since its start, the most a character '
                              f'file keeps; restore a checkpoint, undo, or start_from again')
            R = A['delta_mm']['range'][1]
            off = doc.face_sum.get(name, 0.0)
            d = kw['delta_mm']
            d2 = min(max(d, -R - off), R - off)
            if d2 != d:
                kw['delta_mm'] = d2
                notes.append(f'{name}: delta_mm {d:g} clamped to {d2:g}: the summed edit of this feature since the '
                             f'start or fit stays within +-{R:g} mm{"" if self.real else BOX_WORDS}')
        elif name == SD.SET_DELTA:                # a replay server only (_dispatch): the file's sum, applied as written
            f = kw['feature']
            n = 'face.adjust_' + f
            if n not in SD.FACE_ADJUST:
                raise Refused(f'{name}: no face feature {f[:MAX_STR]!r}'
                              f'{nearest(f, [x[len("face.adjust_"):] for x in SD.FACE_ADJUST])}')
            R, v = LANG.prims[n]['delta_mm']['range'][1], kw['total_mm']      # +-R bounds the sum too (Y-11)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or \
                    not -R - SUM_SLACK_MM <= v <= R + SUM_SLACK_MM:
                raise Refused(f'{name}: total_mm of {f} is a number within +-{R:g} mm, the bound of its summed edits '
                              f'(a replay never clamps)')
            kw['total_mm'] = float(v)
            if n not in doc.face_sum and len(doc.face_ops) >= MAX_FACE_OPS:
                raise Refused(f'{name}: the face holds {MAX_FACE_OPS} edits since its start, the most a character '
                              f'file keeps')
        elif name in SD.WORLD:                    # P3 Q7: one world slot; the reply notes the replace (the edit log)
            gone = sorted({k[0] for k in doc.slots if k[0] in SD.WORLD and k[0] != name})
            if gone:
                notes.append(f'{name}: replaced the world {gone[0]} set (one world at a time; cg.doc.undo(cells=1) '
                             f'brings it back)')
        elif name == 'env.add_light':
            if sum(1 for k in doc.slots if k[0] == 'env.add_light') >= MAX_LIGHTS:
                raise Refused(f'env.add_light: {MAX_LIGHTS} lights already, the most a scene holds; '
                              f'env.remove_light(name=...) or env.clear_lights() first')
        elif name == 'env.remove_light':
            lights = doc.lights()
            if kw.get('name') not in lights:
                raise Refused(f'env.remove_light: no light {str(kw.get("name"))[:MAX_STR]!r}; lights: '
                              f'{", ".join(sorted(lights)[:MAX_LIGHTS]) or "none"}')
        vid = self.max_id + 1
        ch = doc.apply(name, kw, vid)
        if ns in scene.parts or ns == 'face':
            ch = scene.apply(name, kw) or ch
        if fresh:
            t['fresh'] = True
            t['dropped'] = self.doc
            ch = True
        if ch:
            self._new_version()
            self.doc, self.scene = doc, scene
        self._logcall(name, kw)
        t['calls'].append(name)
        t['prim_calls'].append(call)
        t['seq'].append(call)
        extra = self.sim.on_prim(name, kw, self)
        for n in notes + ([extra] if extra else []):
            self._note(n)
        # the reply value: None, unless the sim answers this call itself (Sim2's face.fit_measured, the real server's
        # reply shape: make_example.Sim2.prim_reply, proto/fit_reply.py). A refused call never gets here. The real
        # backend defines no prim_reply: bind() puts its own fit report in the reply (scene_server/backend.py).
        reply = getattr(self.sim, 'prim_reply', None)
        return reply(name, kw, pre, self) if reply is not None else None

    def _logcall(self, name, kw):
        self.n_logged += 1
        self.log.append({'tx': self.tx['label'] if self.tx else None, 'name': name, 'kwargs': dict(kw)})

    def _note(self, s):
        t = self.tx
        if t is None:
            return
        s = textguard.clip(s, MAX_NOTE_CHARS)
        if s in t['notes']:
            return
        if len(t['notes']) >= MAX_NOTES:
            t['n_notes_dropped'] += 1
        else:
            t['notes'].append(s)

    # ------------------------------------------------------------------------------------------- session calls
    def _pub(self, rec):
        d = {'image_id': rec['image_id'], 'view': rec['view'], 'size': list(rec['size']), 'tier': rec.get('tier'),
             'version': rec.get('version')}
        if rec.get('path'):
            d['path'] = rec['path']
        return d

    def _s_refs(self):
        for r in self.refs.values():
            self._ensure_file(r)
        return [self._pub(r) for r in self.refs.values()]

    def _s_budget(self):
        left = (self.budget * 4 - self._used_q) / 4
        return {'used': self.used, 'left': int(left) if left == int(left) else left, 'budget': self.budget}

    def _state(self):
        d = self.doc
        out = {'face_start': d.face_start, 'face_fit': d.face_fit, 'face_mix': d.face_mix, 'face_delta': d.face_delta,
               'face_ops': d.face_ops, 'slots': d.slots, 'version': self.version}
        if d.face_shape is not None:       # the fitter round: only a set shape adds the key (older readers'
            out['face_shape'] = d.face_shape   # states stay as they were)
        return out

    def _add_image(self, rec):
        self.images[rec['image_id']] = rec
        extra = [i for i in self.images if i not in self.refs]
        for i in extra[:max(0, len(extra) - MAX_IMAGES)]:
            self._drop_image(i)

    def _drop_image(self, iid, record=True):
        rec = self.images.pop(iid, None)
        if rec is None or iid in self.refs:
            return
        if record:
            m = re.fullmatch(r'([rz])(\d+)', iid)
            if m:
                self._dropped[m.group(1)] = max(self._dropped[m.group(1)], int(m.group(2)))
        if rec.get('path'):
            try:
                os.unlink(rec['path'])
            except OSError:
                pass

    def _s_render(self, views=None, tier='P1', expression='neutral'):
        views = ['front'] if views is None else (views if isinstance(views, list) else [views])
        if not views:
            raise Refused('render: views is empty, e.g. views=["front"]')
        if not isinstance(tier, str) or tier not in TIER_Q:
            raise Refused(f'render: tier {str(tier)[:16]!r} is not one of P0, P1, P2')
        if not isinstance(expression, str) or (isinstance(EXPRESSIONS, list) and expression not in EXPRESSIONS):
            raise Refused(f'render: expression {str(expression)[:MAX_STR]!r} is not an expression preset'
                          f'{nearest(expression, EXPRESSIONS or [])}')
        for v in views:
            ok = isinstance(v, str) and (v in VIEWS or (v.startswith('match:') and v[6:] in self.refs)
                                         or (v.startswith('close:') and v[6:] in PARTS))
            if not ok:
                raise Refused(f'render: view {str(v)[:MAX_STR]!r} is not one of {", ".join(VIEWS)}, match:<ref id>, '
                              f'close:<part>{nearest(v, list(VIEWS) + ["match:" + i for i in self.refs])}')
        cost = TIER_Q[tier] * len(views)
        if self._used_q + cost > self.budget * 4:
            raise Refused(f'render budget: {(self.budget * 4 - self._used_q) / 4:g} of {self.budget} left; this '
                          f'render needs {cost / 4:g} (P0 0.25, P1 1, P2 4 per view)')
        self._used_q += cost
        out, state = [], self._state()
        hook = getattr(self.sim, 'render', None)
        real = hook(views=list(views), tier=tier, expression=expression, server=self) if callable(hook) else None
        for i, v in enumerate(views):
            self.n_render += 1
            rid = f'r{self.n_render}'
            size = [768, 1024] if tier == 'P2' else ([512, 512] if v.startswith('close:') else [384, 512])
            rec = {'image_id': rid, 'view': v, 'size': size, 'state': state, 'tier': tier, 'kind': 'render',
                   'version': self.version}
            if real is not None:         # a real back end (BUILD_PLAN 1.2 edit 1): its file, size and shot record
                rec['file'], rec['size'], rec['shot'] = real[i]['file'], list(real[i]['size']), real[i].get('shot')
            self._add_image(rec)
            out.append(self._pub(rec))
        self._logcall('render', {'views': views, 'tier': tier, 'expression': expression})
        self.tx['render_s'] += TIER_S[tier] * len(views)
        return out

    def _image(self, name, k, iid):
        if not isinstance(iid, str):
            raise Refused(f'{name}: {k} is an image or an image id, got {type(iid).__name__}')
        rec = self.images.get(iid)
        if rec is not None:
            return rec
        m = re.fullmatch(r'([rz])(\d{1,9})', iid)
        if m and int(m.group(2)) <= self._dropped[m.group(1)]:
            raise Refused(f'{name}: {iid} was dropped (the session keeps the last {MAX_IMAGES} images): render '
                          f'again')
        raise Refused(f'{name}: no image {iid[:MAX_STR]!r}{nearest(iid, list(self.images))}')

    def _image_ids(self, name, k, v, many=False):
        if isinstance(v, list) and not many:
            raise Refused(f'{name}: {k} takes one image')
        ids = v if isinstance(v, list) else [v]
        return [self._image(name, k, i)['image_id'] for i in ids]

    def _s_show(self, images=()):
        ids = self._image_ids('show', 'images', images if isinstance(images, list) else [images], many=True)
        t = self.tx
        if len(t['shown']) + len(ids) > MAX_SHOW:
            raise Refused(f'show: at most {MAX_SHOW} images per cell')
        for i in ids:
            self._ensure_file(self.images[i])
        t['shown'] += ids
        return None

    def _s_image_file(self, image):
        rec = self._image('image_file', 'image', image)
        return self._ensure_file(rec)

    def _s_zoom(self, image, part):
        src = self._image('zoom', 'image', image)
        if not isinstance(part, str) or part not in PARTS:
            raise Refused(f'zoom: part {str(part)[:MAX_STR]!r} is not one of {", ".join(PARTS)}{nearest(part, PARTS)}')
        t = self.tx
        if t['n_zooms'] >= MAX_ZOOMS:
            raise Refused(f'zoom: at most {MAX_ZOOMS} zooms per cell')
        t['n_zooms'] += 1
        self.n_zoom += 1
        zid = f'z{self.n_zoom}'
        rec = {'image_id': zid, 'view': f'{part} of {src["image_id"]}', 'size': [256, 256], 'state': src['state'],
               'tier': src.get('tier'), 'kind': 'zoom', 'version': src.get('version'), 'source': src['image_id']}
        self._add_image(rec)
        return self._pub(rec)

    def _s_find(self, kind, query='', page=1):
        if not isinstance(kind, str) or kind not in FIND_KINDS:
            raise Refused(f'find: kind {str(kind)[:MAX_STR]!r} is not one of {", ".join(FIND_KINDS)}'
                          f'{nearest(kind, FIND_KINDS)}')
        if not isinstance(query, str):
            raise Refused('find: query is text, e.g. query="wavy"')
        t = self.tx
        if t['n_finds'] >= MAX_FINDS:
            raise Refused(f'find: at most {MAX_FINDS} finds per cell')
        t['n_finds'] += 1
        out = []
        # 22 Nov 2026 (R3b): find('skin') may list a whole group of textures (its head line + up to 48 short rows)
        rows = self.sim.find(kind, query) or []
        rows, more = find_page(rows, kind, query, page)
        for x in rows[:FIND_ROWS_SKIN if kind == 'skin' else FIND_ROWS_HAIR if kind == 'hair_style' else FIND_ROWS]:
            out.append([textguard.clip(x[0], MAX_STR), textguard.clip(x[1], 200)])
        return out + more

    # ------------------------------------------------------------------------------------------- measures
    def _measure(self, name, kw):
        A = LANG.meas[name]
        t = self.tx
        for k in kw:
            if k not in A:
                raise Refused(f'{name} has no argument {k}; it takes {", ".join(A)}')
        recs = {}
        for k, a in A.items():
            if a.get('default') is None and k not in kw:
                raise Refused(f'{name} needs {k}')
            if k in ('image', 'ref', 'render', 'image_a', 'image_b'):
                kw[k] = self._image_ids(name, k, kw[k])[0]
                recs[k] = [self.images[kw[k]]]
            elif k in ('refs', 'renders', 'images'):
                kw[k] = self._image_ids(name, k, kw[k], many=True)
                recs[k] = [self.images[i] for i in kw[k]]
            elif k in kw:
                kw[k], _ = dsl.check_value(a, kw[k], name)
        self._measure_kinds(name, kw)
        versions = set()
        for k, rs in recs.items():
            for r in rs:
                if r['kind'] == 'overlay':
                    raise Refused(f'{name}: {r["image_id"]} is a face_fit overlay, not a photo or a render')
                if r['kind'] == 'reference':
                    continue
                if not self._live(r['version']):
                    raise Refused(f'{name}: {self._stale(r["image_id"], r["version"])}')
                if name in P0_REFUSED and r.get('tier') == 'P0':
                    raise Refused(f'{name}: {r["image_id"]} is a P0 clay render (no colour, no hair, no skin detail); '
                                  f'render P1')
                versions.add(r['version'])
        if name == 'measure.compare_shape' and len(versions) > 1:
            raise Refused(f'{name}: the renders show different states ({", ".join(kw["renders"])}); render the views '
                          f'again in one render() call')
        if t['n_measures'] >= MAX_MEASURES:
            raise Refused(f'{name}: at most {MAX_MEASURES} measures per cell')
        t['n_measures'] += 1
        self._logcall(name, kw)
        res = self.sim.measure(name, dict(kw), self)
        ids = [i for k in ('refs', 'ref', 'image', 'image_a') for i in (kw[k] if isinstance(kw.get(k), list)
                                                                           else [kw[k]] if k in kw else [])]
        ids2 = [i for k in ('renders', 'render', 'image_b', 'images') for i in (kw[k] if isinstance(kw.get(k), list)
                                                                                 else [kw[k]] if k in kw else [])]
        head = f'{name.split(".", 1)[1]} {",".join(ids)}' + (f' vs {",".join(ids2)}' if ids2 else '')
        value = res.get('value', {}) if isinstance(res, dict) else {}
        self._basis = max(versions) if versions else None
        if name == 'measure.face_fit' and isinstance(value, dict):
            value = self._fit_overlays(value)
            return {'kind': res.get('kind'), 'value': value, 'text': fit_text(head, value)}
        if name == 'measure.compare_shape' and isinstance(value, dict) and \
                all(isinstance(v, dict) for v in value.values()):
            shown = {f: v for f, v in value.items() if f in SHAPE_SHOWN}
            if shown and isinstance(value.get('fit_args'), dict):     # the whole face.fit_measured call, not a row:
                shown['fit_args'] = value['fit_args']                 # kept, and printed by shape_text
            if not hasattr(self, 'shape_all'):
                self.shape_all = []
            self.shape_all.append({'head': head, 'rows': value})
            return {'kind': res.get('kind'), 'value': shown, 'value_all': value, 'text': shape_text(head, value)}
        return {'kind': res.get('kind'), 'value': value, 'text': measure_text(head, value)}

    def _fit_overlays(self, value):
        """measure.face_fit (the fitter round): each photo row's overlay points drawn into an image v<n>
        (proto/overlay.py), shown in this cell; the row then names the image (overlay) instead of the points."""
        import overlay as OV
        out = {}
        for row, v in value.items():
            if not (isinstance(v, dict) and 'ov_photo' in v):
                out[row] = v
                continue
            v = dict(v)
            pts, fit = v.pop('ov_photo'), v.pop('ov_fit', [])
            src = self.images.get(v.get('image'))
            path = self._ensure_file(src) if src is not None else None
            oid = None
            if path and pts and len(pts) == len(fit):
                with open(path, 'rb') as f:
                    data, size = OV.draw(f.read(pngstrip.MAX_BYTES + 1), pts, fit)
                self.n_overlay = getattr(self, 'n_overlay', 0) + 1
                oid = f'v{self.n_overlay}'
                rec = {'image_id': oid, 'view': f'face_fit overlay of {src["image_id"]}', 'size': size,
                       'state': src.get('state'), 'tier': src.get('tier'), 'kind': 'overlay',
                       'version': src.get('version'), 'source': src['image_id']}
                if self.publish:
                    rec['path'] = pngstrip.publish(data, self.dirs()['renders'])
                self._add_image(rec)
                t = self.tx
                if t is not None and len(t['shown']) < MAX_SHOW:
                    t['shown'].append(oid)
            v['overlay'] = oid if oid is not None else 'none'
            out[row] = v
        return out

    @staticmethod
    def _image_kind(i):
        if i.startswith('v'):
            return 'overlay'
        return 'reference' if i.startswith('ref') else ('zoom' if i.startswith('z') else 'render')

    def _measure_kinds(self, name, kw):
        """Which image kinds each comparison takes (the measure service's contract, checked before it runs)."""
        if name == 'measure.compare_shape':
            refs, rens = kw['refs'], kw['renders']
            if not 1 <= len(refs) <= 5 or len(refs) != len(rens):
                raise Refused(f'{name}: refs and renders are lists of 1-5 images of the same length, one render per '
                              f'reference view (got {len(refs)} and {len(rens)})')
            if any(self.images[i]['kind'] != 'reference' for i in refs) or \
                    any(self.images[i]['kind'] != 'render' for i in rens):
                raise Refused(f'{name}: refs are reference ids (ref1 ...), renders are render ids (r1 ...), not crops')
        elif name == 'measure.compare_colour':
            if self.images[kw['ref']]['kind'] != 'reference' or self.images[kw['render']]['kind'] != 'render':
                raise Refused(f'{name}: ref is a reference id (ref1 ...), render is a render id (r1 ...)')
            if self.images[kw['ref']].get('light_noted') is False:
                # Round A: a task whose notes give no light. A photo's colours depend on its light,
                # so they are not compared with a render's (the task list's own flag on the reference; no picture
                # is read for it)
                raise Refused(LIGHT_NOT_NOTED_TEXT.format(ref=kw['ref']))
        elif name == 'measure.compare_edit':
            a, b = kw['image_a'], kw['image_b']
            ra, rb = self.images[a], self.images[b]
            if ra['kind'] != 'render' or rb['kind'] != 'render':
                raise Refused(f'{name}: image_a and image_b are render ids (r1 ...) of the same view, camera and light')
            if ra['view'] != rb['view'] or self._shot(ra) != self._shot(rb):
                raise Refused(f'{name}: {a} and {b} differ in view, camera or light; compare_edit needs one shot '
                              f'(compare_shape compares across shots)')

    @staticmethod
    def _shot(rec):
        """The camera and light part of a render: the real shot record's when the image has one (S57; BUILD_PLAN 1.2
        edit 4), else the env and camera slots of its document snapshot."""
        shot = (rec or {}).get('shot')
        if isinstance(shot, dict):
            return {k: shot.get(k) for k in ('shot_key', 'camera', 'light', 'ev')}
        state = (rec or {}).get('state')
        return {k: v for k, v in (state or {}).get('slots', {}).items() if k[0].split('.')[0] in ('env', 'camera')}

    # ------------------------------------------------------------------------------------------- document
    def _snap(self):
        d = self.doc
        return {'face_start': d.face_start, 'face_fit': d.face_fit, 'face_mix': d.face_mix, 'face_delta': d.face_delta,
                'face_ops': d.face_ops, 'face_shape': d.face_shape, 'slots': d.slots, 'seq': d.seq, 'doc': d,
                'scene': self.scene}

    def _restore(self, s):
        self.doc, self.scene = s['doc'], s['scene']

    @staticmethod
    def _changed(a, b):
        ns = set()
        if a['face_start'] != b['face_start'] or a.get('face_ops') != b.get('face_ops') or \
                a['face_delta'] != b['face_delta'] or a.get('face_fit') != b.get('face_fit') or \
                a.get('face_mix') != b.get('face_mix') or a.get('face_shape') != b.get('face_shape'):
            ns.add('face')
        for k in set(a['slots']) | set(b['slots']):
            if a['slots'].get(k) != b['slots'].get(k):
                ns.add(k[0].split('.')[0])
        return ns

    @staticmethod
    def _doc_args(name, kw):
        """Types and ranges of the doc.* arguments, checked before anything is read or changed."""
        if name in ('doc.checkpoint', 'doc.restore'):
            if not isinstance(kw.get('name'), str) or not kw['name']:
                raise Refused(f'{name} needs name, e.g. name="before_hair"')
        elif name == 'doc.undo':
            c = kw.get('cells', 1)
            if isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 10:
                raise Refused(f'doc.undo: cells is a whole number 1..10, got {str(c)[:16]}')
        elif name == 'doc.show':
            d = kw.get('domain')
            if not isinstance(d, str) or d not in SHOW_DOMAINS:
                raise Refused(f'doc.show: domain {str(d)[:MAX_STR]!r} is not one of {", ".join(SHOW_DOMAINS)}'
                              f'{nearest(d, SHOW_DOMAINS)}')
        elif name == 'doc.get':
            c = kw.get('call')
            if not isinstance(c, str) or c not in LANG.prims:
                raise Refused(f'doc.get: call {str(c)[:MAX_STR]!r} is not a primitive name, e.g. '
                              f'call="hair.set_length"{nearest(c, list(LANG.prims))}')
            for s in SELECTORS:
                if s in kw and not isinstance(kw[s], str):
                    raise Refused(f'doc.get: {s} is a name, e.g. {s}="all"')

    def _goto(self, v, doc, scene):
        """Make (doc, scene) the head: back along the line if v is on it, else as a new version (a forward change
        after which every earlier face measure is stale)."""
        if self._live(v):
            self._truncate(v)
            self.doc, self.scene = doc, scene
        else:
            vid = self._new_version()
            d = doc.copy()
            d.face_epoch = vid
            self.doc, self.scene = d, scene

    def _doc(self, name, kw):
        self._doc_args(name, kw)
        t = self.tx
        if name == 'doc.checkpoint':
            n = kw['name']
            if n not in self.checkpoints and len(self.checkpoints) >= MAX_CHECKPOINTS:
                raise Refused(f'doc.checkpoint: {MAX_CHECKPOINTS} checkpoints saved, the most a session keeps; save '
                              f'under an existing name to replace it{nearest(n, list(self.checkpoints))}')
            self.checkpoints = dict(self.checkpoints, **{n: (self.version, self.doc, self.scene)})
            return None
        if name == 'doc.restore':
            n = kw['name']
            if n not in self.checkpoints:
                raise Refused(f'doc.restore: no checkpoint {n[:MAX_STR]!r}'
                              f'{nearest(n, list(self.checkpoints)) if self.checkpoints else "; none saved"}')
            self._goto(*self.checkpoints[n])
            t['calls'].append(name)
            return None
        if name == 'doc.undo':
            n = int(kw.get('cells', 1))
            if not 1 <= n <= len(self.undo_stack):
                raise Refused(f'doc.undo: {len(self.undo_stack)} cell(s) that changed the character can be undone')
            v, doc, scene, _ = self.undo_stack[-n]
            self.undo_stack = self.undo_stack[:-n]
            self._goto(v, doc, scene)
            t['calls'].append(name)
            t['undid'] = True
            t['base'] = (self.version, self.doc, self.scene)
            return None
        if name == 'doc.show':
            dom = kw['domain']
            if dom == 'face_edits':
                recs = self.doc.program(['face'])
                if self.doc.sums:                 # Q3: each sum as the agent's own call, marked as a sum
                    shown = recs[:40]
                    text = '\n'.join(
                        dsl.dsl_text([(_label(n, kw), {'delta_mm': kw['total_mm']})]) + SUM_MARK if n == SD.SET_DELTA
                        else dsl.dsl_text([(n, kw)]) for n, kw in shown)
                    text += f'\n... and {len(recs) - 40} more face edits' if len(recs) > 40 else ''
                    return text or '(no face edits)'
                text = dsl.dsl_text(recs[:40]) + (f'\n... and {len(recs) - 40} more face edits' if len(recs) > 40
                                                  else '')
                return text or '(no face edits)'
            return dsl.dsl_text(self.doc.program([dom])) or f'({dom}: nothing set)'
        if name == 'doc.get':
            call = kw.pop('call')
            if call.startswith('face.'):
                raise Refused('doc.get: face feature values are not readable; measure renders instead')
            kw = SD.canon(call, kw)
            sel = tuple((s, kw[s]) for s in SELECTORS if s in kw)
            self._basis = self.version
            if (call, sel) in self.doc.slots:
                return dict(self.doc.slots[(call, sel)])
            d = self.sim.default_for(call, sel, self)
            if d is None:
                # 22 Nov 2026 (R3b): a call that was never set answers with its documented defaults, so "read the
                # value, then change it by a step" works on a fresh head. Only a call with no default at all (a
                # name or index that has to be chosen) is still refused.
                d = {k: a['default'] for k, a in LANG.prims[call].items()
                     if k not in SELECTORS and isinstance(a, dict) and a.get('default') is not None}
                if not d:
                    raise Refused(f'doc.get: {call} {dict(sel)} is not set')
                d = dict(sel, **d)
            return dict(d)
        if name == 'doc.export':
            return self.export_text()
        raise Refused(f'no call {name}')

    def export_text(self):
        return SD.export_text(self.doc)

    # ------------------------------------------------------------------------------------------- transactions
    def begin(self, label, script=False, client=None, source=None):
        """Open a cell (control endpoint). client: the connection whose calls belong to it (default: the latest
        attached). source: the cell's code (a python cell) or the tool call (XML form), for the note on an exact repeat
        of the previous cell (S19)."""
        if self.tx is not None:
            self.end(False, abnormal='superseded')
        client = client if client is not None else self.default_client
        h = (hashlib.sha256(source.encode('utf-8', 'surrogatepass')).hexdigest()
             if isinstance(source, str) and not script else None)
        lc = self.last_change
        repeat = bool(h and lc and lc['hash'] == h and lc['version'] == self.version)
        self.tx = {'label': str(label)[:80], 'script': bool(script), 'client': client, 'doc0': self.doc,
                   'scene0': self.scene, 'base': (self.version, self.doc, self.scene), 'saved_from': len(self.line),
                   'saved': [], 'cp0': self.checkpoints, 'undo0': self.undo_stack, 'calls': [], 'prim_calls': [],
                   'seq': [],
                   'notes': [], 'n_notes_dropped': 0, 'shown': [], 'render_s': 0.0, 'n_calls': 0, 'n_measures': 0,
                   'n_zooms': 0, 'n_finds': 0, 'fresh': False, 'dropped': None, 'repeat': repeat,
                   'undid': False, 'hash': h}

    def _abort(self, t):
        self.doc, self.scene = t['doc0'], t['scene0']
        del self.line[t['saved_from']:]
        self.line.extend(t['saved'])
        self.checkpoints, self.undo_stack = t['cp0'], t['undo0']

    def end(self, ok, abnormal=None):
        """Close the cell (control endpoint). ok False (any exception, SystemExit, timeout, a killed process):
        everything the cell did to the character, checkpoints and undo history is undone."""
        t, self.tx = self.tx, None
        if t is None:
            return {'notes': [], 'status': '[no cell]', 'shown': [], 'changed': [], 'refused': False}
        notes, refused = list(t['notes']), False
        if ok and t['script'] and t['fresh']:
            before, after = t['dropped'], self.doc
            loose = SD.strand_ops(after.slots) if not any(k[0] in SD.GROW or k[0] == 'hair.remove'
                                                          for k in after.slots) else []
            if after.face_start is None:
                ok, refused = False, True
                notes.append(f'{t["label"]} calls primitives, so it defines the whole character, but it has no '
                             f'face.start_from: refused, the character was kept. A build script starts with '
                             f'cg.face.start_from(); to change one thing use a python cell, or edit the build '
                             f'script and run it')
            elif loose:
                ok, refused = False, True
                notes.append(f'{t["label"]} defines the whole character, but it sets hair ops '
                             f'({", ".join(sorted({k[0] for k in loose})[:6])}) without growing a style: refused, the '
                             f'character was kept. Grow the hair in the script first (cg.hair.grow_style(...)).')
            else:
                old = {(_label(n, kw), repr(sorted(kw.items()))) for n, kw in before.program(SD.CHAR_NS)}
                new = {(_label(n, kw), repr(sorted(kw.items()))) for n, kw in after.program(SD.CHAR_NS)}
                gone = sorted({n for n, _ in old - new} - {n for n, _ in new})
                if gone:
                    notes.append(f'{t["label"]} defines the whole character; calls of the previous character it '
                                 f'does not make were dropped: {", ".join(gone[:12])}'
                                 f'{f" and {len(gone) - 12} more" if len(gone) > 12 else ""}')
        if not ok:
            n_calls = len(t['calls'])
            self._abort(t)
            if n_calls and not refused:
                why = {'timeout': 'ran past its time limit', 'exit': 'ended its process',
                       'protocol': 'broke the session protocol', 'superseded': 'was not closed'}.get(abnormal, 'raised')
                notes.append(f'the {t["label"]} {why}: its {n_calls} character call(s) were undone')
        changed = changed_ns(t['doc0'], self.doc) if ok else set()
        if ok and changed:
            if 'face' in changed:
                # a warning or None: the synthetic worlds warn on their own d2 above their pool p99; the real
                # backend returns None (no server scales a face back; a refusal is raised, never noted)
                fn = self.sim.face_note(self)
                if fn:
                    notes.append(fn)
            bv, bdoc, bscene = t['base']
            if self.doc is not bdoc and changed_ns(bdoc, self.doc):
                self.undo_stack = (self.undo_stack + [(bv, bdoc, bscene, t['label'])])[-MAX_UNDO:]
        n_adj = sum(1 for n, kw in t['prim_calls'] if n in SD.RELATIVE_FACE and kw.get('delta_mm')) if ok else 0
        n_add = sum(1 for n, kw in t['prim_calls'] if n in ADDING) if ok else 0
        if (n_adj or n_add) and t['repeat']:              # spec v2 S19: no skip; run it and say what added again
            kinds = (['adjust_*'] if n_adj else []) + (['add_light'] if n_add else [])
            what = ([f'{n_adj} face.adjust_* call{"s" if n_adj != 1 else ""} moved the face again'] if n_adj else []) + \
                   ([f'{n_add} env.add_light call{"s" if n_add != 1 else ""} added {"lights" if n_add != 1 else "a light"} '
                     f'again'] if n_add else [])
            notes.append(f'this cell is the same as the previous one, and {" and ".join(kinds)} '
                         f'{"adds" if len(kinds) == 1 else "add"} (set_* replaces): its {" and ".join(what)}; '
                         f'cg.doc.undo(cells=1) takes this run back')
        if ok and changed:                                # a failed cell or one that changed nothing keeps it
            self.last_change = ({'hash': t['hash'], 'version': self.version} if t['hash'] and (n_adj or n_add)
                                else None)
        if len(self.line) > LINE_KEEP + 1000:
            del self.line[:len(self.line) - LINE_KEEP]
        secs, parts = 0.0, []
        for ns in sorted(changed, key=lambda n: list(REDERIVE_S).index(n) if n in REDERIVE_S else 99):
            secs += REDERIVE_S.get(ns, 0.05)
            parts.append(ns)
        if 'face' in changed:
            present = {k[0].split('.')[0] for k in self.doc.slots}
            for dep, s in FACE_DEP.items():
                if dep in present and dep not in changed:
                    secs += s
                    parts.append(dep + ' (re-placed)')
        by_ns = collections.Counter(c.split('.')[0] for c in t['calls'])
        what = ', '.join(f'{k} {v}' for k, v in by_ns.items())
        n_calls = len(t['calls'])
        status = [f'{t["label"]} {"ok" if ok else ("refused" if refused else "failed")}']
        if n_calls and ok:
            status.append(f'{n_calls} call{"s" if n_calls != 1 else ""} logged ({what})')
        if parts:
            status.append(f're-derived {", ".join(parts)} in {secs:.1f} s')
        if t['render_s']:
            status.append(f'rendered in {t["render_s"]:.1f} s')
        if t['render_s'] or t['shown']:
            status.append(f'renders {self.used:g} of {self.budget} used')
        if t['n_notes_dropped']:
            notes.append(f'... and {t["n_notes_dropped"]} more notes')
        return {'notes': notes, 'status': '[' + '; '.join(status) + ']', 'shown': list(t['shown']),
                'changed': sorted(changed), 'refused': refused, 'ok': ok}

    # ------------------------------------------------------------------------------------------- submit
    def verify_replay(self):
        """Export, parse (literals only), replay in a fresh server, compare document and scene with the live ones.
        Returns (same, detail, text)."""
        text = self.export_text()
        live = self.doc.program(SD.CHAR_NS)
        try:
            calls = SD.parse_program(text)
        except (ValueError, SyntaxError) as e:
            return False, f'the canonical file does not parse ({e})', text
        if calls != live:
            return False, 'the parsed file differs from the document', text
        rebuild = getattr(self.sim, 'rebuild', None)
        if callable(rebuild):            # a real back end (BUILD_PLAN 1.2 edit 3): a fresh rebuild pair replays the file
            try:
                rb = rebuild(text)
            except Exception as e:
                return False, f'the rebuild failed ({type(e).__name__}: {str(e)[:200]})', text
            if rb.get('error'):
                return False, str(rb['error'])[:MAX_ERROR_CHARS], text
            if rb.get('program') != live:
                return False, 'the replayed document differs from the live document', text
            if rb.get('scene_key') != self.scene.key():
                return False, 'the replayed scene differs from the live scene', text
            dig = getattr(self.sim, 'digests', None)
            mine, theirs = (dig() if callable(dig) else None), rb.get('digests')
            if mine != theirs:
                keys = sorted(str(k) for k in set(mine or {}) | set(theirs or {})
                              if (mine or {}).get(k) != (theirs or {}).get(k))
                return False, f'the rebuilt scene differs from the live one in {", ".join(keys[:8])} (digests)', text
            return True, '', text
        fresh = Server(self.sim.fork(), budget=0, publish=False, replay=self.real)   # Sim2: replay=False, as in v3.3
        tok = fresh.attach('replay')
        fresh.begin('replay', client=tok)
        for i, (n, kw) in enumerate(calls):
            r = fresh.handle(n, kw, client=tok)
            if 'error' in r:
                fresh.end(False)
                return False, f'replay refused call {i + 1} ({n}): {r["error"]}', text
        fresh.end(True)
        if fresh.doc.program(SD.CHAR_NS) != live:
            return False, 'the replayed document differs from the live document', text
        if fresh.scene.key() != self.scene.key():
            return False, 'the replayed scene differs from the live scene', text
        return True, '', text

    def submit(self, library=None):
        """Control endpoint: end the episode. Kills the agent's processes, refuses every later call, exports the
        canonical file and checks that a fresh server rebuilds the same document and scene from it."""
        if self.tx is not None:
            self.end(False, abnormal='superseded')
        self._run_closers()
        self.closed = True
        if self.closer_failure is not None:        # this call's or an earlier one's: no submit returns after it
            raise self.closer_failure
        same, detail, text = self.verify_replay()
        n = len(self.doc.program(SD.CHAR_NS))
        return text, same, (f'submit: exported the character file ({n} calls); replayed it in a fresh session: '
                            f'{"document and scene identical" if same else "DIFFERENT: " + detail}; 5 final shots '
                            f'rendered (synthetic); episode over.')
