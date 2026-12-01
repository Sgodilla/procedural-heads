"""X1-real (P9, M1 exit 2 in PREREG_R3a draft 1 section 10): Sim2 against the real Blender scene server
over random R3a cell sequences, 0 unexplained mismatches. Phase-1 design note ruled by the coordinator, 17 Nov.

Three legs per sequence, state and digests only (never image bytes: GPU renders differ by up to 1 LSB between sessions,
ruled 17 Nov; the shot record's image-derived clip shares are left out for the same reason):
  A  Sim2 (make_example.Sim2 under the post-E7 rules, through the proto Server) and the real server (an Episode on a
     BlenderBackend built R3A_BUILT, mode 'agent', an R3aFaceAuthority) get the same calls. Compared per call: the reply
     (ok value or refusal text) and the call's notes; per cell: the end result (notes, status, shown, changed, ok);
     after each cell: Document.key(), Scene.key(), face_sum, versions, budget, images, checkpoints, undo depth.
     A diff is EXPLAINED only when a row of x1_expected/p9.json (final) matches it, each row a recompute of
     the real side's exact text or value where one can be computed; anything else is UNEXPLAINED. E17 has no matcher
     (on main both sides give the same text; a diff there is UNEXPLAINED). E09 drops the real S58 note only when the
     real side gives it (when neither side gives it there is no diff).
  B  W-8: after every cell that may move the face (a face call, undo, restore, the start), a second R3aFaceAuthority
     (cache cleared each time) evaluates canonical(doc, gen): W and the float32 rest equal the live ones. At the end
     a FRESH rebuild pair (a child process: python -I, its own authority, its own Blender worker, mode 'rebuild')
     replays the face load, the canonical file and the shot rows (env with the live light names, camera), and the 10
     backend.digests() keys plus the character program and scene key must equal the live ones (one box).
  C  The shot: at every live render the record is recomputed from the document (slots, view_dir, S58 white balance
     wb_of, S62 face_frac 'report', eps from eps_seed, n_lights_built, h3 zone) and S56 is checked (same held key ->
     same held frame; same view -> same camera, face edits between). The rebuild replays the last live record
     (shot.record) and renders it once: every record field equal except the replay-form fields (REPLAY_FORM).
  W-9: a refusal after call-time acceptance is UNEXPLAINED, except env at commit.
  Voids (review M1-M3): only a genuine infrastructure fault makes a sequence VOID: a WorkerInfraError
  kind or skin_library_missing / skin_library_unreadable in backend.infra_faults (INFRA_KINDS), an escaped
  WorkerInfraError, or the OS failing (IO_ERRNO_RE, MemoryError); a render_failed only when its worker detail names an
  allowed cause (RENDER_INFRA_RE: out of memory, a lost device, CUDA/driver, IO_ERRNOS; v2 final check SH1), else it
  is UNEXPLAINED ("real render fault"). A worker or env build fault is UNEXPLAINED ("real
  build fault"). A void keeps every diff recorded before the faulting call (unexplained_before_void; the report fails
  on any). The rebuild: an error is UNEXPLAINED unless its own text cites a genuine fault's ref (or the child died of an
  allowed cause). A start that does not commit ends the sequence: explained only as E04 with no UNEXPLAINED (the
  report caps these: 0 pool starts, at most 1 % person starts), else a failure. A screening run (not --counted) retries
  a refused person start on the studio rig (checks.start_env_fallback); a counted run never does, and
  the report fails a counted row that did and counts every fallback row as a person-start refusal, never a sequence
  (MU1). A void is re-drawn at the next index. A lane stops after 5 voids or harness exceptions in a row, above its
  void cap, or after 3 start refusals in a row (N1); each lane run writes start and end markers (SH2) and the parent
  exits 0 only when every lane did.
  S56 (MU2): the block's face edits are small (S56_DELTA_FRAC of the range) and the second is re-issued
  once at half its delta when the real side does not move the face, so every block moves the face (s56_block_moved).

Sequences: draw_plan(label, i, ctx) is a pure function: seeds from sha256 bytes (never crc32 or hash()), sorted
inputs, int-seeded random.Random. Starts: the pooled mean or one r3a_dev person (read-only; sha-checked). The R3a
view: the stand-in of design/primitives/r2/oracle_r2.py's R3a scope (zoom is out, ruled 17 Nov: F-1; P24c's library
view 'r3a' refuses it, and its tree proto/chargen_r3a is not on main yet, so both live servers keep 'full': X1 never
draws zoom and never reads lib/); the 23 controls the real server builds. Starts as P24c's r3a_start_face applies them.

  python3 -I -B scene_server/tests/x1real.py run --label dev1 --sequences 8 --out DIR --people DRAW/manifest.json \
      --pool-state START/pool_mean_state.json --template mh:<mh01> [--screening | --gate-person T,TS,R,RS
      --gate-pool T,TS,R,RS --pool-recipe-sha256 SHA] [--counted] [--deadline-s 950] [--lanes N|auto]
      [--box --template "$CHARGEN_BOX_TEMPLATE"  (refused when it is unset or differs; BLENDER_USER_RESOURCES set)]
  python3 -I -B scene_server/tests/x1real.py report --out DIR [DIR ...] [--counted --min-sequences N] [--floor-tool N]
  The box run: --counted --sequences 56; its report --counted --min-sequences 50 (--floor-s56 50).
Outputs (DIR): lane<k>.jsonl, one row per finished sequence, HDRI ids hashed (never written), stamped not_for_use;
lane<k>.markers.jsonl (each lane run's start and end: rows, voids, stop reason); lane<k>.log. Nothing is viewed; no
image file is read.
"""
import os
import sys

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):     # one BLAS thread (S55), before numpy
    os.environ[_k] = '1'
os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'

import argparse  # noqa: E402
import ast  # noqa: E402
import collections  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import uuid  # noqa: E402

TESTS = os.path.dirname(os.path.abspath(__file__))
# X1REAL_ROOT: the tree a hold runs against when the harness itself runs from a snapshot copy (hold.sh freezes the
# harness at queue time, so an edit in the worktree never reaches a hold that starts later)
ROOT = os.environ.get('X1REAL_ROOT') or os.path.dirname(os.path.dirname(TESTS))
SS = os.path.join(ROOT, 'scene_server')                      # procedural-heads/scene_server
PRIM_DIR = os.path.join(ROOT, 'design', 'primitives')
EXPECTED = os.path.join(SS, 'x1_expected', 'p9.json')
for _p in (SS, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

VERSION = 'x1real_v1'
SEED_DOMAIN = b'chargen x1real v1|'
NOT_FOR_USE = 'X1-real check records: never viewed, never handed out, never training data'
GPU_ENV = {'LD_LIBRARY_PATH': '/usr/lib/wsl/lib', 'OMP_NUM_THREADS': '2'}     # as r3a_render / R2h-a's laptop episodes
VIEWS = ('front', 'left34', 'right34', 'left90', 'right90')
CLOSE_PARTS = ('eyes', 'nose', 'mouth')
# the R3a view (stand-in: oracle_r2's R3a scope; P24c's library_view 'r3a' replaces it, with a subset assert)
SKIN_OPS = ('skin.set_texture', 'skin.set_tone', 'skin.set_tone_offset', 'skin.set_oiliness', 'skin.set_redness',
            'skin.set_detail')
EYES_OPS = ('eyes.set_sclera_brightness',)
ENV_OPS = ('env.set_hdri', 'env.add_light', 'env.remove_light', 'env.clear_lights', 'env.set_grey_world')
CAMERA_OPS = ('camera.set_view', 'camera.set_lens', 'camera.set_aperture', 'camera.set_framing',
              'camera.set_white_balance', 'camera.set_ev_offset')
STATE_OPS = ('doc.undo', 'doc.get', 'doc.show', 'doc.checkpoint', 'doc.restore', 'doc.export')
SESSION_OPS = ('render', 'show', 'find', 'budget')           # zoom: out of the R3a view (F-1)
PROBES = ('eyes.set_pupil_diameter', 'render:close', 'face.adjust:unbuilt', 'face.start_from', 'face.mix_region',
          'face.fit_measured', 'env.set_hdri:unknown', 'doc.get:face')
NS_WEIGHTS = (('face', 35), ('skin', 20), ('camera', 20), ('env', 15), ('eyes', 10))
CELL_WEIGHTS = (('edit', 45), ('render', 15), ('undo', 8), ('checkpoint', 6), ('fail', 6), ('repeat', 4),
                ('state', 5), ('probe', 3), ('twin', 8))
REPLAY_FORM = ('render_s', 'resolved', 'replayed', 'metered', 'mode', 'clipped_share', 'face_clipped_share')
FACE_MOVERS = ('doc.undo', 'doc.restore')
COMMIT_NOTE = 'the cell was undone at commit: '
D2_NOTE_RE = re.compile(r'face: prior d2 \d+(?:\.\d+)? is above the pool p99 27\.7 \(warning\)')


D_ROOT = '/data/chargen_data'                               # D: (an external drive): real data stays on it
# The laptop test (the coordinator): D: is a MOUNT at /data on the laptop. An R3a box has a plain folder
# /data/chargen_data/server_env/ (the staged HDRI manifest's link, PE.HDRI_MANIFEST_DIR), so /data existing is no
# test.
LAPTOP_MOUNT = '/data'


def laptop_d():
    """True on the laptop: LAPTOP_MOUNT is a mount point (os.path.ismount), never merely a folder."""
    return os.path.ismount(LAPTOP_MOUNT)


def on_d(path):
    """COMMON_RULES addendum 1: a folder that may hold real data is under /data/ and on D:'s device (a folder not made
    yet: its nearest existing parent's device)."""
    try:
        rp = os.path.realpath(path)
        q = rp
        while not os.path.exists(q):
            q = os.path.dirname(q)
        return laptop_d() and rp.startswith('/data/') and os.stat(q).st_dev == os.stat(D_ROOT).st_dev
    except (OSError, TypeError, ValueError):
        return False


def placement_problems(args):
    """Where real data may go. The laptop: every folder on D: (addendum 1). A rented box (--box): no D: there, so
    no D: rule; --box on the laptop (laptop_d(): /data is a mount) is refused; a box's plain /data folder passes."""
    if getattr(args, 'box', False):
        return ['--box on the laptop (/data is a mount): the laptop keeps real data on D:'] \
            if laptop_d() else []
    where = [('--out', args.out), ('the work folder', args.work), ('TMPDIR', tempfile.gettempdir()),
             ('CHARGEN_SESSION_BASE', os.environ.get('CHARGEN_SESSION_BASE') or '')]
    if os.environ.get('CHARGEN_DETAIL_LOG'):                  # review N4: the backend's details (worker log tails)
        where.append(('CHARGEN_DETAIL_LOG', os.environ['CHARGEN_DETAIL_LOG']))
    return [f'{what} is not a folder on D: (real dev face states and renders stay on D:)'
            for what, path in where if not on_d(path)]


def box_problems(args):
    """A rented box runs exactly the R3a boxes' environment (the coordinator's ruling, L1a patch 5): the job's
    CHARGEN_BOX_TEMPLATE is the template (--template "$CHARGEN_BOX_TEMPLATE"), refused when it is unset; the box's
    Blender profile is the job's BLENDER_USER_RESOURCES (the converter), refused when it is unset."""
    if not getattr(args, 'box', False):
        return []
    tpl = os.environ.get('CHARGEN_BOX_TEMPLATE') or ''
    out = []
    if not tpl:
        out.append('--box: CHARGEN_BOX_TEMPLATE is unset (the R3a box job sets it)')
    elif args.template != tpl:
        out.append('--box: --template is not the job\'s CHARGEN_BOX_TEMPLATE')
    if not os.environ.get('BLENDER_USER_RESOURCES'):
        out.append('--box: BLENDER_USER_RESOURCES is unset (the R3a box job sets the converter\'s profile)')
    return out


def expected_problems():
    """Review S6: a counted run needs the final closed list (no DRAFT status, no PENDING row)."""
    with open(EXPECTED, encoding='utf-8') as f:
        d = json.load(f)
    out = []
    if 'DRAFT' in str(d.get('status')) or 'FINAL' not in str(d.get('status')):
        out.append('the closed list x1_expected/p9.json is not FINAL')
    out += [f'{r.get("id")} is PENDING' for r in d.get('rows', ()) if 'PENDING' in json.dumps(r)]
    return out


_PROV = {}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


CODE_SHA_ROOTS = ('scene_server', 'runner', 'design/primitives/proto', 'design/primitives/serverlib',
                  'design/primitives/e2_face', 'mh_env', 'mh_trial/blender', 'mh_hair2', 'mh_character')
PROV_EXTRA = ('design/primitives/api.json', 'design/primitives/cheatsheet.txt')      # v2 final check SH3
_MOD_SHA = {}


def module_map():
    """v2 final check SH3: {path relative to ROOT: sha256} of every module this process loaded from under ROOT (each
    sys.modules entry's __file__; Sim2's make_example and dsl too). A path the label hook would block is never opened
    (skipped). Hashes are cached by (path, size, mtime)."""
    import runner.r3a_render as RR
    root = os.path.realpath(ROOT) + os.sep
    out = {}
    for m in list(sys.modules.values()):
        fn = getattr(m, '__file__', None)
        if not isinstance(fn, str):
            continue
        p = os.path.realpath(fn)
        if not p.startswith(root) or RR.label_kind(p) or not os.path.isfile(p):
            continue
        try:
            st = os.stat(p)
            key = (p, st.st_size, st.st_mtime_ns)
            if key not in _MOD_SHA:
                _MOD_SHA[key] = file_sha256(p)
            out[os.path.relpath(p, ROOT)] = _MOD_SHA[key]
        except OSError:                          # gone or unreadable since it loaded: a value no clean row has
            out[os.path.relpath(p, ROOT)] = 'unreadable'
    return dict(sorted(out.items()))


def provenance():
    """Review S6: what produced a row: this file's and the closed list's sha256, a sha256 over the server code (the
    .py files under CODE_SHA_ROOTS, by relative path; on a box without git too), api.json's and the cheatsheet's
    sha256 (SH3), the git HEAD and a dirty flag (None without git). Once per process (each row also carries
    module_map(): every module loaded from under ROOT). A path the label hook would block (r3a_render.label_kind:
    label and quarantine paths, R-1) is never opened, nor a folder under one descended: skipped and counted
    (code_files_skipped)."""
    if _PROV:
        return dict(_PROV)
    mods()
    import runner.r3a_render as RR
    rows = []
    skipped = 0
    for r in CODE_SHA_ROOTS:
        top = os.path.join(ROOT, r)
        for dp, dns, fns in os.walk(top):
            keep = sorted(d for d in dns if d != '__pycache__')
            skipped += sum(1 for d in keep if RR.label_kind(os.path.join(dp, d) + '/'))
            dns[:] = [d for d in keep if not RR.label_kind(os.path.join(dp, d) + '/')]
            for fn in sorted(fns):
                if fn.endswith('.py'):
                    p = os.path.join(dp, fn)
                    if RR.label_kind(p):
                        skipped += 1
                        continue
                    rows.append(f'{file_sha256(p)}  {os.path.relpath(p, ROOT)}\n')
    head = dirty = None
    try:
        env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
        r = subprocess.run(['git', '-C', ROOT, 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=60,
                           env=env)
        if r.returncode == 0:
            head = r.stdout.strip()
            s = subprocess.run(['git', '-C', ROOT, 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True, timeout=120, env=env)
            dirty = bool(s.stdout.strip()) if s.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    extra = {r: (file_sha256(os.path.join(ROOT, r)) if os.path.isfile(os.path.join(ROOT, r)) else None)
             for r in PROV_EXTRA}
    _PROV.update({'x1real_sha256': file_sha256(os.path.abspath(__file__)), 'p9_json_sha256': file_sha256(EXPECTED),
                  'code_sha256': hashlib.sha256(''.join(rows).encode()).hexdigest(), 'code_files': len(rows),
                  'code_files_skipped': skipped, 'extra_sha256': extra,
                  'head': head, 'dirty': dirty})
    return dict(_PROV)


GEN_TEST_ID_RE = re.compile(r'(?<![0-9A-Za-z])gen0[0-4][0-9](?![0-9])')


def draw_problems(mfst):
    """Review S8: the people come only from the R3a dev draw (manifest kind 'r3a_dev'), never a test or eval id."""
    out = []
    if not isinstance(mfst, dict) or mfst.get('kind') != 'r3a_dev':
        out.append('the draw is not an r3a_dev draw (manifest kind)')
    ids = [str(r.get('person_id')) for r in (mfst.get('people') or ()) if isinstance(r, dict)] \
        if isinstance(mfst, dict) else []
    if any(GEN_TEST_ID_RE.search(i) for i in ids):
        out.append('the draw holds a gen000-gen049 id')
    if not ids:
        out.append('the draw has no people')
    return out


class X1Error(RuntimeError):
    """The harness refuses (bad inputs, a missing pin): nothing is counted."""


# An OSError with one of these errnos inside a real-side call is the drive or the OS failing (EIO, ENOMEM, ENODEV,
# ENOSPC, ESTALE: D: is an external USB drive on 9p; ENOMEM when memory is committed by other holds), not a Sim2-vs-real
# mismatch: the sequence is VOID (counted, capped at 5 %), never a pass. Narrowed in review M1 (6 and 16 dropped).
IO_ERRNOS = (5, 12, 19, 28, 116)
IO_ERRNO_RE = re.compile(r'^[^:]*: OSError: \[Errno (' + '|'.join(map(str, IO_ERRNOS)) + r')\] ')
# Review M1: the backend.infra_faults kinds that are genuine infrastructure: the worker's InfraFault kinds
# (WorkerInfraError: GPU out of memory, the renderer failing) and the skin library being missing or unreadable. The
# kinds 'worker' and 'env' are a real build fault: UNEXPLAINED.
INFRA_KINDS = frozenset(('gpu_oom', 'render_failed', 'skin_library_missing', 'skin_library_unreadable'))
# v2 final check SH1: render_failed is the worker's catch-all for a RuntimeError of the render operator,
# so it voids only when its worker detail names an infrastructure cause: out of memory, a lost device or a CUDA/driver
# error, or an IO errno of IO_ERRNOS; any other render_failed is UNEXPLAINED ("real render fault").
RENDER_INFRA_RE = re.compile(
    r'out of memory|cannot allocate memory|failed to allocate|device (?:was |is )?lost|device_lost|\bcuda|\bnvidia|'
    r'\bdriver\b|\[errno (?:' + '|'.join(map(str, IO_ERRNOS)) + r')\]|input/output error|no such device|'
    r'no space left on device|stale file handle', re.I)
# Review M2: a rebuild child that exits rc != 0 is UNEXPLAINED unless its stderr tail's LAST exception line (v2 final
# check N3) is one of these causes.
CHILD_INFRA_RE = re.compile(r'(?:[A-Za-z_]\w*\.)*(MemoryError|OSError: \[Errno (?:' + '|'.join(map(str, IO_ERRNOS)) +
                            r')\])')
EXC_LINE_RE = re.compile(r'(?:[A-Za-z_]\w*\.)*[A-Za-z_]\w*(?:Error|Exception|Exit|Interrupt)(?::|$)')
START_PERSON_CAP = 0.01                    # review M3: explained person-start refusals, share of sequences
S56_DELTA_FRAC = (0.05, 0.15)              # MU2: the S56 block's face edits, a share of the per-call range
START_REFUSALS_IN_A_ROW = 3                # v2 final check N1: a lane stops after this many start refusals in a row
LANE_STOPS_OK = ('quota', 'deadline')      # v2 final check SH2: the only stop reasons a report accepts
DIGEST_KEYS = ('face', 'face_W', 'face_rest32', 'gen', 'mask_source', 'materials', 'meshes', 'parts', 'spec_keys',
               'tint_attrs')               # backend.digests() with R3A_BUILT (skin built; no placed_mix key)
DIGEST_NOT_NONE = ('face_W', 'face_rest32', 'materials', 'meshes', 'parts')      # review N3
CONSECUTIVE_VOIDS = 5                      # review S5: a lane stops after this many voids in a row


class Void(RuntimeError):
    """An infrastructure fault: the sequence is void (re-drawn at the next index), never a pass or a mismatch."""

    def __init__(self, msg, kind='void'):
        super().__init__(msg)
        self.kind = str(kind)[:60]


class StartRefused(RuntimeError):
    """The start document did not commit (review M3): the sequence ends; explained only as E04 with no UNEXPLAINED."""

    def __init__(self, kind, explained):
        super().__init__(f'the {kind} start did not commit')
        self.kind, self.explained = kind, bool(explained)


def infra_exception_kind(e):
    """The void kind of an exception that escaped a sequence, or None (then it is UNEXPLAINED): an escaped
    WorkerInfraError, an OSError of IO_ERRNOS (never PermissionError: a blocked label open is never a void), or
    MemoryError."""
    B = mods()['B']
    if isinstance(e, B.WorkerInfraError):
        if e.kind == 'render_failed' and not render_infra_cause(f'{e} {e.detail}'):
            return None                          # v2 final check SH1: not an allowed cause
        return f'infra:{e.kind}'
    if isinstance(e, MemoryError):
        return 'memory'
    if isinstance(e, OSError) and not isinstance(e, PermissionError) and e.errno in IO_ERRNOS:
        return f'os_errno:{e.errno}'
    return None


def render_infra_cause(text):
    """SH1: True when a render_failed's worker detail names an allowed infrastructure cause (RENDER_INFRA_RE)."""
    return bool(RENDER_INFRA_RE.search(str(text or '')))


def fault_text(f, details=None):
    """An infra_faults entry's worker detail: its own 'infra_text' (a rebuild's, carried out of the child) or the
    backend Details item its ref names (detail and worker_detail); '' when neither is there."""
    if f.get('infra_text') is not None:
        return str(f['infra_text'])
    for it in (getattr(details, 'items', None) or ()):
        if it.get('ref') == f.get('ref'):
            return f'{it.get("detail", "")} {it.get("worker_detail", "")}'
    return ''


def genuine_fault(f, details=None):
    """M1 and SH1: an infra_faults entry that voids: an INFRA_KINDS kind; a render_failed only with an allowed cause."""
    k = f.get('kind')
    if k not in INFRA_KINDS:
        return False
    return k != 'render_failed' or render_infra_cause(fault_text(f, details))


def with_infra_text(faults, details):
    """A backend's infra_faults with each render_failed entry's worker detail attached (the rebuild child's, so the
    parent can classify them, SH1)."""
    out = []
    for f in faults:
        f = dict(f)
        if f.get('kind') == 'render_failed':
            f['infra_text'] = fault_text(f, details)[:3000]
        out.append(f)
    return out


def ref_pattern(text):
    """A refusal that the backend builds as f'{text} (ref d<N>)' (Details.add's refs; _worker_refusal), whole. Review
    S1: the ref is 'd' plus digits. Episode.end keeps 300 characters of it: a longer text cannot be matched whole."""
    if len(text) + len(' (ref d999999)') > 300:
        raise X1Error('a ref-carrying refusal text longer than Episode.end keeps (300): no exact matcher')
    return re.escape(text) + r' \(ref d[0-9]+\)'


# ============================================================================================== seeds and the plan
def seq_seed(label, i):
    """The sequence's seed: the first 8 bytes of sha256(domain | label | i), big-endian (never crc32 or hash())."""
    return int.from_bytes(hashlib.sha256(SEED_DOMAIN + str(label).encode('utf-8') + b'|' + str(int(i)).encode())
                          .digest()[:8], 'big')


def sub_seed(seed, name):
    return int.from_bytes(hashlib.sha256(SEED_DOMAIN + str(int(seed)).encode() + b'|' + name.encode('utf-8'))
                          .digest()[:8], 'big')


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False, default=str)


def plan_sha256(plan):
    return hashlib.sha256(canon(plan).encode('utf-8')).hexdigest()


def _r(x, n=3):
    return round(float(x), n)


def _pick(rng, weighted):
    tot = sum(w for _k, w in weighted)
    x = rng.random() * tot
    for k, w in weighted:
        x -= w
        if x < 0:
            return k
    return weighted[-1][0]


def _float(rng, lo, hi, out_p=0.10, bound_p=0.10):
    """70 %+ uniform in the api range, bound_p at a bound, out_p outside it (the proto clamps with a note)."""
    u = rng.random()
    if u < out_p:
        span = (hi - lo) * rng.uniform(0.05, 0.5)
        return _r(hi + span if rng.random() < 0.5 else lo - span)
    if u < out_p + bound_p:
        return _r(hi if rng.random() < 0.5 else lo)
    return _r(rng.uniform(lo, hi))


class Planner:
    """Draws one sequence (draw_plan). ctx: {'controls': sorted built adjust features, 'unbuilt': sorted others,
    'hdri_ids': sorted manifest ids, 'people': sorted person ids, 'pool_ok': bool, 'band': (lo, hi, pitch, margin),
    'ranges': {call: {arg: spec}} (proto LANG), 'rig_lights': [names]}."""

    def __init__(self, label, i, ctx):
        self.ctx = ctx
        self.seed = seq_seed(label, i)
        self.rng = random.Random(self.seed)
        self.lights = list(ctx.get('rig_lights') or ())
        self.checkpoints = []
        self.n_light = 0
        self.n_cp = 0
        self.prev = None

    # ---- one call per namespace
    def A(self, call):
        return self.ctx['ranges'][call]

    def face(self, big=False):
        rng = self.rng
        f = rng.choice(self.ctx['controls'])
        R = float(self.A('face.adjust_' + f)['delta_mm']['range'][1])
        u = rng.random()
        if big or u < 0.08:
            d = rng.choice((-1, 1)) * R * rng.uniform(0.7, 1.0)
        elif u < 0.16:
            d = rng.choice((-1, 1)) * R * rng.uniform(1.1, 2.0)          # outside the per-call range: clamped
        elif u < 0.26:
            d = rng.choice((-1, 1)) * R * rng.uniform(0.3, 0.7)
        else:
            d = rng.uniform(-0.25, 0.25) * R
        out = [('face.adjust_' + f, {'delta_mm': _r(d)})]
        if rng.random() < 0.08:                                            # push the summed edit past +-R
            s = 1 if d >= 0 else -1
            out.append(('face.adjust_' + f, {'delta_mm': _r(s * R * rng.uniform(0.6, 1.0))}))
        return out

    def skin(self):
        rng = self.rng
        op = rng.choice(SKIN_OPS)
        A = self.A(op)
        if op == 'skin.set_texture':
            lo, hi = A['index']['range']
            v = rng.randint(int(lo), int(hi)) if rng.random() > 0.08 else int(hi) + rng.randint(1, 20)
            return [(op, {'index': v})]
        if op == 'skin.set_tone':
            return [(op, {'tone': rng.choice(A['tone']['range'])})]
        if op == 'skin.set_redness':
            return [(op, {'region': rng.choice(A['region']['range']), 'share': _float(rng, *A['share']['range'])})]
        kw = {}
        for k in sorted(A):
            if rng.random() < 0.8 or not kw:
                kw[k] = _float(rng, *A[k]['range'])
        return [(op, kw)]

    def eyes(self):
        return [('eyes.set_sclera_brightness', {'gain': _float(self.rng, *self.A('eyes.set_sclera_brightness')
                                                                ['gain']['range'])})]

    def hdri(self):
        return self.rng.choice(self.ctx['hdri_ids'])

    def light(self):
        rng = self.rng
        A = self.A('env.add_light')
        kw = {'kind': rng.choice(A['kind']['range']),
              'azimuth_deg': _float(rng, *A['azimuth_deg']['range'], out_p=0.03),
              'elevation_deg': _float(rng, *A['elevation_deg']['range'], out_p=0.03),
              'distance_m': _r(rng.uniform(0.6, 3.0)) if rng.random() < 0.8 else _float(rng, *A['distance_m']['range']),
              'size_m': _r(rng.uniform(0.1, 1.2)) if rng.random() < 0.8 else _float(rng, *A['size_m']['range']),
              'power_w': _r(10 ** rng.uniform(0.0, 2.7))}
        u = rng.random()
        if u < 0.20:
            kw['colour_k'] = _r(rng.uniform(2200.0, 9000.0))
        elif u < 0.30:
            kw['gel_rgb'] = [_r(rng.uniform(0.3, 1.8)) for _ in range(3)]
        elif u < 0.35:                                                     # one colour only: refused at commit
            kw['colour_k'] = _r(rng.uniform(2200.0, 9000.0))
            kw['gel_rgb'] = [_r(rng.uniform(0.3, 1.5)) for _ in range(3)]
        elif u < 0.40:
            kw['colour_from'] = 'hdri_mean'
        if rng.random() < 0.15:
            kw['reference_k'] = _r(rng.uniform(3000.0, 9000.0))
        if rng.random() < 0.7:
            self.n_light += 1
            kw['name'] = f'xl{self.n_light}'
            self.lights.append(kw['name'])
        return kw

    def env(self):
        rng = self.rng
        op = _pick(rng, (('env.set_hdri', 25), ('env.set_grey_world', 10), ('env.add_light', 35),
                         ('env.remove_light', 18), ('env.clear_lights', 5)))
        if op == 'env.set_hdri':
            A = self.A(op)
            kw = {'hdri_id': self.hdri()}
            if rng.random() < 0.8:
                kw['rotation_deg'] = _float(rng, *A['rotation_deg']['range'], out_p=0.05)
            if rng.random() < 0.6:
                kw['strength'] = _float(rng, *A['strength']['range'])
            return [(op, kw)]
        if op == 'env.set_grey_world':
            A = self.A(op)
            kw = {'level': _float(rng, *A['level']['range'])}
            if rng.random() < 0.5:
                kw['rgb'] = [_r(rng.uniform(0.2, 0.9)) for _ in range(3)]
            return [(op, kw)]
        if op == 'env.add_light':
            return [(op, self.light())]
        if op == 'env.remove_light':
            if self.lights and rng.random() < 0.85:
                return [(op, {'name': rng.choice(sorted(self.lights))})]
            return [(op, {'name': 'x1_no_such_light'})]
        return [(op, {})]

    def view_angles(self, safe=False):
        """(yaw, pitch): mostly clear; the registered band and its margin hit on purpose unless safe."""
        rng = self.rng
        lo, hi, pm, mg = self.ctx['band']
        u = rng.random()
        if safe or u < 0.55:
            return _r(rng.uniform(-(lo - mg) + 1.0, (lo - mg) - 1.0)), _r(rng.uniform(-12.0, 12.0))
        s = rng.choice((-1, 1))
        if u < 0.70:                                                       # in the band
            return _r(s * rng.uniform(lo, hi)), _r(rng.uniform(-pm, pm))
        if u < 0.82:                                                       # in its margin
            return _r(s * rng.choice((rng.uniform(lo - mg, lo), rng.uniform(hi, hi + mg)))), _r(rng.uniform(-pm, pm))
        return _r(rng.uniform(-95.0, 95.0)), _r(rng.uniform(-30.0, 30.0))

    def camera(self, safe=False):
        rng = self.rng
        op = rng.choice(CAMERA_OPS)
        A = self.A(op)
        if op == 'camera.set_view':
            y, p = self.view_angles(safe)
            kw = {'yaw_deg': y, 'pitch_deg': p}
            if rng.random() < 0.3:
                kw['roll_deg'] = _float(rng, *A['roll_deg']['range'], out_p=0.05)
            return [(op, kw)]
        if op == 'camera.set_white_balance':
            u = rng.random()
            if u < 0.2:
                kw = {'kelvin': 'scene'}
            elif u < 0.6:
                kw = {'kelvin': _r(rng.uniform(3000.0, 9000.0))}
            else:
                kw = {'kelvin': _r(10 ** rng.uniform(math_log10(1800.0), math_log10(50000.0)))}
            if rng.random() < 0.4:
                kw['tint_offset'] = _float(rng, *A['tint_offset']['range'])
            return [(op, kw)]
        if op == 'camera.set_aperture':
            kw = {'fstop': _float(rng, *A['fstop']['range'])}
            if rng.random() < 0.4:
                kw['dof'] = rng.random() < 0.5
            return [(op, kw)]
        kw = {}
        for k in sorted(A):
            if rng.random() < 0.7 or not kw:
                kw[k] = _float(rng, *A[k]['range'])
        return [(op, kw)]

    def edit_calls(self, n=None, safe_camera=False):
        rng = self.rng
        n = n or rng.randint(1, 6)
        out = []
        while len(out) < n:
            ns = _pick(rng, NS_WEIGHTS)
            out += (self.camera(safe_camera) if ns == 'camera' else getattr(self, ns)())
        return out[:max(n, 1)] if len(out) > n + 1 else out

    def render(self, views=None, tier=None):
        rng = self.rng
        if views is None:
            k = 1 if rng.random() < 0.7 else 2
            views = sorted(rng.sample(VIEWS, k), key=VIEWS.index)
        tier = tier or ('P0' if rng.random() < 0.8 else 'P1')
        return ('render', {'views': list(views), 'tier': tier})

    def probe(self):
        rng = self.rng
        p = rng.choice(PROBES)
        if p == 'eyes.set_pupil_diameter':
            return [(p, {'diameter_mm': 4.0})]
        if p == 'render:close':
            return [('render', {'views': [f'close:{rng.choice(CLOSE_PARTS)}'], 'tier': 'P0'})]
        if p == 'face.adjust:unbuilt':
            f = rng.choice(self.ctx['unbuilt'])
            return [('face.adjust_' + f, {'delta_mm': _r(rng.uniform(-1.0, 1.0))})]
        if p == 'face.start_from':
            return [(p, {})]
        if p == 'face.mix_region':
            return [(p, {'region': rng.choice(('nose', 'jaw', 'mouth')), 'preset': '$preset', 'share': 0.5})]
        if p == 'face.fit_measured':
            return [(p, {})]
        if p == 'env.set_hdri:unknown':
            return [('env.set_hdri', {'hdri_id': 'x1_not_a_manifest_id'})]
        return [('doc.get', {'call': 'face.adjust_' + rng.choice(self.ctx['controls'])})]

    def state(self):
        rng = self.rng
        u = rng.random()
        if u < 0.25:
            return [('doc.get', {'call': rng.choice(('camera.set_view', 'camera.set_white_balance', 'skin.set_tone',
                                                     'skin.set_texture', 'eyes.set_sclera_brightness',
                                                     'skin.set_tone_offset', 'env.set_grey_world'))})]
        if u < 0.45:
            return [('doc.show', {'domain': rng.choice(('face_edits', 'skin', 'eyes'))})]
        if u < 0.65:
            return [('doc.export', {})]
        if u < 0.80:
            return [('find', {'kind': 'hdri', 'query': rng.choice(('', 'studio', 'outdoor', 'night', 'sky'))})]
        return [('budget', {})]

    # ---- cells
    def cell(self, kind):
        rng = self.rng
        if kind == 'edit':
            return {'kind': kind, 'calls': self.edit_calls(), 'ok': True}
        if kind == 'twin':          # env and camera in a random order, then a render (S58: a pure function of the doc)
            calls = self.env() + self.camera(safe=True) + (self.camera(safe=True) if rng.random() < 0.5 else [])
            rng.shuffle(calls)
            return {'kind': kind, 'calls': calls + [self.render(['front'])], 'ok': True}
        if kind == 'render':
            calls = [self.render()]
            if rng.random() < 0.3:
                calls.append(('show', {'images': '$last'}))
            return {'kind': kind, 'calls': calls, 'ok': True}
        if kind == 'undo':
            return {'kind': kind, 'calls': [('doc.undo', {'cells': rng.choice((1, 1, 1, 2, 3, 40))})], 'ok': True}
        if kind == 'checkpoint':
            if self.checkpoints and rng.random() < 0.5:
                nm = rng.choice(sorted(self.checkpoints)) if rng.random() < 0.85 else 'x1_no_such_checkpoint'
                return {'kind': kind, 'calls': [('doc.restore', {'name': nm})], 'ok': True}
            self.n_cp += 1
            self.checkpoints.append(f'cp{self.n_cp}')
            return {'kind': kind, 'calls': [('doc.checkpoint', {'name': f'cp{self.n_cp}'})], 'ok': True}
        if kind == 'fail':
            return {'kind': kind, 'calls': self.edit_calls(), 'ok': False}
        if kind == 'repeat' and self.prev is not None:
            return {'kind': kind, 'calls': copy.deepcopy(self.prev['calls']), 'ok': True}
        if kind == 'state':
            return {'kind': kind, 'calls': self.state(), 'ok': True}
        if kind == 'probe':
            return {'kind': kind, 'calls': self.probe(), 'ok': True}
        return {'kind': 'edit', 'calls': self.edit_calls(), 'ok': True}

    def s56(self):
        """S56: a camera cell, a face edit, a render, a face edit, the same view again (held frame unmoved). MU2
       : the block's face edits are small (s56_face: inside the guard), so the face moves between the
        two renders; run_cells re-issues the second at half its delta when the real side still refuses it."""
        return [{'kind': 's56', 'role': 'camera', 'calls': self.camera(safe=True), 'ok': True},
                {'kind': 's56', 'role': 'edit1', 'calls': self.s56_face(), 'ok': True},
                {'kind': 's56', 'role': 'render1', 'calls': [self.render(['front'], 'P0')], 'ok': True},
                {'kind': 's56', 'role': 'edit2', 'calls': self.s56_face(), 'ok': True},
                {'kind': 's56', 'role': 'render2', 'calls': [self.render(['front'], 'P0')], 'ok': True}]

    def s56_face(self):
        """One small face edit (MU2): S56_DELTA_FRAC of the control's per-call range, either sign."""
        rng = self.rng
        f = rng.choice(self.ctx['controls'])
        R = float(self.A('face.adjust_' + f)['delta_mm']['range'][1])
        d = rng.choice((-1, 1)) * R * rng.uniform(*S56_DELTA_FRAC)
        return [('face.adjust_' + f, {'delta_mm': _r(d)})]

    def draw(self):
        rng, ctx = self.rng, self.ctx
        people = list(ctx.get('people') or ())
        pool = bool(ctx.get('pool_ok'))
        if not people and not pool:
            raise X1Error('no start face: neither the pooled mean nor any person may be used')
        if pool and (not people or rng.random() < 0.5):
            start = {'kind': 'pool', 'face': ctx['pool_id']}
        else:
            start = {'kind': 'person', 'face': rng.choice(people)}
        start['start_seed'] = sub_seed(self.seed, 'start') % (2 ** 31)
        start['occlusion'] = ({'top_strength': _r(rng.random()), 'bottom_strength': _r(rng.random())}
                              if rng.random() < 0.2 else None)
        budget = 3 if rng.random() < 0.08 else 400
        n = rng.randint(4, 12)
        cells = []
        at = rng.randint(0, n)
        for k in range(n):
            if k == at:
                cells += self.s56()
            c = self.cell(_pick(rng, CELL_WEIGHTS))
            if c['kind'] in ('edit', 'twin', 'render'):
                self.prev = c
            cells.append(c)
        if at == n:
            cells += self.s56()
        cells.append({'kind': 'final', 'calls': [('render', {'views': ['front'], 'tier': 'P0'})], 'ok': True})
        for k, c in enumerate(cells):
            c['label'] = f'cell {k + 1}'
            c['calls'] = [[nm, kw] for nm, kw in c['calls']]
            c['source'] = canon(c['calls'])
        return {'version': VERSION, 'seed': self.seed, 'start': start, 'budget': budget,
                'sim2_seed': sub_seed(self.seed, 'sim2') % (2 ** 31), 'cells': cells}


def math_log10(x):
    import math
    return math.log10(x)


def draw_plan(label, i, ctx):
    """The plan of sequence i of label: a pure function of (label, i, ctx)."""
    p = Planner(label, i, ctx).draw()
    p['label'], p['index'] = str(label), int(i)
    return p


# ============================================================================================== imports (lazy)
_M = {}


def mods():
    """backend, proto server, scene_doc, episode, prim camera/env/eyes, make_example, r3a faces/target, env_meter."""
    if _M:
        return _M
    import backend as B
    import server as S
    import scene_doc as SD
    import textguard
    import episode as EP
    from prim import camera as PC
    from prim import env as PE
    from prim import eyes as PEY
    if PRIM_DIR not in sys.path:
        sys.path.insert(0, PRIM_DIR)
    import make_example as ME
    import runner.r3a_faces as F
    import runner.r3a_target as T
    try:
        import env_meter
    except ImportError:
        sys.path.insert(0, os.path.join(ROOT, 'mh_env'))
        import env_meter
    _M.update(B=B, S=S, SD=SD, TG=textguard, EP=EP, PC=PC, PE=PE, PEY=PEY, ME=ME, F=F, T=T, EM=env_meter)
    return _M


def light_check_text():
    """worker.LIGHT_CHECK_TEXT, read from worker.py's source (the worker module imports bpy)."""
    with open(os.path.join(SS, 'worker.py'), 'rb') as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'LIGHT_CHECK_TEXT'
                                                for t in node.targets):
            return ast.literal_eval(node.value)
    raise X1Error('worker.py has no LIGHT_CHECK_TEXT')


def ranges():
    SD = mods()['SD']
    out = {}
    for n in ('face.adjust_' + f[len('face.adjust_'):] for f in SD.FACE_ADJUST):
        out[n] = SD.LANG.prims[n]
    for n in SKIN_OPS + EYES_OPS + ENV_OPS + CAMERA_OPS:
        out[n] = SD.LANG.prims[n]
    return json.loads(json.dumps(out))


def make_ctx(controls, hdri_ids, people, pool_ok, band):
    """The planner's inputs (sorted: the plan never depends on set or dict order)."""
    SD = mods()['SD']
    PE = mods()['PE']
    feats = sorted(n[len('face.adjust_'):] for n in SD.FACE_ADJUST)
    controls = sorted(controls)
    return {'controls': controls, 'unbuilt': [f for f in feats if f not in set(controls)],
            'hdri_ids': sorted(hdri_ids), 'people': sorted(people), 'pool_ok': bool(pool_ok),
            'pool_id': 'r3a_pool_mean', 'band': tuple(float(x) for x in band), 'ranges': ranges(),
            'rig_lights': sorted(kw['name'] for n, kw in PE.START_CALLS if n == 'env.add_light')}


def subset_problems():
    """The stand-in view against P24c's r3a library tree, once it is on main: [] or the calls the tree lacks."""
    tree = os.path.join(PRIM_DIR, 'proto', 'chargen_r3a')
    if not os.path.isdir(tree):
        return None                                      # not landed: the stand-in is the view
    text = []
    for dp, _dn, fn in os.walk(tree):
        for f in sorted(fn):
            if f.endswith('.py'):
                with open(os.path.join(dp, f), encoding='utf-8') as fh:
                    text.append(fh.read())
    blob = '\n'.join(text)
    out = []
    for n in SKIN_OPS + EYES_OPS + ENV_OPS + CAMERA_OPS + STATE_OPS + SESSION_OPS:
        short = n.split('.', 1)[-1]
        if short not in blob:
            out.append(n)
    return out


# ============================================================================================== HDRI scrub
class Scrub:
    """Every HDRI id replaced by <hdri:sha8> in anything written (never an id in a log or a message)."""

    def __init__(self, ids):
        ids = sorted({i for i in ids if isinstance(i, str) and i}, key=lambda s: (-len(s), s))
        self.ids = frozenset(ids)
        self.re = re.compile('|'.join(re.escape(i) for i in ids)) if ids else None

    def tag(self, i):
        return '<hdri:' + hashlib.sha256(i.encode('utf-8')).hexdigest()[:8] + '>'

    def text(self, s):
        if self.re is None or not isinstance(s, str):
            return s
        return self.re.sub(lambda m: self.tag(m.group(0)), s)

    def __call__(self, obj):
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, dict):
            return {self.text(k) if isinstance(k, str) else k: self(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self(v) for v in obj]
        return obj


# ============================================================================================== the two sides
class Side:
    """One server driven by the harness: a proto Server (Sim2) or an Episode's (real)."""

    def __init__(self, kind, server, tok, end_fn):
        self.kind, self.server, self.tok, self.end_fn = kind, server, tok, end_fn

    def begin(self, label, source=None):
        self.server.begin(label, client=self.tok, source=source)

    def handle(self, name, kw):
        return self.server.handle(name, copy.deepcopy(kw), client=self.tok)

    def notes(self):
        t = self.server.tx
        return list(t['notes']) if t is not None else []

    def mark(self):
        return self.server._mark()

    def rollback(self, m):
        self.server._rollback(m)

    def end(self, ok, abnormal=None):
        return self.end_fn(ok, abnormal)

    def state(self):
        s = self.server
        imgs = {k: (r.get('view'), r.get('tier'), r.get('version'), list(r.get('size') or ()), r.get('kind'))
                for k, r in s.images.items()}
        return {'doc_key': s.doc.key(), 'scene_key': s.scene.key(), 'face_sum': dict(s.doc.face_sum),
                'version': s.version, 'max_id': s.max_id, 'line': list(s.line), 'used_q': s._used_q,
                'budget': s.budget, 'images': imgs, 'n_render': s.n_render,
                'checkpoints': {k: v[0] for k, v in s.checkpoints.items()},
                'undo': [(u[0], u[3]) for u in s.undo_stack], 'n_logged': s.n_logged,
                'internal_errors': list(s.internal_errors)}


def sim2_class():
    ME = mods()['ME']
    if 'X1Sim2' in _M:
        return _M['X1Sim2']

    class X1Sim2(ME.Sim2):
        """Sim2 (post-E7 rules) with the real server's HDRI catalogue for env.set_hdri (catalogue('hdri'): the
        manifest ids, so the same ids land on both sides) and no references (the X1-real real server has none).
        find('hdri') stays Sim2's own (p3 row 2)."""
        hdri_ids = frozenset()

        def catalogue(self, kind):
            return self.hdri_ids if kind == 'hdri' else None

        def refs(self):
            return []

    _M['X1Sim2'] = X1Sim2
    return X1Sim2


def make_sim_side(plan, hdri_ids):
    M = mods()
    sim = sim2_class()(seed=plan['sim2_seed'], rules=M['ME'].SIM2_RULES_POST_E7)
    if sim.rules != M['ME'].SIM2_RULES_POST_E7:
        raise X1Error('Sim2 is not under the post-E7 rules')
    sim.hdri_ids = frozenset(hdri_ids)
    srv = M['S'].Server(sim, budget=plan['budget'], publish=False)
    tok = srv.attach('control')
    return Side('sim', srv, tok, srv.end)


def real_episode_class():
    """An Episode on a BlenderBackend built R3A_BUILT with an R3aFaceAuthority. P24c's Episode(built=, face=)
    builds the same backend; this class stays because the tests inject a fake worker's factory (start_worker), which
    Episode does not take. Inherits Episode's end (commit-time checks),
    begin, call and close; the proto Server publishes nothing (no image file is read)."""
    if 'RealEpisode' in _M:
        return _M['RealEpisode']
    M = mods()
    B, S, EP = M['B'], M['S'], M['EP']

    class RealEpisode(EP.Episode):
        def __init__(self, template, authority, built, budget=400, threads=2, device='GPU', nice=19, worker_env=None,
                     label='x1real', start_worker=None):
            self.label = label
            pins = B.pin_problems()
            if pins:
                raise B.unpinned_error(pins)
            self.unpinned = pins
            tpl = EP.parse_template(template) if isinstance(template, str) else dict(template)
            wargs = ['--device', device, '--lib', B.MH_LIB]
            if start_worker is None:                 # tests pass a fake worker's factory
                def start_worker():
                    return B.WorkerClient.start(threads=threads, nice=nice, env=worker_env, extra_args=wargs)
            t0 = time.time()
            self.worker = start_worker()
            self.timing = {'worker_start_s': round(time.time() - t0, 2)}
            self.backend = None
            try:
                self.worker.call('begin', episode=label)
                self.backend = B.BlenderBackend(worker=self.worker, template=tpl, mode='agent',
                                                worker_factory=start_worker, face=authority, built=built)
                probs = self.backend.self_test()
                if probs:
                    raise X1Error(f'the backend failed its self-test ({len(probs)} problems): '
                                  + '; '.join(str(p)[:160] for p in probs[:4]))
                t0 = time.time()
                self.template_info = self.backend.load_template()
                self.timing['template_s'] = round(time.time() - t0, 2)
            except BaseException:
                if self.backend is not None:
                    self.backend.close()
                else:
                    self.worker.close()
                raise
            self.server = S.Server(self.backend, budget=budget, publish=False)
            self.server.slot_session = None
            self.backend.bind(self.server)
            self._end = self.server.end
            self.server.end = self.end
            self.kernel = None
            self.tok = self.server.attach('control')
            self.closed = False
            self.start_info = None
            self.start_rows = []

        def trusted_load(self, face_id, sha256, occlusion=None):
            """The generator-only face load (and eye occlusion) in a generator-mode window, as P24c's trusted start
            op does (try/finally: the mode is 'agent' again whatever happens)."""
            b = self.backend
            b.mode = 'generator'
            try:
                out = b.load_face(face_id, M['F'].LIBRARY_NAME, sha256=sha256)
                if occlusion:
                    b.set_eye_occlusion(dict(occlusion))
                return out
            finally:
                b.mode = 'agent'

    _M['RealEpisode'] = RealEpisode
    return RealEpisode


# ============================================================================================== the matchers
class Ctx:
    """What the matchers read: the real side's backend and manifest, the Sim2 side, the second authority."""

    def __init__(self, real, sim, backend, fa2, scrub):
        self.real, self.sim, self.backend, self.fa2, self.scrub = real, sim, backend, fa2, scrub
        self.lct = light_check_text()


def _norm_reply(name, r):
    if name == 'render' and isinstance(r, dict) and isinstance(r.get('ok'), list):
        return dict(r, ok=[{k: v for k, v in x.items() if k != 'path'} for x in r['ok']])
    return r


def expected_face_refusal(cx, doc):
    """The text the real server's update_face gives for doc's face, recomputed with the second authority (cache
    cleared), or None when the face evaluates."""
    M = mods()
    B, FL = M['B'], M['B'].FL
    fa = cx.fa2
    fa._cache.clear()
    try:
        fa.evaluate(fa.canonical(doc, cx.backend.gen))
        return None
    except B.FaceGeometryError as e:
        return f'face: {e}; the call changed nothing'
    except B.PlacedFaceRefusal as e:
        return str(e)
    except FL.FaceLibraryError as e:
        return f'face: {e}; the call changed nothing'
    except Exception as e:                       # noqa: BLE001  (review M4: the server's internal-failure path, not
        return ('internal failure', type(e).__name__)    # a guard refusal: never a str, so never E12)


def expected_render_refusal(cx, views, slots):
    M = mods()
    B, PC = M['B'], M['PC']
    for v in views:
        if v not in B.VIEWS_M0 and not (isinstance(v, str) and v.startswith('match:')):
            return (f'render: view {str(v)[:64]!r} is not built yet on the real server (it renders '
                    f'{", ".join(B.VIEWS_M0)} and match:<ref id>; close: views come later)')
    cs = PC.slots_of(slots)
    for v in views:
        d = PC.view_dir(cs, v)
        try:
            PC.check_zone(d['yaw'], d['pitch'], 'agent', f'render: view {v}')
        except PC.CameraRefused as e:
            return str(e)
    return None


def classify_call(cx, name, kw, rr, sr, nr, ns, sim_doc_after, new_slot_kw, fixes=None):
    """[(row, detail)] for one call: row 'E..' (explained), 'UNEXPLAINED', or nothing when equal. fixes: the
    cell's note fixes (E09's dropped real notes, E10's Sim2 note -> real note), which classify_end applies to the
    cell's notes (the cell result repeats every call's notes)."""
    fixes = fixes if fixes is not None else {'real_drop': [], 'sim_map': []}
    M = mods()
    B, PC, PE, PEY, F, TG, S = M['B'], M['PC'], M['PE'], M['PEY'], M['F'], M['TG'], M['S']
    out = []
    er, es = 'error' in rr, 'error' in sr
    if er and es:
        if rr['error'] != sr['error']:
            if name == 'face.mix_region' and rr['error'] == B.mix_refusal_text():   # E16: every mix, its fixed text
                out.append(('E16', {'call': name, 'sim_refused': True}))
                return out
            out.append(('UNEXPLAINED', {'what': 'refusal texts differ', 'call': name, 'real': rr['error'],
                                        'sim': sr['error']}))
        return out
    if er and not es:
        t = rr['error']
        row = via = None
        if name in PEY.REFUSED_ROWS and t == PEY.PUPIL_REFUSAL:
            row = 'E01'
        elif name == 'env.add_light' and new_slot_kw is not None:
            try:
                B.mirror_add_light(new_slot_kw, cx.backend)
            except S.Refused as e:
                if str(e) == t:
                    row = 'E05'
        elif name == 'camera.set_view':
            cs = PC.slots_of(sim_doc_after.slots)
            try:
                PC.check_zone(cs['yaw_deg'], cs['pitch_deg'], 'agent', name)
            except PC.CameraRefused as e:
                if str(e) == t:
                    row = 'E06'
        elif name == 'render':
            exp = expected_render_refusal(cx, kw.get('views') or ['front'], sim_doc_after.slots)
            if exp == t:
                row = 'E08' if any(str(v).startswith('close:') for v in kw.get('views') or ()) else 'E07'
            elif exp is None:                    # E18: the env the cell set cannot be built (render-time materialize)
                try:
                    PE.spec_of(sim_doc_after.slots, cx.backend.hdri_manifest)
                    if re.fullmatch(ref_pattern('scene: ' + cx.lct[:300]), t):      # review S1: (ref d<N>)
                        row, via = 'E18', 'light_check'
                except PE.EnvRefused as e:
                    if t == e.agent_text:
                        row, via = 'E18', 'spec_of'
        elif name.startswith('face.adjust_') and name[len('face.adjust_'):] not in cx.fa2.controls():
            try:
                cx.fa2.check_call(name, kw)
            except S.Refused as e:
                if str(e) == t:
                    row = 'E14'
        elif name.startswith('face.adjust_'):
            exp = expected_face_refusal(cx, sim_doc_after)
            if isinstance(exp, str) and exp == t:            # review M4: the guard texts only, exactly
                row = 'E12'
        elif name == 'face.start_from' and t == f'face: {F.NO_START_TEXT}; the call changed nothing':
            row = 'E15'
        elif name == 'face.mix_region' and t == B.mix_refusal_text():      # review N2: the row's text
            row = 'E16'
        if row is None:
            out.append(('UNEXPLAINED', {'what': 'real refused, Sim2 accepted', 'call': name, 'real': t}))
        else:
            out.append((row, dict({'call': name}, **({'via': via} if via else {}))))
        return out
    if es and not er:
        out.append(('UNEXPLAINED', {'what': 'Sim2 refused, real accepted', 'call': name, 'sim': sr['error']}))
        return out
    # both accepted: the reply
    a, b = _norm_reply(name, rr), _norm_reply(name, sr)
    if a != b:
        row = None
        if name == 'env.set_hdri' and b.get('ok') is None and a.get('v') == b.get('v'):
            import wb_rule
            row_m = cx.backend.hdri_manifest.row(kw.get('hdri_id'))
            if row_m is not None and a.get('ok') == PE.set_hdri_result(row_m, wb_rule.valid_kelvin):
                row = 'E02'
        elif name == 'find' and kw.get('kind') == 'hdri' and a.get('v') == b.get('v'):
            q = kw.get('query', '')
            mx = getattr(S, 'MAX_STR', 64)
            ra = [[TG.clip(x[0], mx), TG.clip(x[1], 200)] for x in PE.find_hdri(cx.backend.hdri_manifest, q)[:8]]
            rs_ = [[TG.clip(x[0], mx), TG.clip(x[1], 200)] for x in (cx.sim.server.sim.find('hdri', q) or [])[:8]]
            if a.get('ok') == ra and b.get('ok') == rs_:
                row = 'E03'
        elif name == 'doc.export' and a.get('v') == b.get('v'):
            sd = cx.sim.server.doc.copy()
            sd.sums = True
            if a.get('ok') == M['SD'].export_text(sd) and b.get('ok') == M['SD'].export_text(cx.sim.server.doc):
                row = 'E11'
        elif name == 'doc.show' and kw.get('domain') == 'face_edits' and a.get('v') == b.get('v'):
            sd = cx.sim.server.doc             # review S3: both sides recomputed (real: sums; Sim2: the plain form)
            if a.get('ok') == show_face_edits(sd, True) and b.get('ok') == show_face_edits(sd, False):
                row = 'E11'
        if row is None:
            out.append(('UNEXPLAINED', {'what': 'replies differ', 'call': name, 'real': a, 'sim': b}))
        else:
            out.append((row, {'call': name}))
    # both accepted: the call's notes
    nr2, ns2 = list(nr), list(ns)
    if name == 'camera.set_white_balance':
        try:
            cs = PC.slots_of(sim_doc_after.slots)
            ref = PC.reference_k(PE.spec_of(sim_doc_after.slots, cx.backend.hdri_manifest))
            want = PC.wb_note(cs, ref)
        except Exception:                        # noqa: BLE001
            want = None
        if want is not None and want in nr2:
            nr2.remove(want)
            fixes['real_drop'].append(want)
            out.append(('E09', {'call': name}))
    box = S.BOX_WORDS
    for k, x in enumerate(ns2):
        if isinstance(x, str) and x.endswith(box) and x[:-len(box)] in nr2:
            ns2[k] = x[:-len(box)]
            fixes['sim_map'].append((x, ns2[k]))
            out.append(('E10', {'call': name}))
    if nr2 != ns2:
        out.append(('UNEXPLAINED', {'what': 'call notes differ', 'call': name, 'real': nr, 'sim': ns}))
    return out


def show_face_edits(doc, sums):
    """doc.show('face_edits') of doc's face as proto server._doc gives it, from a copy of the Sim2 document: sums=True
    is the real server's path (each sum as the agent's call, marked), sums=False the plain form Sim2 gives."""
    M = mods()
    SD, S = M['SD'], M['S']
    import dsl
    d = doc.copy()
    d.sums = bool(sums)
    recs = d.program(['face'])
    more = f'\n... and {len(recs) - 40} more face edits' if len(recs) > 40 else ''
    if not sums:
        return (dsl.dsl_text(recs[:40]) + more) or '(no face edits)'
    text = '\n'.join(
        dsl.dsl_text([(S._label(n, kw), {'delta_mm': kw['total_mm']})]) + S.SUM_MARK if n == SD.SET_DELTA
        else dsl.dsl_text([(n, kw)]) for n, kw in recs[:40])
    return (text + more) or '(no face edits)'


def classify_end(cx, er, es, commit_expect, fixes=None):
    """[(row, detail)] for a cell's end results. commit_expect: the expected commit note when the real side undid the
    cell at commit (computed before the Sim2 cell was ended), else None. fixes: the call-level E09/E10 note fixes
    (counted there, applied here once each)."""
    out = []
    nr, ns = list(er.get('notes') or ()), list(es.get('notes') or ())
    for x in (fixes or {}).get('real_drop', ()):
        if x in nr:
            nr.remove(x)
    for a, b in (fixes or {}).get('sim_map', ()):
        if a in ns:
            ns[ns.index(a)] = b
    if commit_expect is not None:
        if nr and nr[-1] is not None and isinstance(nr[-1], str) and nr[-1].startswith(COMMIT_NOTE):
            got = nr[-1]
            ok = bool(commit_expect.fullmatch(got)) if isinstance(commit_expect, re.Pattern) else \
                got == commit_expect
            if ok:
                nr = nr[:-1]                     # N4: a light-check pattern or spec_of's agent text
                out.append(('E04', {'via': 'light_check' if isinstance(commit_expect, re.Pattern) else 'spec_of'}))
            else:
                out.append(('UNEXPLAINED', {'what': 'commit-time undo text', 'real': got}))
                nr = nr[:-1]
        else:
            out.append(('UNEXPLAINED', {'what': 'commit-time undo without its note', 'real': nr}))
    k = [i for i, x in enumerate(ns) if isinstance(x, str) and D2_NOTE_RE.fullmatch(x)]
    for i in reversed(k):
        if cx.sim.server.sim.face_note(cx.sim.server) == ns[i]:
            del ns[i]
            out.append(('E13', {}))
    if nr != ns:
        out.append(('UNEXPLAINED', {'what': 'cell notes differ', 'real': er.get('notes'), 'sim': es.get('notes')}))
    for key in ('status', 'shown', 'changed', 'refused', 'ok'):
        if er.get(key) != es.get(key):
            out.append(('UNEXPLAINED', {'what': f'cell {key} differs', 'real': er.get(key), 'sim': es.get(key)}))
    return out


def commit_expectation(cx):
    """The note the real Episode.end writes when the commit-time materialize refuses this cell's document (the Sim2
    side's open cell holds the same document): spec_of's agent text, or (the worker's mh_env light check) a pattern
    of LIGHT_CHECK_TEXT with its ref."""
    M = mods()
    PE = M['PE']
    try:
        PE.spec_of(cx.sim.server.doc.slots, cx.backend.hdri_manifest)
    except PE.EnvRefused as e:
        return f'{COMMIT_NOTE}{str(e.agent_text)[:300]}'
    return re.compile(re.escape(COMMIT_NOTE) + ref_pattern('scene: ' + cx.lct[:300]))      # review S1: (ref d<N>)


def compare_state(rs, ss):
    a, b = rs.state(), ss.state()
    diff = sorted(k for k in a if a[k] != b.get(k))
    return [('UNEXPLAINED', {'what': 'state differs after the cell', 'keys': diff})] if diff else []


# ============================================================================================== the live shot checks (C)
def subkeys(a, b):
    """The keys whose values differ between two dicts (one level; nested dicts as key.sub)."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return [] if a == b else ['(value)']
    out = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if x != y:
            out += ([f'{k}.{q}' for q in subkeys(x, y)] if isinstance(x, dict) and isinstance(y, dict) else [k])
    return out


def framing(camera, tier, other_tier):
    """S56's comparable camera: the worker sets dof.use from the slots AND the tier (off at P0), so across tiers DOF
    use is not framing (review N1: dropped only when the two tiers differ); everything else (location, rotation, lens,
    sensor, shift, clip, focus, spec, distance) is."""
    if not isinstance(camera, dict) or tier == other_tier:
        return camera
    c = json.loads(json.dumps(camera))
    if isinstance(c.get('dof'), dict):
        c['dof'].pop('use', None)
    return c


class ShotChecks:
    """C on the live side: each new record recomputed from the document at the render; S56 across renders."""

    def __init__(self):
        self.prev = None                         # (held_key, held, view, camera, face_moved_since)
        self.face_moved = False
        self.n = collections.Counter()
        self.last = None

    def face_changed(self):
        self.face_moved = True

    def check(self, cx, real_server, new_ids):
        M = mods()
        PC, PE, EM = M['PC'], M['PE'], M['EM']
        out = []
        doc = real_server.doc
        cs = PC.slots_of(doc.slots)
        env = PE.spec_of(doc.slots, cx.backend.hdri_manifest)
        hk = PC.held_key(cs, env)
        first = True
        for iid in new_ids:
            rec = real_server.images[iid]
            sh = rec.get('shot') or {}
            v = rec['view']
            bad = []
            if sh.get('slots') != cs:
                bad.append('slots')
            if sh.get('view_dir') != PC.view_dir(cs, v):
                bad.append('view_dir')
            wb = PC.wb_of(cs, PC.reference_k(env))
            if sh.get('wb') != wb or sh.get('kelvin_applied') != wb['kelvin_applied']:
                bad.append('wb (S58)')
            if not (sh.get('face_frac_applied') == sh.get('face_frac_asked') == float(cs['face_frac'])):
                bad.append('face_frac (S62 report)')
            if (sh.get('bust_edge') or {}).get('raised'):
                bad.append('bust_edge raised')
            if sh.get('eps') is not None:
                seed = PC.eps_seed(sh['view_dir'], env)
                if float(sh['eps']) != float(EM.draw_eps(random.Random(seed))):
                    bad.append('eps')
                self.n['eps'] += 1
            if sh.get('n_lights_built') != len(env['lights']):
                bad.append('n_lights_built')
            h3 = sh.get('h3') or {}
            if h3.get('zone') not in ('clear', 'margin') or sh.get('mode') != 'agent':
                bad.append('h3')
            if first:
                if self.prev is not None and self.prev[0] == hk:
                    if sh.get('held') != self.prev[1]:
                        bad.append('held (S56)')
                    if v == self.prev[2]:
                        ca = framing(sh.get('camera'), sh.get('tier'), self.prev[5])
                        cb = framing(self.prev[3], self.prev[5], sh.get('tier'))
                        if ca != cb or sh.get('camera10') != self.prev[4]:
                            bad.append('camera (S56): ' + ','.join(subkeys(ca, cb) or ['camera10']))
                    if sh.get('resolved'):
                        bad.append('resolved again under the same held key')
                    if self.face_moved and v == self.prev[2]:
                        self.n['s56'] += 1
                elif not sh.get('resolved'):
                    bad.append('not resolved after the held key changed')
            self.n['records'] += 1
            if bad:
                out.append(('UNEXPLAINED', {'what': 'live shot record', 'view': v, 'fields': bad}))
            if first:
                self.prev = (hk, sh.get('held'), v, sh.get('camera'), sh.get('camera10'), sh.get('tier'))
                self.face_moved = False
                first = False
            self.last = iid
        return out


# ============================================================================================== one sequence
def jn(x):
    return json.loads(json.dumps(x, sort_keys=True, default=str))


def resolve_kw(kw, side, cx):
    """Placeholders: '$last' (the last render id of the Sim2 side), '$preset' (the first preset). None: drop it."""
    kw = copy.deepcopy(kw)
    for k, v in list(kw.items()):
        if v == '$last':
            ids = sorted((i for i in side.server.images if re.fullmatch(r'r\d+', i)), key=lambda s: int(s[1:]))
            if not ids:
                return None
            kw[k] = ids[-1]
        elif v == '$preset':
            kw[k] = sorted(cx.fa2.presets())[0]
    return kw


class Sequence:
    def __init__(self, plan, cfg, cx_factory, start_fallback=False):
        self.plan, self.cfg = plan, cfg
        # the studio-rig fallback for a person start (ruled 17 Nov: screening runs only, so smoke1 counts how often it
        # would be needed; a counted run takes none: a start P24c's apply_start refuses is a person-start refusal)
        self.start_fallback = bool(start_fallback)
        self.fallback_explained = None               # the first attempt's explained, when the fallback ran
        self.final_shot = False
        self.events = collections.Counter()
        self.unexplained = []
        self.coverage = collections.Counter()
        self.checks = collections.Counter()
        self.shots = ShotChecks()
        self.cx_factory = cx_factory
        self.timing = {}
        self.settled = 0                             # UNEXPLAINED before the call in progress (review M1: per call); a
        #                                              void never hides them (unexplained_before_void)
        self.n_faults = 0                            # backend.infra_faults entries already looked at
        self.final_shot = False                      # the final cell's real render made a record (the camera leg)

    def faults(self, faults, where, before, details=None):
        """The backend's new infra_faults (review M1): a 'worker' or 'env' build fault is UNEXPLAINED ("real build
        fault"), as is a render_failed whose worker detail (details: the backend's Details) names no allowed cause
        ("real render fault", SH1); a genuine fault (genuine_fault) voids the sequence, keeping every diff recorded
        before `before` (the faulting call's own refusal is the fault's) plus the faults recorded here."""
        new = list(faults[self.n_faults:])
        self.n_faults = len(faults)
        build = [f for f in new if not genuine_fault(f, details)]
        for f in build:
            what = 'real render fault' if f.get('kind') == 'render_failed' else 'real build fault'
            self.record([('UNEXPLAINED', {'what': what, 'kind': str(f.get('kind'))[:32], 'ref': f.get('ref')})],
                        where)
        genuine = [f for f in new if genuine_fault(f, details)]
        if genuine:
            self.settled = before + len(build)
            k = genuine[-1].get('kind')
            raise Void(f'infrastructure fault ({k}) in {where}', kind=f'infra:{k}')

    def record(self, evs, where):
        for row, det in evs:
            self.events[row] += 1
            if row in ('E04', 'E18') and isinstance(det, dict) and det.get('via'):
                self.checks[f'{row.lower()}_{det["via"]}'] += 1          # v2 final check N4: light check / spec_of
            if row == 'UNEXPLAINED' and len(self.unexplained) < 20:
                self.unexplained.append(dict(det, where=where))

    def cell(self, cx, rs, ss, cell, label=None):
        label = label or cell['label']
        rs.begin(label, cell.get('source'))
        ss.begin(label, cell.get('source'))
        refused = False
        face_cell = False
        fixes = {'real_drop': [], 'sim_map': []}
        for name, kw in cell['calls']:
            kw = resolve_kw(kw, ss, cx)
            if kw is None:
                continue
            self.settled = self.events['UNEXPLAINED']        # review M1: per call
            nr0, ns0 = len(rs.notes()), len(ss.notes())
            mr, ms = rs.mark(), ss.mark()
            ids0 = set(rs.server.images)
            slots0 = dict(ss.server.doc.slots)
            ie0 = len(rs.server.internal_errors)
            rr = rs.handle(name, kw)
            for x in rs.server.internal_errors[ie0:]:
                m = IO_ERRNO_RE.match(x)
                if m:
                    raise Void(f'real-side I/O error (errno {m.group(1)}) in {name}', kind=f'os_errno:{m.group(1)}')
            sr = ss.handle(name, kw)
            nr, ns = rs.notes()[nr0:], ss.notes()[ns0:]
            new_kw = None
            if name == 'env.add_light' and 'error' not in sr:
                new = [v for k, v in ss.server.doc.slots.items() if k[0] == name and slots0.get(k) != v]
                new_kw = dict(new[0]) if len(new) == 1 else None
            evs = classify_call(cx, name, kw, rr, sr, nr, ns, ss.server.doc, new_kw, fixes)
            self.record(evs, f'{label}: {name}')
            er, es = 'error' in rr, 'error' in sr
            self.coverage[(name if not name.startswith('face.adjust_') else 'face.adjust_*',
                           'refused' if er else 'accepted')] += 1
            if er and not es:
                ss.rollback(ms)
            elif es and not er:
                rs.rollback(mr)
            if not er and name == 'render':
                new_ids = sorted(set(rs.server.images) - ids0, key=lambda s: int(s[1:]))
                self.record(self.shots.check(cx, rs.server, new_ids), f'{label}: render')
            if not er and (name.startswith('face.') or name in FACE_MOVERS):
                face_cell = True
                if name.startswith('face.'):     # W-8 after every face call (jobs_v4 X1-real)
                    self.check_w(cx, rs, f'{label}: {name}')
            # a refused call's own refusal is the fault's; an accepted call's diffs all stand (review M1)
            self.faults(cx.backend.infra_faults, f'{label}: {name}', self.settled if er else self.events['UNEXPLAINED'],
                        getattr(cx.backend, 'details', None))
            if er or es:
                refused = True
                break
        before_end = self.events['UNEXPLAINED']
        commit = None
        if cell['ok'] and not refused:
            res_r = rs.end(True)
            if not res_r.get('ok'):
                commit = commit_expectation(cx)
                res_s = ss.end(False, 'refused')
            else:
                res_s = ss.end(True)
        else:
            res_r, res_s = rs.end(False), ss.end(False)
        self.record(classify_end(cx, res_r, res_s, commit, fixes), f'{label}: end')
        self.record(compare_state(rs, ss), f'{label}: state')
        self.settled = self.events['UNEXPLAINED']            # v2 final check N2: after the end and state diffs
        if commit is not None:
            self.checks['commit_undo'] += 1
        moved = bool(res_r.get('ok')) and 'face' in (res_r.get('changed') or ())
        if moved:
            self.shots.face_changed()
        if moved or (face_cell and not cell['ok']) or any(n in FACE_MOVERS for n, _ in cell['calls']):
            self.check_w(cx, rs, label)
        # the commit: when the real side undid the cell at commit, its end diffs are the fault's (as a call's refusal)
        self.faults(cx.backend.infra_faults, f'{label}: commit',
                    before_end if commit is not None else self.events['UNEXPLAINED'],
                    getattr(cx.backend, 'details', None))
        self.settled = self.events['UNEXPLAINED']
        return res_r

    def start_cell(self, cx, rs, ss, cell):
        """A start cell: (end result, explained). A start that does not commit is explained only when the cell gave an
        E04 (the commit-time env refusal) and no UNEXPLAINED; otherwise, when no diff says why, it is UNEXPLAINED."""
        u0, e0 = self.events['UNEXPLAINED'], self.events['E04']
        r = self.cell(cx, rs, ss, cell)
        if r.get('ok'):
            return r, True
        explained = self.events['UNEXPLAINED'] == u0 and self.events['E04'] > e0
        if not explained and self.events['UNEXPLAINED'] == u0:
            self.record([('UNEXPLAINED', {'what': 'the start did not commit (not an explained E04)'})], cell['label'])
        return r, explained

    def check_w(self, cx, rs, label):
        """W-8: the live W and float32 rest against the second authority's evaluation of canonical(doc, gen)."""
        b = cx.backend
        try:
            b.update_face()
        except Exception as e:                   # noqa: BLE001  (the live face no longer evaluates: W-9)
            self.record([('UNEXPLAINED', {'what': f'live face does not evaluate: {type(e).__name__}'})], label)
            return
        fa = cx.fa2
        fa._cache.clear()
        ev = fa.evaluate(fa.canonical(rs.server.doc, b.gen))
        self.checks['w8'] += 1
        if (ev.w_digest, ev.key) != (b.live.w_digest, b.live.key):
            self.record([('UNEXPLAINED', {'what': 'canonical W or rest differs from the live face (W-8)'})], label)

    def start(self, cx, rs, ss, real_ep):
        """The trusted start (P24c's r3a_start_face, runner/scene_proc.py): the face load (generator window), then
        the start rows in one aligned cell; the undo floor on both sides (apply_start's, Episode.start's body). The
        rows are P24c's: a pooled-mean start's are Episode.start_calls(start_seed, task, [], built); a person start's
        are its released rows exactly (character_rows + env_rows + camera_rows of ref1; no draw and no default row)."""
        M = mods()
        EP, T = M['EP'], M['T']
        st = self.plan['start']
        fid = st['face']
        ent = self.cfg['faces'][fid]
        real_ep.trusted_load(fid, ent['sha256'], st.get('occlusion'))
        setup, char, cam = [], [], []
        if st['kind'] == 'person':
            rec = self.cfg['targets'][fid]
            shot = next(s for s in rec['shots'] if s.get('ref') == 'ref1')
            char = [(r['name'], r['args']) for r in T.character_rows(rec)]
            cam = [(r['name'], r['args']) for r in T.camera_rows(shot)]
            setup = char + [(r['name'], r['args']) for r in T.env_rows(rec['env']['record'])] + cam
        task = f'x1real/{self.plan["label"]}/{self.plan["index"]}'
        if st['kind'] == 'person':
            rows = list(setup)                   # P24c: START_SOURCES['person'], the released rows as they are
        else:
            rows, _rec = EP.start_calls(st['start_seed'], task, setup, built=real_ep.backend.built)
        cell = {'label': 'start', 'calls': [[n, kw] for n, kw in rows], 'ok': True, 'source': None}
        r, explained = self.start_cell(cx, rs, ss, cell)
        if not r.get('ok') and st['kind'] == 'person' and self.start_fallback:
            self.checks['start_env_fallback'] += 1
            self.fallback_explained = explained      # MU1: the report counts the row as this person-start refusal
            # (screening runs only; P24c itself refuses such a start) the person's own rows in their order (character,
            # env, camera) with the studio rig's 4 rows as the env: without env rows start_calls would put the rig
            # LAST, after camera.set_white_balance, which then finds no world (a start document R3a never builds)
            rows = char + M['PE'].start_calls() + cam
            cell = {'label': 'start (studio rig)', 'calls': [[n, kw] for n, kw in rows], 'ok': True, 'source': None}
            r, explained2 = self.start_cell(cx, rs, ss, cell)
            explained = explained and explained2
        if not r.get('ok'):                      # review M3: never a void; a failure unless an explained E04
            raise StartRefused(st['kind'], explained)
        rs.server.undo_stack = []
        ss.server.undo_stack = []
        real_ep.start_info = {'n_calls': len(rows)}
        self.check_w(cx, rs, 'start')

    def run(self, real_ep, rs, ss, fa2, scrub):
        cx = Ctx(rs, ss, real_ep.backend, fa2, scrub)
        t0 = time.time()
        self.start(cx, rs, ss, real_ep)
        self.timing['start_s'] = round(time.time() - t0, 2)
        t0 = time.time()
        self.run_cells(cx, rs, ss)
        self.timing['cells_s'] = round(time.time() - t0, 2)
        self.checks['s56'] += self.shots.n['s56']
        self.checks['shot_records'] += self.shots.n['records']
        self.checks['eps'] += self.shots.n['eps']
        text = self.end_checks(rs, ss)
        return cx, text

    def run_cells(self, cx, rs, ss):
        """The plan's cells in order. The final cell and the S56 block's renders get the harness's budget top-up (both
        sides alike, never an agent's); final_shot says whether the final render made a record (the camera leg's
        shot). MU2: when the S56 block's second face edit does not move the real face, it is re-issued
        once with half its delta (a fixed function of the plan); checks.s56_block_moved says whether it moved."""
        self.final_shot = False
        for c in self.plan['cells']:
            r0 = self.shots.n['records']
            if c['kind'] == 'final' or c.get('role') in ('render1', 'render2'):
                need = 1
                for srv in (rs.server, ss.server):
                    if srv._used_q + need > srv.budget * 4:
                        srv.budget += 1                  # the harness tops up both sides alike (never an agent's)
            res = self.cell(cx, rs, ss, c)
            if c.get('role') == 'edit2':
                moved = face_moved(res)
                if not moved:
                    half = s56_half(c)
                    if half is not None:
                        self.checks['s56_retry'] += 1
                        moved = face_moved(self.cell(cx, rs, ss, half))
                if moved:
                    self.checks['s56_block_moved'] += 1
            if c['kind'] == 'final':
                self.final_shot = self.shots.n['records'] > r0

    def end_checks(self, rs, ss):
        """After the cells: Sim2's own replay (its fresh server), the real canonical file's parse check and both
        sides' internal errors. Returns the real canonical file."""
        same, detail, _ = ss.server.verify_replay()
        self.checks['sim2_replay'] += 1
        if not same:
            self.record([('UNEXPLAINED', {'what': 'Sim2 replay', 'detail': detail})], 'end')
        SD = mods()['SD']
        text = rs.server.export_text()
        if SD.parse_program(text) != rs.server.doc.program(SD.CHAR_NS):
            self.record([('UNEXPLAINED', {'what': 'the real canonical file does not parse to its program'})], 'end')
        for side in (rs, ss):
            if side.server.internal_errors:
                self.record([('UNEXPLAINED', {'what': f'{side.kind} internal errors',
                                              'n': len(side.server.internal_errors),
                                              'texts': list(side.server.internal_errors[:3])})], 'end')
        self.settled = self.events['UNEXPLAINED']
        return text


def face_moved(res):
    """A cell's real end result moved the face (committed, with 'face' in its changed parts)."""
    return bool((res or {}).get('ok')) and 'face' in ((res or {}).get('changed') or ())


def s56_half(c):
    """MU2: the S56 block's second face edit re-issued once with half its delta (its label marked), or None when
    the cell is not one face.adjust_* call."""
    calls = c.get('calls') or ()
    if len(calls) != 1 or not str(calls[0][0]).startswith('face.adjust_'):
        return None
    name, kw = calls[0]
    kw = dict(kw, delta_mm=_r(float(kw['delta_mm']) / 2))
    out = {'kind': 's56', 'role': 'edit2_half', 'calls': [[name, kw]], 'ok': True, 'label': f'{c["label"]} (half)'}
    out['source'] = canon(out['calls'])
    return out


def shot_rows(doc):
    """The env (world, then the lights by counter with their live names) and camera rows of the live document: the
    rebuild's shot rows (the canonical file holds the character only)."""
    M = mods()
    PE = M['PE']
    world = [(k[0], dict(v)) for k, v in sorted(doc.slots.items(), key=lambda kv: repr(kv[0]))
             if k[0] in ('env.set_hdri', 'env.set_grey_world')]
    lights = []
    for k in sorted((k for k in doc.slots if k[0] == 'env.add_light'), key=PE._seq):
        kw = dict(doc.slots[k])
        kw['name'] = PE.light_name(k, kw)
        lights.append(('env.add_light', kw))
    return [[n, kw] for n, kw in world + lights + [tuple(x) for x in doc.program(['camera'])]]


def grab_details(seq, ep, row):
    """The backend's hidden details (worker log tails, exception texts) for every '(ref dN)' the row's unexplained
    diffs quote: runner-side, into the row on D: (scrubbed with the row), never into a message."""
    refs = set(re.findall(r'\(ref (d[0-9]+)\)', json.dumps(seq.unexplained)))
    items = [dict(it, detail=str(it.get('detail'))[-1500:], worker_detail=str(it.get('worker_detail', ''))[-1500:])
             for it in getattr(ep.backend.details, 'items', ()) if it.get('ref') in refs]
    if items:
        row['details'] = items[:4]


def rebuild_payload(cfg, real_ep, text, last_rec):
    b = real_ep.backend
    return {'faces': cfg['faces'], 'gates': cfg.get('gates'), 'screening': cfg['screening'],
            'template': cfg['template'], 'device': cfg['device'], 'threads': cfg['threads'], 'nice': cfg['nice'],
            'built': sorted(b.built), 'gen': jn(b.gen), 'text': text, 'shot_rows': jn(shot_rows(real_ep.server.doc)),
            'record': jn(last_rec['shot']) if last_rec else None, 'tier': last_rec['tier'] if last_rec else None,
            'view': last_rec['view'] if last_rec else None}


def compare_rebuild(seq, live, rb, last_rec):
    """B and the rebuild half of C."""
    if rb.get('error'):
        seq.record([('UNEXPLAINED', {'what': 'rebuild refused', 'detail': rb['error'],
                                     'stderr_tail': rb.get('stderr_tail')})], 'rebuild')
        return
    if rb.get('pid') == os.getpid():
        seq.record([('UNEXPLAINED', {'what': 'the rebuild ran in the live process'})], 'rebuild')
    if rb.get('pins'):
        seq.record([('UNEXPLAINED', {'what': 'the rebuild process is unpinned'})], 'rebuild')
    seq.checks['rebuild'] += 1
    for k in ('program', 'scene_key'):
        if live[k] != rb.get(k):
            seq.record([('UNEXPLAINED', {'what': f'rebuild {k} differs'})], 'rebuild')
    dl, dr = live['digests'], rb.get('digests') or {}
    keys = sorted(k for k in set(dl) | set(dr) if dl.get(k) != dr.get(k))
    if keys:
        seq.record([('UNEXPLAINED', {'what': 'rebuild digests differ', 'keys': keys})], 'rebuild')
    for side, d in (('live', dl), ('rebuild', dr)):          # review N3: the whole key set, and no empty digest
        if sorted(d) != sorted(DIGEST_KEYS):
            seq.record([('UNEXPLAINED', {'what': f'{side} digest keys are not the R3a set',
                                         'keys': sorted(set(d) ^ set(DIGEST_KEYS))})], 'rebuild')
        empty = [k for k in DIGEST_NOT_NONE if d.get(k) is None]
        if empty:
            seq.record([('UNEXPLAINED', {'what': f'{side} digests empty', 'keys': empty})], 'rebuild')
    seq.checks['digest_keys'] = len(dl)
    if last_rec is None:
        seq.checks['camera_leg_skipped'] += 1
        return
    if rb.get('shot_error'):
        seq.record([('UNEXPLAINED', {'what': 'camera leg refused', 'detail': rb['shot_error']})], 'rebuild')
        return
    a, b = jn(last_rec['shot']), rb.get('shot') or {}
    diff = []
    for k in sorted(set(a) | set(b)):
        if k in REPLAY_FORM:
            continue
        x, y = a.get(k), b.get(k)
        if k == 'h3':
            x = {kk: vv for kk, vv in (x or {}).items() if kk != 'mode'}
            y = {kk: vv for kk, vv in (y or {}).items() if kk != 'mode'}
        if x != y:
            if k == 'parts' and subkeys(x, y) == ['camera']:
                seq.record([('E19', {})], 'rebuild')   # the rebuild's camera spec carries the replay record (S68)
                continue
            diff.append(k)
    seq.checks['camera_leg'] += 1
    if diff:
        sub = {k: subkeys(a.get(k), b.get(k)) for k in diff if isinstance(a.get(k), dict)}
        vals = {k: [a.get(k), b.get(k)] for k in diff if k in ('face_px_box',)}
        seq.record([('UNEXPLAINED', {'what': 'rebuilt shot record differs', 'fields': diff, 'subkeys': sub,
                                     'values': vals})], 'rebuild')


# ============================================================================================== the rebuild child
def make_authority(faces, gates_cfg, screening):
    M = mods()
    F = M['F']
    gates = None
    if gates_cfg:
        import runner.r3a_gate as GATE
        gates = {k: GATE.Gate(*v) for k, v in gates_cfg.items()}
    return F.authority_class()(faces, gates=gates, screening=bool(screening) and gates is None)


def rebuild_core(q, start_worker):
    """The rebuild pair's work (rebuild_child's; tests call it with a fake worker): a fresh authority, a worker from
    start_worker(), mode 'rebuild'. Replays the face load, the eye occlusion (REPLAY_CALLS), the canonical file and
    the shot rows in one cell; digests; then the camera leg (shot.record of the last live record, one render).
    Returns {'program', 'scene_key', 'digests', 'shot' | 'shot_error', 'pid', 'pins', 'evaluated', 'infra_faults',
    'blocked_label_opens'}, or with 'error' (review M2: the whole body; an escaped WorkerInfraError also gives
    'infra_cause')."""
    import runner.r3a_render as RR
    M = mods()
    B = M['B']
    nb0 = len(RR.BLOCKED)
    out = {'pid': os.getpid(), 'pins': B.pin_problems(), 'label_hook': bool(getattr(RR.install_hook, 'done', False))}
    t0 = time.time()
    try:
        _rebuild_body(q, start_worker, out, t0, M)
    except Exception as e:                       # noqa: BLE001  (review M2: never a crash, never a silent void)
        out['error'] = f'rebuild {type(e).__name__}: {str(e)[:300]}'
        kind = infra_exception_kind(e)
        if kind:
            out['infra_cause'] = kind
    finally:
        out['blocked_label_opens'] = len(RR.BLOCKED) - nb0
        out['seconds'] = round(time.time() - t0, 2)
        try:
            out['modules'] = module_map()                   # SH3: what the rebuild ran
        except Exception as e:                  # noqa: BLE001  (rebuild_core never raises)
            out['modules_error'] = type(e).__name__
    return out


def _rebuild_body(q, start_worker, out, t0, M):
    """rebuild_core's work; fills `out` (so the faults seen so far survive an exception)."""
    B, S, SD, EP, PEY = M['B'], M['S'], M['SD'], M['EP'], M['PEY']
    fa = make_authority(q['faces'], q.get('gates'), q['screening'])
    tpl = EP.parse_template(q['template']) if isinstance(q['template'], str) else dict(q['template'])
    worker = start_worker()
    b = None
    try:
        worker.call('begin', episode='rebuild')
        gen = dict(q['gen'])
        occ = gen.pop(PEY.GEN_KEY, None)
        ref = gen.pop('load_face', None)
        b = B.BlenderBackend(worker=worker, face=fa, mode='rebuild', template=tpl, built=q['built'], gen=gen)
        b.load_template()
        out['template_s'] = round(time.time() - t0, 2)
        fresh = S.Server(b, budget=0, publish=False, replay=True)
        b.bind(fresh)
        n0 = fa.n_eval
        if ref:
            b.load_face(ref['id'], ref['library'], sha256=ref['sha256'], replay=True)
        tok = fresh.attach('replay')
        fresh.begin('replay', client=tok)
        calls = []
        if occ is not None:
            calls.append((PEY.OCC_CALL, dict(occ)))
        calls += SD.parse_program(q['text']) + [(n, kw) for n, kw in q['shot_rows']]
        for i, (n, kw) in enumerate(calls):
            r = fresh.handle(n, kw, client=tok)
            if 'error' in r:
                fresh.end(False)
                out['error'] = f'replay refused call {i + 1} ({n}): {r["error"]}'
                break
        if 'error' not in out:
            fresh.end(True)
            b.update_face()
            out['program'] = jn(fresh.doc.program(SD.CHAR_NS))
            out['scene_key'] = jn(fresh.scene.key())
            out['digests'] = jn(b.digests())
            out['evaluated'] = fa.n_eval - n0
            if q.get('record'):
                try:
                    b.replay_shot(q['record'])
                    got = b.render([q['view']], q['tier'], server=fresh)
                    out['shot'] = jn(got[0]['shot'])
                except S.Refused as e:
                    out['shot_error'] = str(e)
    finally:
        if b is not None:
            out['infra_faults'] = with_infra_text(b.infra_faults, b.details)  # also when the body raised (M2; SH1)
            b.close()
        else:
            worker.close()
    return out


def rebuild_child(inp, outp):
    """A FRESH rebuild pair in this process (python -I): rebuild_core with a real Blender worker."""
    import runner.r3a_render as RR
    RR.install_hook()
    B = mods()['B']
    with open(inp, encoding='utf-8') as f:
        q = json.load(f)
    env = dict(GPU_ENV) if q['device'] == 'GPU' else None

    def start_worker():
        return B.WorkerClient.start(threads=q['threads'], nice=q['nice'], env=env,
                                    extra_args=['--device', q['device'], '--lib', B.MH_LIB])
    out = rebuild_core(q, start_worker)
    with open(outp, 'w', encoding='utf-8') as f:
        json.dump(out, f, sort_keys=True)


def run_child(payload, work, timeout=900):
    """The rebuild child; on any exit of this process (SIGTERM: SystemExit) the child gets SIGTERM first, so its
    finally closes its Blender worker (a worker runs in its own session)."""
    d = tempfile.mkdtemp(prefix='x1rb-', dir=work)
    p = None
    try:
        inp, outp, errp = os.path.join(d, 'in.json'), os.path.join(d, 'out.json'), os.path.join(d, 'err.txt')
        with open(inp, 'w', encoding='utf-8') as f:
            json.dump(payload, f, sort_keys=True)
        with open(errp, 'wb') as ef:
            p = subprocess.Popen([sys.executable, '-I', '-B', os.path.abspath(__file__), 'rebuild-child', inp, outp],
                                 stdout=subprocess.DEVNULL, stderr=ef, env=dict(os.environ))
            try:
                rc = p.wait(timeout)
            except subprocess.TimeoutExpired:
                return {'error': f'the rebuild child did not finish in {timeout} s'}      # finally stops it
        p = None
        if rc != 0 or not os.path.isfile(outp):      # review M2: UNEXPLAINED unless an allowed infrastructure cause
            with open(errp, encoding='utf-8', errors='replace') as f:
                return child_failure(rc, f.read()[-1500:])
        with open(outp, encoding='utf-8') as f:
            return json.load(f)
    finally:
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(45)
            except subprocess.TimeoutExpired:
                p.kill()
        shutil.rmtree(d, ignore_errors=True)


def last_exception_line(tail):
    """The last line of a stderr tail that is an exception line ('Name: text' or 'Name', a class ending in Error,
    Exception, Exit or Interrupt), stripped; '' when there is none."""
    for ln in reversed(str(tail or '').splitlines()):
        if EXC_LINE_RE.match(ln.strip()):
            return ln.strip()
    return ''


def child_failure(rc, tail):
    """The rebuild child exited rc != 0 (or wrote nothing): an error (UNEXPLAINED), with infra_cause only when its
    stderr tail shows an allowed infrastructure cause (CHILD_INFRA_RE; review M2)."""
    out = {'error': f'the rebuild child failed (rc {rc})', 'stderr_tail': str(tail)[-400:]}
    m = CHILD_INFRA_RE.match(last_exception_line(tail))        # v2 final check N3: the last exception line only
    if m:
        out['infra_cause'] = 'child:' + m.group(1)[:40]
    return out


def on_sigterm(*_a):
    raise SystemExit(143)


# ============================================================================================== the lane
def load_inputs(args):
    """The face registry (pooled mean + the dev people, read-only, sha-checked), their target records, the gates."""
    M = mods()
    F, T = M['F'], M['T']
    faces, targets = {}, {}
    with open(args.pool_state, 'rb') as f:
        pool_sha = hashlib.sha256(f.read()).hexdigest()
    if pool_sha != F.T_START_POOL_SHA:
        raise X1Error('the pooled-mean state is not T-START\'s accepted start')
    faces[F.POOL_MEAN_FACE] = {'path': os.path.abspath(args.pool_state), 'sha256': pool_sha}
    if args.pool_recipe_sha256:
        faces[F.POOL_MEAN_FACE]['recipe_sha256'] = args.pool_recipe_sha256
    base = os.path.dirname(os.path.abspath(args.people))
    mfst = T.check_draw_dir(base, 'x1real')
    bad = draw_problems(mfst)
    if bad:
        raise X1Error('; '.join(bad))
    for r in mfst['people']:
        rec, row = T.block_record(base, r['person_id'])
        T.check_block_dir(base, r['person_id'], rec)
        faces[r['person_id']] = {'path': os.path.join(base, row['dir'], 'state.json'),
                                 'sha256': row['face_state_sha256'], 'block': mfst['block'],
                                 'recipe_sha256': row['recipe_sha256']}
        targets[r['person_id']] = rec
    gates = None
    if args.gate_person or args.gate_pool:
        gates = {}
        for kind, spec in (('person', args.gate_person), ('pool_mean', args.gate_pool)):
            if spec:
                parts = spec.split(',')
                if len(parts) != 4:
                    raise X1Error(f'--gate-{kind}: TABLE,TABLE_SHA256,REPORT,REPORT_SHA256')
                gates[kind] = parts
    return faces, targets, gates


def admitted_people(faces, gates):
    """(people, pool_ok, dropped): with gates, only faces with a PASS row; without, all (H0 only)."""
    M = mods()
    F = M['F']
    people = sorted(k for k in faces if k != F.POOL_MEAN_FACE)
    if not gates:
        return people, True, []
    import runner.r3a_gate as GATE
    g = {k: GATE.Gate(*v) for k, v in gates.items()}
    ok, dropped = [], []
    for pid in people:
        e = faces[pid]
        try:
            if 'person' not in g:
                raise GATE.GateRefused('no person table')
            g['person'].check(GATE.PERSON, {'person_id': pid, 'block': e['block'], 'face_sha256': e['sha256'],
                                            'recipe_sha256': e['recipe_sha256'], 'image_sha256': []})
            ok.append(pid)
        except GATE.GateRefused:
            dropped.append(pid)
    pool_ok = False
    try:
        e = faces[F.POOL_MEAN_FACE]
        if 'pool_mean' in g:
            g['pool_mean'].check(GATE.POOL_MEAN, {'face_sha256': e['sha256'],
                                                  'recipe_sha256': e.get('recipe_sha256'), 'image_sha256': []})
            pool_ok = True
    except GATE.GateRefused:
        pool_ok = False
    return ok, pool_ok, dropped


def run_one(plan, cfg, hdri_ids, scrub, counted=False, work=None, log=None, start_worker=None, rebuild=None):
    """One sequence: the live pair (RealEpisode + Sim2), legs A and C live, the live digests, the live worker closed,
    then the fresh rebuild pair (B and C's rebuild half). Returns its JSONL row (HDRI ids scrubbed). start_worker and
    rebuild: tests' fakes (default: Blender workers and the rebuild child process)."""
    import runner.r3a_render as RR
    M = mods()
    B, S = M['B'], M['S']
    faces, gates = cfg['faces'], cfg.get('gates')
    t0 = time.time()
    nb0 = len(RR.BLOCKED)
    row = {'version': VERSION, 'not_for_use': NOT_FOR_USE, 'label': plan['label'], 'index': plan['index'],
           'counted': bool(counted), 'gated': bool(gates), 'plan_sha256': plan_sha256(plan),
           'start': plan['start']['kind'], 'n_cells': len(plan['cells']),
           'n_calls': sum(len(c['calls']) for c in plan['cells']), 'budget': plan['budget'],
           'provenance': provenance(), 'label_hook': bool(getattr(RR.install_hook, 'done', False)),
           'start_fallback': not counted, 'void': None}
    seq = Sequence(plan, cfg, None, start_fallback=not counted)      # ruled 17 Nov: never in a counted run
    ep = None
    rb = None
    try:
        fa_live = make_authority(faces, gates, cfg['screening'])
        fa2 = make_authority(faces, gates, cfg['screening'])
        ep = real_episode_class()(cfg['template'], fa_live, B.R3A_BUILT, budget=plan['budget'],
                                  threads=cfg['threads'], device=cfg['device'], nice=cfg['nice'],
                                  worker_env=dict(GPU_ENV) if cfg['device'] == 'GPU' else None,
                                  label=f'x1real-{plan["index"]}', start_worker=start_worker)
        seq.timing.update(ep.timing)
        rs = Side('real', ep.server, ep.tok, ep.end)
        ss = make_sim_side(plan, hdri_ids)
        _cx, text = seq.run(ep, rs, ss, fa2, scrub)
        t1 = time.time()
        seq.settled = seq.events['UNEXPLAINED']
        try:
            dg = jn(ep.backend.digests())
        except S.Refused as e:
            seq.faults(ep.backend.infra_faults, 'live digests', seq.settled, ep.backend.details)   # genuine: void
            seq.record([('UNEXPLAINED', {'what': 'live digests refused', 'detail': str(e)[:300]})], 'live digests')
            dg = None
        seq.faults(ep.backend.infra_faults, 'live digests', seq.events['UNEXPLAINED'], ep.backend.details)
        seq.timing['live_digests_s'] = round(time.time() - t1, 2)
        if dg is not None:
            live = {'program': jn(ep.server.doc.program(M['SD'].CHAR_NS)), 'scene_key': jn(ep.server.scene.key()),
                    'digests': dg}
            # the camera leg replays the final cell's render; when that render was refused (already UNEXPLAINED unless
            # a row explains it) an earlier shot would be compared with the final document: skipped, counted
            last = ep.server.images.get(seq.shots.last) if (seq.shots.last and seq.final_shot) else None
            last = copy.deepcopy(last)
            grab_details(seq, ep, row)
            payload = rebuild_payload(cfg, ep, text, last)
            ep.close()
            ep = None
            t1 = time.time()
            rb = rebuild(payload) if rebuild is not None else run_child(payload, work)
            seq.timing['rebuild_s'] = round(time.time() - t1, 2)
            seq.settled = seq.events['UNEXPLAINED']
            rebuild_faults(seq, rb)
            compare_rebuild(seq, live, rb, last)
    except Void as e:
        row['void'] = str(e)[:300]
        row['void_kind'] = e.kind
        row['unexplained_before_void'] = seq.settled
    except StartRefused as e:                    # review M3: ends the sequence; never a void
        row['start_refused'] = {'kind': e.kind, 'explained': e.explained}
    except Exception as e:                       # noqa: BLE001
        if isinstance(e, X1Error):
            raise
        kind = infra_exception_kind(e)           # review M1: only a genuine infrastructure fault voids
        if kind:
            row['void'] = f'{type(e).__name__}: {str(e)[:200]}'
            row['void_kind'] = kind
            row['unexplained_before_void'] = seq.settled
        else:
            seq.record([('UNEXPLAINED', {'what': f'exception {type(e).__name__}', 'detail': str(e)[:300]})],
                       'harness')
        if log is not None:
            log('exception: ' + scrub.text(traceback.format_exc()[-2000:]))
    finally:
        if ep is not None:
            try:
                grab_details(seq, ep, row)
            except Exception:                    # noqa: BLE001
                pass
            try:
                ep.close()
            except Exception:                    # noqa: BLE001
                pass
    label_open_fields(row, rb, len(RR.BLOCKED) - nb0)
    mods_live = module_map()                     # SH3: every module this process and the rebuild child loaded
    mods_rb = (rb or {}).get('modules') or {}
    row['modules'] = dict(sorted(dict(mods_rb, **mods_live).items()))
    clash = sorted(k for k in mods_rb if k in mods_live and mods_rb[k] != mods_live[k])
    if clash:
        row['modules_conflict'] = clash[:20]
    if seq.fallback_explained is not None:
        row['start_fallback_explained'] = bool(seq.fallback_explained)
    row.update({'seconds': round(time.time() - t0, 1), 'timing': seq.timing, 'events': dict(seq.events),
                'unexplained': seq.unexplained, 'n_unexplained': seq.events.get('UNEXPLAINED', 0),
                'checks': dict(seq.checks),
                'coverage': {f'{a}|{b}': n for (a, b), n in sorted(seq.coverage.items())}})
    return scrub(row)


def label_open_fields(row, rb, n_new):
    """Review S7: the row's blocked label opens, live (n_new: this process's new RR.BLOCKED entries, less an
    in-process rebuild's own) and in the rebuild child; a rebuild child without the label hook marks the row."""
    rb_opens = int((rb or {}).get('blocked_label_opens') or 0)
    in_proc = rb is not None and rb.get('pid') in (0, os.getpid())
    row['blocked_label_opens'] = {'live': n_new - (rb_opens if in_proc else 0), 'rebuild': rb_opens}
    if rb is not None and not in_proc and rb.get('label_hook') is False:
        row['label_hook'] = False


def rebuild_faults(seq, rb):
    """Review M2: the rebuild's error is checked first. An error voids only when its cause is a genuine
    infrastructure fault: an escaped WorkerInfraError or an allowed child exit (infra_cause), or a genuine fault whose
    ref the error's own text cites; any other error is UNEXPLAINED (compare_rebuild). Without an error, its faults
    follow M1: build faults UNEXPLAINED, a genuine fault a void."""
    flt = list(rb.get('infra_faults') or ())
    genuine = [f for f in flt if genuine_fault(f)]          # SH1: a render_failed by its carried worker detail
    for f in flt:
        if not genuine_fault(f):
            what = 'rebuild render fault' if f.get('kind') == 'render_failed' else 'rebuild build fault'
            seq.record([('UNEXPLAINED', {'what': what, 'kind': str(f.get('kind'))[:32], 'ref': f.get('ref')})],
                       'rebuild')
    seq.settled = seq.events['UNEXPLAINED']         # a void below keeps these
    err = rb.get('error') or rb.get('shot_error')
    if err:
        if rb.get('infra_cause'):
            raise Void(f'infrastructure fault in the rebuild ({rb["infra_cause"]})',
                       kind=f'rebuild:{rb["infra_cause"]}')
        cited = [f for f in genuine if f.get('ref') and f'(ref {f["ref"]})' in err]
        if cited:
            raise Void(f'infrastructure fault in the rebuild ({cited[-1]["kind"]})',
                       kind=f'rebuild:infra:{cited[-1]["kind"]}')
        return
    if genuine:
        raise Void(f'infrastructure fault in the rebuild ({genuine[-1]["kind"]})',
                   kind=f'rebuild:infra:{genuine[-1]["kind"]}')


def lane(args):
    import runner.r3a_render as RR
    RR.install_hook()
    M = mods()
    B = M['B']
    bad = placement_problems(args)
    if bad:                                    # before anything is written (fail closed, no fallback)
        raise X1Error('; '.join(bad))
    if args.counted and expected_problems():   # review S6: a counted run needs the FINAL closed list
        raise X1Error('; '.join(expected_problems()))
    os.makedirs(args.out, exist_ok=True)
    k = int(args.lane or 0)
    log_path = os.path.join(args.out, f'lane{k}.log')
    rows_path = os.path.join(args.out, f'lane{k}.jsonl')
    run_id = getattr(args, 'run_id', None) or uuid.uuid4().hex
    logf = open(log_path, 'a', encoding='utf-8')
    t_lane = time.time()

    def log(msg):
        logf.write(time.strftime('%F %T ') + msg + '\n')
        logf.flush()

    mark = {'run': run_id, 'lane': k, 'lanes': int(args.lanes_n), 'label': args.label, 'counted': bool(args.counted)}
    write_marker(args.out, dict(mark, event='start', first=int(args.first), sequences=int(args.sequences)))
    log(f'lane {k}/{args.lanes_n} start: label {args.label} first {args.first} sequences {args.sequences}')
    faces, targets, gates = load_inputs(args)
    if args.counted and not gates:
        raise X1Error('a counted run needs the G14 gate (ruling Q2): --gate-person/--gate-pool')
    if not args.counted and not args.screening and not gates:
        raise X1Error('an uncounted run without gates says --screening (H0 only, ruling Q2)')
    people, pool_ok, dropped = admitted_people(faces, gates)
    hdri = B.load_hdri_manifest()
    scrub = Scrub(hdri.ids)
    fa_probe = make_authority(faces, gates, args.screening)
    import hdri_rule
    st, _why = hdri_rule._h3_camera()
    if st is None:
        raise X1Error('the H3 registration cannot be read')
    band = tuple(st['band']) + (st['min_margin'],)
    ctx = make_ctx(fa_probe.controls(), hdri.ids, people, pool_ok, band)
    sp = subset_problems()
    if sp:
        raise X1Error(f'the stand-in view has calls the r3a library tree lacks: {sp}')
    cfg = {'faces': faces, 'targets': targets, 'gates': gates, 'screening': bool(args.screening and not gates),
           'template': args.template, 'device': args.device, 'threads': args.threads, 'nice': 19}
    log(f'lane {k}/{args.lanes_n}: label {args.label} counted {bool(args.counted)} people {len(people)} '
        f'(dropped {len(dropped)}) pool {pool_ok} controls {len(ctx["controls"])} hdri {len(ctx["hdri_ids"])} '
        f'view {"stand-in" if sp is None else "r3a tree"} provenance {json.dumps(provenance(), sort_keys=True)}')
    i = int(args.first) + k
    done = n_void = run_bad = run_sr = n_rows = 0
    per_seq = []
    void_cap = void_cap_of(args.sequences, args.lanes_n)
    stop = 'quota'
    while done < args.sequences:
        el = time.time() - t_lane
        est = max(per_seq) if per_seq else 0.0
        if args.deadline_s and el + est > args.deadline_s:
            log(f'deadline: {el:.0f} s used, next estimated {est:.0f} s: stop')
            stop = 'deadline'
            break
        plan = draw_plan(args.label, i, ctx)
        t0 = time.time()
        row = run_one(plan, cfg, hdri.ids, scrub, counted=bool(args.counted), work=args.work, log=log)
        row.update(run=run_id, lane=k)           # SH2: the lane run the row belongs to (its markers)
        secs = time.time() - t0
        per_seq.append(secs)
        with open(rows_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(row, sort_keys=True) + '\n')
            f.flush()
            os.fsync(f.fileno())
        n_rows += 1
        sr = row.get('start_refused')
        fb = bool((row.get('checks') or {}).get('start_env_fallback'))
        state = ('VOID ' + row['void']) if row['void'] else \
            (f'START-REFUSED {sr["kind"]} explained {sr["explained"]}' if sr else
             (f'START-FALLBACK (a person-start refusal, explained {row.get("start_fallback_explained")})' if fb else
              ('PASS' if not row['n_unexplained'] else 'FAIL')))
        log(f'seq {i}: {state} cells {row["n_cells"]} calls {row["n_calls"]} {secs:.0f} s '
            f'unexplained {row["n_unexplained"]}')
        broken = bool(row['void']) or any(str(u.get('what', '')).startswith('exception ')
                                          for u in row.get('unexplained') or ())
        run_bad = run_bad + 1 if broken else 0
        run_sr = run_sr + 1 if (sr or fb) and not row['void'] else 0
        if row['void']:
            n_void += 1
        elif not sr and not fb:                  # MU1: a fallback row is a start refusal, never a sequence
            done += 1
        why = lane_stop(run_bad, n_void, void_cap)
        if why:
            log(f'{why}: stop (review S5)')
            stop = 'voids'
            break
        why = start_stop(run_sr)
        if why:
            log(f'{why}: stop (v2 final check N1)')
            stop = 'start_refusals'
            break
        i += int(args.lanes_n)
    log(f'lane {k} done: {done} sequences, {n_void} voids in {time.time() - t_lane:.0f} s; stop {stop}')
    write_marker(args.out, dict(mark, event='end', rows=n_rows, done=done, voids=n_void, stop=stop))
    logf.close()
    return 0


def write_marker(out, m):
    """SH2: one lane marker line (start, or end with rows, voids and the stop reason), appended and synced."""
    with open(os.path.join(out, f'lane{int(m["lane"])}.markers.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(m, t=round(time.time(), 1)), sort_keys=True) + '\n')
        f.flush()
        os.fsync(f.fileno())


def start_stop(run_sr):
    """v2 final check N1: why a lane stops on start refusals (START_REFUSALS_IN_A_ROW in a row), or None."""
    return f'{run_sr} start refusals in a row' if run_sr >= START_REFUSALS_IN_A_ROW else None


def lanes_rc(rcs):
    """SH2: the parent's exit code: 0 only when every lane returned 0 (a lane killed by a signal is negative)."""
    rcs = list(rcs)
    return 0 if rcs and all(c == 0 for c in rcs) else 1


def void_cap_of(sequences, lanes_n):
    """Review S5: with every other lane clean, more voids than this in one lane already break the report's 5 % cap."""
    return int(0.05 * int(sequences) * int(lanes_n) / 0.95)


def lane_stop(run_bad, n_void, void_cap):
    """Why a lane stops now (review S5), or None: CONSECUTIVE_VOIDS voids or harness exceptions in a row (a dead GPU
    must not loop while a box bills), or more voids than the lane's cap."""
    if run_bad >= CONSECUTIVE_VOIDS:
        return f'{run_bad} voids or harness exceptions in a row'
    if n_void > void_cap:
        return f'{n_void} voids in this lane, above its cap ({void_cap})'
    return None


def lanes_auto():
    """min(6, cgroup cpu.max cores / 6, RAM GiB / 16): cpu.max, never nproc."""
    cores = None
    try:
        with open('/sys/fs/cgroup/cpu.max') as f:
            q, p = f.read().split()[:2]
        if q != 'max':
            cores = int(q) / int(p)
    except (OSError, ValueError):
        pass
    if cores is None:
        cores = os.cpu_count() or 1
    ram = None
    try:
        with open('/sys/fs/cgroup/memory.max') as f:
            v = f.read().strip()
        if v != 'max':
            ram = int(v) / 2 ** 30
    except (OSError, ValueError):
        pass
    if ram is None:
        with open('/proc/meminfo') as f:
            ram = int(next(x for x in f if x.startswith('MemTotal')).split()[1]) / 2 ** 20
    return max(1, min(6, int(cores // 6), int(ram // 16))), cores, ram


def lane_cmd(args, k, n, per):
    """A lane's command line (review M5: the 'run' subcommand, then this run's own arguments)."""
    return [sys.executable, '-I', '-B', os.path.abspath(__file__), 'run'] + list(args.argv_run) + \
        ['--lane', str(k), '--lanes-n', str(n), '--sequences', str(per), '--run-id', str(args.run_id)]


def run(args):
    args.work = args.work or os.path.join(args.out, 'work')
    bad = placement_problems(args)             # review N4: before anything is made
    if args.box and not args.deadline_s:
        bad.append('--box needs --deadline-s (review S5: a lane never outlives the box)')
    bad += box_problems(args)
    if args.counted and expected_problems():
        bad += expected_problems()
    if bad:
        raise X1Error('; '.join(bad))
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    if args.lane is None:
        args.run_id = uuid.uuid4().hex           # SH2: one id for this run's lanes and their markers
    if args.lanes in (None, '1') and args.lane is None:
        args.lanes_n = 1
        return lane(args)
    if args.lane is not None:
        return lane(args)
    n = lanes_auto()[0] if args.lanes == 'auto' else int(args.lanes)
    gpu_log = None
    if shutil.which('nvidia-smi'):
        gpu_log = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used,memory.total',
                                    '--format=csv', '-l', '30'],
                                   stdout=open(os.path.join(args.out, 'nvidia_smi.csv'), 'a'),
                                   stderr=subprocess.DEVNULL)
    procs = []
    per = -(-args.sequences // n)
    try:
        for k in range(n):
            procs.append(subprocess.Popen(lane_cmd(args, k, n, per), env=dict(os.environ)))
        rcs = [p.wait() for p in procs]
        rc = lanes_rc(rcs)                       # SH2: every lane must return 0
        if rc:
            print(f'x1real: lanes failed (lane, rc): {[(k, c) for k, c in enumerate(rcs) if c != 0]}', file=sys.stderr)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        if gpu_log is not None:
            gpu_log.terminate()
    return rc


# ============================================================================================== the report
def expected_rows():
    with open(EXPECTED, encoding='utf-8') as f:
        d = json.load(f)
    return [r['id'] for r in d['rows']]


def outcome(r):
    """A row's outcome (review M6: two rows of one sequence must agree on it)."""
    sr = r.get('start_refused') or {}
    return json.dumps([bool(r.get('void')), r.get('void_kind'), sr.get('kind'), sr.get('explained'),
                       r.get('n_unexplained'), r.get('unexplained_before_void'), r.get('events')], sort_keys=True)


def start_of(r):
    """A row's start refusal: its own, or (MU1) a studio-rig fallback row's, which is the person-start
    refusal its first attempt was (explained as that attempt was); None for a started sequence."""
    if r.get('start_refused'):
        return r['start_refused']
    if (r.get('checks') or {}).get('start_env_fallback'):
        return {'kind': 'person', 'explained': bool(r.get('start_fallback_explained')), 'fallback': True}
    return None


def lane_problems(markers, rows):
    """SH2: {problem: count}. Every lane run that has a start marker (or a row) ended with its end marker, stopped on
    quota or deadline (LANE_STOPS_OK) and wrote the rows its marker says; every lane 0..n-1 of a run started."""
    starts = {(m.get('run'), m.get('lane')): m for m in markers if m.get('event') == 'start'}
    ends = {(m.get('run'), m.get('lane')): m for m in markers if m.get('event') == 'end'}
    n_rows = collections.Counter((r.get('run'), r.get('lane')) for r in rows)
    bad = collections.Counter()
    for key, n in n_rows.items():
        if key not in starts:
            bad['rows without a lane start marker'] += n
    runs = {}
    for (run, k), m in starts.items():
        runs.setdefault(run, set()).add(m.get('lanes'))
    for run, ns in runs.items():
        if len(ns) != 1:
            bad['a run whose lanes disagree on their number'] += 1
            continue
        for k in range(int(next(iter(ns)) or 0)):
            key = (run, k)
            if key not in starts:
                bad['a lane that never started'] += 1
            elif key not in ends:
                bad['a lane without its end marker'] += 1
            elif ends[key].get('stop') not in LANE_STOPS_OK:
                bad[f'a lane stopped on {str(ends[key].get("stop"))[:20]}'] += 1
            elif int(ends[key].get('rows', -1)) != n_rows.get(key, 0):
                bad['a lane whose rows differ from its end marker'] += 1
    return dict(bad)


def report(args):
    rows = []
    markers = []
    outs = [args.out] if isinstance(args.out, str) else list(args.out)
    for d in outs:                             # review M6: several --out folders
        for fn in sorted(os.listdir(d)):
            if re.fullmatch(r'lane\d+\.jsonl', fn):
                with open(os.path.join(d, fn), encoding='utf-8') as f:
                    rows += [json.loads(x) for x in f if x.strip()]
            elif re.fullmatch(r'lane\d+\.markers\.jsonl', fn):        # SH2
                with open(os.path.join(d, fn), encoding='utf-8') as f:
                    markers += [json.loads(x) for x in f if x.strip()]
    if args.counted:
        rows = [r for r in rows if r.get('counted')]
        markers = [m for m in markers if m.get('counted')]
    lanes_bad = lane_problems(markers, rows)
    min_seq = getattr(args, 'min_sequences', None)
    if min_seq is None:                        # review N5: a counted report names its minimum
        if args.counted:
            raise X1Error('report --counted needs --min-sequences')
        min_seq = 1
    by = {}
    conflicts = []
    for r in rows:                             # review M6: one row per (label, index, plan_sha256)
        key = (r.get('label'), r.get('index'), r.get('plan_sha256'))
        if key in by:
            if outcome(by[key]) != outcome(r):
                conflicts.append(key)
            continue
        by[key] = r
    uniq = list(by.values())
    void = [r for r in uniq if r.get('void')]
    started = [r for r in uniq if not r.get('void') and start_of(r)]      # MU1: fallback rows too
    done = [r for r in uniq if not r.get('void') and not start_of(r)]
    ev = collections.Counter()
    cov = collections.Counter()
    chk = collections.Counter()
    for r in done:
        ev.update(r['events'])
        for k, v in r['coverage'].items():
            cov[k] += v
        chk.update(r['checks'])
    known = expected_rows()
    tools = sorted({k.split('|')[0] for k in cov})
    acc = {t: cov.get(f'{t}|accepted', 0) for t in tools}
    in_view = ['face.adjust_*'] + list(SKIN_OPS + EYES_OPS + ENV_OPS + CAMERA_OPS + STATE_OPS + SESSION_OPS)
    low = [t for t in in_view if acc.get(t, 0) < args.floor_tool]
    fails = [r['index'] for r in done if r['n_unexplained']]
    fails += [r['index'] for r in void if r.get('unexplained_before_void')]   # a fault never hides earlier diffs
    fails += [r['index'] for r in started if r.get('n_unexplained') or not start_of(r).get('explained')]
    # review S2: every passing sequence had its rebuild and its camera leg
    legs = [r['index'] for r in done if not r['n_unexplained'] and
            ((r['checks'].get('rebuild', 0), r['checks'].get('camera_leg', 0)) != (1, 1)
             or r['checks'].get('camera_leg_skipped', 0))]
    sr_ok = [start_of(r)['kind'] for r in started if start_of(r).get('explained') and not r.get('n_unexplained')]
    sr = {'pool': sr_ok.count('pool'), 'person': sr_ok.count('person')}
    # ruled 17 Nov: the studio-rig fallback is for screening runs only; a counted row that took it fails the report
    fb_counted = [r['index'] for r in uniq if r.get('counted') and (r.get('checks') or {}).get('start_env_fallback')]
    # review S7: blocked label opens, live and in the rebuild child; and the hook was there to count them
    opens = sum(int((r.get('blocked_label_opens') or {}).get(w) or 0) for r in uniq for w in ('live', 'rebuild'))
    unhooked = sum(1 for r in uniq if r.get('label_hook') is not True)
    # review S6: one provenance for every row, and the closed list the report reads is the one the rows ran with
    provs = sorted({json.dumps(r.get('provenance'), sort_keys=True) for r in uniq})
    p9_now = file_sha256(EXPECTED)
    p9_bad = sorted({(r.get('provenance') or {}).get('p9_json_sha256') for r in uniq} - {p9_now})
    # SH3: every module path one sha256 over all rows (a row's own live/rebuild clash too); every row has its map
    mod_shas = collections.defaultdict(set)
    for r in uniq:
        for path, h in (r.get('modules') or {}).items():
            mod_shas[path].add(h)
    mod_mixed = sorted(p for p, hs in mod_shas.items() if len(hs) > 1)
    mod_mixed += sorted({p for r in uniq for p in (r.get('modules_conflict') or ())} - set(mod_mixed))
    mod_missing = sum(1 for r in uniq if not r.get('modules'))
    rf_voids = sum(1 for r in void if str(r.get('void_kind') or '').endswith('infra:render_failed'))
    out = {'rows': len(rows), 'distinct': len(uniq), 'duplicate_rows': len(rows) - len(uniq),
           'conflicting_duplicates': len(conflicts),
           'sequences': len(done), 'void': len(void), 'void_share': round(len(void) / max(1, len(uniq)), 4),
           'void_reasons': dict(collections.Counter(str(r.get('void_kind') or r['void'])[:80] for r in void)),
           'void_with_earlier_unexplained': sum(1 for r in void if r.get('unexplained_before_void')),
           'start_refused': {'explained': sr, 'failed': sum(1 for r in started if r['index'] in fails)},
           'start_env_fallback': {'rows': sum(1 for r in uniq if (r.get('checks') or {}).get('start_env_fallback')),
                                  'counted_rows': len(fb_counted)},
           'render_failed_voids': rf_voids,                                  # SH1
           'light_check': {'E04': chk.get('e04_light_check', 0), 'E18': chk.get('e18_light_check', 0)},      # N4
           'spec_of': {'E04': chk.get('e04_spec_of', 0), 'E18': chk.get('e18_spec_of', 0)},
           'lanes': {'runs': len({m.get('run') for m in markers}), 'ended': sum(1 for m in markers
                                                                                  if m.get('event') == 'end'),
                     'stops': dict(collections.Counter(str(m.get('stop')) for m in markers
                                                       if m.get('event') == 'end')),
                     'problems': lanes_bad},
           'modules': {'paths': len(mod_shas), 'mixed': mod_mixed[:20], 'rows_without': mod_missing},
           'unexplained_sequences': len(fails), 'unexplained': ev.get('UNEXPLAINED', 0),
           'explained': {k: ev.get(k, 0) for k in known}, 'unknown_rows': sorted(set(ev) - set(known) -
                                                                                  {'UNEXPLAINED'}),
           'checks': dict(chk), 'tools_below_floor': low, 'accepted_by_tool': acc,
           'passing_without_both_legs': len(legs), 'blocked_label_opens': opens, 'rows_without_label_hook': unhooked,
           'provenances': len(provs), 'provenance': json.loads(provs[0]) if len(provs) == 1 else None,
           'rows_with_another_closed_list': len(p9_bad),
           'seconds_median': sorted(r['seconds'] for r in done)[len(done) // 2] if done else None}
    out['why_not'] = why = [w for w, bad in (
        ('too few sequences', len(done) < min_seq), ('unexplained', bool(fails)),
        ('void share above 5 %', out['void_share'] > 0.05), ('tools below the floor', bool(low)),
        ('S56 below the floor', chk.get('s56', 0) < args.floor_s56), ('unknown rows', bool(out['unknown_rows'])),
        ('conflicting duplicates', bool(conflicts)), ('a passing sequence without both rebuild legs', bool(legs)),
        ('rebuild != camera_leg != sequences', not chk.get('rebuild', 0) == chk.get('camera_leg', 0) == len(done)),
        ('pool start refusals above 0', sr['pool'] > 0),
        ('person start refusals above 1 %', sr['person'] > START_PERSON_CAP * len(done)),
        ('a counted sequence took the studio-rig fallback', bool(fb_counted)),
        ('blocked label opens', opens > 0), ('rows without the label hook', unhooked > 0),
        ('mixed provenance', len(provs) != 1 or provs[0] == 'null'), ('another closed list', bool(p9_bad)),
        ('mixed module provenance', bool(mod_mixed) or mod_missing > 0), ('lane markers', bool(lanes_bad)),
        ('the closed list is not final', bool(args.counted and expected_problems()))) if bad]
    out['pass'] = not why
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0 if out['pass'] else 1


# ============================================================================================== main
def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    import signal
    signal.signal(signal.SIGTERM, on_sigterm)       # finally blocks close the Blender workers (own sessions)
    if len(argv) == 3 and argv[0] == 'rebuild-child':
        rebuild_child(argv[1], argv[2])
        return 0
    a = build_parser().parse_args(argv)
    if a.cmd == 'run':
        a.argv_run = argv[1:]
        return run(a)
    return report(a)


def build_parser():
    ap = argparse.ArgumentParser(prog='x1real')
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--label', required=True)
    r.add_argument('--sequences', type=int, required=True)
    r.add_argument('--first', type=int, default=0)
    r.add_argument('--out', required=True)
    r.add_argument('--work', default=None)
    r.add_argument('--people', required=True, help='the r3a_dev draw folder\'s manifest.json')
    r.add_argument('--pool-state', required=True)
    r.add_argument('--pool-recipe-sha256', default=None)
    r.add_argument('--template', required=True)
    r.add_argument('--device', default='GPU', choices=('GPU', 'CPU'))
    r.add_argument('--threads', type=int, default=2)
    r.add_argument('--screening', action='store_true', help='H0 only (ruling Q2): no gate')
    r.add_argument('--gate-person', default=None)
    r.add_argument('--gate-pool', default=None)
    r.add_argument('--counted', action='store_true')
    r.add_argument('--deadline-s', type=float, default=0.0)
    r.add_argument('--lanes', default=None)
    r.add_argument('--lane', type=int, default=None)
    r.add_argument('--lanes-n', type=int, default=1)
    r.add_argument('--run-id', default=None)         # SH2: set by the parent for its lanes
    r.add_argument('--box', action='store_true', help='a rented box (no D: mount): refused where /data is a mount')
    p = sub.add_parser('report')
    p.add_argument('--out', required=True, nargs='+')
    p.add_argument('--counted', action='store_true')
    p.add_argument('--min-sequences', type=int, default=None)
    p.add_argument('--floor-tool', type=int, default=10)
    p.add_argument('--floor-s56', type=int, default=50)
    return ap


if __name__ == '__main__':
    sys.exit(main())
