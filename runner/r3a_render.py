"""R3a's generator render driver (design note sections 4, 5 and 7): a draw's refs rendered in
generator mode into a screening folder stamped not_for_use (the screen's inputs; nothing is handed out here, and
release_target refuses a not_for_use draw). One generator session (one Blender worker) per target, one at a time.

Laptop smoke (coordinator): the topo template, so the face, the environment and the camera only. No MetaHuman
char folder, no skin, no eyes: those are covered later by R2h-a's real-server preflight (once P3 and P6b land).

Production refs (part 3 review S3): a run without --smoke is REFUSED (check_production) unless S3 is lifted and the
template builds skin and eyes. The switch was built behind the refusal (part 3b): --template mh:<character folder>
gives the MetaHuman template (built_for: face, env, skin, eyes), on which render_target sends the target's character
rows (r3a_target.character_rows, the rows P25 rebuilds from the target table) in one cell after the face load, each
render row recording their sha256, and render_pool_mean renders the pooled mean's 32 tone x texture screening shots
(r3a_target.pool_screen_shots) in the full-episode start (pool_start_rows: one start cell after the face load, then
per shot one skin cell and one render, at the default camera), which screen_pool turns into its G14 row
(r3a_target.pool_people_row). S3 is lifted (S3_LIFTED True, the lift turn
after P3 and P6b landed and the slot3 smoke on the mh template built the identical state for a screened ref and P25's
rebuild of its target table row: digests and Document equal, pixels within 1 LSB): production refs render on the mh
template only. Without --template the topo template builds neither
part, sends no character rows and renders the pooled mean once (in the env start rows); it stays a smoke only.

The pooled mean's start (lift turn, ruling 1 of 17 Nov): a full R3a episode starts from the pooled mean plus the rows
scene_server/episode.start_calls gives it, so the screen renders exactly those rows: pool_start_rows(shot, built) is
start_calls(POOL_START_SEED, 'r3a_pool_mean/<ref>', the shot's skin rows, built=the session's built). Texture and tone
are the shot's own (no skin draw reaches the rows: they do not depend on the seed); start_calls adds the start
defaults and the env start (on main 9f1ab68 with the mh template: eyes.set_sclera_brightness at its api default, then
P3's studio rig, env.set_grey_world and three env.add_light; P6b adds skin.set_tone_offset at its default). Since P3 a
document that builds env and holds no world is refused, so the pooled mean never renders without these rows. Every
pool row's character_rows_sha256 is the sha256 of its shot's full start rows; on the topo template (a smoke only)
the start of no task row (the env rig alone).

Smoke renders never reach the screen (part 3 review S2): every renders.jsonl row and the screen manifest carry
'smoke' (True or False), and screen_people(), the builder of the G14 screen's people rows from a render folder,
refuses a smoke manifest, any row whose smoke is not False, and a folder that is not this driver's whole output.

R-1 in this process: an audit hook BLOCKS (raises before the open) any open of presets_meta, u9_labels, the PR states,
pool_cache, the quarantine or a library state file (identities/.../state.json). Consequences:
  self_test   On main b01f414 BlenderBackend.self_test opens no label file (the presets_meta problem of main
              ffd206e is gone, and so is its allowance). It still reports one problem on an R3a authority: its start
              block (skipped only for v1_starts) asks for start_ref() and the start pool, which
              R3aFaceAuthority refuses (part-2 review MUST 2: no document start). Ruled (a), 16 Nov: the authority
              declares document_starts = False and backend.self_test (P13's batch-1 fix diff) runs its
              start_problems() instead of that block. By default a Session refuses ANY self_test problem.
              SMOKE-ONLY until P13's diff lands: with --smoke (smoke=True) the laptop smoke accepts
              exactly that one problem (KNOWN_SELF_TEST); every other self_test check has run by then. Part 3 (the
              production refs) runs without --smoke: zero problems, or the session refuses. Episode, which refuses any
              problem, is not used here; Session mirrors its construction and its commit-time checks.
  template    the topo template's positions come from the pooled mean (identity_v21, served by R3aFaceAuthority from
              its registry), never from identity_v1's L2_1048 (a library state file).
Face edits go through the shared label-free guard (R3aFaceAuthority.guard()); a generator does not edit faces.

Environment: a PROVISIONAL map of env_draw's record calls to the server's primitives (r3a_target.env_rows, the
rows small_start and P25's target table carry too; P26b's dataset-mode draw replaces the stand-in env and this map):
  env.lights_clear       -> env.clear_lights
  env.hdri               -> env.set_hdri(hdri_id, rotation_deg, strength)
  env.light              -> env.add_light(kind, azimuth_deg, elevation_deg, distance_m, size_m, power_w, colour_k,
                            reference_k, name); colour_model is not sent; an rgb that is not white, with no
                            colour_k, is sent as gel_rgb (mh_env's light colour as given)
  env.world_grey         -> env.set_grey_world(level, rgb)
  camera.white_balance   -> camera.set_white_balance(kelvin, tint_offset)
  camera.exposure        -> not sent: the server meters every render itself
Any other tool refuses. The pooled mean renders in the episode start environment (its start rows: pool_start_rows)
at the default camera. Before P3, BlenderBackend catalogued no HDRI, so a drawn HDRI was refused. SMOKE-ONLY: with
--smoke that one refusal is recorded (env_status) and the env cell is re-run without env.set_hdri (lights, white
balance, the default world); without --smoke it refuses. HDRI ids are
scrubbed from every error text ('<hdri id>'): a refused call, a commit-time undo, a cell that did not commit, a render
that returned no image (Session remembers every hdri_id it sent).

Shots: per ref, one cell of its four camera slots, then render(['front'], tier). Per image: <out>/<pid>/<ref>.png
and a row in <out>/renders.jsonl {person_id, ref, shot, image_sha256, size, tier, shot summary, smoke}. The stored
file is pngstrip.strip of the worker's render (ruled, part 3b: design/primitives/proto/pngstrip, the module episodes
publish references with, applied once here before hashing and screening), so image_sha256 everywhere (the render
row, people_row, the gate row, the target table) is the sha256 of the bytes the screen reads and P24c publishes
verbatim; screen_people refuses an image file that strip would change. <out>/screen_manifest.json is stamped
not_for_use and names the pngstrip file and the zlib it ran with. <out>/shot_records.jsonl (v4, ruled 17 Nov: P24c's
full tasks copy a ref's held frame and camera, and S57's compare checks against the ref's record) holds, per image,
P24c's row {image_sha256, person_id, shot, record}: record is the worker's img['shot'] as returned (shot_m1_v1, every
prim/camera.MATCH_NEED key; it names the HDRI, so the file stays on D: and is never printed), cross-checked at write
time against the row's shot summary (shot_record_row); the manifest pins it (shot_records_sha256) and shot_records()
reads it back. renders.jsonl, shot_records.jsonl and screen_manifest.json are written once (O_EXCL: a rerun into the
same --out refuses before any session); each image is written once too. The draw
folder is checked as release checks it (r3a_target.check_block_dir: the stop marker, a stopped draw or no clean
reachability count refuses; each target.json and state.json at the manifest's sha256). Printed: counts only (no
HDRI id, no image).

--skip-pool POOL_FOLDER (P26b, the coordinator's ruling of 17 Nov: the dev people's refs in several slot3 holds render
the pooled mean's 32 screening shots once): the pooled mean is not rendered again when POOL_FOLDER is this driver's
production output (pool_folder_problems: not a smoke, renders.jsonl at its pin, no skip itself) for the same pooled
mean state, template, built parts, tier and device, holding its 32 screening shots each once in their full-episode
start rows, each image file at its row's sha256. The new folder's manifest records pool_from {screen_manifest_sha256,
renders_sha256, n_rows} and holds no pooled-mean row: screen_people reads it as before; screen_pool refuses it (screen
the pooled mean from POOL_FOLDER). Refused before any session; never with --smoke.

  python3 -I -B runner/r3a_render.py --manifest DRAW/manifest.json --first 3 --pool-state START/pool_mean_state.json \
      --out SCREEN [--device GPU|CPU] [--tier P2] [--smoke] [--skip-pool POOL_FOLDER]   (inside the laptop's
      heavy-lock slot: one Blender)
"""
import os
import sys

for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):     # as episode.py, before numpy loads
    os.environ[_k] = '1'
os.environ['NUMPY_MADVISE_HUGEPAGE'] = '0'

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import stat  # noqa: E402
import importlib.util  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCENE = os.path.join(ROOT, 'scene_server')
PNGSTRIP = os.path.join(ROOT, 'design', 'primitives', 'proto', 'pngstrip.py')
VERSION = 'r3a_render_v4'                 # v2 (part 3b): images stored as pngstrip.strip(raw); v3 (the lift turn):
#                                           the pooled mean renders in its full-episode start rows (pool_start_rows);
#                                           v4: shot_records.jsonl, each image's full worker shot record
SHOT_RECORDS = 'shot_records.jsonl'
SHOT_ROW_KEYS = ('image_sha256', 'person_id', 'record', 'shot')          # P24c's row form (relayed 17 Nov)
SUMMARY_CHECKED = ('ev', 'ev_clipped', 'face_frac_applied', 'resolved', 'h3_zone')   # cross-checked at write time
SHA_HEX = re.compile(r'^[0-9a-f]{64}$')
CODE_NOTE_KEYS = ('base_commit', 'episode_version', 'worker_fix_commit', 'worker_fix_diff_sha256')
COMMIT_HEX = re.compile(r'^[0-9a-f]{7,40}$')
DETAIL_CHARS = 300                         # a refusal detail's line in the hold's log (coordinator)
DETAIL_PATH = re.compile(r'(?:/[\w.\-@+~]+)+/?')
DETAIL_FILE = re.compile(r'[\w.\-]+\.(?:png|exr|tiff?|jpe?g|jsonl?|npy|npz|dna|hdr|blend|txt|py|log)\b', re.I)
NOT_FOR_USE = 'screening renders: no adult-screen PASS; never handed out'
LABEL_KINDS = ('presets_meta', 'u9_labels', '/identities/PR', 'pool_cache', 'quarantine')
# SMOKE-ONLY ALLOWANCE (coordinator): the one self_test problem the laptop smoke may accept, and
# only with smoke=True (--smoke). On main b01f414 it is no longer the presets_meta hash (gone) but the refused
# document start (r3a_faces.NO_START_TEXT, part-2 review MUST 2): backend.self_test asks every authority without
# v1_starts for start_ref() and the start pool, until P13's diff runs start_problems() for document_starts
# False. Never accepted without the flag; part 3 runs without it and needs zero problems.
KNOWN_SELF_TEST = ('face start: FaceLibraryError: face.start_from: an R3a episode starts from the pooled mean; a '
                   'document start (the v1 or v2.1 start pool) is refused')
GPU_ENV = {'LD_LIBRARY_PATH': '/usr/lib/wsl/lib', 'OMP_NUM_THREADS': '2'}     # as R2h-a's laptop episodes
TOPO_BUILT = ('face', 'env')  # the topo template: no eyes, no skin; the camera part is always built (ALWAYS_BUILT)
CHARACTER_PARTS = ('skin', 'eyes', 'hair')    # R3b: hair (and with it the brows) on the mh template
S3_LIFTED = True              # S3 lifted: P3 and P6b on main; the slot3 mh smoke built the identical state (digests
#                               and Document equal, pixels within 1 LSB) for a screened ref and P25's rebuild
POOL_START_SEED = 0           # the pooled mean's screening start (pool_start_rows): no draw reaches its rows (a test)
POOL_ENV_STATUS = 'start'     # a pool row's env_status: the env is the start rows' (episode.start_calls), nothing else
PRODUCTION_REFUSAL = ('production refs (no --smoke) are refused until S3 is lifted (P3 and P6b on main) and the '
                      'template builds skin and eyes (--template mh:<character folder>); the topo template would '
                      'screen refs without the character the target table rebuilds')
BLOCKED = []


class RenderError(RuntimeError):
    """The driver stops (fail closed)."""


def label_kind(path):
    for k in LABEL_KINDS:
        if k in path:
            return k
    if '/identities/' in path and path.endswith('state.json'):
        return 'library_state'
    return None


def open_path(args):
    """The path of an 'open' audit event as a str, or None for a file descriptor (os.fspath: str, bytes, PathLike)."""
    try:
        return os.fsdecode(os.fspath(args[0]))
    except TypeError:
        return None


def _hook(event, args):
    if event == 'open' and open_path(args) is not None:
        k = label_kind(open_path(args))
        if k:
            BLOCKED.append(k)
            raise PermissionError(f'blocked label open ({k})')


def install_hook():
    if not getattr(install_hook, 'done', False):
        sys.addaudithook(_hook)
        install_hook.done = True


def _imports():
    if SCENE not in sys.path:
        sys.path.insert(0, SCENE)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import backend as B
    import server as S                             # proto/server.py, on the path through backend
    import runner.r3a_faces as F
    return B, S, F


def _episode():
    """scene_server/episode.py: start_calls, the start rows the runner gives an episode (ruling 1)."""
    _imports()
    import episode as EP
    return EP


def code_note(path):
    """--code-note (coordinator, 17 Nov: the v4 renders run on 744a3f9 + P9's worker fix and say so): a JSON object of
    exactly CODE_NOTE_KEYS {base_commit, worker_fix_commit (hex), worker_fix_diff_sha256, episode_version: this
    episode module's VERSION}, returned with worker_sha256, the sha256 of the worker.py the backend runs (hashed here).
    The folder's manifest records it as 'code'. Raises RenderError."""
    try:
        with open(path, 'rb') as f:
            note = json.loads(f.read())
    except (OSError, ValueError):
        raise RenderError('--code-note is not a readable JSON file') from None
    if not isinstance(note, dict) or tuple(sorted(note)) != CODE_NOTE_KEYS:
        raise RenderError(f'--code-note is exactly {CODE_NOTE_KEYS}')
    if not all(isinstance(note[k], str) and COMMIT_HEX.fullmatch(note[k]) for k in ('base_commit',
                                                                                      'worker_fix_commit')):
        raise RenderError('--code-note: the commits are hex commit ids')
    if not (isinstance(note['worker_fix_diff_sha256'], str) and SHA_HEX.fullmatch(note['worker_fix_diff_sha256'])):
        raise RenderError('--code-note: worker_fix_diff_sha256 is 64 hex')
    if note['episode_version'] != _episode().VERSION:
        raise RenderError(f'--code-note: episode_version is not this tree\'s ({_episode().VERSION})')
    return dict(note, worker_sha256=sha256_file(_imports()[0].WORKER_PY))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------- the environment map
def _target():
    """runner/r3a_target (its record-to-server row maps, shared with small_start and P25's target table)."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import runner.r3a_target as T
    return T


def _expr():
    """runner/r3a_expr (expressions in the target records; off unless a shot or --expr-draw asks)."""
    _target()
    import runner.r3a_expr as X
    return X


def env_calls(record):
    """[(primitive, kwargs)] of an env_draw record: r3a_target.env_rows, the map in the module docstring; any other
    tool refuses (RenderError)."""
    T = _target()
    try:
        return [(r['name'], r['args']) for r in T.env_rows(record)]
    except T.TargetError as e:
        raise RenderError(str(e)) from None


def shot_calls(shot):
    """The four camera slot calls of a target shot: r3a_target.camera_rows; any other slot set refuses."""
    T = _target()
    try:
        return [(r['name'], r['args']) for r in T.camera_rows(shot)]
    except T.TargetError as e:
        raise RenderError(str(e)) from None


def character_calls(target):
    """[(primitive, kwargs)] of a target's skin then eyes calls: r3a_target.character_rows, the rows the target table
    carries (S3: the screened refs and P25's rebuild send the same rows)."""
    T = _target()
    return [(r['name'], r['args']) for r in T.character_rows(target)]


def template_spec(template):
    """(kind, character folder) of --template: None is the topo template on the pooled mean ('topo', None);
    'mh:<character folder>' the MetaHuman template (episode.parse_template's form). Anything else refuses."""
    if template is None:
        return 'topo', None
    kind, _, char = template.partition(':') if isinstance(template, str) else ('', '', '')
    if kind != 'mh' or not char.strip('/'):
        raise RenderError('--template is mh:<character folder> (without it: the topo template, a smoke only)')
    return 'mh', char


def built_for(template):
    """The parts a session builds: the face and the environment; the MetaHuman template also skin and eyes (backend's
    default_built of an mh template, plus env). The camera part is always built (ALWAYS_BUILT)."""
    return TOPO_BUILT + (CHARACTER_PARTS if template_spec(template)[0] == 'mh' else ())


def check_production(smoke, template=None):
    """S3: only a smoke renders until S3 is lifted, and then only a template that builds the character parts renders
    production refs (module docstring). A --template that is not mh:<folder> refuses either way."""
    built = built_for(template)
    if smoke is not True and not (S3_LIFTED is True and set(CHARACTER_PARTS) <= set(built)):
        raise RenderError(PRODUCTION_REFUSAL)


def pool_skin_rows(shot):
    """The skin rows of one pooled-mean screening shot as [{name, args}] (its skin cell before the render)."""
    return [{'name': n, 'args': dict(kw)} for n, kw in shot['skin']]


def pool_start_rows(shot, built):
    """The full-episode start rows of one pooled-mean screening shot as [{name, args}] (ruling 1, 17 Nov; module
    docstring): episode.start_calls(POOL_START_SEED, 'r3a_pool_mean/<ref>', the shot's skin rows, built=built), the
    function the runner starts a full episode with. With skin not built (the topo template; shot None) the start of no
    task row: start_calls(..., [], built), the env start alone."""
    EP = _episode()
    built = tuple(built)
    if 'skin' in built:
        calls, ref = [(n, dict(kw)) for n, kw in shot['skin']], shot['ref']
    else:
        calls, ref = [], 'front_default'
    rows, _rec = EP.start_calls(POOL_START_SEED, f'r3a_pool_mean/{ref}', calls, built=built)
    return [{'name': n, 'args': dict(kw)} for n, kw in rows]


def _camera():
    """scene_server/prim/camera (the module the backend's shot rules are; pure Python): RECORD_VERSION, MATCH_NEED."""
    if SCENE not in sys.path:
        sys.path.insert(0, SCENE)
    from prim import camera as PC
    return PC


def _key_named(obj, name, depth=0):
    if depth > 64:
        return True
    if isinstance(obj, dict):
        return any(k == name or _key_named(v, name, depth + 1) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_key_named(v, name, depth + 1) for v in obj)
    return False


def record_problem(record):
    """None when record is a shot record P24c's full tasks can use, else why not: shot_m1_v1 with every
    prim/camera.MATCH_NEED key (match:<ref> copies them), projection.mm_per_px_face_ctr a positive number and res two
    positive ints (S57's compare_shape reads both from the ref's record)."""
    PC = _camera()
    if not isinstance(record, dict):
        return 'the worker returned no shot record'
    if record.get('version') != PC.RECORD_VERSION:
        return f'the shot record is not {PC.RECORD_VERSION}'
    miss = [k for k in PC.MATCH_NEED if k not in record]
    if miss:
        return f'the shot record lacks {len(miss)} key(s) of prim/camera.MATCH_NEED ({miss[0]})'
    proj = record.get('projection')
    v = proj.get('mm_per_px_face_ctr') if isinstance(proj, dict) else None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        return 'the shot record has no positive projection.mm_per_px_face_ctr (compare_shape reads it)'
    res = record.get('res')
    if not (isinstance(res, (list, tuple)) and len(res) == 2 and all(type(x) is int and x > 0 for x in res)):
        return 'the shot record has no res [width, height] of positive ints (compare_shape reads it)'
    return None


def check_record(record, where):
    """record_problem as a RenderError, right after each render (a hold stops at its first unusable record)."""
    why = record_problem(record)
    if why:
        raise RenderError(f'{where}: {why}')


def shot_line(row):
    """One shot_records.jsonl line (P24c's form): canonical compact JSON, UTF-8, '\\n'-terminated; NaN refuses."""
    return (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def shot_record_row(row, record):
    """P24c's shot_records row of one rendered image: {image_sha256: the stored (pngstrip'd) bytes'
    sha256, as in the G14 row; person_id: the G14 row's (the pooled mean's is r3a_markers.POOL_MEAN_ID); shot: the
    G14 label (the ref); record: the worker's img['shot'] as returned, never redacted}, as its line reads back. The
    record must pass record_problem (before and after its JSON form), be JSON without NaN, hold no label key
    (R-1: r3a_dataset.LABEL_KEYS), and give the row's shot summary fields (SUMMARY_CHECKED) again; anything else refuses."""
    where = f'{row.get("person_id")} {row.get("ref")}'
    check_record(record, where)
    pid = _target().M.POOL_MEAN_ID if row.get('person_id') == 'r3a_pool_mean' else row.get('person_id')
    if not (isinstance(row.get('image_sha256'), str) and SHA_HEX.fullmatch(row['image_sha256'])
            and isinstance(pid, str) and pid and isinstance(row.get('ref'), str) and row['ref']):
        raise RenderError(f'{where}: the row has no image sha256, person or ref')
    try:
        back = json.loads(shot_line({'image_sha256': row['image_sha256'], 'person_id': pid, 'shot': row['ref'],
                                     'record': record}))
    except (TypeError, ValueError):
        raise RenderError(f'{where}: the shot record is not JSON (or holds NaN)') from None
    check_record(back['record'], where)                            # again, as the line reads back
    if any(_key_named(back['record'], k) for k in ('age',)):         # r3a_dataset.LABEL_KEYS
        raise RenderError(f'{where}: R-1: a label key in the shot record')
    summ, got = row.get('summary') or {}, shot_summary(back['record'])
    bad = [k for k in SUMMARY_CHECKED if got.get(k) != summ.get(k) or k not in summ]
    if bad:
        raise RenderError(f'{where}: the shot record disagrees with the row\'s shot summary ({bad[0]})')
    return back


def shot_summary(rec):
    """The fields of the worker's shot record a smoke reports (no HDRI id, no face number)."""
    rec = rec or {}
    be = rec.get('bust_edge') or {}
    h3 = rec.get('h3') or {}
    return {'resolved': rec.get('resolved'), 'h3_zone': h3.get('zone') if isinstance(h3, dict) else h3,
            'would_clamp': be.get('would_clamp'), 'face_frac_asked': rec.get('face_frac_asked'),
            'face_frac_applied': rec.get('face_frac_applied'), 'clipped_share': rec.get('clipped_share'),
            'face_clipped_share': rec.get('face_clipped_share'), 'ev': rec.get('ev'),
            'ev_clipped': rec.get('ev_clipped'), 'res': rec.get('res'), 'mask_source': rec.get('mask_source')}


def scrub(text, calls):
    """text with every hdri_id named in calls replaced (no HDRI id in a log or a message)."""
    for _n, kw in calls:
        h = kw.get('hdri_id') if isinstance(kw, dict) else None
        if isinstance(h, str) and h:
            text = text.replace(h, '<hdri id>')
    return text


def scrub_detail(text, hdri=()):
    """A backend refusal detail as the hold's log may keep it: the session's HDRI ids (longest first), then paths and
    file names replaced, whitespace folded to one line, at most DETAIL_CHARS characters."""
    t = str(text)
    for h in sorted((h for h in hdri if isinstance(h, str) and h), key=len, reverse=True):
        t = t.replace(h, '<hdri id>')
    t = DETAIL_FILE.sub('<file>', DETAIL_PATH.sub('<path>', t))
    return ' '.join(t.split())[:DETAIL_CHARS]


def detail_mark(details):
    """(items kept, items counted) of a backend.Details now: refusal_details' starting point."""
    if details is None:
        return 0, 0
    return len(details.items), details.n


def refusal_details(details, mark, hdri=()):
    """The backend's refusal details added since mark (backend.Details: items capped, n counts every one), one
    scrubbed line each: '<ref> <where> <type>: <detail>'; when the cap kept fewer than were added, a last line says
    how many are missing. The 17 Nov h3 stop (dev30610's skin.set_texture, ref d1) left no evidence: this is it."""
    if details is None:
        return []
    kept, counted = mark
    new = list(details.items[kept:])
    out = [scrub_detail(f'{it.get("ref")} {it.get("where")} {it.get("type")}: {it.get("detail")}', hdri)
           for it in new]
    lost = details.n - counted - len(new)
    if lost > 0:
        out.append(f'{lost} more details were not kept (the backend\'s detail cap)')
    return out


HDRI_NOT_IN_CATALOGUE = 'is not in the catalogue'


def env_cell(session, label, calls, smoke=False):
    """The env cell. Returns env_status: 'built' or, SMOKE-ONLY, 'built without env.set_hdri: the HDRI is not in
    this server's catalogue (P3 pending)'. Without smoke any refusal raises."""
    try:
        session.cell(label, calls)
        return 'built'
    except RenderError as e:
        if not (smoke is True and 'env.set_hdri refused' in str(e) and HDRI_NOT_IN_CATALOGUE in str(e)):
            raise
    session.cell(label + ' (no hdri)', [c for c in calls if c[0] != 'env.set_hdri'])
    return 'built without env.set_hdri: the HDRI is not in this server\'s catalogue (P3 pending)'


# --------------------------------------------------------------------------------------------- one generator session
def check_self_test(probs, smoke=False):
    """Zero problems pass. smoke=True (SMOKE-ONLY, see KNOWN_SELF_TEST) also passes exactly the known problem.
    Anything else refuses. Returns whether the known problem was accepted."""
    allowed = (KNOWN_SELF_TEST,) if smoke is True else ()
    other = [p for p in probs if p not in allowed]
    if other:
        raise RenderError(f'self test: {len(other)} problems: ' + '; '.join(str(p)[:160] for p in other[:4]))
    return KNOWN_SELF_TEST in probs


class Session:
    """One generator session: Episode's construction (pins, worker, begin, backend, self test, template, Server, bind,
    control token) and its commit-time checks, with the R-1 self test of the module docstring."""

    def __init__(self, faces, label, device='GPU', threads=2, nice=19, budget=400, smoke=False, template=None,
                 r3a_pool=None, r3a_start_person=None, expr=False):
        install_hook()
        kind, char = template_spec(template)
        self.built = built_for(template) + (('expr',) if expr and kind == 'mh' else ())   # expressions: only for
        #                                              a draw that has a non-neutral shot (run() asks); mh template
        B, S, F = _imports()
        self.B, self.S, self.F = B, S, F
        pins = B.pin_problems()
        if pins:
            raise B.unpinned_error(pins)
        # r3a_pool (S1 enabler): a v2 pool document; the screening authority then admits that pool's v2
        # faces and takes that pool's pooled mean as its start (R3aFaceAuthority.start_problems)
        # r3a_start_person (S2, amendment 2026-11-18c): an S2 start candidate (person_id, seed, k, sha256); the
        # screening authority then takes start_of that person as its start, recomputed (passed only when given)
        sp = {} if r3a_start_person is None else {'r3a_start_person': r3a_start_person}
        self.fa = F.authority_class()(faces, screening=True, r3a_pool=r3a_pool, **sp)
        if kind == 'mh':                      # the MetaHuman template: a converter import of the character folder
            tpl = {'kind': 'mh', 'char': char, 'id': f'mh:{os.path.basename(char.rstrip("/"))}'}
        else:
            tpl = {'kind': 'topo', 'face': F.POOL_MEAN_FACE, 'library': F.LIBRARY_NAME,
                   'id': f'topo:{F.POOL_MEAN_FACE}'}
        wargs = ['--device', device, '--lib', B.MH_LIB]
        env = dict(GPU_ENV) if device == 'GPU' else None
        t0 = time.time()
        self.worker = B.WorkerClient.start(threads=threads, nice=nice, env=env, extra_args=wargs)
        self.timing = {'worker_start_s': round(time.time() - t0, 2)}
        self.backend = None
        try:
            self.worker.call('begin', episode=label)
            self.backend = B.BlenderBackend(worker=self.worker, face=self.fa, template=tpl, mode='generator',
                                            built=self.built)
            known = check_self_test(self.backend.self_test(), smoke=smoke)
            self.self_test = {'smoke_allowance_used': known}
            t0 = time.time()
            self.template_info = self.backend.load_template()
            self.timing['template_s'] = round(time.time() - t0, 2)
            self.server = S.Server(self.backend, budget=budget)
            self.backend.bind(self.server)
            self.tok = self.server.attach('control')
        except BaseException:
            self.close()
            raise

    hdri = ()

    def scrub(self, text, calls=()):
        """text with every hdri_id this session sent, or calls name, replaced (longest first)."""
        ids = set(self.hdri) | {kw.get('hdri_id') for _n, kw in calls if isinstance(kw, dict)}
        return scrub(text, [(None, {'hdri_id': h}) for h in sorted((h for h in ids if isinstance(h, str) and h),
                                                                    key=len, reverse=True)])

    def load_face(self, face_id, sha256):
        return self.backend.load_face(face_id, self.F.LIBRARY_NAME, sha256=sha256)

    def end(self, ok):
        S, t = self.S, self.server.tx
        checks = getattr(self.backend, 'commit_checks', ())
        if ok and t is not None and checks:
            need = sorted(S.changed_ns(t['doc0'], self.server.doc) & set(checks))
            if need:
                try:
                    self.backend.materialize()
                except S.Refused as e:
                    r = self.server.end(False, abnormal='refused')
                    r['notes'].append(self.scrub(f'the cell was undone at commit: {str(e)[:300]}'))
                    return r
        return self.server.end(ok)

    def cell(self, label, calls):
        """Run calls in one transaction; any refused call undoes the cell and raises RenderError (HDRI ids scrubbed)."""
        self.hdri = tuple(self.hdri) + tuple(kw['hdri_id'] for _n, kw in calls
                                             if isinstance(kw, dict) and isinstance(kw.get('hdri_id'), str))
        self.server.begin(label, client=self.tok)
        mark = detail_mark(getattr(self.backend, 'details', None))
        res = []
        for n, kw in calls:
            r = self.server.handle(n, kw, client=self.tok)
            if isinstance(r, dict) and 'error' in r:
                self.end(False)
                raise self.refusal(f'{label}: {n} refused: {str(r["error"])[:300]}', calls, mark)
            res.append(r)
        out = self.end(True)
        if not (isinstance(out, dict) and out.get('ok') is True):
            raise self.refusal(f'{label}: the cell did not commit: {str((out or {}).get("notes"))[:300]}', calls,
                               mark)
        return res

    def refusal(self, text, calls, mark):
        """RenderError(text, HDRI ids scrubbed) with .details: refusal_details since mark, which also go to stderr
        (the hold's log), one 'refusal detail:' line each. The error's text is unchanged (env_cell reads it)."""
        e = RenderError(self.scrub(text, calls))
        hdri = set(self.hdri) | {kw.get('hdri_id') for _n, kw in calls if isinstance(kw, dict)}
        e.details = refusal_details(getattr(self.backend, 'details', None), mark, hdri)
        for line in e.details:
            print(f'refusal detail: {line}', file=sys.stderr, flush=True)
        return e

    def render(self, label, tier):
        r = self.cell(label, [('render', {'views': ['front'], 'tier': tier})])[0]
        ims = r.get('ok') if isinstance(r, dict) else None
        if not isinstance(ims, list) or len(ims) != 1:
            raise RenderError(self.scrub(f'{label}: render returned {str(r)[:200]}'))
        return self.server.images[ims[0]['image_id']]

    def close(self):
        if self.backend is not None:
            self.backend.close()
        elif getattr(self, 'worker', None) is not None:
            self.worker.close()


# --------------------------------------------------------------------------------------------- the driver
def write_once(path, data):
    """r3a_target.write_once (O_EXCL and O_NOFOLLOW; the same bytes again pass): refusals as RenderError."""
    T = _target()
    try:
        T.write_once(path, data)
    except T.TargetError as e:
        raise RenderError(str(e)) from None


def write_new(path, data):
    """Create a file that must not exist yet (r3a_target.write_excl: O_EXCL, O_NOFOLLOW)."""
    try:
        _target().write_excl(path, data)
    except FileExistsError:
        raise RenderError(f'{os.path.basename(path)} exists: a render folder is written once') from None


def pngstrip():
    """design/primitives/proto/pngstrip, the module the episode server publishes references with, registered as
    'pngstrip' (the server's own import finds this module); another module of that name refuses."""
    m = sys.modules.get('pngstrip')
    if m is None:
        spec = importlib.util.spec_from_file_location('pngstrip', PNGSTRIP)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        sys.modules['pngstrip'] = m
    if os.path.realpath(getattr(m, '__file__', '') or '') != os.path.realpath(PNGSTRIP):
        raise RenderError('another pngstrip module is loaded')
    return m


def stripped(data):
    """Whether data is a stripped PNG: pngstrip.stripped_problem's read-only check (strip's chunks only, one IDAT
    that is one complete zlib stream, nothing after IEND). R3b: the old check re-deflated every image at
    level 9 (3.6 s a picture at full quality: over an hour for a 540-person block, twice)."""
    return pngstrip().stripped_problem(data) is None


def keep_image(img, dst):
    """Store the worker's render in the screening folder as an episode publishes it (part 3b): the stored file
    holds exactly pngstrip.strip(raw), applied once, here, before hashing and screening. Returns the sha256 of those
    bytes (image_sha256 in every row downstream). A render strip refuses (not a PNG, too large) raises RenderError."""
    P = pngstrip()
    with open(img['file'], 'rb') as f:
        raw = f.read(P.MAX_BYTES + 1)
    try:
        data = P.strip(raw)
    except ValueError as e:
        raise RenderError(f'{os.path.basename(dst)}: the render is not a PNG pngstrip takes ({str(e)[:80]})') from None
    write_once(dst, data)
    return hashlib.sha256(data).hexdigest()


def has_expression(targets):
    """True when a shot of these targets is not neutral: its session then builds expressions (Session(expr=True))."""
    return any(sh.get('expression') != 'neutral' for t in targets for sh in t['shots'])


def render_target(target, faces, out, device, tier, threads=2, smoke=False, template=None, r3a_pool=None,
                  session=None):
    """A target's refs: [{person_id, ref, shot, image_sha256, size, tier, shot summary, character, smoke}].
    r3a_pool: the Session's (run's --pool-doc; passed only when given). session (R3b): a Session to render
    in, kept open for the next person (run's --reuse: the template loads once per group of people, not once per
    person; every row of a person's cells is set again for the next one, so nothing carries over)."""
    check_production(smoke, template)
    T = _target()
    pid, ssha = target['person_id'], target['meta']['face_state_sha256']
    rows, t0 = [], time.time()
    pk = {} if r3a_pool is None else {'r3a_pool': r3a_pool}
    s = session or Session(faces, f'r3a-screen-{pid}', device=device, threads=threads, smoke=smoke,
                           template=template, expr=has_expression([target]), **pk)
    try:
        s.load_face(pid, ssha)
        if set(CHARACTER_PARTS) <= set(s.built):              # S3: the target table's character rows
            s.cell(f'{pid} character', character_calls(target))
            character = T.sha_of(T.character_rows(target))
        else:
            character = None                                   # the topo template (a smoke only: check_production)
        env_status = env_cell(s, f'{pid} env', env_calls(target['env']['record']), smoke=smoke)
        os.makedirs(os.path.join(out, pid), exist_ok=True)
        posed = False                 # expressions: a shot's expression rows in one cell before its render
        for sh in target['shots']:
            try:
                xr = [(r['name'], r['args']) for r in _expr().expr_rows(sh)]
            except _expr().TargetError as e:
                raise RenderError(str(e)) from None
            if xr and 'expr' not in s.built:
                raise RenderError(f'{pid} {sh["ref"]}: not neutral (this session builds no expression: the '
                                  f'MetaHuman template with the expression basis does)')
            if xr or posed:
                s.cell(f'{pid} {sh["ref"]} expression', [('expr.reset', {})] + xr)
            posed = bool(xr)
            s.cell(f'{pid} {sh["ref"]} camera', shot_calls(sh))
            img = s.render(f'{pid} {sh["ref"]} render', tier)
            check_record(img.get('shot'), f'{pid} {sh["ref"]}')
            h = keep_image(img, os.path.join(out, pid, f'{sh["ref"]}.png'))
            rows.append({'person_id': pid, 'ref': sh['ref'], 'shot': sh['shot'], 'image_sha256': h,
                         'size': list(img['size']), 'tier': tier, 'yaw_asked': sh['slots']['camera.set_view']['yaw_deg'],
                         'h3_zone_drawn': sh['h3']['zone'], 'env_class': target['env']['class'],
                         'env_source': target['env']['source'], 'env_status': env_status,
                         'character_rows_sha256': character, 'smoke': smoke is True,
                         'summary': shot_summary(img.get('shot')), '_record': img.get('shot')})
        if posed:                     # nothing carries over to the next person of a reused session
            s.cell(f'{pid} expression off', [('expr.reset', {})])
        timing = dict(s.timing, total_s=round(time.time() - t0, 1), self_test=s.self_test)
    finally:
        if session is None:
            s.close()
    return rows, timing


def render_pool_mean(pool_sha, faces, out, device, tier, threads=2, smoke=False, template=None, r3a_pool=None,
                     r3a_start_person=None):
    """The pooled mean's renders in its full-episode start (pool_start_rows; module docstring) at the default camera (no
    camera call): with skin built, its 32 screening shots (r3a_target.pool_screen_shots): one start cell after the face
    load (the first shot's start rows), then per shot one skin cell and a render, so each render's document holds that
    shot's start rows exactly (checked: every shot's start rows are its skin rows plus the same others); each row
    records their sha256. On the topo template (a smoke only) one render in the start of no task row, never screened.
    r3a_pool: the Session's (S1 enabler: the v2 pooled mean of that pool, rendered by runner/r3a_presets.py
    render-mean); r3a_start_person: the Session's (S2: a start candidate, rendered by r3a_presets.py render-start)."""
    check_production(smoke, template)
    T = _target()
    _B, _S, F = _imports()
    t0 = time.time()
    rows = []
    sp = {} if r3a_start_person is None else {'r3a_start_person': r3a_start_person}
    s = Session(faces, 'r3a-screen-pool-mean', device=device, threads=threads, smoke=smoke, template=template,
                r3a_pool=r3a_pool, **sp)
    try:
        s.load_face(F.POOL_MEAN_FACE, pool_sha)
        os.makedirs(os.path.join(out, 'r3a_pool_mean'), exist_ok=True)
        base = {'person_id': 'r3a_pool_mean', 'shot': None, 'tier': tier, 'yaw_asked': None, 'h3_zone_drawn': None,
                'env_class': None, 'env_source': 'episode start environment', 'env_status': POOL_ENV_STATUS,
                'smoke': smoke is True}
        if 'skin' in s.built:
            shots = T.pool_screen_shots()
            starts = [pool_start_rows(sh, s.built) for sh in shots]
            others = starts[0][len(shots[0]['skin']):]
            for sh, st in zip(shots, starts):
                k = len(sh['skin'])
                if st[:k] != pool_skin_rows(sh) or st[k:] != others:
                    raise RenderError(f'pool mean {sh["ref"]}: its start rows are not its skin rows plus the start '
                                      f'rows every shot shares')
            s.cell('pool mean start', [(r['name'], r['args']) for r in starts[0]])
            for sh, st in zip(shots, starts):
                skin = pool_skin_rows(sh)
                s.cell(f'pool mean {sh["ref"]} skin', [(r['name'], r['args']) for r in skin])
                img = s.render(f'pool mean {sh["ref"]} render', tier)
                check_record(img.get('shot'), f'pool mean {sh["ref"]}')
                h = keep_image(img, os.path.join(out, 'r3a_pool_mean', f'{sh["ref"]}.png'))
                rows.append(dict(base, ref=sh['ref'], image_sha256=h, size=list(img['size']),
                                 character_rows_sha256=T.sha_of(st), summary=shot_summary(img.get('shot')),
                                 _record=img.get('shot')))
        else:
            st = pool_start_rows(None, s.built)
            s.cell('pool mean start', [(r['name'], r['args']) for r in st])
            img = s.render('pool mean render', tier)
            h = keep_image(img, os.path.join(out, 'r3a_pool_mean', 'front_default.png'))
            rows.append(dict(base, ref='front_default', image_sha256=h, size=list(img['size']),
                             character_rows_sha256=T.sha_of(st), summary=shot_summary(img.get('shot')),
                             note='skin not built on the topo template: one render, never screened',
                             _record=img.get('shot')))
        timing = dict(s.timing, total_s=round(time.time() - t0, 1), self_test=s.self_test)
    finally:
        s.close()
    return rows, timing


def template_label(template):
    """The render manifest's template field."""
    _B, _S, F = _imports()
    return (f'topo:{F.POOL_MEAN_FACE} (identity_v21)' if template is None else
            f'mh:{os.path.basename(template_spec(template)[1].rstrip("/"))}')


def pool_folder_problems(pool_dir, pool_sha, template, tier, device):
    """(problems, pool_from): why POOL_FOLDER cannot stand in for this run's pooled-mean renders (--skip-pool; module
    docstring), and when it can, {screen_manifest_sha256, renders_sha256, n_rows} for the new manifest."""
    T = _target()
    try:
        out, sm, rows = _render_folder(pool_dir)
    except RenderError as e:
        return [str(e)], None
    built = list(built_for(template)) + ['camera']
    probs = []
    for k, want in (('pool_mean_state_sha256', pool_sha), ('template', template_label(template)), ('built', built),
                    ('tier', tier), ('device', device)):
        if sm.get(k) != want:
            probs.append(f'its {k} is not this run\'s')
    if 'pool_from' in sm:
        probs.append('it skipped the pooled mean itself')
    if probs:
        return probs, None
    shots = T.pool_screen_shots()
    mine = [r for r in rows if r.get('person_id') == 'r3a_pool_mean']
    if sorted(str(r.get('ref')) for r in mine) != sorted(sh['ref'] for sh in shots):
        return ['its pooled-mean rows are not the screening shots, each once'], None
    got = {r['ref']: r for r in mine}
    pb = tuple(b for b in built if b != 'camera')
    for sh in shots:
        r = got[sh['ref']]
        if (r.get('env_status'), r.get('character_rows_sha256')) != (POOL_ENV_STATUS,
                                                                      T.sha_of(pool_start_rows(sh, pb))):
            return [f'its row of {sh["ref"]} is not in the shot\'s full-episode start rows'], None
        try:
            img = _read_nofollow(os.path.join(out, 'r3a_pool_mean', f'{sh["ref"]}.png'))
        except OSError:
            return [f'its image of {sh["ref"]} cannot be read'], None
        if hashlib.sha256(img).hexdigest() != r.get('image_sha256'):
            return [f'its image of {sh["ref"]} is not the row\'s image_sha256'], None
    return [], {'screen_manifest_sha256': sha256_file(os.path.join(out, 'screen_manifest.json')),
                'renders_sha256': sm['renders_sha256'], 'n_rows': len(mine)}


def mem_available_gib():
    """MemAvailable of this machine in GiB (None where /proc/meminfo has none)."""
    try:
        with open('/proc/meminfo') as f:
            return int(next(ln for ln in f if ln.startswith('MemAvailable')).split()[1]) / 1048576
    except (OSError, StopIteration, ValueError):
        return None


def rss_gib(pid):
    """[resident now, peak] of a process in GiB (None where it cannot be read)."""
    try:
        with open(f'/proc/{int(pid)}/status') as f:
            st = dict(ln.split(':', 1) for ln in f if ':' in ln)
        return [round(int(st['VmRSS'].split()[0]) / 1048576, 2), round(int(st['VmHWM'].split()[0]) / 1048576, 2)]
    except (OSError, KeyError, ValueError, TypeError):
        return None


def worker_pid(sess):
    """The pid of a session's Blender (None where it cannot be told)."""
    w = getattr(sess, 'worker', None)
    return getattr(w, 'pid', None) or getattr(getattr(w, 'proc', None), 'pid', None)


def gpu_mib(pid=None):
    """{'used': MiB in use on each GPU, 'worker': MiB of the process pid where the driver tells it} from nvidia-smi;
    None without one. A record for sizing how many streams fit a GPU, never a check."""
    import subprocess
    try:
        used = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=10).stdout.split()
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=10).stdout
        mine = [x.split(',')[1].strip() for x in apps.splitlines() if x.split(',')[0].strip() == str(pid)]
        return {'used': [int(x) for x in used if x.isdigit()], 'worker': int(mine[0]) if mine and mine[0].isdigit() else None}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def run(manifest_path, pool_state, out, first=None, people=None, device='GPU', tier='P2', threads=2, smoke=False,
        template=None, skip_pool=None, code=None, pool_doc=None, reuse=1, min_free_gib=None, expr_draw=False, pose_draw=False):
    """Render a draw's refs into a screening folder (module docstring). Refused before any session: a run without
    --smoke (check_production, S3) or with a --template that is not mh:<folder>; a draw folder release would refuse
    (check_draw_dir, then check_block_dir with each target.json: the stop marker, a stopped draw, no clean reachability
    count, a record or state file that is not the manifest's); no person selected; an --out that holds renders.jsonl
    or screen_manifest.json already; skip_pool (--skip-pool) with --smoke, or a folder pool_folder_problems refuses.
    code: code_note()'s dict, recorded as the manifest's 'code' (checked again here: the worker.py it hashed).
    pool_doc (--pool-doc at --pool-doc-sha256; the pin patch, while no start is pinned): (path, sha256) of a
    v2 pool document; every session's screening authority then holds it (r3a_pool: its start is that pool's pooled
    mean, recomputed, so --pool-state must be that mean's state file), and the manifest records it as pool_doc."""
    check_production(smoke, template)
    if code is not None and (not isinstance(code, dict) or tuple(sorted(code)) != CODE_NOTE_KEYS + ('worker_sha256',)
                             or code['worker_sha256'] != sha256_file(_imports()[0].WORKER_PY)):
        raise RenderError('code is code_note()\'s record of this tree\'s worker.py')
    install_hook()
    T = _target()
    _B, _S, F = _imports()
    doc = None
    if pool_doc is not None:
        try:
            doc = F.read_pool_doc(pool_doc[0], pool_doc[1], 'given')
        except F.R3aFaceError as e:
            raise RenderError(f'--pool-doc: {e}') from None
    if os.path.basename(manifest_path) != 'manifest.json':
        raise RenderError('--manifest is a draw folder\'s manifest.json')
    base = os.path.dirname(os.path.abspath(manifest_path))
    try:
        mfst = T.check_draw_dir(base, 'render')
        rows = mfst['people']
        if people:
            rows = [r for r in rows if r['person_id'] in set(people)]
        if first is not None:
            rows = rows[:first]
        if not rows:
            raise RenderError('no person of the draw is selected')
        targets = []
        for r in rows:
            rec, _row = T.block_record(base, r['person_id'])
            T.check_block_dir(base, r['person_id'], rec)
            if pose_draw:                                 # --pose-draw (Round A): r3a_round_a's drawn poses, any photo
                import runner.r3a_round_a as RA
                rec = RA.with_round_a_poses(rec)
            targets.append(_expr().with_expression(rec) if expr_draw else rec)      # --expr-draw: the person's
            #                  drawn expression on every photo but the main one; off, the stored records as they are
    except T.TargetError as e:
        raise RenderError(str(e)) from None
    for n in ('renders.jsonl', 'screen_manifest.json', SHOT_RECORDS):
        if os.path.lexists(os.path.join(out, n)):
            raise RenderError(f'{n} exists in --out: a render folder is written once')
    with open(pool_state, 'rb') as f:
        pool_sha = hashlib.sha256(f.read()).hexdigest()
    pool_from = None
    if skip_pool is not None:
        if smoke:
            raise RenderError('--skip-pool is for production refs only (never with --smoke)')
        probs, pool_from = pool_folder_problems(skip_pool, pool_sha, template, tier, device)
        if probs:
            raise RenderError('--skip-pool refused: ' + '; '.join(probs))
    faces = {F.POOL_MEAN_FACE: {'path': os.path.abspath(pool_state), 'sha256': pool_sha}}
    for r in rows:
        faces[r['person_id']] = {'path': os.path.join(base, r['dir'], 'state.json'), 'sha256': r['face_state_sha256'],
                                 'block': mfst['block'], 'recipe_sha256': r['recipe_sha256']}
    os.makedirs(out, exist_ok=True)
    all_rows, timings = [], {}
    dk = {} if doc is None else {'r3a_pool': doc}                 # passed only when --pool-doc is given
    stopped = None                    # R3b: the person the run stopped before, when memory ran low
    for g in range(0, len(targets), max(1, int(reuse))):          # R3b: --reuse people per session (1: as R3a)
        group = targets[g:g + max(1, int(reuse))]
        sess = None
        free = mem_available_gib()
        if stopped is not None or (min_free_gib and free is not None and free < min_free_gib):
            stopped = stopped or group[0]['person_id']
            break
        if len(group) > 1:
            sess = Session(faces, f'r3a-screen-{group[0]["person_id"]}', device=device, threads=threads, smoke=smoke,
                           template=template, expr=has_expression(group),
                           budget=max(16 * len(group), 4 * sum(len(t['shots']) for t in group)) + 10,
                           **dk)   # a person: at most 4 P2 pictures (4 units each)
        try:
            for t in group:
                free = mem_available_gib()                        # before every person: a clean early end, not a fail
                if min_free_gib and free is not None and free < min_free_gib:
                    stopped = t['person_id']
                    break
                rr, tm = render_target(t, faces, out, device, tier, threads, smoke, template=template, session=sess,
                                       **dk)
                if sess is not None:
                    tm['worker_rss_gib'] = rss_gib(worker_pid(sess))
                    tm['mem_available_gib'] = None if free is None else round(free, 1)
                    tm['gpu_mib'] = gpu_mib(worker_pid(sess)) if device == 'GPU' else None
                    print(json.dumps({'person': t['person_id'], 'total_s': tm.get('total_s'),
                                      'worker_rss_gib': tm['worker_rss_gib'], 'free_gib': tm['mem_available_gib'],
                                      'gpu_mib': tm['gpu_mib']}),
                          flush=True)
                all_rows += rr
                timings[t['person_id']] = tm
        finally:
            if sess is not None:
                sess.close()
    if stopped is not None:
        targets = [t for t in targets if t['person_id'] in timings]
        print(json.dumps({'stopped_before': stopped, 'done': len(targets),
                          'why': f'MemAvailable under {min_free_gib} GiB'}), flush=True)
        if not targets:
            raise RenderError(f'no person rendered: MemAvailable is under {min_free_gib} GiB')
    if pool_from is None:
        prows, ptm = render_pool_mean(pool_sha, faces, out, device, tier, threads, smoke, template=template, **dk)
        all_rows += prows
        timings['r3a_pool_mean'] = ptm
    records = [r.pop('_record', None) for r in all_rows]          # P24c's shot records: never in renders.jsonl
    shot_rows = [shot_record_row(r, rec) for r, rec in zip(all_rows, records)]
    if len({r['image_sha256'] for r in shot_rows}) != len(shot_rows):
        raise RenderError('two images of the folder have the same sha256 (shot_records keys by it)')
    srec = b''.join(shot_line(r) for r in shot_rows)
    data = ''.join(json.dumps(r, sort_keys=True) + '\n' for r in all_rows).encode()
    write_new(os.path.join(out, 'renders.jsonl'), data)
    write_new(os.path.join(out, SHOT_RECORDS), srec)
    sm = {'version': VERSION, 'not_for_use': NOT_FOR_USE, 'draw_manifest_sha256': sha256_file(manifest_path),
          'block': mfst['block'], 'tier': tier, 'device': device,
          'template': template_label(template),
          'built': list(built_for(template)) + ['camera'], 'people': [t['person_id'] for t in targets],
          'pool_mean_state_sha256': pool_sha, 'n_images': len(all_rows), 'timings': timings,
          'renders_sha256': hashlib.sha256(data).hexdigest(), 'blocked_label_opens': len(BLOCKED),
          'shot_records_sha256': hashlib.sha256(srec).hexdigest(), 'n_shot_records': len(shot_rows),
          'png': {'pngstrip_sha256': sha256_file(PNGSTRIP), 'zlib_runtime': zlib.ZLIB_RUNTIME_VERSION},
          'pool_start': {'function': 'scene_server/episode.start_calls', 'seed': POOL_START_SEED,
                         'episode_version': _episode().VERSION},
          'smoke': smoke is True}
    if pool_from is not None:
        sm['pool_from'] = pool_from
    if expr_draw:
        sm['expr_draw'] = _expr().EXPR_DRAW_VERSION
    if pose_draw:
        import runner.r3a_round_a as RA
        sm['pose_draw'] = RA.POSE_DRAW_VERSION
    if doc is not None:
        sm['pool_doc'] = {'sha256': pool_doc[1], 'pool': F.pool_ref(doc)}
    if code is not None:
        sm['code'] = code
    write_new(os.path.join(out, 'screen_manifest.json'), json.dumps(sm, sort_keys=True, indent=1).encode())
    return sm, all_rows


# --------------------------------------------------------------------------------------------- the screen's input (S2)
def _read_nofollow(path):
    """The bytes of a regular file, opened with O_NOFOLLOW (OSError otherwise)."""
    with open(path, 'rb', opener=_target().nofollow) as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise OSError(f'{os.path.basename(path)} is not a regular file')
        return f.read()


def _render_folder(render_dir):
    """(folder, render manifest, rows) of this driver's non-smoke output (read with O_NOFOLLOW); screen_people's
    folder refusals."""
    out = os.path.abspath(render_dir)
    try:
        sm = json.loads(_read_nofollow(os.path.join(out, 'screen_manifest.json')))
        data = _read_nofollow(os.path.join(out, 'renders.jsonl'))
    except (OSError, ValueError):
        raise RenderError('the render folder has no readable screen_manifest.json and renders.jsonl') from None
    if not isinstance(sm, dict) or sm.get('version') != VERSION:
        raise RenderError(f'the render folder is not {VERSION}\'s output')
    if sm.get('smoke') is not False:
        raise RenderError('a smoke render folder is never screened (its manifest is not smoke: false)')
    if hashlib.sha256(data).hexdigest() != sm.get('renders_sha256'):
        raise RenderError('renders.jsonl is not at the render manifest\'s renders_sha256')
    try:
        rows = [json.loads(ln) for ln in data.decode().splitlines() if ln.strip()]
    except ValueError:
        raise RenderError('renders.jsonl is not JSON lines') from None
    if not all(isinstance(r, dict) for r in rows):
        raise RenderError('renders.jsonl holds a row that is not an object')
    if any(r.get('smoke') is not False for r in rows):
        raise RenderError('renders.jsonl holds a smoke row (smoke not false); smoke renders are never screened')
    return out, sm, rows


def shot_records(render_dir):
    """The folder's shot_records.jsonl rows (P24c's form), read with O_NOFOLLOW at the render manifest's
    shot_records_sha256: every line shot_line's canonical form with exactly SHOT_ROW_KEYS, each record shot_m1_v1 with
    every MATCH_NEED key, image_sha256 unique, and exactly one row per renders.jsonl row (its image_sha256, person,
    the pooled mean's as POOL_MEAN_ID, and ref). Refuses otherwise (RenderError)."""
    out, sm, rows = _render_folder(render_dir)
    try:
        data = _read_nofollow(os.path.join(out, SHOT_RECORDS))
    except OSError:
        raise RenderError(f'the render folder has no readable {SHOT_RECORDS}') from None
    if hashlib.sha256(data).hexdigest() != sm.get('shot_records_sha256'):
        raise RenderError(f'{SHOT_RECORDS} is not at the render manifest\'s shot_records_sha256')
    lines = data.split(b'\n')
    if lines[-1] != b'':
        raise RenderError(f'{SHOT_RECORDS}: the last line is torn')
    recs = []
    for ln in lines[:-1]:
        try:
            r = json.loads(ln)
        except ValueError:
            raise RenderError(f'{SHOT_RECORDS}: a line is not JSON') from None
        if not isinstance(r, dict) or tuple(sorted(r)) != SHOT_ROW_KEYS or shot_line(r) != ln + b'\n':
            raise RenderError(f'{SHOT_RECORDS}: a line is not P24c\'s row form (canonical, {SHOT_ROW_KEYS})')
        why = record_problem(r['record'])
        if why:
            raise RenderError(f'{SHOT_RECORDS}: {r["person_id"]} {r["shot"]}: {why}')
        recs.append(r)
    pool_id = _target().M.POOL_MEAN_ID
    want = sorted((r.get('image_sha256'), pool_id if r.get('person_id') == 'r3a_pool_mean' else r.get('person_id'),
                   r.get('ref')) for r in rows)
    got = sorted((r['image_sha256'], r['person_id'], r['shot']) for r in recs)
    if len({r['image_sha256'] for r in recs}) != len(recs) or got != want:
        raise RenderError(f'{SHOT_RECORDS} is not one row per render row (image, person, ref)')
    return recs


def screen_people(render_dir, block_dir):
    """The G14 screen's people rows of a render folder (r3a_target.people_row per person, in the render manifest's
    order): with screen_pool, the only builder of the screen's input from this driver's output (part 3 review S2).
    Refused (RenderError):
    a folder without this driver's screen_manifest.json and renders.jsonl (read with O_NOFOLLOW); a smoke manifest
    (smoke not False: a smoke drops an uncatalogued HDRI and accepts the known self-test problem); renders.jsonl not
    at the manifest's renders_sha256; any row whose smoke is not False; another draw (the block, draw_manifest_sha256)
    or a draw folder release would refuse (check_draw_dir, check_block_dir); rows of a person outside the manifest; a
    person whose rows are not exactly its record's refs, each once, with its record's shot, env_status 'built', the
    sha256 of its record's character rows (S3) and an image file <pid>/<ref>.png with those bytes, which pngstrip.strip
    leaves unchanged (part 3b: the screened bytes are the published bytes). The pooled mean's renders: screen_pool."""
    T = _target()
    out, sm, rows = _render_folder(render_dir)
    pids = sm.get('people')
    if not (isinstance(pids, list) and pids and len(set(pids)) == len(pids)):
        raise RenderError('the render manifest names no people')
    by_pid = {}
    for r in rows:
        by_pid.setdefault(r.get('person_id'), []).append(r)
    if set(by_pid) - set(pids) - {'r3a_pool_mean'}:
        raise RenderError('renders.jsonl holds rows of people the render manifest does not name')
    out_rows = []
    try:
        mfst = T.check_draw_dir(block_dir, 'screen input')
        msha = T.sha256_file(os.path.join(os.path.abspath(block_dir), 'manifest.json'))
        if mfst.get('block') != sm.get('block') or \
                msha != sm.get('draw_manifest_sha256'):
            raise RenderError('the render folder is not of this draw (block, draw_manifest_sha256)')
        for pid in pids:
            rec, _row = T.block_record(block_dir, pid)
            T.check_block_dir(block_dir, pid, rec)
            got = {r.get('ref'): r for r in by_pid.get(pid, [])}
            if len(got) != len(by_pid.get(pid, [])) or set(got) != {s['ref'] for s in rec['shots']}:
                raise RenderError(f'{pid}: its render rows are not its record\'s refs, each once')
            char = T.sha_of(T.character_rows(rec))
            shas = []
            for s in rec['shots']:
                r = got[s['ref']]
                if r.get('shot') != s['shot'] or r.get('env_status') != 'built' or \
                        r.get('character_rows_sha256') != char:
                    raise RenderError(f'{pid} {s["ref"]}: its render row is not its record shot\'s, built with its '
                                      f'environment and character rows')
                try:
                    img = _read_nofollow(os.path.join(out, pid, f'{s["ref"]}.png'))
                except OSError:
                    raise RenderError(f'{pid} {s["ref"]}: its image file cannot be read') from None
                if hashlib.sha256(img).hexdigest() != r.get('image_sha256'):
                    raise RenderError(f'{pid} {s["ref"]}: its image file is not the row\'s image_sha256')
                if not stripped(img):
                    raise RenderError(f'{pid} {s["ref"]}: its image file is not pngstrip.strip\'s output')
                shas.append(r['image_sha256'])
            out_rows.append(T.people_row(rec, shas))
    except T.TargetError as e:
        raise RenderError(str(e)) from None
    return out_rows


def screen_pool(render_dir, pool_rec):
    """The G14 screen's row of the pooled mean from a render folder (r3a_target.pool_people_row; part 3b, the S3
    switch): this driver's non-smoke output (_render_folder's refusals); pool_rec the pooled mean's record
    (r3a_target.pool_record) with the screening shots (pool_screen_shots) and its face at the render manifest's
    pool_mean_state_sha256; its rows exactly those shots' refs, each once, rendered in their full-episode start
    (env_status POOL_ENV_STATUS, the sha256 of pool_start_rows on the render manifest's built parts, which must build
    skin and eyes), each image file <ref>.png at the row's image_sha256 and unchanged by pngstrip.strip. The topo
    template's one render is no screening shot: refused."""
    T = _target()
    out, sm, rows = _render_folder(render_dir)
    if 'pool_from' in sm:
        raise RenderError('the render folder skipped the pooled mean (--skip-pool): screen it from its pool folder')
    built = sm.get('built')
    if not (isinstance(built, list) and set(CHARACTER_PARTS) <= set(built)):
        raise RenderError('the render folder did not build skin and eyes (a topo template render has no screening '
                          'shot)')
    built = tuple(b for b in built if b != 'camera')
    if not isinstance(pool_rec, dict) or pool_rec.get('person_id') != T.M.POOL_MEAN_ID or \
            (pool_rec.get('meta') or {}).get('face_state_sha256') != sm.get('pool_mean_state_sha256'):
        raise RenderError('the pool record is not the pooled mean this render folder rendered')
    try:
        shots = T.pool_screen_shots()
    except T.TargetError as e:
        raise RenderError(str(e)) from None
    if pool_rec.get('shots') != shots:
        raise RenderError('the pool record\'s shots are not the screening shots (pool_screen_shots)')
    mine = [r for r in rows if r.get('person_id') == 'r3a_pool_mean']
    got = {r.get('ref'): r for r in mine}
    if len(got) != len(mine) or set(got) != {sh['ref'] for sh in shots}:
        raise RenderError('the pooled mean\'s render rows are not its screening shots, each once (a topo template '
                          'render has none)')
    shas = []
    for sh in shots:
        r = got[sh['ref']]
        if r.get('env_status') != POOL_ENV_STATUS or \
                r.get('character_rows_sha256') != T.sha_of(pool_start_rows(sh, built)):
            raise RenderError(f'r3a_pool_mean {sh["ref"]}: its render row is not the shot\'s, in its full-episode '
                              f'start rows')
        try:
            img = _read_nofollow(os.path.join(out, 'r3a_pool_mean', f'{sh["ref"]}.png'))
        except OSError:
            raise RenderError(f'r3a_pool_mean {sh["ref"]}: its image file cannot be read') from None
        if hashlib.sha256(img).hexdigest() != r.get('image_sha256'):
            raise RenderError(f'r3a_pool_mean {sh["ref"]}: its image file is not the row\'s image_sha256')
        if not stripped(img):
            raise RenderError(f'r3a_pool_mean {sh["ref"]}: its image file is not pngstrip.strip\'s output')
        shas.append(r['image_sha256'])
    try:
        return T.pool_people_row(pool_rec, shas)
    except T.TargetError as e:
        raise RenderError(str(e)) from None


def main(argv=None):
    ap = argparse.ArgumentParser(prog='r3a_render.py')
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--pool-state', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--first', type=int, default=None)
    ap.add_argument('--people', default='')
    ap.add_argument('--device', default='GPU', choices=('GPU', 'CPU'))
    ap.add_argument('--tier', default='P2', choices=('P0', 'P1', 'P2'))
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--template', default=None,
                    help='mh:<character folder>: the MetaHuman template (skin and eyes; production refs once S3 is '
                         'lifted); without it the topo template (a smoke only)')
    ap.add_argument('--skip-pool', default=None, metavar='POOL_FOLDER',
                    help='an earlier production render folder of the same pooled mean, template, tier and device: '
                         'the pooled mean is not rendered again (module docstring)')
    ap.add_argument('--code-note', default=None, metavar='JSON',
                    help='{base_commit, worker_fix_commit, worker_fix_diff_sha256, episode_version}: the code this '
                         'folder renders with, recorded in its manifest as code (with worker_sha256)')
    ap.add_argument('--pool-doc', default=None, metavar='POOL.json',
                    help='a v2 pool document (with --pool-doc-sha256): the sessions\' start is its pooled mean, '
                         'recomputed (run\'s pool_doc; while no start is pinned)')
    ap.add_argument('--pool-doc-sha256', default=None)
    ap.add_argument('--min-free-gib', type=float, default=None,
                    help='end the folder early and cleanly before a person when MemAvailable is under this')
    ap.add_argument('--reuse', type=int, default=1, metavar='N',
                    help='R3b: render N people per session (the template loads once per N people); 1: one session '
                         'per person, as R3a')
    ap.add_argument('--expr-draw', action='store_true',
                    help='expressions: every photo but the main one carries the person\'s drawn expression '
                         '(r3a_expr.with_expression); off by default')
    ap.add_argument('--pose-draw', action='store_true',
                    help='Round A: the photos r3a_round_a.pose_draw names (the main one too) show an expression; '
                         'not with --expr-draw')
    ap.add_argument('--smoke', action='store_true',
                    help='SMOKE-ONLY: accept the one known self_test problem, the refused document start, until P13\'s '
                         'backend change (never for production refs)')
    a = ap.parse_args(argv)
    if (a.pool_doc is None) != (a.pool_doc_sha256 is None):
        raise SystemExit('--pool-doc and --pool-doc-sha256 go together')
    if os.path.realpath(a.out).startswith(os.path.realpath(ROOT) + os.sep):
        raise SystemExit('--out must lie outside the repository (renders stay on D:)')
    if not os.environ.get('CHARGEN_SESSION_BASE'):
        os.environ['CHARGEN_SESSION_BASE'] = tempfile.mkdtemp(prefix='r3a-render-')     # 0700, removed below
        own = os.environ['CHARGEN_SESSION_BASE']
    else:
        own = None
    code = code_note(a.code_note) if a.code_note else None
    try:
        sm, rows = run(a.manifest, a.pool_state, a.out, first=a.first, code=code,
                       people=[p for p in a.people.split(',') if p] or None, device=a.device, tier=a.tier,
                       threads=a.threads, smoke=a.smoke, template=a.template, skip_pool=a.skip_pool, reuse=a.reuse,
                       min_free_gib=a.min_free_gib, pool_doc=None if a.pool_doc is None else (a.pool_doc, a.pool_doc_sha256),
                       expr_draw=a.expr_draw, pose_draw=a.pose_draw)
    finally:
        if own:
            shutil.rmtree(own, ignore_errors=True)
    print(json.dumps({'n_images': sm['n_images'], 'people': len(sm['people']), 'blocked_label_opens': len(BLOCKED),
                      'env_status': sorted({f'{r["env_source"]}: {r["env_status"]}' for r in rows}),
                      'zones': sorted({str(r['summary']['h3_zone']) for r in rows}),
                      'resolved': sum(r['summary']['resolved'] is True for r in rows),
                      'unique_image_sha256': len({r['image_sha256'] for r in rows}),
                      'pool_skipped': 'pool_from' in sm, 'n_shot_records': sm['n_shot_records'],
                      'timings_s': {k: v['total_s'] for k, v in sm['timings'].items()}}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
