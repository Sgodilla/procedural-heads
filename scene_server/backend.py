"""BlenderBackend: the real back end behind the prototype's Server (BUILD_PLAN 1.2, M0). chargen scene_server, 12 Nov
2026. Runs in the episode process (plain Python 3.12 + numpy, one BLAS thread; the episode process sets the thread
variables before numpy loads, and FaceAuthority refuses an interpreter that is not the pinned numpy + OpenBLAS or whose
loaded OpenBLAS runs another thread count: pin_problems). The proto Server stays the authority: this object is the
`sim` it takes, and it implements the hooks Server calls (refs, on_prim, measure, find, default_for, face_note, fork,
catalogue) plus the new ones (render, rebuild, digests, close). Blender is a per-episode worker (worker.py) that only
caches the document.

The authority's face (REVIEW1 must-fix 4). After EVERY call the face weights W are recomputed from the canonical face
state, never accumulated:
    base     face.start_from (a pool mean: v2.1's start table, below) if the document has a start, else
             doc.load_face (generator only: the exact stored state of a library-qualified face, facelib). load_face is
             refused once the document has a face part, so a start in the document always came after the load: the
             later call wins (M1 ruling 3), with S6's replaced-edits note
    fit      face.fit_measured (placed_fit.PlacedFit: serverlib/fit_measured.FaceFit, float64, 3 Gauss-Newton steps,
             frozen basis; on a v2.1 start its observation includes the start's fixed T_place and its prior is the
             v2.1 faces' pooled covariance, the pinned fit_prior_v21)
    mixes    face.mix_region per region in FACE_REGIONS order: w_g = (1 - share) w_g(base after fit) + share P
    deltas   the SUMMED delta of each feature (doc.face_sum), features in FACE_ADJUST order:
             z = sum_f total_f D[:, col_f];  W += (B z) reshaped     (controls_anchored.npz D, WeightSpace B)
    exactify per group (identity_spec.exactify via e2lib.Model.face_dict), coefficients recomputed from the weights
The live server and a rebuild that replays the exported file reach the same face state, so they run the same float
path and W is equal bytes on one box (1e-9 across machines). rest = face_model.rest_from_presets(state) (float32,
DNA cm), sent to the worker as 406,140 raw bytes with a sha256 (REVIEW1 should-fix 4).

Placed faces (M1 item 1; facelib). A face of a placed library (identity_v2, identity_v21) carries T_place [22, 3],
its groups' translations; W alone gives v1's placement. Its unedited rest is rest_from_presets(stored state,
check_mix=False) after facelib verified the state with WP4's rebuild2 (v2) or rebuild21 (v2.1); an edited one is
face_dict(W') with the placement added group by group in the verifier's order: v2's deltas on the placed groups, then
(v2.1) the person's offset on every group (versions 'e2_face_edit_v2', 'e2_face_edit_v21'; T_place stays fixed
through edits: re-anchoring would undo an adjust_eye_height); rest64 = Model.rest(W) + Dtr @ T_place. A v2.1 face's W
is read from its verified state (library_weights), never through e2lib's load_face_weights or load_level (the
adoption's condition 2). face.mix_region on a placed face is refused with api.json's text unless the authority serves
the placed mix (placed-edits change 2, below). face.fit_measured on a loaded placed face is refused (FIT_PLACED_TEXT; a
fit needs a start, so the proto does not reach it).

face.mix_region on EVERY face (R2 ruling (f) of 15 Nov 2026: refused for R2 unless G5 passes before the G28 freeze; a
G5 package may lift it with evidence): a default FaceAuthority refuses every face.mix_region call at call time
(check_call) with api.json's tier1 text, and weight_parts refuses any canonical state with a mix (a replayed file
too): on a placed face unless placed_mix, on an unplaced one (an identity_v1 load, the registered v1 start) unless
unplaced_mix. unplaced_mix is the M0/M1 tests' flag for the v1 machinery (mixes on v1 faces), never an episode's:
self_test() names such an authority, so Episode refuses to start on it.

The face record (FaceEval.record(): digests and shot records) names its library on EVERY face: a load's
library, identity_v21 for a v2.1 start, identity_v1 for the registered v1 start. Every result of a v2.1 start carries
facelib.V21_INTERIM_FLAG (C12's interim rule in code: R2 uses v22; nothing uses v2.1 for kept start_from examples or
targets until G18).

The export (R2 ruling 2 of 15 Nov 2026): this backend has rebuild(), so the proto Server runs the real server's path:
the canonical file writes each face feature's summed delta as the generator-only face.set_delta(feature, total_mm),
and rebuild() replays it in a replay server (Server(replay=True)), the only one that applies it. canonical() reads the
sums (doc.face_sum), so the live server and its rebuild reach the same face state.
face.fit_measured's reply (rulings notes 2 and 5) is {ok, moved_mm_p95, quality, cleared_deltas, text}:
what THIS call did to the face. moved_mm_p95: how far the head moved from the face before the call; quality: each
targeted feature's residual (face - target) / se on the face before the call (its fit, mixes and deltas) and on the
served face after it, on the fit's own observation; cleared_deltas: the face deltas the fit cleared (FaceAuthority.
fit_report). Not returned: prior_d2, guard_scale (api.json says they are not returned; neither predicts whether a fit
helped, review of 1b section 6). The proto Server's reply hook answers only for a sim with prim_reply (Sim2); this
backend has none, so the proto's reply value is None and bind's handle wrapper puts the report in its place (R1-N2).
The iris: a fit given none of the 6 iris arguments (the proto Server takes all 6 or none;
compare_shape's fit_args has no iris row in R3a) keeps the 3 iris features at the fit's base, the start face's own
values, as targets with se IRIS_HOLD_SE_MM, so they do not drift (they moved up to 4.6 mm when simply left out); the
reply then carries iris='held_at_start' (proto/fit_reply.py v2). With all 6 given the fit is the unchanged one.
FaceAuthority.fit_refusal names the faces a fit is refused on, with FIT_PLACED_TEXT: a loaded placed face and a loaded
face outside identity_v1 (R3a's faces: no prior is pinned for them). Through the server a loaded face is refused
earlier, by the proto (the document has no face_start); compare_shape's provider asks fit_refusal so its fit_args row is
printed only where a fit is served. No face state carries a label key.

The start face. face.start_from() (no arguments) writes {library,
table_sha256} into the canonical state, library = facelib.start_library() (identity_v21) and its pinned start table's
sha256: canonical() adds them, so the export (face.start_from()) and its rebuild reach the same state. The start is the
table's one pool row (facelib.StartTable; pool 'all': every one of the 1,199 faces): W = the pool mean, offset zero, T_place = the pool mean of each placed group's v2 delta; its state is face_dict(W) with the deltas
added (version 'e2_face_start_v21', a 'placement' and a 'start' block: e2lib's weights-only readers refuse it), its rest
rest_from_presets(check_mix=False), rest64 = Model.rest(W) + Dtr @ T_place; summed deltas keep T_place fixed. On the
first use of the pool the bare start's rest key must equal the table's rest32_sha256, the face whose G1-G3 the builder
checked; else the pool is refused. face.mix_region on a v2.1 start is refused (PlacedFaceRefusal, ruling
Q2 of item 3) unless the authority serves the placed mix (below): NO TRAINING DATA may be generated with a
v2.1 start followed by a mix until both conditions of change 2's rule (below) hold. A registered start {} (no
library: the M0/M1 records) is the mean of all 1,200 v1 L2 faces, flagged "v1 (flag-only)";
only a FaceAuthority made with v1_starts=True (the M0/M1 tests of the v1 machinery) writes it for new calls, and its
results carry the flag.
A v2.1 start's face record (FaceEval.record(): digests and shot records) names its start, pool.ref() = {library, pool,
n, ids_sha256, table_sha256}, so a replay under a re-pinned table differs in its digests and fails
closed on a digest compare; loaded faces and v1 starts have no 'start' key (their records are unchanged). Coordinator
ruling 1 of 13 Nov: real-server exports made before the item 3 commit that contain face.start_from are v1 faces (the
v1 pool mean, unflagged) and are never replayed as training data without a digest compare against their stored
records; ruling 2: no training data uses start_from on v2.1 until the placed-face fit has landed and been reviewed.

face.mix_region on a placed face (placed-edits change 2; rulings Q1 rel): built, and still behind
api.json's tier1 refusal. A FaceAuthority refuses it with api.json's text unless it was made with placed_mix=True:
change 2's tests and rehearsals only, never an episode's. BlenderBackend's own authority (no face=: Episode's and
episode.py main's) is a default one, and self_test() names a placed_mix authority, so Episode refuses to start on one
. Every result of a placed mix carries PLACED_MIX_FLAG, which holds the training exporter's
text stamp (design/primitives/dataengine/exporter.py STAMP_TEXT), and every digests() of a placed_mix authority holds
the exporter's not_for_training key, so the exporter refuses a record that holds either. The rule:
NO TRAINING DATA may be generated with a placed mix (face.mix_region on a v2.1 start, or on a v2 or v2.1 load) until
BOTH queue item (g) "1c", mix_region's reply measured on the face with its mixes (WP1 rulings note 3 item 3(g) and
note 5 item 6), has landed and been reviewed, AND the post-E7 proto change lifts api.json's tier1 refusal;
PLACED_MIX_FLAG is dropped only then. Sim2 does not refuse face.mix_region yet (WP2's open item, SPEC Y-8:
make_example's Sim2.on_prim refuses expr.* only), so Sim2 data is not mix-free either. The weights mix as for unplaced
faces, w_g = (1 - share) w_g(base after fit) + share P; each mixed group's patches then get T'_g = T_g +
region_delta (WP4's identity_spec_v2.region_delta: shape = the placed face after the mixes, place = the placed base,
both under the base's T_place; translation only), so the group's head-skin anchor stays where the base had it. The
neck (patch 19, the anchor patch) keeps its T: its A in the placement table is -7,310 (< 0), WP4's group_anchor
refuses a group whose A does not sum to > 0, and patch 19 never moves (WP4's apply_offset refuses it too);
T_place[19] == 0 is checked after every edit. The summed deltas come after the mixes and keep T' fixed. The state
carries 'mix_placement' {rule, delta_cm, kept, base_t_place_sha256} (e2lib's weights-only readers refuse it);
t_place_sha256 and FaceEval.t_place are T'; rest64 = Model.rest(W) + Dtr @ T'. The guards are change 1's (G3
against the unedited base's counts; a start's are 0), with v1's guards on the unplaced state too (below).

face.fit_measured on a v2.1 start (placed-edits change 1): T_place stays the start's, FIXED (the
region placement, not identity evidence), and the observation is T-aware: placed_fit.PlacedFit observes the 13
features on Model.rest_sub(W) + Dtr @ T_place, with FaceFit's STORED Jacobian and 3 Gauss-Newton steps, mu = the
start's W and S = the pooled covariance of the 1,199 v2.1 faces (facelib's pinned fit_prior_v21, built by
fit_prior_v21.py; review NOTE-5), shrunk as FaceFit shrinks its own. The state is the start's (start_state over
face_dict(W_fit)), version 'e2_face_start_v21'. A registered v1 start keeps FaceFit.fit at its bytes (v1 prior, no T).

Edited placed faces are guarded at call time (placed_guard.PlacedGuard): every edited face of a placed
base (a v2 / v2.1 load with mixes or deltas, a v2.1 start with a fit, mixes or deltas) must pass v1's guards
(placed_guard.V1Check under v1_arithmetic, Sampler2's check without its pools since R1-LF: layout, finite, nearest
preset >= 0.25) on its UNPLACED state (face_dict(W)'s
coefficients, no placement) and on its placed coefficients, as WP4's acceptance rule checks v1's state of a face before
its placed state (identity_spec_v2.Sampler2.accept; review of change 2, R1-5: T adds distance on the translation
entries, so a face that copies a preset's shapes passed on its placed coefficients alone), G1 == 0, G2 <= 14.85 and G3
(eye-region edges under 0.5x, flipped triangles: each no more than the unedited base's counts; a v2.1 start's are 0),
and keep the anchor patch 19 at zero. A failure refuses the call with the guard and the face's numbers. The state
records them in a top-level block state['edit_guard'] = {rule, base (the base's G3 counts and where they come from),
numbers, unplaced (v1's guards on the unplaced state: v1_guards, near_preset_distance)}, so a reader sees why a face
whose base has G3 > 0 was served; e2lib's weights-only readers refuse a state that carries it. Unedited faces and v1
faces are not guarded here (the libraries' and the start table's checks cover them).

Call-time refusals: a call the worker would refuse later is refused at call time, before the cell can
commit it. In M0 the worker builds the face, the default studio rig and the default camera only, so every primitive
of another part is refused as "not built yet". expr.* and render(expression != "neutral") are refused with api.json
v3.3's text, exactly (not_built_text, as Sim2). The mirrors of the worker's own checks (mh_env check_light_args, the
iris pattern file) are wired here for the parts M1 adds (MIRRORS, enabled per namespace with `built`); checks that
need Blender (the light check) run at cell commit through Episode.end (materialize the namespaces in commit_checks,
roll the cell back on a refusal). self_test() runs catalogue.backend_problems: the episode refuses to start on any.

Skin (P6): built by default on the template that carries a skin material
(SKIN_TEMPLATES: the box's MetaHuman template; default_built), or when `built` names it. specs() sends skin's spec,
built from the document by skinspec.build_spec (no hidden default: a document without a skin source is refused at
materialize; a library file that cannot be read is an infra fault, review S2), with ABSENT keys
for the upstream parts this backend does not send (cache.with_keys); materialize sends the tint records beside it
(skinspec.tint_wire). Skin calls are checked when made (check_skin_call: skin.check_call, then the whole spec with a
missing index or tone filled in: the library set and the redness table). find('skin') and catalogue('skin') answer from
skin_find's table, built at run time from the library's pinned files. The laptop topo template has no UV map and
no skin material: it sends no skin, and its skin calls are refused as not built.

Eyes (P5; phase 2 Q1-Q7 and N5): built by default on the template that carries the eye map and
eye material (EYE_TEMPLATES: the box's MetaHuman template; default_built), or when `built` names it. specs() sends
eyes' spec (prim/eyes.py: the resolved iris rows, the pinned pattern sha256, the lid-shadow strengths from gen). The
laptop topo template has no eye map: it sends no eyes, and its eye calls are refused with eyes.NOT_ON_TEMPLATE.
eyes.set_pupil_diameter is refused on every template (tier1, M1b). world.set_eye_occlusion is generator-only: the
control op set_eye_occlusion stores it in gen['eye_occlusion'] (refused unless mode 'generator', values refused out of
range, never clamped; dropped when equal to the defaults), a rebuild replays it through the proto's REPLAY_CALLS in
the replay cell, and the document's world.* slot never enters the program or the scene key.
"""
import copy
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))                 # procedural-heads/scene_server
ROOT = os.path.dirname(HERE)                                      # procedural-heads
PRIM = os.path.join(ROOT, 'design', 'primitives')
PROTO = os.path.join(PRIM, 'proto')
for _p in (os.path.join(PRIM, 'serverlib'), os.path.join(PRIM, 'e2_face'), PRIM, PROTO, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cache as C  # noqa: E402
import digest as DG  # noqa: E402
import facelib as FL  # noqa: E402
import wire  # noqa: E402
import scene_doc as SD  # noqa: E402
from prim import camera as PC  # noqa: E402  (P4: the camera part and the shot rules)
from prim import env as PE  # noqa: E402          (P3: the env spec, find and set_hdri's texts; pure)
from prim import eyes as E  # noqa: E402
from prim import hair as HR  # noqa: E402        (R3b: the hair and brows specs and the style lanes; pure)
from prim import hdri_manifest as HMF  # noqa: E402   (P3: the drawable manifest; pure)
from prim import looks as LK  # noqa: E402        (P6's skin part: pure Python and numpy, no bpy)
from prim import skin as SKIN  # noqa: E402
from prim import skin_find as SF  # noqa: E402
from prim import skinlib  # noqa: E402
from prim import skinspec as SKS  # noqa: E402
from exprlib import basis as XB  # noqa: E402     (expressions, 22 Nov: the pose of a document; numpy only)

BLENDER = os.environ.get('CHARGEN_BLENDER') or os.path.join(ROOT, 'vendor', 'blender', 'blender-5.2.3-linux-x64',
                                                            'blender')
WORKER_PY = os.path.join(HERE, 'worker.py')
MH_LIB = os.environ.get('CHARGEN_MH_LIB') or '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
SKIN_ROOT = os.path.join(MH_LIB, 'skins2k')       # P6: skinlib's library and find('skin')'s files (the worker's too)
SKIN_TEMPLATES = ('mh',)                          # templates with a skin material and DiffuseUV (topo has neither)
E2_OUT = os.environ.get('CHARGEN_E2_OUT') or '/data/chargen_data/primitives_2026-11-11/e2_face'
REGION_PATCHES = {'scalp': (0,), 'temples': (1, 2), 'back_of_head': (3,), 'forehead': (4,), 'brows': (5, 6),
                  'eyes': (7, 8), 'upper_cheeks': (9, 10), 'ears': (11, 12), 'nose': (13,), 'lower_cheeks': (14, 15),
                  'mouth': (16,), 'chin': (17,), 'jaw_under': (18,), 'neck': (19,), 'jaw_sides': (20, 21)}
VIEWS_M0 = ('front', 'left34', 'right34', 'left90', 'right90')
SESSION_CALLS = ('render', 'show', 'zoom', 'find', 'budget', 'refs', 'image_file')
REST_BYTES = 33845 * 3 * 4
# the 9 LOD0 meshes in rest_from_presets order (worker.MESH_NAMES / MESH_COUNTS; m1_item8_test checks they agree)
MESH_COUNTS = (24049, 4246, 660, 770, 770, 552, 2144, 268, 386)
MESH_OFFS = tuple(sum(MESH_COUNTS[:k]) for k in range(len(MESH_COUNTS) + 1))
HEAD_MESH, EYE_L_MESH, EYE_R_MESH = 0, 3, 4
IOD_RANGE_M = (0.045, 0.085)                  # worker.refresh_head: "not a head in metres" outside it
# M0 review SHOULD: the scene worker gets an allow-list of the environment, never the episode's whole environment
# (keys, tokens and the agent harness's variables stay out of Blender). WorkerClient.start(env=...) adds to it.
WORKER_ENV = ('PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'LANGUAGE', 'LC_ALL', 'LC_CTYPE', 'LC_NUMERIC', 'TZ', 'TMPDIR',
              'XDG_CONFIG_HOME', 'XDG_CACHE_HOME', 'XDG_DATA_HOME', 'XDG_RUNTIME_DIR', 'LD_LIBRARY_PATH',
              'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'CUDA_CACHE_PATH', 'CUDA_CACHE_MAXSIZE',
              'NVIDIA_VISIBLE_DEVICES', 'NVIDIA_DRIVER_CAPABILITIES', 'BLENDER_USER_RESOURCES',
              'NUMPY_MADVISE_HUGEPAGE', 'OPENCV_FOR_THREADS_NUM', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'MKL_NUM_THREADS', 'PYTHONHASHSEED', 'MH_ENV_CATALOGUE', 'MH_ENV_FROZEN', 'MH_ENV_HDRI_MAPS',
              'MH_ENV_HDRI_DIRS', 'CHARGEN_HAIR_STORE', 'CHARGEN_HAIR_LANE', 'CHARGEN_HAIR_MAX_POINTS',
              'CHARGEN_MH_ANCHORS')         # the UV points read off your MetaHuman head (mh_hair/build_mh_anchors.py)
RENDER_RETRIES = 2                            # an infrastructure fault (GPU out of memory) is retried, then refused
RETRY_WAIT_S = (2.0, 5.0)


def black_frames(out, raw):
    """30 Nov 2026 (the fa1 box: after a GPU out-of-memory render the retry "succeeded" and every later render of the
    episode was an all-black frame, so the model re-rendered to the turn cap and a final step's target read as
    unmeasured): the returned frames that decode as images and are all black (every pixel 0). A frame that does not
    decode, or one outside the render directory raw, is not judged here (the file checks after the loop see it).
    Such a render is an infrastructure fault (kind black_frame): retried, then refused, and the runner voids the
    episode (an all-black frame recorded but recovered by a retry is a recovered render, as for gpu_oom)."""
    try:
        from PIL import Image
    except ImportError:                       # an authority without Pillow judges nothing (the box runner has it)
        return []
    bad = []
    for f in (out.get('files') if isinstance(out, dict) else None) or []:
        p = f.get('path') if isinstance(f, dict) else None
        if not isinstance(p, str) or os.path.islink(p) or not os.path.isfile(p) or \
                os.path.dirname(os.path.realpath(p)) != os.path.realpath(raw):
            continue
        try:
            with Image.open(p) as im:
                a = np.asarray(im.convert('RGB'))
        except Exception:                     # noqa: BLE001 - not an image: not this check's call
            continue
        if a.size and int(a.max()) == 0:
            bad.append(os.path.basename(p))
    return bad


DETAIL_CAP = 256


def _refused():
    import server as S                        # the proto Server's Refused: raising it rolls the call back
    return S.Refused


def worker_environment(base=None, extra=None):
    """The scene worker's environment: the WORKER_ENV names present in `base` (default os.environ), then `extra`
    (the trusted caller's own additions), then NUMPY_MADVISE_HUGEPAGE=0 unless set."""
    base = os.environ if base is None else base
    e = {k: base[k] for k in WORKER_ENV if k in base}
    e.update({str(k): str(v) for k, v in (extra or {}).items()})
    e.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
    return e


class Details:
    """Refusal details the agent must not see (M0 review SHOULD): worker log tails, tracebacks, paths and exception
    texts. The agent's refusal carries a fixed text and a reference ('d<n>'); the details stay here (Episode.stats,
    the runner's side only) and, when CHARGEN_DETAIL_LOG names a file, are appended to it as JSON lines."""

    def __init__(self, cap=DETAIL_CAP, path=None):
        self.items, self.n, self.cap = [], 0, cap
        self.path = path if path is not None else os.environ.get('CHARGEN_DETAIL_LOG')

    def add(self, where, e, **extra):
        self.n += 1
        item = dict({'ref': f'd{self.n}', 'where': str(where)[:64], 'type': type(e).__name__,
                     'detail': str(e)[:4000], 't': round(time.time(), 3)}, **extra)
        if len(self.items) < self.cap:
            self.items.append(item)
        if self.path:
            try:
                with open(self.path, 'a') as f:
                    f.write(json.dumps(item, default=str) + '\n')
            except OSError:
                pass
        return item['ref']


class FaceGeometryError(ValueError):
    """The authority's mirror of the worker's head checks failed: the text is computed from the face only, so it may
    reach the agent."""


def head_geometry(rest_cm):
    """worker.refresh_head's two checks on a float32 rest (DNA cm, rest_from_presets order), in Blender metres
    (to_blender: x, -z, y): the interocular distance of the two eyeball centres and the facing (the eye midpoint
    lies on the -Y side of the head's y-midpoint). Returns {'interocular_m', 'forward_y', 'problems'}."""
    V = np.asarray(rest_cm, np.float32)
    bl = np.empty(V.shape, np.float64)
    bl[:, 0], bl[:, 1], bl[:, 2] = V[:, 0] * np.float32(0.01), -V[:, 2] * np.float32(0.01), V[:, 1] * np.float32(0.01)
    o = MESH_OFFS
    eyes = [bl[o[k]:o[k + 1]].mean(0) for k in (EYE_L_MESH, EYE_R_MESH)]
    iod = float(np.linalg.norm(eyes[0] - eyes[1]))
    em = 0.5 * (eyes[0] + eyes[1])
    skin_y = bl[o[HEAD_MESH]:o[HEAD_MESH + 1], 1]
    fwd_y = float(em[1] - 0.5 * (skin_y.min() + skin_y.max()))
    probs = []
    if not IOD_RANGE_M[0] < iod < IOD_RANGE_M[1]:
        probs.append(f'the interocular distance would be {iod * 1000:.1f} mm (a head has '
                     f'{IOD_RANGE_M[0] * 1000:.0f}-{IOD_RANGE_M[1] * 1000:.0f} mm)')
    if fwd_y > 0:
        probs.append('the face would no longer look forward (the eyes behind the middle of the head)')
    return {'interocular_m': iod, 'forward_y': fwd_y, 'problems': probs}


_NOT_BUILT = []


def not_built_text():
    """api.json v3.3's refusal text for expr.* and for render(expression != "neutral") (each expr primitive's tier1
    field: refused with "..."), read the way Sim2 reads it (make_example._not_built_text), so the prototype's worlds,
    Sim2 and the real server refuse with the same words (coordinator ruling 3, M0 exit 9)."""
    if not _NOT_BUILT:
        with open(os.path.join(PRIM, 'api.json')) as f:
            api = json.load(f)
        for p in api['primitives']:
            m = re.search(r'refused with "([^"]+)"', str(p.get('tier1') or '')) if p['name'].startswith('expr.') \
                else None
            if m:
                _NOT_BUILT.append(m.group(1))
                break
        else:
            raise ValueError('api.json has no expr.* tier1 refusal text (v3.3)')
    return _NOT_BUILT[0]


_MIX_REFUSAL = []
PLACED_MIX_RULE = 'mix_region_relative_v1'          # placed-edits change 2: the state's mix_placement rule
# The training exporter's stamp (design/primitives/dataengine/exporter.py STAMP_KEY and STAMP_TEXT; m1_placed_mix_test
# checks they are the exporter's): exportable() refuses a record that holds the key, or the text in any string, at any
# depth. Every result of a placed mix carries PLACED_MIX_FLAG (flags, face record, digests, shot records), and every
# digests() of a placed_mix authority holds the key, so the exporter refuses them (R1-1 and R1-2).
NOT_FOR_TRAINING_KEY = 'not_for_training'
NOT_FOR_TRAINING_TEXT = 'TEST ONLY, never export to training'
PLACED_MIX_FLAG = 'placed mix (placed edits change 2, behind api.json tier1): TEST ONLY, never export to training'
PLACED_MIX_AUTHORITY = ('a placed_mix=True authority (placed edits change 2: tests and rehearsals only): TEST ONLY, '
                        'never export to training')
PLACED_MIX_SELF_TEST = ("face: placed_mix serves face.mix_region on placed faces for change 2's tests and rehearsals "
                        "only (api.json refuses it); an episode never serves it")
UNPLACED_MIX_SELF_TEST = ("face: unplaced_mix serves face.mix_region on unplaced (v1) faces for the M0/M1 tests of the "
                          "v1 machinery only (R2 ruling (f): refused on every face); an episode never serves it")


def mix_refusal_text():
    """api.json v3.4's refusal text for face.mix_region (its tier1 field: refused with "..."; SPEC Y-8), read like
    not_built_text. M1 item 1 refuses it on placed faces; item 6 extends it to every face."""
    if not _MIX_REFUSAL:
        with open(os.path.join(PRIM, 'api.json')) as f:
            api = json.load(f)
        for p in api['primitives']:
            if p['name'] == 'face.mix_region':
                m = re.search(r'refused with "([^"]+)"', str(p.get('tier1') or ''))
                if m:
                    _MIX_REFUSAL.append(m.group(1))
                    break
        else:
            raise ValueError('api.json has no face.mix_region tier1 refusal text (v3.4)')
    return _MIX_REFUSAL[0]


FIT_PLACED_TEXT = ('face.fit_measured is not available yet on this face; the call changed nothing (the face.adjust_* '
                   'edits work on it)')


# ============================================================================================ S55/S67: the authority's build
# serverlib/basis_xkernel_test.py passed in this build (12 Nov 2026, ~/venvs/chargen-model: ALL_PASS on 4
# OpenBLAS kernels, default kernel bit-identical to the reference; /data/chargen_data/agent_tmp/wp1/xkernel_authority/).
# Another build must pass that test before the pin moves. ONE BLAS thread: more threads change W's bytes (M0 review:
# 4 threads, 835 elements, max |dW| 1.5e-14). The thread count is read from the LOADED OpenBLAS, not the environment:
# the variables only count when they are set before numpy loads (entry points set them; this checks they did).
# CPython 3.12: the pinned numpy is a cp312 build, and this makes that pin explicit. W no longer depends on
# builtins.sum (compensated from 3.12 on, left to right before): since the sum-fix landing (patch 01), identity_spec and
# anchors_spec add with anchors_spec.lr_sum, a plain left-to-right loop. Before it, a left-to-right builtins.sum changed
# W in 192 of PREREG_m1_entry's 201 states (max 1.9e-15); after it, amendment A1's double build (13 Nov, the
# normal build against one with builtins.sum swapped to a left-to-right sum) gave W, the float32 and the float64 rest in
# equal bytes in all 201 states.
AUTHORITY_PIN = {'numpy': '2.5.4', 'openblas': '0.3.34.106.0', 'blas_threads': 1, 'python': (3, 12)}
BLAS_ENV = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')


def blas_runtime():
    """{'threads', 'core', 'lib'} of the OpenBLAS this process has loaded (ctypes on the library numpy mapped; None
    where unknown, e.g. a numpy without OpenBLAS such as Blender's)."""
    import ctypes
    out = {'threads': None, 'core': None, 'lib': None}
    try:
        with open('/proc/self/maps') as f:
            libs = sorted({ln.split(None, 5)[5].strip() for ln in f
                           if len(ln.split(None, 5)) == 6 and 'openblas' in os.path.basename(ln.split(None, 5)[5]).lower()})
    except OSError:
        return out
    for path in libs:
        try:
            lib = ctypes.CDLL(path)                         # already mapped: the same handle, nothing re-initialised
        except OSError:
            continue
        for pre, suf in (('scipy_', '64_'), ('', '64_'), ('', ''), ('scipy_', '')):
            get = getattr(lib, f'{pre}openblas_get_num_threads{suf}', None)
            if get is None:
                continue
            get.restype = ctypes.c_int
            out.update(threads=int(get()), lib=os.path.basename(path))
            core = getattr(lib, f'{pre}openblas_get_corename{suf}', None)
            if core is not None:
                core.restype = ctypes.c_char_p
                out['core'] = (core() or b'').decode('ascii', 'replace')
            return out
    return out


def pin_problems():
    """[] when this interpreter's numpy and OpenBLAS are the pinned ones AND the loaded OpenBLAS runs the pinned
    number of threads (S55/S67), else one line per mismatch."""
    out = []
    py = AUTHORITY_PIN.get('python')
    if py is not None and (sys.implementation.name != 'cpython' or tuple(sys.version_info[:2]) != tuple(py)):
        out.append(f"Python {sys.implementation.name} {sys.version.split()[0]}, the authority pins CPython "
                   f"{'.'.join(str(x) for x in py)} (the pinned numpy {AUTHORITY_PIN['numpy']} is a CPython 3.12 "
                   f"build)")
    if np.__version__ != AUTHORITY_PIN['numpy']:
        out.append(f"numpy {np.__version__}, the authority pins {AUTHORITY_PIN['numpy']}")
    try:
        v = str(np.show_config(mode='dicts')['Build Dependencies']['blas'].get('version'))
    except (KeyError, TypeError, AttributeError):
        v = 'unknown'
    if v != AUTHORITY_PIN['openblas']:
        out.append(f"OpenBLAS {v}, the authority pins {AUTHORITY_PIN['openblas']}")
    t = blas_runtime()['threads']
    if t is None:
        out.append('no loaded OpenBLAS reports a thread count (the authority needs the pinned OpenBLAS)')
    elif t != AUTHORITY_PIN['blas_threads']:
        out.append(f"the loaded OpenBLAS runs {t} threads, the authority pins {AUTHORITY_PIN['blas_threads']} "
                   f"(set {', '.join(BLAS_ENV)} to 1 before numpy loads)")
    return out


def unpinned_error(pins):
    return RuntimeError('the authority interpreter is not the pinned build: ' + '; '.join(pins))


# ============================================================================================ the authority's face
class PlacedFaceRefusal(ValueError):
    """An edit the real server does not make (mix_region on any face since R2 ruling (f), unless a test authority
    serves it; fit_measured on a loaded placed face), or an edited placed face its guards refuse. The text is fixed
    (api.json's for mix_region) or computed from the face alone, so it may reach the agent."""


def fit_targets(kw):
    """({feature: target mm}, {feature: se mm}) of face.fit_measured's canonical arguments, OBSERVED order: the
    features with a target only; a missing or zero se is 1.0 mm."""
    from fit_measured import OBSERVED
    tg = {f: float(kw[f + '_mm']) for f in OBSERVED if kw.get(f + '_mm') is not None}
    se = {f: float(kw.get(f + '_se_mm') or 1.0) for f in tg}
    return tg, se


IRIS_FEATURES = ('iris_spacing', 'iris_drop_nasion', 'iris_rise_menton')
IRIS_HOLD_SE_MM = 0.05                # the anchor's se, the api's lowest: the held iris moved 0.00 mm
IRIS_KEY, IRIS_HELD = 'iris', 'held_at_start'


def iris_held(kw):
    """True when face.fit_measured's arguments give none of the 6 iris arguments (absent or None)."""
    return all(kw.get(f + s) is None for f in IRIS_FEATURES for s in ('_mm', '_se_mm'))


def iris_anchor(ff, W0, t_place, tg, se):
    """(targets, ses) with the 3 iris features added at W0's own values (the fit's base, observed as the fit observes
    it: with t_place on a placed start) and se IRIS_HOLD_SE_MM. A target the call gives is never replaced."""
    from fit_measured import OBSERVED
    y0 = ff.observe_placed(W0, t_place)
    tg, se = dict(tg), dict(se)
    for f in IRIS_FEATURES:
        if f not in tg:
            tg[f], se[f] = float(y0[OBSERVED.index(f)]), IRIS_HOLD_SE_MM
    return tg, se


def round2(x):
    """A reply number: rounded to 2 decimals, -0.0 as 0.0."""
    return round(float(x), 2) + 0.0


V1_START_LIBRARY = 'identity_v1'      # the registered v1 start: the mean of the 1,200 v1 L2 faces (start_mean)


class FaceEval:
    """One evaluation of a canonical face state. source: the library face it starts from ({library, id, sha256}) or
    None (a start face); start: a v2.1 start's pool.ref() {library, pool, n, ids_sha256, table_sha256} (None
    otherwise); t_place: its [22, 3] placement (None: unplaced); flags: what every result of it carries."""
    __slots__ = ('W', 'state', 'rest', 'key', 'w_digest', 'fs', 'source', 'start', 't_place', 'flags', 'version')

    def __init__(self, W, state, rest, fs, source=None, t_place=None, flags=(), start=None):
        self.W, self.state, self.rest, self.fs = W, state, rest, fs
        self.source, self.t_place, self.flags = source, t_place, tuple(flags)
        self.start = dict(start) if start else None
        self.version = state.get('version') if isinstance(state, dict) else None
        self.key = hashlib.sha256(np.ascontiguousarray(rest, '<f4').tobytes()).hexdigest()
        self.w_digest = DG.array_digest(W)

    @property
    def placed(self):
        return self.t_place is not None

    @property
    def library(self):
        """The library the face comes from: a load's, a v2.1 start's (identity_v21), or identity_v1
        for the registered v1 start (V1_START_LIBRARY)."""
        if self.source is not None:                  # explicit by kind, never a silent fallback
            return self.source['library']
        if self.start is not None:
            return self.start['library']
        return V1_START_LIBRARY

    def record(self):
        """The face's part of digests and shot records: its library (every face: R2 ruling (j), so the exporter can
        refuse a start or target library by name), source, version, flags and placement digest, and for a v2.1 start
        its start (pool.ref(): the table it came from). The 'start' key is there for v2.1 starts
        only."""
        out = {'library': self.library, 'source': dict(self.source) if self.source else None,
               'version': self.version, 'flags': list(self.flags),
               't_place': DG.array_digest(self.t_place) if self.t_place is not None else None}
        if self.start is not None:
            out['start'] = dict(self.start)
        return out



def loaded_shape(lf):
    """The stored identity shape of a loaded varied face (r3a_faces.VARIED_LEVEL: 'shape', face.set_shape's weights on
    the start slot's state), or None for every other face."""
    st = getattr(lf, 'state', None)
    if isinstance(st, dict) and st.get('level') == 'varied' and st.get('shape') is not None:
        return st['shape']
    return None

class FaceAuthority:
    """numpy face of the authority. Everything loads on first use (the warm pool pays it once per episode process)."""

    def __init__(self, lib=MH_LIB, e2out=E2_OUT, max_cache=64, allow_unpinned=False, roots=None, v1_starts=False,
                 placed_mix=False, unplaced_mix=False):
        """v1_starts: face.start_from writes the registered v1 start {} (flagged "v1 (R55, flag-only)") instead
        of the v2.1 start table's: the M0/M1 tests of the v1 machinery only, never training data. placed_mix: serve
        face.mix_region on a placed face by the region-relative rule (placed-edits change 2) instead of refusing it with
        api.json's tier1 text: change 2's tests and rehearsals only, never training data (the module docstring's rule:
        not until 1c has landed and been reviewed AND api.json lifts its tier1 refusal). BlenderBackend.self_test()
        names such an authority, so no Episode serves it; every result of a placed mix carries PLACED_MIX_FLAG, and
        every digests() of its backends the exporter's not_for_training key. placed_mix is read-only once made: the
        gate in weight_parts runs after evaluate's cache lookup. unplaced_mix: serve
        face.mix_region on an unplaced face (an identity_v1 load, the registered v1 start) instead of refusing it with
        api.json's tier1 text: the M0/M1 tests of the v1 machinery only; self_test() names such an
        authority, and its results carry the v1 flag. Read-only, as placed_mix."""
        pins = pin_problems()                     # S55/S67 in the authority itself: W is computed here, whoever runs it
        if pins and not allow_unpinned:
            raise unpinned_error(pins)
        self.unpinned, self.blas = pins, blas_runtime()
        self.lib, self.e2out = lib, e2out
        self.libs = FL.Libraries(dict({'identity_v1': lib}, **(roots or {})))   # the pinned table (M1 item 1)
        self._model = self._ws = self._D = self._cols = self._pool = self._fit = self._guard = None
        self._guard_base = {}                     # (library, id, sha256) -> the unedited loaded face's G3 counts
        self._mean = None
        self._start_ok = set()                    # (start table sha256, pool) whose bare rest matched the table's
        self.v1_starts = bool(v1_starts)
        self._placed_mix = bool(placed_mix)
        self._unplaced_mix = bool(unplaced_mix)
        self._cache = {}
        self.max_cache = max_cache
        self.n_eval = 0

    @property
    def placed_mix(self):
        """True: this authority serves face.mix_region on placed faces (change 2's tests and rehearsals only). Set in
        __init__ and read-only, so the gate and the cached evaluations cannot disagree."""
        return self._placed_mix

    @property
    def unplaced_mix(self):
        """True: this authority serves face.mix_region on unplaced (v1) faces (the M0/M1 tests of the v1 machinery
        only; R2 ruling (f)). Set in __init__ and read-only, as placed_mix."""
        return self._unplaced_mix

    # ---- data
    @property
    def model(self):
        if self._model is None:
            import e2lib as E
            self._model = E.Model(os.path.join(self.lib, 'face_model_presets.npz'))
        return self._model

    @property
    def ws(self):
        if self._ws is None:
            import basis_guard
            import e2lib as E
            basis_guard.check(need_numpy=True)          # S55/S67: refuse a changed frozen basis
            self._ws = E.WeightSpace(self.model)
        return self._ws

    def controls(self):
        """{feature: column of controls_anchored D} for the anchored controls (E2 ctrl list)."""
        if self._cols is None:
            import e2lib as E
            with np.load(os.path.join(self.e2out, 'controls_anchored.npz'), allow_pickle=False) as z:
                self._D = np.array(z['D'], np.float64)
            with np.load(os.path.join(self.e2out, 'controls.npz'), allow_pickle=False) as z:
                ctrl = [int(x) for x in z['ctrl']]
            self._cols = {E.FNAMES[k]: k for k in ctrl}
        return self._cols

    def presets(self):
        M = self.model
        return [M.names[j] for j in M.free]

    def start_mean(self):
        """The REGISTERED v1 start {}: the mean weights of all 1,200 v1 L2 faces (pool_cache.npz). For the M0/M1
        records; new work starts from the v2.1 start table (start_pool)."""
        if self._mean is None:
            if self._pool is None:
                import e2lib as E
                with E.load_pool_cache(os.path.join(self.e2out, 'pool_cache.npz')) as z:
                    self._pool = np.array(z['W'], np.float64)
            if not len(self._pool):
                raise ValueError('the pool cache holds no faces')
            self._mean = self._pool.mean(0)
        return self._mean

    def load(self, library, face_id, replay=False, sha256=None):
        """doc.load_face's admission of a library-qualified face (facelib: the pinned table, the version dispatch,
        WP4's rebuild2 for v2, held-back faces refused for new work). Returns the LoadedFace."""
        lf = self.libs.load(library, face_id, replay=replay, sha256=sha256)
        if lf.placed:
            self._check_blocks(lf)
        return lf

    def face_of(self, ref):
        """The LoadedFace of a canonical state's 'load' ref {library, id, sha256} (the file must still be that one)."""
        if not isinstance(ref, dict) or set(ref) != {'library', 'id', 'sha256'}:
            raise FL.FaceLibraryError(f'a loaded face is named {{library, id, sha256}}, not {str(ref)[:60]}')
        return self.libs.face(ref['library'], ref['id'], ref['sha256'])

    def _check_blocks(self, lf):
        """The model's patch layout is the one WP4's apply_delta uses (once per library)."""
        self._check_layout(lf.library)

    def _check_layout(self, library):
        lib = self.libs.library(library)
        _, _, blocks = lib.verifier()
        if [tuple(b) for b in blocks] != [tuple(int(x) for x in b) for b in self.model.blocks]:
            raise FL.FaceLibraryError(f'library {library}: the presets model\'s patch layout is not the one its '
                                      f'placement uses')

    # ---- the v2.1 start
    def start_ref(self):
        """{library, table_sha256} a new face.start_from writes: the start source and its pinned table (refused, fail
        closed, when there is none)."""
        name = FL.start_library()
        return {'library': name, 'table_sha256': self.libs.start_table(name).sha256}

    def start_pool(self, st):
        """The StartPool of a v2.1 start {library, table_sha256}. The record's table must be the pinned one; on the
        first use of the pool its bare start must have the table's rest32_sha256."""
        if not isinstance(st, dict) or set(st) != {'library', 'table_sha256'}:
            raise FL.FaceLibraryError(f'a v2.1 start is {{library, table_sha256}}, not {str(st)[:80]}')
        tab = self.libs.start_table(st['library'])
        if st['table_sha256'] != tab.sha256:
            raise FL.FaceLibraryError(f'face.start_from: the start names table {str(st["table_sha256"])[:16]}, not '
                                      f'the pinned {tab.sha256[:16]} of {st["library"]}')
        pool = tab.pool()
        k = (tab.sha256, pool.name)
        if k not in self._start_ok:
            self._check_layout(pool.library)
            state, _ = self.model.face_dict(pool.W, 'scene_server')
            import face_model as FM
            rest = FM.rest_from_presets(self.start_state(state, pool), self.model.M, check_mix=False)
            key = hashlib.sha256(np.ascontiguousarray(rest, '<f4').tobytes()).hexdigest()
            if key != pool.rest32_sha256:
                raise FL.FaceLibraryError(f'face.start_from: pool {pool.name} of {pool.library}: the bare start\'s '
                                          f'rest {key[:16]} is not the start table\'s {pool.rest32_sha256[:16]} (the '
                                          f'face the table\'s G1-G3 checked); refused')
            self._start_ok.add(k)
        return pool

    def start_state(self, state, pool):
        """A v2.1 start state: face_dict's state of the start's (edited) weights with each placed group's mean v2
        delta added (WP4's apply_delta; offset zero: no apply_offset), under the start version and its blocks."""
        V2 = FL._v2()
        lib = self.libs.library(pool.library)
        _, _, blocks = lib.verifier()
        v = [float(x) for x in state['coeffs']]
        for key in pool.groups_placed:
            V2.apply_delta(v, blocks, FL.group_patches(key), pool.delta_cm[key])
        return dict(state, coeffs=v, version=pool.version,
                    placement={'rule': pool.rule, 'groups_placed': list(pool.groups_placed),
                               'delta_cm': {k: list(pool.delta_cm[k]) for k in pool.groups_placed},
                               'placement_table_sha256': lib.spec['table'][2]},
                    start=pool.ref(), t_place_sha256=DG.array_digest(pool.t_place))

    def placed_state(self, state, lf):
        """An edited state of a placed face: the mix's state with the placement added to the translation entries in
        the verifier's order: each placed group's v2 delta (WP4's apply_delta, as rebuild2 adds them), then for v2.1
        the person's offset on every group (WP4's apply_offset, as rebuild21 adds it). T_place stays fixed through
        edits."""
        V2 = FL._v2()
        _, _, blocks = self.libs.library(lf.library).verifier()
        v = [float(x) for x in state['coeffs']]
        for key in lf.placement['groups_placed']:
            V2.apply_delta(v, blocks, FL.group_patches(key), lf.placement['delta_cm'][key])
        extra = {}
        if lf.version == 'identity_v21':
            if lf.offset is None:
                raise FL.FaceLibraryError(f'{lf.library}/{lf.ref["id"]}: a v2.1 face without its offset')
            v = FL._v21().apply_offset(v, blocks, lf.offset['offset_cm'])
            extra = {'offset_basis_sha256': lf.offset['basis_sha256'], 'offset_s': lf.offset['s']}
        elif lf.offset is not None:
            raise FL.FaceLibraryError(f'{lf.library}/{lf.ref["id"]}: an offset on a {lf.version} face')
        out = dict(state, coeffs=v, version='e2_face_edit_v21' if lf.version == 'identity_v21' else 'e2_face_edit_v2',
                   source=dict(lf.ref), t_place_sha256=DG.array_digest(lf.t_place),
                   placement_table_sha256=lf.placement['table_sha256'], **extra)
        return out

    def library_weights(self, lf):
        """W [15, J] float64 of a loaded face, before any edit. v1, v2: e2lib.load_face_weights (M0's reader; after
        WP4's guard patch, v2 passes allow_placed=True). v2.1: read here from the verified state's patch_weights
        (facelib admitted it through rebuild21, which rebuilt every coefficient from these weights): e2lib's readers
        never see a v2.1 state (the adoption's condition 2)."""
        import e2lib as E
        import face_model as FM
        M = self.model
        if lf.version != 'identity_v21':
            return E.load_face_weights(M, lf.state, allow_placed=lf.placed)
        pw = lf.state['patch_weights']
        W = np.zeros((len(E.GKEYS), M.J))
        for g, key in enumerate(E.GKEYS):
            for n, x in pw[key].items():
                W[g, M.names.index(FM.short_name(n))] = float(x)
        shape = loaded_shape(lf)
        if shape is not None:                   # a varied face (r3a_faces.VARIED_LEVEL): its stored identity shape,
            z = np.asarray(shape, np.float64)   # face.set_shape's weights on the start slot's weights (a face.set_shape
            if z.shape != (self.ws.n,) or not np.isfinite(z).all():    # of the build adds to these, as on any base)
                raise FL.FaceLibraryError(f'{lf.library}/{lf.ref["id"]}: a stored shape has {z.size} weights, not '
                                          f'{self.ws.n}')
            W = W + (self.ws.B @ z).reshape(W.shape)
        return W

    def fitter(self):
        """placed_fit.PlacedFit: FaceFit (v1 prior, its bytes) plus the T-aware fit of a v2.1 start under the pinned
        v2.1 prior (facelib's fit_prior_v21, opened and checked here)."""
        if self._fit is None:
            self.model                            # e2lib first: it puts serverlib's imports on sys.path
            import placed_fit
            self._fit = placed_fit.PlacedFit(self.libs.fit_prior('identity_v21'))
        return self._fit

    def fit_report(self, pre, post, kw, cleared):
        """face.fit_measured's reply (rulings note 5): what THIS call did to the face. pre: the FaceEval
        of the face before the call (its fit, mixes, deltas and placement); post: the served face after it (the new
        fit, the mixes kept, the deltas cleared); kw: the fit's canonical arguments; cleared: the face deltas it
        cleared (the proto's note counts the same). moved_mm_p95: the p95, over the 24,049 head vertices, of the
        distance (mm) between the two faces' rests, each with its own placement (rest64). quality: {feature: {before,
        after}} for each targeted feature, (face - target) / se of pre and of post on the fit's observation (T-aware
        with a placement, FaceFit's without). Every number is rounded to 2 decimals (-0.00 is 0.00). text: the same
        numbers on one line (a tool call prints only the text). Deterministic."""
        import fit_measured as FMx
        tg, se = fit_targets(kw)
        ff = self.fitter()
        idx = [FMx.OBSERVED.index(f) for f in tg]
        y0 = ff.observe_placed(pre.W, pre.t_place)[idx]
        y1 = ff.observe_placed(post.W, post.t_place)[idx]
        nh = MESH_COUNTS[HEAD_MESH]
        moved = 10.0 * np.linalg.norm((self.rest64(post) - self.rest64(pre))[:nh], axis=1)
        p95 = round2(np.percentile(moved, 95))
        quality = {f: {'before': round2((y0[i] - tg[f]) / se[f]), 'after': round2((y1[i] - tg[f]) / se[f])}
                   for i, f in enumerate(tg)}
        n = int(cleared)
        text = (f'face.fit_measured: the head moved {p95:.2f} mm (p95) from the face before this call; cleared {n} '
                f'face deltas; residual (face - target) / se, before -> after: '
                + ', '.join(f'{f} {q["before"]:+.2f} -> {q["after"]:+.2f}' for f, q in quality.items()))
        out = {'ok': True, 'moved_mm_p95': p95, 'quality': quality, 'cleared_deltas': n, 'text': text}
        if iris_held(kw):
            out[IRIS_KEY] = IRIS_HELD
        return out

    def guard(self):
        """placed_guard.PlacedGuard over the v1 library, the placed libraries' presets and placement table."""
        if self._guard is None:
            import placed_guard as PG
            presets, table, _ = self.libs.library('identity_v21').verifier()
            self._guard = PG.PlacedGuard(self.libs.root('identity_v1'), presets, table)
        return self._guard

    def unplaced_guard(self, coeffs):
        """v1's guards on an edited placed face's UNPLACED state (face_dict(W)'s coefficients, no placement): the
        guard's own V1Check (placed_guard: Sampler2's check without its pool, label-free since R1-LF) and
        nearest_preset under v1_arithmetic, as PlacedGuard.numbers runs them on the placed coefficients
        (PlacedGuard.unplaced is this body, for a caller outside the server). Returns {'v1_guards': 'pass' or the
        failing guard, 'near_preset_distance'}. WP4's acceptance rule (identity_spec_v2.Sampler2.accept) checks v1's
        state of a face before its placed state; T adds distance on the translation entries, so the placed check alone
        served faces that copy a preset's shapes (review of change 2, R1-5: 14 regions of one preset at share 1 on
        a v2.1 start, 0.228 unplaced, 0.296 placed)."""
        import placed_guard as PG
        g = self.guard()
        g._open()                                 # its pins first, then its Sampler2, presets and scale
        v = [float(x) for x in coeffs]
        with g._V2.v1_arithmetic():
            why = g._S2.check(v)
            near = g._IS.nearest_preset(v, g.presets, g._S2.scale)
        return {'v1_guards': why or ('near_preset' if float(near[0]) < PG.NEAR_MIN else 'pass'),
                'near_preset_distance': float(near[0])}

    def guard_base(self, kind, lf):
        """The unedited base's G3 counts an edited placed face is held to, with where they come from: a
        v2.1 start's are 0 (absolute; the start table checked its bare rest), a loaded face's are measured on its
        exact stored state (cached per library, id and sha256)."""
        if kind == 'start':
            return {'G3_eye_edges_under_0.5x': 0, 'G3_tris_flipped': 0, 'source': 'v2.1 start (absolute)'}
        k = (lf.library, lf.ref['id'], lf.ref.get('sha256'))
        if k not in self._guard_base:              # the unedited rest, as evaluate() makes it: the stored state
            import face_model as FM
            rest = np.ascontiguousarray(FM.rest_from_presets(lf.state, self.model.M, check_mix=False), np.float32)
            num = self.guard().numbers(rest, lf.state['coeffs'])
            self._guard_base[k] = {'G3_eye_edges_under_0.5x': num['G3_eye_edges_under_0.5x'],
                                   'G3_tris_flipped': num['G3_tris_flipped'],
                                   'source': f'unedited base {lf.library}/{lf.ref["id"]}'}
        return dict(self._guard_base[k])

    # ---- call-time checks (must-fix 3 for the face)
    def check_call(self, name, kw):
        R = _refused()
        if name == SD.SET_DELTA:                  # a replayed sum (rebuild's replay server): its feature's control
            name = 'face.adjust_' + str(kw.get('feature'))
        if name.startswith('face.adjust_'):
            f = name[len('face.adjust_'):]
            if f not in self.controls():
                raise R(f'{name}: this control is not built yet on the real server (E2 anchors 23 controls; the eye '
                        f'placement, joint, ear and back-of-head controls come in M1b/E15)')
        elif name == 'face.mix_region':
            if not (self.placed_mix or self.unplaced_mix):      # R2 ruling (f): refused on every face
                raise R(mix_refusal_text())
            if kw.get('preset') not in self.presets():
                raise R(f'face.mix_region: preset {str(kw.get("preset"))[:64]!r} is not one of the 28 presets '
                        f'(find(kind="preset"))')
            if kw.get('region') not in REGION_PATCHES:
                raise R(f'face.mix_region: region {str(kw.get("region"))[:64]!r}')

    # ---- the canonical face state and its evaluation
    def canonical(self, doc, gen=None):
        """The face part of the document in canonical form (what the export writes and the rebuild reaches). A start
        names the start source and its pinned table (start_ref) unless v1_starts."""
        start = doc.face_start
        if start is not None and not self.v1_starts:
            start = dict(start, **self.start_ref())
        out = {'load': (gen or {}).get('load_face'), 'start': start, 'fit': doc.face_fit,
               'mix': {r: dict(doc.face_mix[r]) for r in SD.FACE_REGIONS if r in doc.face_mix},
               'sum': {n: doc.face_sum[n] for n in SD.FACE_ADJUST if doc.face_sum.get(n)}}
        shape = getattr(doc, 'face_shape', None)
        if shape is not None:                     # the fitter round: face.set_shape's weights; the key is
            out['shape'] = [float(x) for x in shape]   # absent without one, so every older canonical state is as it was
        return out

    def mix_placement(self, kind, lf, pool, Wb, Wm, fs):
        """Placed-edits change 2 (rulings Q1 rel): ({group key: delta cm}, [kept group keys]) of a placed face's
        mixes. Each mixed group's delta is WP4's identity_spec_v2.region_delta (the placement function: translation
        only) with shape = the placed face after the mixes (Wm) and place = the placed base after the fit (Wb), both
        under the base's T_place and without the summed deltas: added to the group's patches it puts the group's
        head-skin anchor where the base had it. The neck (patch 19, the anchor patch: A_19 = -7,310 < 0 in the
        placement table, so WP4's group_anchor refuses the group, and patch 19 never moves) keeps its T."""
        import e2lib as E
        V2 = FL._v2()
        _, table, blocks = self.libs.library(lf.library if kind == 'load' else pool.library).verifier()

        def placed(W):
            st, _ = self.model.face_dict(W, 'scene_server')
            st = self.start_state(st, pool) if kind == 'start' else self.placed_state(st, lf)
            return st['coeffs'], st['patch_weights']

        vb, pwb = placed(Wb)
        vm, pwm = placed(Wm)
        delta, kept = {}, []
        with V2.v1_arithmetic():                                    # as rebuild2 runs region_delta
            for r in SD.FACE_REGIONS:
                if not (fs.get('mix') or {}).get(r):
                    continue
                key = E.GKEYS[E.GROUPS.index(REGION_PATCHES[r])]
                pats = FL.group_patches(key)
                if FL.ANCHOR_PATCH in pats:
                    kept.append(key)
                    continue
                delta[key] = [float(x) for x in V2.region_delta(table, pats, vm, pwm[key], vb, pwb[key], blocks)]
        return delta, kept

    def mix_placed_state(self, state, kind, lf, pool, Wb, Wm, fs):
        """(state, T') of a placed face with mixes: the edited state (start_state / placed_state of the final W) with
        each mixed group's delta added to its patches' translations (WP4's apply_delta, groups in e2lib's order) and
        the 'mix_placement' block; T' = the base's T_place plus the deltas (T'[19] = T[19])."""
        import e2lib as E
        V2 = FL._v2()
        delta, kept = self.mix_placement(kind, lf, pool, Wb, Wm, fs)
        _, _, blocks = self.libs.library(lf.library if kind == 'load' else pool.library).verifier()
        t0 = np.asarray(lf.t_place if kind == 'load' else pool.t_place, np.float64)
        T = np.array(t0, np.float64, copy=True)
        v = [float(x) for x in state['coeffs']]
        order = sorted(delta, key=E.GKEYS.index)
        for key in order:
            pats = FL.group_patches(key)
            V2.apply_delta(v, blocks, pats, delta[key])
            for p in pats:
                T[p] = T[p] + np.asarray(delta[key], np.float64)
        out = dict(state, coeffs=v, t_place_sha256=DG.array_digest(T),
                   mix_placement={'rule': PLACED_MIX_RULE, 'delta_cm': {k: list(delta[k]) for k in order},
                                  'kept': list(kept), 'base_t_place_sha256': DG.array_digest(t0)})
        return out, T

    def base_of(self, fs):
        """('start', None) | ('load', LoadedFace) | (None, None): the face a canonical state starts from. A start in
        the document wins over the load: load_face is refused once the document has a face part, so the start came
        later (M1 ruling 3)."""
        if fs.get('start') is not None:                         # {} is the registered v1 start
            return 'start', None
        if fs.get('load'):
            return 'load', self.face_of(fs['load'])
        return None, None

    def weights(self, fs):
        """W (float64 [15, 29], before exactify) of a canonical face state, or None (no face set: the template's)."""
        Wb, Wm, W = self.weight_parts(fs)
        return W

    def fit_refusal(self, fs):
        """The fixed text face.fit_measured is refused with on this canonical state's base face, or None when a fit
        is served there. Refused: a loaded placed face (the placed load fit is FIT-D's) and a loaded face outside identity_v1
        (R3a's faces: no prior is pinned for them; R-1: the text does not say why). weight_parts refuses a fit with it; compare_shape's
        provider asks it, so the fit_args row is printed only when the fit would be served."""
        kind, lf = self.base_of(fs)
        if kind == 'load' and (lf.placed or lf.library != V1_START_LIBRARY):
            return FIT_PLACED_TEXT
        return None

    def weight_parts(self, fs):
        """(Wb, Wm, W): the base after the fit, after the mixes, after the summed deltas (float64 [15, 29],
        before exactify), or Nones. A mix is refused with api.json's text on every face: on a placed
        face unless placed_mix, on an unplaced one unless unplaced_mix. A fit is refused with fit_refusal's text."""
        import e2lib as E
        M = self.model
        kind, lf = self.base_of(fs)
        if kind is not None and (fs.get('mix') or {}):          # R2 ruling (f): a mix on any face, unless a test
            placed = lf.placed if kind == 'load' else 'library' in fs['start']   # authority serves that kind
            if not (self.placed_mix if placed else self.unplaced_mix):
                raise PlacedFaceRefusal(mix_refusal_text())
        if kind is not None and fs.get('fit'):
            text = self.fit_refusal(fs)
            if text is not None:
                raise PlacedFaceRefusal(text)
        if kind == 'load':
            W0, t_fit = self.library_weights(lf), None
        elif kind == 'start':
            st = fs['start']
            if 'library' in st:                                     # the v2.1 start: a placed face
                pool = self.start_pool(st)
                W0, t_fit = pool.W, pool.t_place                    # the fit observes the fixed T_place
            else:                                                   # the registered v1 start, unchanged bytes
                if st:
                    raise FL.FaceLibraryError(f'a start is {{}} (v1, registered) or {{library, table_sha256}}, not '
                                              f'{str(st)[:80]}')
                W0, t_fit = self.start_mean(), None
        else:
            return None, None, None
        Wb = np.array(W0, np.float64, copy=True)
        if fs.get('fit'):
            tg, se = fit_targets(fs['fit'])
            ff = self.fitter()
            if iris_held(fs['fit']):                                # P13 item 5: the iris kept at the start's
                tg, se = iris_anchor(ff, Wb, t_fit, tg, se)
            Wb = np.array(ff.fit(Wb, tg, se, t_place=t_fit), np.float64)
        W = Wb.copy()
        for r in SD.FACE_REGIONS:                                   # mixes: absolute against the base
            m = (fs.get('mix') or {}).get(r)
            if not m:
                continue
            g = E.GROUPS.index(REGION_PATCHES[r])
            P = np.zeros(M.J)
            P[M.names.index(m['preset'])] = 1.0
            s = float(m['share'])
            W[g] = (1.0 - s) * Wb[g] + s * P
        Wm = W.copy()
        shape = fs.get('shape')
        if shape is not None:                                       # face.set_shape: the full identity shape, in the
            z = np.asarray(shape, np.float64)                       # frozen weight space (405 free numbers), on top
            if z.shape != (self.ws.n,) or not np.isfinite(z).all():  # of the base and its mixes; deltas after it
                raise ValueError(f'a face shape has {z.size} weights, not {self.ws.n}')
            W = W + (self.ws.B @ z).reshape(W.shape)
        sums = fs.get('sum') or {}
        if sums:                                                    # summed deltas, one fixed feature order
            cols = self.controls()
            z = np.zeros(self._D.shape[0])
            for n in SD.FACE_ADJUST:
                t = sums.get(n)
                if t:
                    z = z + float(t) * self._D[:, cols[n[len('face.adjust_'):]]]
            W = W + (self.ws.B @ z).reshape(W.shape)
        return Wb, Wm, W

    def evaluate(self, fs):
        """FaceEval (exact W, state dict, float32 rest in DNA cm, key) of a canonical face state, or None."""
        ck = C.spec_key({'fs': fs})
        hit = self._cache.get(ck)
        if hit is not None:
            return hit
        Wb, Wm, W = self.weight_parts(fs)                             # imports e2lib (face_model's dir onto sys.path)
        if W is None:
            return None
        import face_model as FM
        self.n_eval += 1
        M = self.model
        kind, lf = self.base_of(fs)
        pool = self.start_pool(fs['start']) if kind == 'start' and 'library' in fs['start'] else None
        placed = (kind == 'load' and lf.placed) or pool is not None
        edits = fs.get('fit') or fs.get('mix') or fs.get('sum') or fs.get('shape') is not None or \
            (kind == 'load' and loaded_shape(lf) is not None)     # a varied face: its rest is its weights' (W)
        t_mix = v1_coeffs = None
        if kind == 'load' and not edits:
            state = lf.state                                       # the exact stored state: never recomputed
            Wx = self.library_weights(lf)
        else:
            state, Wx = M.face_dict(W, 'scene_server')
            v1_coeffs = state['coeffs']                            # v1's (unplaced) state of W: guarded too
            if pool is not None:
                state = self.start_state(state, pool)              # the start's T_place, fixed through the deltas
                if fs.get('fit'):                                  # the prior the fit used (placed edits change 1)
                    state = dict(state, fit_prior=self.fitter().prior.ref())
            elif placed:
                state = self.placed_state(state, lf)               # T_place fixed through the edits
            if placed and (fs.get('mix') or {}):                   # placed-edits change 2: rulings Q1 rel, Q2
                state, t_mix = self.mix_placed_state(state, kind, lf, pool, Wb, Wm, fs)
        # float64 inside, float32 out (cm, DNA axes). The mix check stays on for unplaced faces (M0's path); a placed
        # state is its weights' mix except the placed translations: facelib verified the stored one with rebuild2,
        # placed_state built the edited one.
        rest = FM.rest_from_presets(state, M.M, check_mix=not placed)
        geo = head_geometry(rest)                 # M0 review SHOULD: the worker's head checks, at call time
        if geo['problems']:
            raise FaceGeometryError('; '.join(geo['problems']))
        if kind == 'load':
            t_place, flags = (lf.t_place if placed else None), self.libs.flags(lf)
        elif pool is not None:
            t_place, flags = pool.t_place, (FL.V21_INTERIM_FLAG,)   # C12's interim rule in code
        else:
            t_place, flags = None, (FL.V1_FLAG,)                   # the registered v1 start
        if t_mix is not None:                                      # the mixed groups' T'
            t_place, flags = t_mix, tuple(flags) + (PLACED_MIX_FLAG,)
        if placed and edits:                                       # placed-edits guards
            import placed_guard as PG
            if np.asarray(t_place)[PG.ANCHOR_PATCH].any():
                raise FL.FaceLibraryError('an edited placed face: the anchor patch 19 moved (T_place[19] != 0); '
                                          'refused')
            base = self.guard_base(kind, lf)
            unplaced = self.unplaced_guard(v1_coeffs)              # WP4's rule: v1's state of the face first
            if unplaced['v1_guards'] != 'pass':
                raise PlacedFaceRefusal(f'face: the edited face fails its guards (v1 guard {unplaced["v1_guards"]}); '
                                        f'the call changed nothing')
            try:
                num = self.guard().check(rest, state['coeffs'], base)
            except PG.PlacedGuardRefusal as e:
                raise PlacedFaceRefusal(f'face: {e}; the call changed nothing') from None
            state = dict(state, edit_guard={'rule': PG.RULE, 'base': base, 'numbers': num, 'unplaced': unplaced})
        ev = FaceEval(np.asarray(Wx, np.float64), state, np.ascontiguousarray(rest, np.float32), fs,
                      source=lf.ref if kind == 'load' else None, t_place=t_place, flags=flags,
                      start=pool.ref() if pool is not None else None)
        if len(self._cache) >= self.max_cache:
            self._cache.pop(next(iter(self._cache)))
        self._cache[ck] = ev
        return ev

    def rest64(self, ev):
        """e2lib's float64 rest (cm) of an evaluation: the 1e-6 mm tier's array. A placed face adds Dtr @ T_place
        (the only path from W to a rest here: no placed face reaches Model.rest(W) without its placement)."""
        r = self.model.rest(ev.W)
        if ev.t_place is not None:
            r = r + self.model.Dtr @ ev.t_place
        return r


# ============================================================================================ the worker client
class WorkerError(RuntimeError):
    """A worker failure. fault (stage C review SHOULD 3): the worker's own class of an unexpected error ('env': the
    env step's server faults, worker.EnvFault; 'worker': anything else, a dead worker or a broken reply too)."""

    def __init__(self, msg, fault='worker'):
        super().__init__(msg)
        self.fault = fault if fault in ('env', 'worker') else 'worker'


class WorkerRefused(WorkerError):
    """The worker refused an operation (a check failed); the scene is as before the operation. agent_text: the part
    of the refusal the worker marked as safe for the agent (a check on the agent's own values), or None."""

    def __init__(self, msg, agent_text=None):
        super().__init__(msg)
        self.agent_text = agent_text if isinstance(agent_text, str) and agent_text else None


class WorkerInfraError(WorkerError):
    """An infrastructure fault in the worker (M0 review NOTE: Cycles reports GPU out-of-memory as "invalid
    argument"): not the agent's doing. retryable: the backend may try the operation again."""

    def __init__(self, msg, kind='infra', retryable=True, detail=None):
        super().__init__(msg)
        self.kind, self.retryable, self.detail = str(kind)[:32], bool(retryable), detail


# R3b pool (21 Nov 2026; the coordinator's ruling: "Keep ONE Blender alive across a whole batch (template loaded once)
# and build each start head once"). With $CHARGEN_WORKER_POOL naming a folder, WorkerClient.start() takes a worker
# from that folder instead of launching one per episode: a Blender started with --pool that outlives its connection
# (worker.py serve). One process holds one pooled worker per signature; a second start() in the same process (the
# rebuild pair's worker_factory) gets a SharedWorker on the same connection, so the replay runs on the live worker
# and rebuilds only the parts whose key differs (for a faithful export: none). S30's "never reused" and the fresh
# rebuild worker are what this overrides; without the variable everything is as before.
POOL_ENV = 'CHARGEN_WORKER_POOL'
POOL_IDLE_S = 3600                                # an unused pooled worker exits after this long
POOL_USES = 40                                    # connections a pooled worker serves, then it exits (memory growth)


def pool_dir():
    """The worker pool folder ($CHARGEN_WORKER_POOL; '', '0' or 'off': none)."""
    v = os.environ.get(POOL_ENV) or ''
    return None if v.lower() in ('', '0', 'off') else v


def pool_shutdown(pool=None):
    """Stop every worker of a pool folder (the batch's end). Each entry names its process (pid, /proc start time)
    and is signalled only while that same process is still there. Returns the number stopped."""
    pool = pool or pool_dir()
    n = 0
    if not pool or not os.path.isdir(pool):
        return n
    for name in sorted(os.listdir(pool)):
        d = os.path.join(pool, name)
        try:
            with open(os.path.join(d, 'pid.json')) as f:
                ent = json.load(f)
            with open(f'/proc/{int(ent["pid"])}/stat') as f:
                st = int(f.read().rsplit(')', 1)[1].split()[19])
            if st == ent['start_time']:
                os.killpg(int(ent['pid']), signal.SIGTERM)
                n += 1
        except (OSError, ValueError, KeyError, IndexError):
            pass
        shutil.rmtree(d, ignore_errors=True)
    return n


class SharedWorker:
    """R3b pool: a second handle on the pooled worker this process already holds (the rebuild pair's). Same
    connection, same process; close() closes nothing (the first handle releases the worker)."""
    pooled = shared = True

    def __init__(self, base):
        self.base = base
        self.closed = False

    hello = property(lambda self: self.base.hello)
    pid = property(lambda self: self.base.pid)
    proc = property(lambda self: self.base.proc)
    sock_dir = property(lambda self: self.base.sock_dir)
    log_path = property(lambda self: self.base.log_path)

    def call(self, op, /, blobs=(), timeout=600.0, **args):
        if self.closed:
            raise WorkerError(f'{op}: the worker is closed')
        return self.base.call(op, blobs=blobs, timeout=timeout, **args)

    def close(self, timeout=30.0):
        self.closed = True


class WorkerClient:
    """One scene worker (a Blender process) and its connection. start() launches it; every call is one request and
    one reply. Never reused across episodes (S30): close() stops the process. R3b: unless $CHARGEN_WORKER_POOL names
    a pool folder (see POOL_ENV above)."""
    pooled = False
    _live = {}                                    # R3b pool: signature -> the pooled worker this process holds

    def __init__(self, conn, proc=None, sock_dir=None, log_path=None):
        self.conn, self.proc, self.sock_dir, self.log_path = conn, proc, sock_dir, log_path
        self.n = 0
        self.closed = False
        self.hello = None
        self._pid = self._lock = self._sig = None

    @classmethod
    def _pool_attach(cls, d, sig):
        """The pooled worker of entry folder d, or None (in use, still starting elsewhere, or gone: a dead entry's
        folder is removed)."""
        import fcntl
        try:
            lock = os.open(os.path.join(d, 'lock'), os.O_RDWR)
        except OSError:
            return None
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(lock)
            return None
        try:
            s = wire.connect_unix(os.path.join(d, 'worker.sock'), timeout=3.0)
            w = cls(wire.Conn(s), None, d, os.path.join(d, 'worker.log'))
            w.pooled, w._lock, w._sig = True, lock, sig
            w.hello = w.call('hello', timeout=60)
            w._pid = w.hello.get('pid')
            return w
        except (wire.WireError, WorkerError, OSError):
            shutil.rmtree(d, ignore_errors=True)
            os.close(lock)
            return None

    @classmethod
    def _pooled(cls, pool, threads, blender, env, timeout, nice, extra_args):
        import fcntl
        sig = hashlib.sha256(json.dumps([blender, int(threads), nice, list(extra_args), sorted((env or {}).items())],
                                        default=str).encode()).hexdigest()[:12]
        live = cls._live.get(sig)
        if live is not None and not live.closed:
            return SharedWorker(live)
        os.makedirs(pool, mode=0o700, exist_ok=True)
        for name in sorted(os.listdir(pool)):
            if name.startswith(f'w-{sig}-'):
                w = cls._pool_attach(os.path.join(pool, name), sig)
                if w is not None:
                    cls._live[sig] = w
                    return w
        d = tempfile.mkdtemp(prefix=f'w-{sig}-', dir=pool)
        os.chmod(d, 0o700)
        lock = os.open(os.path.join(d, 'lock'), os.O_RDWR | os.O_CREAT, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        log_path = os.path.join(d, 'worker.log')
        cmd = [blender, '-b', '--factory-startup', '--offline-mode', '-t', str(int(threads)), '--python-exit-code', '1',
               '-P', WORKER_PY, '--', '--sock', d, '--pool', '--pool-idle', str(POOL_IDLE_S),
               '--pool-uses', str(POOL_USES)] + list(extra_args)
        if nice is not None:
            cmd = ['nice', '-n', str(int(nice))] + cmd
        with open(log_path, 'ab') as logf:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                    env=worker_environment(os.environ, env), start_new_session=True, cwd=d)
        try:
            s = wire.connect_unix(os.path.join(d, 'worker.sock'), timeout=timeout)
        except wire.WireError:
            cls._kill(proc)
            os.close(lock)
            raise WorkerError(f'the pooled worker did not start (log {log_path}): {cls._tail(log_path)}')
        w = cls(wire.Conn(s), proc, d, log_path)
        w.pooled, w._lock, w._sig = True, lock, sig
        w.hello = w.call('hello', timeout=60)
        w._pid = w.hello.get('pid')
        try:
            with open(f'/proc/{proc.pid}/stat') as f:
                st = int(f.read().rsplit(')', 1)[1].split()[19])
            with open(os.path.join(d, 'pid.json'), 'w') as f:
                json.dump({'pid': proc.pid, 'start_time': st}, f)
        except (OSError, ValueError, IndexError):
            pass
        cls._live[sig] = w
        return w

    @classmethod
    def start(cls, threads=2, blender=BLENDER, env=None, timeout=180.0, log_dir=None, nice=None, extra_args=()):
        if pool_dir():
            return cls._pooled(pool_dir(), threads, blender, env, timeout, nice, extra_args)
        sock_dir = tempfile.mkdtemp(prefix='cgw-sock-', dir=os.environ.get('CHARGEN_SESSION_BASE') or None)
        os.chmod(sock_dir, 0o700)
        log_path = os.path.join(log_dir or sock_dir, 'worker.log')
        cmd = [blender, '-b', '--factory-startup', '--offline-mode', '-t', str(int(threads)), '--python-exit-code', '1',
               '-P', WORKER_PY, '--', '--sock', sock_dir] + list(extra_args)
        if nice is not None:
            cmd = ['nice', '-n', str(int(nice))] + cmd
        e = worker_environment(os.environ, env)          # an allow-list, never the whole environment
        logf = open(log_path, 'ab')
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, env=e,
                                    start_new_session=True, cwd=sock_dir)
        except BaseException:
            shutil.rmtree(sock_dir, ignore_errors=True)
            raise
        finally:
            logf.close()
        try:
            s = wire.connect_unix(os.path.join(sock_dir, 'worker.sock'), timeout=timeout)
        except wire.WireError:
            cls._kill(proc)
            raise WorkerError(f'the worker did not start (log {log_path}): {cls._tail(log_path)}')
        w = cls(wire.Conn(s), proc, sock_dir, log_path)
        w.hello = w.call('hello', timeout=60)
        return w

    @staticmethod
    def _tail(path, n=600):
        try:
            with open(path, 'rb') as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - n))
                return f.read().decode('utf-8', 'replace')
        except OSError:
            return ''

    @staticmethod
    def _kill(proc, grace=10.0):
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)               # the worker's own process group (start_new_session)
        except OSError:
            pass
        try:
            proc.wait(grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait(5)

    @property
    def pid(self):
        return self.proc.pid if self.proc is not None else self._pid

    def call(self, op, /, blobs=(), timeout=600.0, **args):
        if self.closed:
            raise WorkerError(f'{op}: the worker is closed')
        self.n += 1
        msg = dict(args, op=op, id=self.n)
        try:
            self.conn.send(msg, blobs, timeout=timeout)
            rep, rblobs = self.conn.recv(timeout=timeout)
        except (wire.WireError, EOFError, OSError) as e:
            self.closed = True
            self._kill(self.proc)
            raise WorkerError(f'{op}: the worker connection failed ({type(e).__name__}: {e}); the worker was stopped '
                              f'(log: {self._tail(self.log_path, 400)})')
        if rep.get('id') != self.n:
            self.closed = True
            self._kill(self.proc)
            raise WorkerError(f'{op}: reply out of step (id {rep.get("id")} for {self.n})')
        if 'error' in rep:
            if rep.get('infra'):
                raise WorkerInfraError(f'{op}: {rep["error"]}', kind=rep.get('infra'),
                                       retryable=bool(rep.get('retryable')), detail=rep.get('detail'))
            if rep.get('refused'):
                raise WorkerRefused(f'{op}: {rep["error"]}', agent_text=rep.get('agent_text'))
            raise WorkerError(f'{op}: {rep["error"]}', fault=rep.get('fault'))
        out = rep.get('ok')
        if rblobs:
            return out, rblobs
        return out

    def close(self, timeout=30.0):
        if not self.closed:
            try:
                self.call('close', timeout=timeout)
            except WorkerError:
                pass
            self.closed = True
        self.conn.close()
        if self.pooled:                               # R3b pool: released, not stopped; its folder stays
            if self._lock is not None:
                os.close(self._lock)
                self._lock = None
            if WorkerClient._live.get(self._sig) is self:
                del WorkerClient._live[self._sig]
            return
        if self.proc is not None:
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self._kill(self.proc)
        if self.sock_dir and os.path.isdir(self.sock_dir) and not os.path.exists(os.path.join(self.sock_dir,
                                                                                                'keep')):
            shutil.rmtree(self.sock_dir, ignore_errors=True)


# ============================================================================================ call-time mirrors
def _one_line(e, n=200):
    """The first line of an exception's own message (a KeyError's without the quotes str() adds), clipped."""
    m = e.args[0] if e.args and isinstance(e.args[0], str) else str(e)
    lines = m.strip().splitlines()
    return lines[0][:n] if lines else ''


def _env_draw():
    p = os.path.join(ROOT, 'mh_env')
    if p not in sys.path:
        sys.path.insert(0, p)
    import env_draw
    return env_draw


def mirror_add_light(kw, backend):
    """mh_env check_light_args, called with the primitive's arguments before the call commits (pure Python). An
    omitted argument takes its api.json default, as the worker's resolved spec would."""
    ed = _env_draw()
    A = SD.LANG.prims['env.add_light']
    a = {k: (kw[k] if k in kw else A[k].get('default')) for k in A}
    rgb = a.get('gel_rgb')
    rgb = None if rgb in (None, 'none') else rgb
    cf = a.get('colour_from')
    cf = None if cf in (None, 'none') else cf
    try:
        ed.check_light_args(a.get('kind'), a.get('azimuth_deg'), a.get('elevation_deg'), a.get('distance_m'),
                            a.get('size_m'), a.get('power_w'), rgb=rgb, colour_from=cf)
    except (ValueError, KeyError) as e:
        # check_light_args' texts name the agent's own arguments and the allowed values only: they may pass
        # (one line, clipped); anything else is a fixed text with the details in the log (M0 review SHOULD)
        msg = _one_line(e)
        raise _refused()(f'env.add_light: {msg}' if msg else 'env.add_light: these light arguments are refused')
    except TypeError as e:
        ref = backend.details.add('env.add_light', e) if getattr(backend, 'details', None) else '-'
        raise _refused()(f'env.add_light: these light arguments could not be checked (ref {ref})')


def mirror_iris_pattern(kw, backend):
    """mhc_look.iris's FileNotFoundError, checked when the call is made: the pattern must be in the server's pinned
    pattern table (prim/eyes.load_table) and its structure map must exist (the worker checks the bytes)."""
    pat = kw.get('pattern')
    if pat in (None, 'own'):
        return
    d = backend.patterns_dir
    table = backend.eyes_table('eyes.set_iris_pattern')
    if pat not in table or not d or not os.path.isfile(E.pattern_path(d, str(pat))):
        raise _refused()(f'eyes.set_iris_pattern: no iris pattern {str(pat)[:64]!r} on this server '
                         f'(find(kind="iris_pattern") lists them)')


def load_hdri_manifest(folder=None, sha256=None, maps=True):
    """P3 Q1: the drawable manifest a server with env built starts with (prim/env.py's pin; fail closed: a
    ManifestError means no agent session starts). Checks the manifest at its pin and its subset (rows and maps)."""
    folder = PE.HDRI_MANIFEST_DIR if folder is None else folder
    mfst = HMF.load(os.path.join(folder, PE.HDRI_MANIFEST_NAME), PE.HDRI_MANIFEST_SHA256 if sha256 is None else sha256)
    HMF.check_subset(mfst, folder, maps=maps)
    return mfst


def _nearest(x, names):
    import server as S
    return S.nearest(x, names)


def mirror_set_hdri(kw, backend):
    """P3 §6.3 layer 2 (defence in depth behind the request layer's catalogue): the id must be a manifest row; the
    one text any other id gets, whatever the reason. The reply is the row's (S71), without Blender."""
    mfst = backend.hdri_manifest
    h = kw.get('hdri_id')
    row = mfst.row(h) if mfst is not None else None
    if row is None:
        raise _refused()(PE.unknown_hdri_text(h, _nearest(h, mfst.ids if mfst is not None else ())))
    import wb_rule
    backend._reply = ('env.set_hdri', PE.set_hdri_result(row, wb_rule.valid_kelvin))


MIRRORS = {'env.add_light': mirror_add_light, 'eyes.set_iris_pattern': mirror_iris_pattern,
           'env.set_hdri': mirror_set_hdri}
SHOT_PARTS = ('env', 'camera')      # P4 Q6: not in the character file; digests leave them out (S10/S68: shot records)
ALWAYS_BUILT = ('camera',)          # P4: the camera part is built on every template and with any `built` (M0_PARTS)


EYE_TEMPLATES = E.EYE_TEMPLATES                    # templates with the eye map and eye material (topo has neither)


# ============================================================================================ the backend
def _skin_text(op, e):
    """A skin refusal's words (prim/skin's texts name the agent's own rows and values only): one line, after the call
    or op that met it; a call's name already says skin, so the text's own 'skin: ' is dropped there."""
    msg = _one_line(e, 300)
    if op.startswith('skin.') and msg.startswith('skin: '):
        msg = msg[len('skin: '):]
    return f'{op}: {msg}'


def default_built(template):
    """The namespaces a backend builds unless told otherwise (R-P1-4): the face, plus the eyes on a template with an
    eye map and eye material (EYE_TEMPLATES, P5 Q4) and skin on a template that carries a skin material
    (SKIN_TEMPLATES). The laptop topo template has neither (no eye map, no UV map, no skin material), so it sends no
    eyes and no skin (P6 draft 2 §3.4's known effect) and refuses their calls as not built on this template. Tests that
    build eyes or skin on the worker's test-only template or fixture name them in `built` themselves (this file never
    names that template: Q27)."""
    kind = template.get('kind') if isinstance(template, dict) else None
    return (('face',) + (('eyes',) if kind in EYE_TEMPLATES else ()) +
            (('skin',) if kind in SKIN_TEMPLATES else ()))


# The parts an R3a episode builds on the mh template (P3's rebase, ruled 17 Nov 2026 00:0x): default_built's face, eyes
# and skin, plus env: the drawable manifest loaded at its pin (fail closed), env.set_hdri and find('hdri') from it,
# the studio rig's 4 start rows when the task sets no env (episode.start_calls), env in the commit checks and the env
# shot fields. default_built() itself does not change, so pinned start documents and records stay where they are.
# P24c's r3a RunConfig passes this set; P25's eval shot and P26a's r3a_render pass their own built sets explicitly.
# R3b: plus hair. 'hair' serves hair.grow_style, hair.set_colour and hair.remove (prim/hair.py) and
# always builds the brows part too, in the hair's colour; no other hair.* or brows.* call is served. The name stays
# R3A_BUILT: mode 'r3a' of the runner (scene_proc, episode, r3a_render) is the mode R3b runs in.
R3A_BUILT = default_built({'kind': 'mh'}) + ('env', 'hair', 'expr')     # expressions: cg.expr


class BlenderBackend:
    """The `sim` the proto Server takes. worker: a WorkerClient (or None: an authority without a scene, renders
    refused). worker_factory: () -> WorkerClient for a rebuild pair's fresh worker. built: the namespaces whose part
    the worker builds (None: default_built(template), the face plus the eyes and skin on a template with an eye
    map and a skin material; env and camera are the worker's defaults). The camera's calls are taken with any
    built (ALWAYS_BUILT, P4: every template builds the camera part). patterns_dir: the iris patterns (None:
    <MH_LIB>/eyes/patterns when the eyes are built, the worker's own default). mode: one of PC.MODES."""

    def __init__(self, worker=None, face=None, refs=(), mode='agent', template=None, worker_factory=None,
                 built=None, patterns_dir=None, gen=None, same_box=True, allow_unpinned=False, details=None,
                 hdri_manifest=None):
        if mode not in PC.MODES:                  # P4 review fix 6: an unknown mode never reaches the band checks
            raise ValueError(f'BlenderBackend: mode {str(mode)[:40]!r} is not one of {", ".join(PC.MODES)}')
        self.worker = worker
        self.face = face if face is not None else FaceAuthority(allow_unpinned=allow_unpinned)
        self._refs = [dict(r) for r in refs]
        self.mode = mode
        self.template = template                  # {'kind': 'topo'|'mh', ...} as given to load_template
        self.worker_factory = worker_factory
        self.built = set(default_built(template) if built is None else built)
        self._expr_basis = self.expr_override = None      # expressions: exprlib's basis, a generator's pose
        self.mouth_override = None                # a proof render's prim/mouth_look values (None: the worker's own)
        self.skin_anim_off = False                # a proof render's switch: posed frames without the animated skin maps
        self.replay_pose = None                   # (pose,) of the shot record being replayed, with self.replay
        if 'expr' in self.built:                  # the built names and the agent's cg.expr.set join the loaded
            XB.register(SD.LANG)                  # language (in memory: api.json is not changed)
        if patterns_dir is None and 'eyes' in self.built:
            patterns_dir = os.path.join(MH_LIB, 'eyes', 'patterns')
        self.patterns_dir = patterns_dir
        self._eyes_table = None                   # prim/eyes.load_table(patterns_dir), read once
        self.gen = dict(gen or {})                # generator-only state: {'load_face': id}
        self.same_box = same_box
        self.server = None
        self.live = None                          # FaceEval of the current document (None: the template's face)
        self.details = details if details is not None else Details()
        self.infra_faults = []                    # {'ref', 'kind', 'attempt'} of infrastructure faults: retried
        #                                           ones (attempt n) and ones recorded once (attempt 0: materialize's
        #                                           server faults, P3 SHOULD 3; the skin library's)
        self.closed = False
        self.n_renders = 0
        self.log = []                             # (op, seconds) of worker operations
        # namespaces whose worker checks need Blender (mh_env's light check): Episode.end materializes them when a
        # cell commits and turns a worker refusal into end(False) (second route). M0: none; M1: 'env'.
        self.commit_checks = frozenset()
        # skin (P6): opened on first use; part_states holds the parts' stored state ({part: {'tint': TintRecord}}),
        # which the hair, brows and beard steps fill; M1 builds none of them, so skin has no tints yet
        self.skin_root = SKIN_ROOT
        self.part_states = {}
        self._skinlib = self._skin_regions = self._skin_table = None
        self.held = None                          # P4 S56: {'key': PC.held_key, 'frame': the worker's held frame}
        self.replay = None                        # P4: a shot record the next render replays (generator only)
        self.h3_log = []                          # P4 G26: the agent's margin views (the runner's view only)
        self.measures = None                      # P12: measure/client.py's client, made at the first measure
        # P3: with env built, the drawable manifest is the only HDRI source, loaded at start (fail closed), and
        # env joins the commit checks (mh_env's light check runs at a cell commit)
        self.hair_lane = HR.lane() if 'hair' in self.built else None     # R3b: 'own' unless $CHARGEN_HAIR_LANE=all
        self.hdri_manifest = None
        if 'env' in self.built:
            self.hdri_manifest = hdri_manifest if hdri_manifest is not None else load_hdri_manifest()
            self.commit_checks = frozenset({'env'})

    def self_test(self):
        """Problems that would let a call pass at call time and fail in Blender, or make a shipped skill or an omitted
        argument fail: catalogue.backend_problems (v3.3) plus the face data, and an authority made with
        placed_mix=True (change 2's tests and rehearsals only: no episode serves a placed mix; review of change 2,
        R1-1) or unplaced_mix=True (the v1 machinery's tests only). [] means the backend may serve;
        Episode refuses to start on anything else. The start table's six served pools are opened unless the authority
        refuses document starts (document_starts False: P26a's R3aFaceAuthority), whose start_problems() lines are
        added instead."""
        import catalogue
        import hdri_rule
        out = list(catalogue.backend_problems(SD.LANG, self))
        if hdri_rule._h3_camera()[0] is None:               # P4 (G26): every view would be refused
            out.append('camera: the H3 registration cannot be checked, so every view is in the band: '
                       + str(hdri_rule._h3_camera()[1])[:200])
        if self.face.placed_mix:
            out.append(PLACED_MIX_SELF_TEST)
        if self.face.unplaced_mix:
            out.append(UNPLACED_MIX_SELF_TEST)
        try:
            n = len(self.face.presets())
            if n != 28:
                out.append(f'preset: {n} presets in face_model_presets.npz, not 28')
            self.face.controls()
        except (OSError, ValueError, KeyError) as e:
            out.append(f'face data: {type(e).__name__}: {str(e)[:200]}')
        for name, spec in FL.LIBRARIES.items():          # M1 item 1: every placed library opens against its pins
            if not spec['placed']:
                continue
            try:
                self.face.libs.library(name).check_pins()  # held_back, presets, table; v2.1: its offset basis
            except (OSError, ValueError, KeyError) as e:
                out.append(f'face library {name}: {type(e).__name__}: {str(e)[:200]}')
        try:                                             # placed edits: the guard's inputs and the v2.1 fit prior
            import placed_guard as PG
            PG.check_pins(self.face.libs.root('identity_v1'))
            self.face.libs.fit_prior('identity_v21')
            for which in ('start', 'fit_prior'):         # the pinned code sidecars (their rows: m1's tests)
                FL.code_sidecar('identity_v21', which)
        except (OSError, ValueError, KeyError) as e:
            out.append(f'face guard / fit prior: {type(e).__name__}: {str(e)[:200]}')
        if getattr(self.face, 'document_starts', True) is False:
            try:                                         # P26a part 2: an authority that refuses document starts
                out += [str(p) for p in self.face.start_problems()]          # (R3aFaceAuthority) checks its own
            except (OSError, ValueError, KeyError) as e:
                out.append(f'face start: {type(e).__name__}: {str(e)[:200]}')
        elif not self.face.v1_starts:                    # part B item 3: the start table and its one pool
            try:
                self.face.start_pool(self.face.start_ref())
            except (OSError, ValueError, KeyError) as e:
                out.append(f'face start: {type(e).__name__}: {str(e)[:200]}')
        if 'skin' in self.built:                         # P6: the library's pinned index and find('skin')'s table
            try:
                self.skin_lib().open()
                self.skin_table()
                self.skin_regions()                     # review S2: the redness side table, before serving
            except (skinlib.SkinLibError, SF.SkinFindError, OSError, ValueError) as e:
                out.append(f'skin: {type(e).__name__}: {str(e)[:200]}')
        from measure import client as MC                 # P12: WP3's frozen measure files at their pins
        out += MC.pin_problems()
        return out

    # ---- binding
    def bind(self, server):
        """Attach to the proto Server. Wraps its handle (no server.py edit; Episode wraps end the same way) to keep
        the document as it was before each call: S6's replaced-edits note counts the edits a face.start_from
        replaces on a loaded face, and on_prim runs only after the call changed the document. A served
        face.fit_measured's reply value is on_prim's fit report; every other reply is the proto's."""
        self.server = server
        if getattr(server, '_pre_doc_hook', None) is not self:
            inner = server.handle

            def handle(name, kw, client=None, basis=None):
                if name == E.OCC_CALL and getattr(server, 'replay', False) and isinstance(kw, dict):
                    try:                          # P5 phase 2 Q1: a replay never clamps (the proto would, with a
                        E.occlusion_set(self.gen.get(E.GEN_KEY), dict(kw))    # note): the raw values, refused
                    except E.EyesRefused as e:
                        return {'error': str(e)}
                self._pre_doc = server.doc
                self._reply = None
                try:
                    reply = inner(name, kw, client=client, basis=basis)
                    if name in ('doc.undo', 'doc.restore') and isinstance(reply, dict) and 'ok' in reply:
                        self.replay = None        # P4 (review NIT 17): the document went back; no replay survives
                    got = self._reply
                    if got is not None and got[0] == name and isinstance(reply, dict) and 'ok' in reply:
                        reply = dict(reply, ok=got[1])
                    return reply
                finally:
                    self._reply = None
            server.handle = handle
            server._pre_doc_hook = self
        return self

    def raw_dir(self):
        """The worker's own render directory (M0 review SHOULD: renders are confined to it). The worker makes it at
        start, inside its 0700 session directory, and names it in hello; it must be a direct child of the session
        directory this process created, ours at mode 0700."""
        w = self.worker
        d = (getattr(w, 'hello', None) or {}).get('raw_dir') if w is not None else None
        sd = getattr(w, 'sock_dir', None)
        if not isinstance(d, str) or not sd or os.path.islink(d) or \
                os.path.dirname(os.path.realpath(d)) != os.path.realpath(sd) or not wire.private_dir_ok(d):
            raise _refused()('render: the scene worker has no render directory of its own')
        return d

    # ---- proto hooks
    def refs(self):
        return [dict(r) for r in self._refs]

    def catalogue(self, kind):
        if kind == 'hdri':                        # P3 §6.2: with env built, the manifest's ids, never None (None
            if 'env' not in self.built:           # would bring the stand-ins); M0 (no env): as before, and on_prim
                return None                       # refuses every env call as not built
            return frozenset(self.hdri_manifest.ids)
        if kind == 'preset':
            try:
                return self.face.presets()
            except (OSError, ValueError):
                return None
        if kind == E.FIND_KIND and 'eyes' in self.built:  # P5: the pinned pattern table's names, in PATTERNS order
            return [n for n in E.PATTERNS if n in self.eyes_table('find')]
        if kind == 'skin' and 'skin' in self.built:      # R-P1-5: every skin name, in index order
            return SF.catalogue(self.skin_table('catalogue'))
        if kind == HR.FIND_KIND and 'hair' in self.built:    # R3b: the lane's styles, in styles2.json's order
            return list(HR.styles(self.hair_lane))
        return None

    def find(self, kind, query):
        if kind == 'preset':
            q = (query or '').lower()
            return [[n, 'MetaHuman preset (face.mix_region)'] for n in self.catalogue('preset') or [] if q in n.lower()]
        if kind == E.FIND_KIND and 'eyes' in self.built:  # P5 Q3: Sim2's form (all words, else all; cap 8)
            return E.find(self.catalogue(kind), query)
        if kind == 'skin' and 'skin' in self.built:      # R-P1-5: Epic's levels and skin_labels.py's measures
            return SF.find(self.skin_table('find'), query)
        if kind == 'hdri':
            if self.hdri_manifest is None:
                return []
            rows = PE.find_hdri(self.hdri_manifest, query)
            if not rows and HR.query_words(query):      # 22 Nov: say that nothing matched, with the nearest ids
                classes = sorted({self.hdri_manifest.rows[i]['class'] for i in self.hdri_manifest.ids})
                return HR.nothing_found(kind, query, PE.find_hdri(self.hdri_manifest, ''),
                                        'A place can also be found by its class: ' + ', '.join(classes) + '.')
            return rows
        if kind == HR.FIND_KIND and 'hair' in self.built:
            rows = HR.matches(self.catalogue(kind), query)
            if not rows:                                # 22 Nov: no silent fall-back to the whole list
                return HR.nothing_found(kind, query, HR.find(self.catalogue(kind), ''),
                                        'A style is a cut, not a colour (cg.hair.set_colour); no hair at all is '
                                        'cg.hair.remove().')
            return rows
        return []

    def default_for(self, call, sel, server):
        return None

    def face_note(self, server):
        return None                               # M1: the 405-d and 28-d prior guards, rest quality, lid clearance

    def fork(self):
        raise RuntimeError('BlenderBackend has no in-process fork: verify_replay uses rebuild()')

    def measure(self, name, kw, server):
        """P12: the measure service (BUILD_PLAN 1.1), a separate process on venv_tools started at the first measure
        that needs it; refusals, defects and the S57 checks are measure/client.py's."""
        if self.measures is None:
            from measure import client as MC
            self.measures = MC.MeasureClient(details=self.details, infra_faults=self.infra_faults, backend=self)
        return self.measures.measure(name, kw, server)

    def on_prim(self, name, kw, server):
        """Authority side of a primitive (no Blender work: lazy). Refuses at call time what the worker would
        refuse at materialize; re-evaluates the face from the canonical state."""
        self.server = server
        ns = name.split('.', 1)[0]
        if ns == 'expr':
            if 'expr' not in self.built or name not in XB.CALLS:
                raise _refused()(not_built_text())   # api.json v3.3's words, exactly (M0 exit 9)
            self.expr_pose()                      # the document's whole pose, checked at call time (fail closed)
            return None
        if name == E.OCC_CALL:                    # a replay server only (the proto refuses it on the agent endpoint)
            return self._replay_occlusion(name, kw, server)
        if ns == 'eyes':
            if name in E.REFUSED_ROWS:            # api.json tier1: not built until M1b, on every template
                raise _refused()(E.PUPIL_REFUSAL)
            if 'eyes' not in self.built:          # P5 Q4: the topo template has no eye map
                raise _refused()(E.NOT_ON_TEMPLATE.format(name=name))
        if ns == 'hair' and 'hair' in self.built:       # R3b: three rows; the whole hair spec at call time
            if name not in HR.ROWS:
                raise _refused()(f'{name}: not built yet on the real server (hair has hair.grow_style, '
                                 f'hair.set_colour and hair.remove)')
            self.hair_spec(name)
            return None
        if ns == 'skin' and ns not in self.built:
            raise _refused()(f'{name}: the skin part is not built yet on this template (it has no skin material; '
                             f'the MetaHuman template builds skin)')
        if ns not in self.built and ns not in ALWAYS_BUILT:
            raise _refused()(f'{name}: the {ns} part is not built yet on the real server (M0 builds the face; '
                             f'eyes and env come in M1, hair and the rest in M3)')
        m = MIRRORS.get(name)
        if m is not None:
            m(kw, self)
        if ns == 'skin':
            self.check_skin_call(name, server.doc)
        note = None
        if ns == 'eyes':
            self.eyes_spec(name)                  # the whole eyes spec from the document, at call time (fail closed)
        if ns == 'camera':
            return self._camera_call(name, server)
        if ns == 'face':
            self.face.check_call(name, kw)
            self.update_face()                    # a placed face refuses mix_region / fit_measured here
            note = self._replaced_load_note(name)
            pre = getattr(self, '_pre_doc', None)
            if name == 'face.fit_measured' and pre is not None:      # change 1b: the reply (bind's handle puts it in)
                ev0 = self.face.evaluate(self.face.canonical(pre, self.gen))
                if ev0 is not None and self.live is not None:
                    self._reply = (name, self.face.fit_report(ev0, self.live, self.face.canonical(server.doc,
                                                                                                   self.gen)['fit'],
                                                              len(pre.face_ops)))
        return note

    def _camera_call(self, name, server):
        """P4: a camera call after it changed the document. set_view refuses the H3 band (every mode) and the margin
        (generator mode); set_white_balance notes the asked and the applied kelvin (S58). A camera call ends a
        pending shot.record replay. Refused: the call is rolled back."""
        try:
            cs = PC.slots_of(server.doc.slots)
            if name == 'camera.set_view':
                PC.check_zone(cs['yaw_deg'], cs['pitch_deg'], self.mode, name)
            note = PC.wb_note(cs, PC.reference_k(self.specs()['env'])) if name == 'camera.set_white_balance' else None
        except PC.CameraRefused as e:
            raise _refused()(str(e))
        self.replay = None
        return note

    def _replaced_load_note(self, name):
        """S6's replaced-edits note when face.start_from replaces a loaded face (M1 ruling 3: the later call wins).
        The prototype's own note (server.py :503-507) covers a start after a start; this covers the start after a
        load, which the prototype does not have. The count is of the document before the call (bind's hook)."""
        ref = self.gen.get('load_face')
        pre = getattr(self, '_pre_doc', None)
        if name != 'face.start_from' or not ref or pre is None or pre.face_start is not None:
            return None
        n = pre.n_face_edits()
        face = f'{ref["library"]}/{ref["id"]}'
        if n:
            return (f'face.start_from: replaced the loaded face {face} and its {n} face edits '
                    f'(cg.doc.undo(cells=1) brings them back)')
        return f'face.start_from: replaced the loaded face {face} (cg.doc.undo(cells=1) brings it back)'

    def update_face(self):
        doc = self.server.doc
        try:
            self.live = self.face.evaluate(self.face.canonical(doc, self.gen))
        except FaceGeometryError as e:            # computed from the face alone: the agent may read it
            raise _refused()(f'face: {e}; the call changed nothing')
        except PlacedFaceRefusal as e:            # a fixed text (api.json's for mix_region)
            raise _refused()(str(e))
        except FL.FaceLibraryError as e:          # names the library, id, versions and pins only
            raise _refused()(f'face: {e}; the call changed nothing')
        except (ValueError, FileNotFoundError, np.linalg.LinAlgError) as e:
            ref = self.details.add('face', e)     # a fixed text; the exception's own words go to the log
            raise _refused()(f'the face could not be evaluated ({type(e).__name__}, ref {ref}); the call changed '
                             f'nothing')
        return self.live

    def _worker_refusal(self, op, e, ref=None):
        """A fixed refusal text for a worker failure (M0 review SHOULD: no log tail, traceback, path or exception
        text reaches the agent); the worker's own words go to self.details (ref: already added there). A refusal the
        worker marked as safe for the agent (its check on the agent's own values) keeps that text."""
        ref = self.details.add(op, e) if ref is None else ref
        if isinstance(e, WorkerRefused):
            if e.agent_text:
                return _refused()(f'{op}: {e.agent_text[:300]} (ref {ref})')
            return _refused()(f'{op}: the scene worker refused it (ref {ref}); the call changed nothing')
        return _refused()(f'{op}: the scene worker failed (ref {ref}); the call changed nothing')

    # ---- generator mode
    def load_face(self, face_id, library=None, sha256=None, replay=False):
        """doc.load_face(face_id, library) (generator only; never on the agent endpoint): the exact stored state of
        a library-qualified face (facelib's pinned table; M1 item 1). The generator loads first: once the document
        has a face part (a start or a face edit) a load is refused, so a later face.start_from replaces the loaded
        face and the canonical state stays a function of the document and the load (M1 ruling 3). replay: a record
        that names the face replays it (its state sha256 must match); only a replay may load a held-back face, and
        its results are flagged. A rebuild pair's backend replays."""
        R = _refused()
        if self.mode not in ('generator', 'rebuild'):
            raise R('doc.load_face is not available to the agent')
        if library is None:
            raise R(f'doc.load_face needs library= ({", ".join(sorted(FL.LIBRARIES))}): face ids name different '
                    f'faces in different libraries')
        doc = self.server.doc if self.server is not None else None
        if doc is not None and (doc.face_start is not None or doc.n_face_edits()):
            raise R('doc.load_face: the document already has a face (face.start_from or face edits); a generator '
                    'loads its face first, and a later face.start_from replaces it')
        try:
            lf = self.face.load(library, face_id, replay=bool(replay) or self.mode == 'rebuild', sha256=sha256)
        except FL.FaceLibraryError as e:
            raise R(f'doc.load_face: {e}')
        old = self.gen.get('load_face')
        self.gen['load_face'] = dict(lf.ref)
        if self.server is not None:
            try:
                self.update_face()
            except Exception:
                if old is None:
                    self.gen.pop('load_face', None)
                else:
                    self.gen['load_face'] = old
                raise
        return {'face': lf.ref['id'], 'library': lf.ref['library'], 'sha256': lf.ref['sha256'],
                'version': lf.version, 'flags': self.face.libs.flags(lf), 'placed': lf.placed,
                'key': self.live.key if self.live else None}

    # ---- skin (P6: R-P1-1 to R-P1-5)
    def skin_lib(self):
        """skinlib.Library at skin_root (the worker opens the same files; each set's maps hashed once per process)."""
        if self._skinlib is None:
            self._skinlib = skinlib.Library(self.skin_root)
        return self._skinlib

    def skin_regions(self):
        """(region boxes, sha256): skinlib.redness_table(), read once per backend (the worker checks the same sha)."""
        if self._skin_regions is None:
            self._skin_regions = skinlib.redness_table()
        return self._skin_regions

    def skin_table(self, op=None):
        """find('skin')'s table (skin_find.load_table: the pinned files, built at run time, never committed). With op
        (an agent-facing call), a table that cannot be built is a refusal with fixed words; the detail goes to the
        log."""
        if self._skin_table is None:
            try:
                self._skin_table = SF.load_table(self.skin_root)
            except SF.SkinFindError as e:
                if op is None:
                    raise
                ref = self.details.add(f'{op} skin', e)
                raise _refused()(f'{op}: the skin table is not available on this server (ref {ref})')
        return self._skin_table

    def head_skin(self):
        """Q16: the head record's skin {index, tone}: the stored state's 'skin' of a face loaded through doc.load_face
        (the live face's source). None for a start or the template's face; no identity library's state has one today
        (v1, v2 and v2.1 carry none), so the start document's slots are the source (the Q16 stop ruling)."""
        ev = self.live
        if ev is None or not ev.source:
            return None
        return self.face.face_of(ev.source).state.get('skin')

    def tint_records(self):
        """The stored TintRecords of the parts present, in slot order (looks.tints_of over part_states)."""
        return LK.tints_of(self.part_states)

    def skin_spec(self, records=None, op='materialize', head=None):
        """skin's spec without 'part', 'up', 'key' (skinspec.build_spec): the document's skin slots, the head record's
        skin, the library set, the tint records and the redness table. Refusals: skin's own texts (they name the
        agent's rows and values only); a library or table fault in fixed words with a log ref; a missing library root
        (skinlib.LibraryMissing, Q43's only void cause) is also recorded in infra_faults. head: the head record to
        use instead of head_skin() (check_skin_call's filled one)."""
        doc = self.server.doc if self.server is not None else None
        slots = doc.slots if doc is not None else {}
        recs = self.tint_records() if records is None else records
        try:
            return SKS.build_spec(slots, self.head_skin() if head is None else head, self.skin_lib(), recs,
                                  self.skin_regions)
        except SKIN.SkinRefused as e:
            raise _refused()(_skin_text(op, e))
        except FL.FaceLibraryError as e:
            ref = self.details.add(f'{op} skin', e)
            raise _refused()(f'{op}: the loaded face\'s record could not be read for its skin (ref {ref})')
        except skinlib.LibraryMissing as e:
            ref = self.details.add(f'{op} skin', e, infra='skin_library_missing')
            self.infra_faults.append({'ref': ref, 'kind': 'skin_library_missing', 'attempt': 0})
            raise _refused()(f'{op}: the skin library is not reachable on this server; this is not the agent\'s '
                             f'doing (ref {ref})')
        except skinlib.LibraryUnreadable as e:          # review S2: an I/O fault, counted; the run is not void
            ref = self.details.add(f'{op} skin', e, infra='skin_library_unreadable')
            self.infra_faults.append({'ref': ref, 'kind': 'skin_library_unreadable', 'attempt': 0})
            raise _refused()(f'{op}: a skin library file could not be read on this server; this is not the agent\'s '
                             f'doing (ref {ref})')
        except (skinlib.SkinLibError, LK.TintError, ValueError) as e:
            ref = self.details.add(f'{op} skin', e)
            raise _refused()(f'{op}: the skin library or a tint record could not be used for this skin (ref {ref})')

    def check_skin_call(self, name, doc):
        """R-P1-2: a skin call materialize would refuse is refused when it is made. The rows' own checks
        (skin.check_call: a missing index or tone waits for materialize, since the start document writes set_texture
        before set_tone), then the whole spec (the library set, the redness table and the tint records) built as
        materialize builds it, with check_call's head record (a missing index or tone filled in)."""
        try:
            head = SKIN.check_call(doc.slots, self.head_skin())
        except SKIN.SkinRefused as e:
            raise _refused()(_skin_text(name, e))
        except FL.FaceLibraryError as e:
            ref = self.details.add(f'{name} skin', e)
            raise _refused()(f'{name}: the loaded face\'s record could not be read for its skin (ref {ref})')
        self.skin_spec(op=name, head=head)

    # ---- eyes (P5)
    def eyes_table(self, op):
        """The pinned iris pattern table ({name: sha256}, prim/eyes.load_table), read once. A table that cannot be
        read is a refusal with fixed words; the detail goes to the log."""
        if self._eyes_table is None:
            try:
                self._eyes_table = E.load_table(self.patterns_dir)
            except (E.EyesRefused, OSError, ValueError) as e:
                ref = self.details.add(op, e)
                raise _refused()(f'{op}: the iris pattern table could not be read on this server (ref {ref})')
        return self._eyes_table

    def eyes_spec(self, op='materialize'):
        """prim/eyes.eyes_spec of the current document and gen; EyesRefused (texts naming the call's own arguments and
        values only) is a refusal."""
        doc = self.server.doc if self.server is not None else None
        slots = doc.slots if doc is not None else {}
        table = self.eyes_table(op)
        try:
            return E.eyes_spec(slots, self.gen, table)
        except E.EyesRefused as e:
            raise _refused()(str(e))

    def set_eye_occlusion(self, kw):
        """The control op (generator only, P5 phase 2 Q1): world.set_eye_occlusion's values into gen['eye_occlusion']
        (a partial call keeps the other value; refused out of range, never clamped; dropped when equal to the
        defaults, so a defaults-only call equals no call). Returns the resolved values."""
        R = _refused()
        if self.mode != 'generator':
            raise R(f'{E.OCC_CALL} is not available to the agent')
        if 'eyes' not in self.built:
            raise R(E.NOT_ON_TEMPLATE.format(name=E.OCC_CALL))
        try:
            v = E.occlusion_set(self.gen.get(E.GEN_KEY), kw)
        except E.EyesRefused as e:
            raise R(str(e))
        if v is None:
            self.gen.pop(E.GEN_KEY, None)
        else:
            self.gen[E.GEN_KEY] = v
        return E.occlusion_values(self.gen)

    def _replay_occlusion(self, name, kw, server):
        """on_prim of world.set_eye_occlusion: a replay server applies gen['eye_occlusion'] (bind's handle has checked
        the raw values: a replay never clamps). The document's world.* slot enters neither the program nor the scene
        key; gen and the eyes spec key carry it."""
        R = _refused()
        if not getattr(server, 'replay', False):
            raise R(f'{name} is not available to the agent')
        if 'eyes' not in self.built:
            raise R(E.NOT_ON_TEMPLATE.format(name=name))
        try:
            v = E.occlusion_set(self.gen.get(E.GEN_KEY), dict(kw))
        except E.EyesRefused as e:
            raise R(str(e))
        if v is None:
            self.gen.pop(E.GEN_KEY, None)
        else:
            self.gen[E.GEN_KEY] = v
        return None

    # ---- hair and brows (R3b)
    def hair_spec(self, op='materialize'):
        doc = self.server.doc if self.server is not None else None
        try:
            return HR.hair_spec(doc.slots if doc is not None else {}, self.hair_lane)
        except HR.HairRefused as e:
            raise _refused()(str(e))

    def brows_spec(self):
        doc = self.server.doc if self.server is not None else None
        try:
            return HR.brows_spec(doc.slots if doc is not None else {}, self.hair_lane)
        except HR.HairRefused as e:
            raise _refused()(str(e))

    def start_iris_rows(self, seed, episode_id, tone):
        """The start document's iris rows (P5 Q5, N5): prim/eyes.start_rows on this backend's built set, so an
        episode without eyes draws nothing. No start code calls it: start documents carry no iris rows (Q5; R3a,
        ruled 16 Nov 12:58), and the scope-keyed exclusion (SHOULD 3(b)) lands with its first caller."""
        return E.start_rows(seed, episode_id, tone, tuple(sorted(self.built)))

    # ---- specs
    def specs(self, records=None):
        """{part: spec} of the parts the worker builds, from the document and the authority's face (skin: when built;
        records: the tint records to key it on, default tint_records())."""
        ev = self.live
        face = {'template': (self.template or {}).get('id', 'template'),
                'rest_sha256': ev.key if ev is not None else None,
                'source': dict(ev.source) if ev is not None and ev.source else None}   # M1 item 1: never shared by
        env = {'rig': 'studio', 'az_offset_deg': 20.0}                      # v1 and v2 of one id (same rest or not)
        if 'env' in self.built:                   # P3: the env spec from the document (prim/env.py; fail closed)
            try:
                env = PE.spec_of(self.server.doc.slots if self.server is not None else {}, self.hdri_manifest)
            except PE.EnvRefused as e:
                raise _refused()(e.agent_text)
        cam = self._camera_spec(env)                                         # P4: slots, held frame, white balance
        out = {'face': face, 'env': env, 'camera': cam}
        if 'eyes' in self.built:                                            # P5: from the document and gen
            out['eyes'] = self.eyes_spec('materialize')
        if 'hair' in self.built:                                            # R3b: both always sent (no hair = style
            out['hair'] = self.hair_spec()                                  # None), so neither is ever ABSENT
            out['brows'] = self.brows_spec()
        if 'skin' in self.built:
            out['skin'] = self.skin_spec(records)
        return out

    def keyed_specs(self, records=None):
        """cache.with_keys of specs(): skin's upstream parts that are not sent are ABSENT (Q9; M1 sends no hair,
        brows, beard or top, so the document has none: their calls are refused as not built)."""
        sp = self.specs(records)
        absent = [p for p in C.DEPENDS['skin'] if p not in sp] if 'skin' in sp else []
        return C.with_keys(sp, absent=absent)

    # ---- P4: the camera part and the shot
    def _slots(self):
        try:
            return PC.slots_of(self.server.doc.slots) if self.server is not None else dict(PC.DEFAULTS)
        except PC.CameraRefused as e:
            raise _refused()(str(e))

    def _camera_spec(self, env):
        """The camera part's spec: the slots, the held frame when the slots and the world kind are the ones it was
        resolved for (S56), the clamped white balance (S58), the floor policy (S62) and a pending replay."""
        cs = self._slots()
        h = self.held
        held = h['frame'] if h is not None and h['key'] == PC.held_key(cs, env) else None
        return {'version': PC.VERSION, 'slots': cs, 'held': held, 'wb': PC.wb_of(cs, PC.reference_k(env)),
                'hdri_shot': PC.world_kind(env) == 'hdri', 'policy': PC.FLOOR_POLICY, 'replay': self.replay}

    def _env_block(self, env):
        """The shot record's env fields (P3 section 4.6): env_version is mh_env's ENV_VERSION verbatim and
        mh_env_commit prim/env.MH_ENV_COMMIT (None until fix 8), for a P3 world."""
        import hdri_rule
        try:
            from prim import env as PE
            commit = PE.MH_ENV_COMMIT
        except ImportError:
            commit = None
        mfst = getattr(self, 'hdri_manifest', None)      # P3's rebase: a grey world's manifest_sha256 is this one's
        return PC.env_block(env, env_version=_env_draw().ENV_VERSION, mh_env_commit=commit,
                            frozen_sha256=hdri_rule.FROZEN_STATS_SHA256,
                            manifest_sha256=mfst.sha256 if mfst is not None else None)

    def _view_plan(self, views):
        """G26, before anything renders: every view's direction (the slots composed with the view; a replay's own
        direction) checked against the registered band. {view: (dir, zone, margin)}."""
        R = _refused()
        if self.replay is not None and list(views) != [self.replay['view']]:
            raise R(f'render: a replayed shot record renders its own view only ({self.replay["view"]})')
        cs = self._slots()
        plan = {}
        for v in views:
            match = self._match_record(v[6:]) if v.startswith('match:') else None
            if match is not None:
                d = dict(match[0]['view_dir'])
            else:
                d = dict(self.replay['view_dir']) if self.replay is not None else PC.view_dir(cs, v)
            try:
                z, m = PC.check_zone(d['yaw'], d['pitch'], self.mode, f'render: view {v}')
            except PC.CameraRefused as e:
                if match is not None:             # no value of the reference's record in the text
                    raise R(f'render: the camera of reference {v[6:46]} is in the held-out view band or its margin, '
                            f'so {v[:46]} cannot be rendered')
                raise R(str(e))
            plan[v] = (d, z, m, match)
        return plan

    def _match_record(self, ref_id):
        """match:<ref id> (ruled 16 Nov 09:16 / 09:20; P3 09:2x): the reference's own shot record, as the worker
        replays it: the recorded camera, EV and white balance (never re-metered or re-framed on the agent's head) and
        the env rebuilt from the record's env_spec (lights relative to the current head's face centre, as P3 rules).
        Fixed texts, no values: an id that is not a reference, no shot record, a record of another version or
        incomplete, a record whose env_spec disagrees with its own env fields, an env this server builds otherwise
        (another mh_env version or commit: None matches None only), an HDRI that is not this server's drawable
        manifest row at the record's md5 and manifest sha256 (review MUST 1: P3's manifest, as env.set_hdri; never
        drawable(), which needs the catalogue and the people file a box does not hold)."""
        R = _refused()
        rid = str(ref_id)[:40]
        ref = {r.get('image_id'): r for r in self._refs}.get(ref_id) if isinstance(ref_id, str) else None
        if ref is None:
            raise R(f'render: match:<ref id> takes a reference id (ref1 ...); {rid!r} is not one')
        rec = ref.get('shot')
        if not isinstance(rec, dict):
            raise R(f'render: reference {rid} has no shot record, so match:{rid} cannot be rendered')
        if rec.get('version') != PC.RECORD_VERSION or any(k not in rec for k in PC.MATCH_NEED):
            raise R(f'render: the shot record of reference {rid} is not one this server replays, so match:{rid} '
                    f'cannot be rendered')
        if PC.env_spec_problems(rec):
            raise R(f'render: the shot record of reference {rid} does not agree with itself, so match:{rid} '
                    f'cannot be rendered')
        now = self._env_block(rec['env_spec'])          # this server's env fields for the reference's env spec
        if any(rec.get(k) != now.get(k) for k in sorted(set(now) | set(PC.env_keys(rec)))):
            raise R(f'render: reference {rid} was lit by another env build than this server\'s, so match:{rid} '
                    f'cannot be rendered')
        w = rec['env_spec'].get('world')
        if isinstance(w, dict) and w.get('kind') == 'hdri':
            try:                                        # P3's backend.hdri_manifest (None: env not built)
                ok = PC.manifest_problems(getattr(self, 'hdri_manifest', None), w, rec) == []
            except Exception:                           # noqa: BLE001  (fail closed)
                ok = False
            if not ok:
                raise R(f'render: the lighting of reference {rid} cannot be drawn on this server, so match:{rid} '
                        f'cannot be rendered')
        return {k: copy.deepcopy(rec.get(k)) for k in PC.MATCH_COPY if k in rec or k not in PC.MATCH_IF_HELD}, \
            {k: copy.deepcopy(rec[k]) for k in PC.env_keys(rec)}

    def _shot_checks(self, views, files, plan, server):
        """After the render: each record's camera direction, recomputed from its location and held centre,
        must be the planned one and outside the band (and the margin for builder-written views); then the record gets
        its h3 block, numpy_authority (Y-3) and the env block, and the held frame is kept (S56)."""
        import hdri_rule
        R = _refused()
        env = self.specs()['env']
        cs = self._slots()
        eb = self._env_block(env)
        npa = PC.numpy_text(np)
        out = []
        for v, f in zip(views, files):
            shot = dict(f.get('shot') or {})
            d, z0, m0, match = plan[v]
            cam, held = shot.get('camera') or {}, shot.get('held') or {}
            got = PC.dir_of_location(cam.get('location') or (), held.get('ctr') or ())
            z, m, _why = PC.zone(*got) if got[0] is not None else ('band', None, '')
            if not PC.same_dir(got, (d['yaw'], d['pitch'])) or z not in ('clear', 'margin') or \
                    (z == 'margin' and self.mode not in PC.MARGIN_MODES):
                ref = self.details.add('render', WorkerError(f'post-render camera check: view {v} planned '
                                                             f'{d} ({z0}), rendered {got} ({z})'))
                raise R(f'render: the rendered camera of view {v} failed the held-out band check (ref {ref}); '
                        f'nothing was published')
            shot['h3'] = {'zone': z, 'margin_deg': m, 'yaw': got[0], 'pitch': got[1], 'zone_planned': z0,
                          'band_source': 'registration', 'registration_sha256': hdri_rule.H3_REGISTRATION_SHA256,
                          'mode': self.mode}
            shot['numpy_authority'] = npa
            shot['mode'] = self.mode
            if match is not None:                 # the reference's groups, verbatim (S57 sees equal groups)
                bad = [k for k in PC.MATCH_VERIFY if shot.get(k) != match[0].get(k)]
                if bad:
                    ref = self.details.add('render', WorkerError(f'match render: view {v} did not reproduce the '
                                                                 f'reference record ({", ".join(bad)})'))
                    raise R(f'render: view {v} did not reproduce the reference\'s shot (ref {ref}); nothing was '
                            f'published')
                shot.update(copy.deepcopy(match[0]))
                shot.update(copy.deepcopy(match[1]))
                shot.update(view=v, ref_id=v[6:], matched=True)
            else:
                shot.update(eb)
            out.append(shot)
        for v, shot in zip(views, out):
            if shot['h3']['zone'] == 'margin':
                self.h3_log.append({'view': v, 'yaw': shot['h3']['yaw'], 'pitch': shot['h3']['pitch'],
                                    'margin_deg': shot['h3']['margin_deg'], 'mode': self.mode})
            be = shot.get('bust_edge') or {}
            if be.get('raised') and server is not None:
                server._note(PC.floor_note(v, shot['face_frac_asked'], shot['face_frac_applied']))
        first = next((x for x, v in zip(out, views) if x.get('resolved') and not v.startswith('match:')), None)
        if self.replay is None and first is not None:
            self.held = {'key': PC.held_key(cs, env), 'frame': first['held']}
        self.replay = None
        return out

    def replay_shot(self, record):
        """shot.record (generator only; P4 Q5): the next render uses this record's camera, EV and white balance and
        never frames or meters again. Refused on another env: world_kind, hdri_md5, env_version and mh_env_commit
        must equal the current ones (None is a value, never a wildcard)."""
        R = _refused()
        if self.mode not in ('generator', 'rebuild'):
            raise R('shot.record is not available to the agent')
        if not isinstance(record, dict) or record.get('version') != PC.RECORD_VERSION:
            raise R(f'shot.record: not a {PC.RECORD_VERSION} shot record')
        need = ('view', 'view_dir', 'camera', 'held', 'wb', 'ev')
        if any(k not in record for k in need) or record['view'] not in PC.VIEW_YAW:
            raise R(f'shot.record: the record lacks {", ".join(k for k in need if k not in record) or "a view"}')
        bad = PC.replay_problems(record, self._env_block(self.specs()['env']))
        if bad:
            raise R(f'shot.record: the record was made on another env ({", ".join(bad)} differ); nothing changed')
        xp = (record.get('expression') or {}).get('pose')      # expressions: the record's pose is replayed
        if xp is not None and 'expr' not in self.built:        # with its camera: like with like at submit
            raise R('shot.record: the record has an expression and this server builds none; nothing changed')
        self.replay = {k: record[k] for k in need}
        for k in ('ev_meter', 'eps', 'ev_offset', 'ev_clipped', 'face_box'):
            self.replay[k] = record.get(k)
        self.replay_pose = (xp,)
        return {'ok': True, 'view': record['view']}

    def materialize(self):
        """Send the part specs (the worker skips the parts whose key it holds). The face is re-derived from the
        CURRENT document first: undo, restore and a rolled-back cell change the document without a primitive call
       , so the face of the last on_prim may be stale."""
        if self.worker is None:
            raise _refused()('no scene worker in this session')
        if self.server is not None:
            self.update_face()
        recs = self.tint_records() if 'skin' in self.built else []
        specs = self.keyed_specs(recs)
        ev = self.live
        blobs = [ev.rest.tobytes()] if ev is not None else []
        blob_of = {'face': 0} if blobs else {}
        kw = {}
        if any(p == 'skin' for p, _ in specs):           # the tint records beside skin's spec (R-P1-1)
            metas, tblobs, tblob_of = SKS.tint_wire(recs, first_blob=len(blobs))
            blobs, kw['tints'] = blobs + tblobs, metas
            blob_of.update(tblob_of)
        t = time.time()
        try:
            out = self.worker.call('materialize', blobs=blobs, specs=[s for _, s in specs], blob_of=blob_of, **kw)
        except WorkerError as e:                  # WorkerRefused, WorkerInfraError and the rest: fixed texts
            ref = self.details.add('scene', e)
            if not isinstance(e, WorkerRefused):  # stage C review SHOULD 3: a server fault is never the model's
                kind = e.kind if isinstance(e, WorkerInfraError) else 'env' if e.fault == 'env' else 'worker'
                self.infra_faults.append({'ref': ref, 'kind': kind, 'attempt': 0})  # failure: the runner voids an
                #                                                     episode that has one (fix review NIT: own kind)
            raise self._worker_refusal('scene', e, ref=ref)
        self.log.append(('materialize', round(time.time() - t, 3)))
        return out

    # ---- expression (exprlib): the document's cg.expr.* rows are a pose; a render sends its positions
    def expr_basis(self):
        if self._expr_basis is None:
            folder = XB.default_folder(MH_LIB)                 # the folder's own copy of rule pr's patch weights
            own = os.path.join(folder, 'patch_weights.npz')    # (basis_pack.py writes it), else the library's
            self._expr_basis = XB.Basis(folder, own if os.path.isfile(own) else
                                        os.path.join(MH_LIB, 'patch_weights.npz'))
        return self._expr_basis

    def expr_pose(self):
        """The canonical pose of the document (None: neutral, or the namespace is not built). expr_override (a
        generator's: the reference renderer sets a drawn pose without document rows) wins when set."""
        if 'expr' not in self.built:
            return None
        try:
            if self.replay is not None and self.replay_pose is not None:
                st = self.replay_pose[0]           # a replayed shot record: its own pose (None: neutral)
            elif self.expr_override is not None:
                st = self.expr_override
            else:
                doc = self.server.doc if self.server is not None else None
                st = XB.state_of_slots(doc.slots if doc is not None else {}, self.expr_basis().meta)
            return XB.pose_of(st)
        except XB.ExprError as e:
            raise _refused()(str(e)) from None

    # ---- new hooks
    def render(self, views, tier, expression='neutral', server=None):
        """Materialize, then render per tier. Returns one {'file', 'size', 'shot'} per view."""
        if server is not None:
            self.server = server
        R = _refused()
        if expression != 'neutral':               # the document's cg.expr.* rows are the expression; the
            raise R(not_built_text())            # render argument stays refused (api.json v3.3's words; M0 exit 9)
        if self.worker is None:
            raise R('render: no scene worker in this session')
        for v in views:
            if v not in VIEWS_M0 and not (isinstance(v, str) and v.startswith('match:')):
                raise R(f'render: view {str(v)[:64]!r} is not built yet on the real server (it renders '
                        f'{", ".join(VIEWS_M0)} and match:<ref id>; close: views come later)')
        plan = self._view_plan(views)            # P4 (G26): every view checked before anything renders
        self.materialize()
        raw = self.raw_dir()
        t = time.time()
        for attempt in range(RENDER_RETRIES + 1):
            try:
                kw = {'match': {v: p[3][0] for v, p in plan.items() if p[3] is not None}}
                pose = self.expr_pose()
                if pose is not None:              # expression: the posed positions ride with the render (the scene
                    posed = self.expr_basis().posed(self.live.W, self.live.rest, pose).tobytes()   # stays neutral)
                    out = self.worker.call('render', blobs=[posed], tier=tier, views=list(views), out_dir=raw,
                                           pose=dict({'key': XB.pose_key(pose), 'pose': pose, 'blob': 0,
                                                      'sha256': hashlib.sha256(posed).hexdigest(),
                                                      'wm': {} if self.skin_anim_off else
                                                      self.expr_basis().masks(pose)},
                                                     **({} if self.mouth_override is None else
                                                        {'mouth': dict(self.mouth_override)})),
                                           **(kw if kw['match'] else {}))
                else:
                    out = self.worker.call('render', tier=tier, views=list(views), out_dir=raw,
                                           **(kw if kw['match'] else {}))
                black = black_frames(out, raw)
                if black:                         # 30 Nov: an all-black frame is the renderer's fault, never a picture
                    raise WorkerInfraError('render: infrastructure fault (black_frame)', kind='black_frame',
                                           retryable=True, detail=f'all-black frame(s): {", ".join(black)[:300]}')
                break
            except WorkerInfraError as e:         # M0 review NOTE: GPU out of memory is not the agent's doing
                ref = self.details.add('render', e, infra=e.kind, attempt=attempt, worker_detail=str(e.detail)[:2000])
                self.infra_faults.append({'ref': ref, 'kind': e.kind, 'attempt': attempt})
                if not e.retryable or attempt == RENDER_RETRIES:
                    raise R(f'render: the renderer hit an infrastructure fault ({e.kind}) {attempt + 1} times; '
                            f'nothing was rendered and nothing was charged; the call can be repeated (ref {ref})')
                time.sleep(RETRY_WAIT_S[min(attempt, len(RETRY_WAIT_S) - 1)])
            except WorkerError as e:
                raise self._worker_refusal('render', e)
        self.log.append(('render', round(time.time() - t, 3)))
        files = out.get('files') if isinstance(out, dict) else None
        if not isinstance(files, list) or len(files) != len(views):
            raise R('render: the scene worker returned the wrong number of images')
        for f in files:                           # only files the worker wrote into its own render directory
            p = f.get('path') if isinstance(f, dict) else None
            if not isinstance(p, str) or os.path.dirname(os.path.realpath(p)) != os.path.realpath(raw) or \
                    os.path.islink(p) or not os.path.isfile(p):
                raise self._worker_refusal('render', WorkerError(f'render: a file outside the render directory: '
                                                                 f'{str(p)[:200]}'))
        shots = self._shot_checks(views, files, plan, self.server)       # P4: Q12, h3, Y-3, env, held (S56)
        self.n_renders += len(views)
        face = self.live.record() if self.live is not None else None      # M1 item 1: source, version, flags
        return [{'file': f['path'], 'size': list(f['size']), 'shot': dict(sh, face=face)}
                for f, sh in zip(files, shots)]

    def digests(self):
        """Canonical digests of the current state: the authority's W and float32 rest, and the worker's
        evaluated meshes (after a materialize). An authority made with placed_mix=True adds the exporter's
        not_for_training key whatever the face (also after an undo, a reset_region or a new start, which drop the
        face's own flag; review of change 2, R1-1), so the exporter refuses a record that holds these digests; the
        live server and its rebuild share the authority, so verify_replay still compares like with like."""
        if self.server is not None:
            self.update_face()
        ev = self.live
        d = {'face_W': ev.w_digest if ev is not None else None, 'face_rest32': ev.key if ev is not None else None,
             'face': ev.record() if ev is not None else None,
             'gen': json.loads(json.dumps(self.gen)),
             'spec_keys': {p: s['key'] for p, s in self.keyed_specs() if p not in SHOT_PARTS}}
        if self.face.placed_mix:
            d[NOT_FOR_TRAINING_KEY] = PLACED_MIX_AUTHORITY
        if self.worker is not None:
            self.materialize()
            w = self.worker.call('digests')
            d['meshes'] = w.get('meshes')
            mats = w.get('materials')
            d['materials'] = None if mats is None else hashlib.sha256(C.canon_json(mats).encode()).hexdigest()
            d['parts'] = {p: v.get('key') for p, v in (w.get('parts') or {}).items() if p not in SHOT_PARTS}
            if 'skin' in self.built:                     # Q30: the tint attributes; S40: tier 1's mask source
                d['tint_attrs'], d['mask_source'] = w.get('tint_attrs'), w.get('mask_source')
        return d

    def rebuild(self, text):
        """A fresh rebuild pair replays the canonical file through its agent endpoint (budget 0, no publishing) and
        materializes every part. Returns {'program', 'scene_key', 'digests', 'calls'} or {'error'}."""
        import server as S
        calls = SD.parse_program(text)
        worker = self.worker_factory() if (self.worker is not None and self.worker_factory) else None
        try:
            if worker is not None and self.template:
                worker.call('begin', episode='rebuild')
                self.load_template(worker)
            gen0 = {k: v for k, v in self.gen.items() if k != E.GEN_KEY}   # P5 Q1: the occlusion is replayed, below
            b = BlenderBackend(worker=worker, face=self.face, mode='rebuild', template=self.template,
                               built=self.built, patterns_dir=self.patterns_dir, gen=gen0, details=self.details,
                               hdri_manifest=self.hdri_manifest)
            b.skin_root = self.skin_root                  # the same skin library as the live server (P6)
            fresh = S.Server(b, budget=0, publish=False, replay=True)     # applies the file's face.set_delta sums
            b.bind(fresh)
            ref = self.gen.get('load_face')
            if ref:                               # a replay of the record's face: its state sha256 must match
                b.load_face(ref['id'], ref['library'], sha256=ref['sha256'], replay=True)
            tok = fresh.attach('replay')
            fresh.begin('replay', client=tok)
            occ = self.gen.get(E.GEN_KEY)
            if occ is not None:                   # gen's world.set_eye_occlusion through REPLAY_CALLS (P5 Q1)
                r = fresh.handle(E.OCC_CALL, dict(occ), client=tok)
                if 'error' in r:
                    fresh.end(False)
                    return {'error': f'replay refused {E.OCC_CALL} (from gen): {r["error"]}'}
            for i, (n, kw) in enumerate(calls):
                r = fresh.handle(n, kw, client=tok)
                if 'error' in r:
                    fresh.end(False)
                    return {'error': f'replay refused call {i + 1} ({n}): {r["error"]}'}
            fresh.end(True)
            b.update_face()
            return {'program': fresh.doc.program(SD.CHAR_NS), 'scene_key': fresh.scene.key(),
                    'digests': b.digests(), 'calls': len(calls)}
        finally:
            if worker is not None:
                worker.close()

    def load_template(self, worker=None):
        """Load the template into a worker. template: {'kind': 'topo', 'face': <L2 id whose rest gives the
        positions>, 'library'?} (laptop: real LOD0 topology, no rig) or {'kind': 'mh', 'char': <character folder>}
        (box: a converter import); optional 'ev' (the stage's fixed EV). The template face is the pilot's p052
        (identity_v1 L2_1048) unless 'library' names another: it only gives the template mesh its positions and is
        never the agent's or the generator's face."""
        w = worker or self.worker
        t = dict(self.template or {})
        t.pop('id', None)
        face = t.pop('face', None)
        library = t.pop('library', 'identity_v1')
        blobs = []
        if t.get('kind') == 'topo':
            if not face:
                raise WorkerError('a topo template needs a face id')
            lf = self.face.load(library, face)
            ev = self.face.evaluate({'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': {}, 'sum': {}})
            blobs, t['blob'] = [ev.rest.tobytes()], 0
        return w.call('load_template', blobs=blobs, timeout=900.0, **t)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.measures is not None:
                self.measures.close()             # P12: stops the measure service
        finally:                                  # the Blender worker is closed even if that raised
            if self.worker is not None:
                self.worker.close()               # removes the worker's session directory and its renders
