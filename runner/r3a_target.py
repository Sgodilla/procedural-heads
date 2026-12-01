"""R3a's target builder (design note sections 2, 4, 5): person ids to drawn targets,
their records and the draw manifest, the screen's people rows, release behind the gate, and the CLI.

Flow per person (exit 6): split_guard.check_seed, then check_use(pid, purpose=<the block's kind>, test='R3a:v1',
run=<run ID read from --runid-file>, block=<block>), before anything is drawn. People come only from admitted(block),
in id order. The run ID is read from its file at run time and never printed, logged or recorded (the records say
'read from file'). The ledger is only read here: claim, close and refuse are never called (the screen's code path,
launched by the coordinator, registers refusals).

Per target (all draws keyed by the person's seed and id; nothing reads a label):
  face     r3a_faces.PoolSampler.draw(pid, seed, k), admitted (a second draw gives the same bytes; rebuild21 exact)
  skin     (index, tone) = prim/skin.skin_draw(seed, 'r3a_target/<pid>') (tones_active() must be T1-T4); from the
           counter-mode SHA stream SPEC_DOMAIN: lighter_share U[-0.08, 0.08], warmer_share U[-0.05, 0.05], and
           oiliness, detail and each redness region uniform over the middle half of their api range;
           the record notes that the oracle does not step oiliness, detail or redness
  eyes     sclera gain U[0.85, 1.05] (same stream, own counter); no iris rows; occlusion at its default (no call)
  env      PROVISIONAL stand-in until P26b's dataset-mode draw: env_draw.environment_draw(class, rng,
           available=hdri_rule.drawable_ids(), on_missing='redraw'), the class drawn among the classes that have a
           drawable id; a drawn HDRI must pass hdri_rule.drawable() and not hdri_rule.reserved() (exit 11, 12)
  shots    mhc_spec.sample_shots(seed, pid): s1 (front, neutral), s4 (neutral), s5 only when its expression is
           neutral; s2, s3 and the pilot's lights dropped. P4 slots: camera.set_view(yaw, pitch, roll),
           set_lens(focal), set_aperture(fstop, dof), set_framing(face_frac, face_y, offset_x); view 'front', tier P2.
           Every shot must pass prim/camera.check_zone(yaw, pitch, 'generator') (band and margin refused: exit 12);
           ref1 = s1 with |yaw| <= 25 degrees (compare_shape's front ref). No white-balance or EV slot draw.
recipe_sha256 = sha256 of the canonical JSON of {face ref, skin, eyes, env, shots, code shas}.

Records (privileged, under --out on D:, never in git): <out>/<pid>/state.json (the face state, canonical bytes) and
<out>/<pid>/target.json; <out>/manifest.json (with 'determinism': the BLAS corename and threads, the thread variables,
the CPU model). The draw manifest is stamped not_for_use: no target is built for use and nothing is handed out before
a PASS row in the sha-pinned R3a G14 table of a pass that went (r3a_gate: the table and its report, both pinned).
release_target and start_face_ref are the only functions that hand anything out; both read the draw folder first
(below), then check the ledger through split_guard (check_use with the run ID: a person refused for any reason,
retired or a spare is refused, and the reason names who holds its place; part-1 review D2), then the gate. Every
process here runs one BLAS thread (OPENBLAS/OMP/MKL_NUM_THREADS=1, set before numpy loads; review SHOULD 3).

Reachability (coordinator ruling): after the draw, runner/r3a_reach.py (its own process, label-open audit)
counts the targets whose per-feature gap from the pooled-mean start, clamped to the api range, needs an edit the
label-free guard refuses on the start face (edges cached once per start face under --reach-cache). The manifest's
'reach' holds the counts, the flagged people and (feature, sign) pairs, and the gaps beyond the api range (counted,
not flagged). It flags only: no target is dropped or replaced. Any flag: a write-once stop marker STOPPED.json
(O_EXCL, never replaced) is written in the draw folder, then the manifest with 'stopped'; the draw exits 5
(BlockStopped) and the coordinator rules. A draw folder holds one draw: a folder with a stop marker or a manifest
refuses any later draw (a later --first k can never clear a stop), and manifest.json, reach.json and
reach_people.json are written once. release_target and start_face_ref read the block folder themselves (the marker
first, then the finished draw with a clean count, the person's row, and for release the record's own target.json and
the state.json bytes of its pinned sha); start_face_ref also pins the start slot's state (T_START_POOL_SHA: since
the S2 pin, 18 Nov, start_of START_PERSON, bb90cafa...; before it T-START's pooled mean, 68d772d3...).

Part 3 (coordinator rulings): admit_release is release_target's admission, shared by small_start (R2g-a's
small-task start: the person's own released state, as the face ref for P24c's trusted r3a_start_face op and the turn -1
setup rows; no image is handed out) and target_table (P25's write-once, sha-pinned table of the released full-episode
targets; format and reader in runner/r3a_target_table.py). env_rows, camera_rows and character_rows map a record to
the server's {name, args} rows; r3a_render renders with the same rows. runner/r3a_small.py pre-checks a small task's
planned face.adjust calls on its start with the server's own rule. Part 3b: people(kind, block_dir, n, gate, ledger,
table) gives R2g-a a family's people of one block, the first n admissible in the manifest's order and up to the next
ceil(0.2 x n) as spares, a stock that can run short (admit_release-clean now; 'full' with the target table's refs,
'small' with no image).

  python3 -I -B runner/r3a_target.py draw --block dev30625-dev30649 --runid-file FILE --out DIR [--ledger L] \
      [--first N] [--reach-cache DIR]                          (the draw manifest, not_for_use; summary numbers only)
  python3 -I -B runner/r3a_target.py facecheck --manifest M1 [M2 ...]       (the cross-block face check)
"""
import os

BLAS1 = {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
for _k, _v in BLAS1.items():           # one BLAS thread, before numpy loads (as episode.py); children inherit it (SHOULD 3)
    os.environ[_k] = _v

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import stat  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if __package__:
    from . import r3a_faces as F
    from . import r3a_gate as GATE
    from . import r3a_markers as M
    from . import r3a_target_table as TT
else:
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    import runner.r3a_faces as F
    import runner.r3a_gate as GATE
    import runner.r3a_markers as M
    import runner.r3a_target_table as TT

VERSION = 'r3a_target_v1'
MANIFEST_VERSION = 'r3a_target_manifest_v1'
SPEC_DOMAIN = b'chargen r3a target v1\x00'
NOT_FOR_USE = 'no adult-screen PASS: a draw manifest only; nothing here is built for use or handed out'
RUNID_NOTE = 'read from the run-ID file at run time; never recorded'
TONES = ('T1_light', 'T2_medium', 'T3_tan', 'T4_deep')
FRONT_MAX_YAW = 25.0                                    # compare_shape's front ref (measure/shape.FRONT_MAX_YAW)
KEEP_SHOTS = ('s1', 's4', 's5')
REDNESS_REGIONS = ('cheeks', 'nose', 'chin', 'forehead', 'ears')
# counters of the spec stream (one per number; never reused)
CTR = {'lighter_share': 0, 'warmer_share': 1, 'oiliness': 2, 'detail': 3, 'sclera_gain': 4,
       **{f'redness_{r}': 5 + i for i, r in enumerate(REDNESS_REGIONS)}}
# R3b: the main photo's camera varies per person (R3a: 85 mm and one identical front view everywhere)
CTR.update({'r3b_cam_yaw': 20, 'r3b_cam_pitch': 21, 'r3b_cam_focal': 22, 'r3b_cam_frac': 23})
R3B_CAM = {'yaw': (-10.0, 10.0), 'pitch': (-4.0, 8.0), 'focal_mm': (50.0, 65.0, 85.0, 105.0, 135.0),
           'face_frac': (0.28, 0.44)}
# R3b camera v2 (the user: "a wider variety of camera angles"). The main photo stays the front reference of
# the shape measure (FRONT_MAX_YAW 25 by the face tracker), so it widens to +-18 only; the extra photo (s4: until now
# one of three fixed poses) is drawn from ranges and gets a three-quarter kind. Yaw 40..70 stays out: 50..60 is the
# held-out view band and a builder-written view keeps 10 degrees from it. Who gets v2 (cam_draw): the train people
# from R3B_CAM2_TRAIN_FROM on (the second half of the train block: the first half was photographed as drawn), half
# of the two test blocks' people by a seeded coin, nobody else.
CTR.update({'r3b_cam_mode': 24, 'r3b_cam4_kind': 25, 'r3b_cam4_yaw': 26, 'r3b_cam4_pitch': 27, 'r3b_cam4_side': 28})
R3B_CAM2 = {'yaw': (-18.0, 18.0), 'pitch': (-8.0, 12.0), 'focal_mm': R3B_CAM['focal_mm'], 'face_frac': (0.28, 0.50)}
R3B_CAM2_S4 = (     # (kind, share, |yaw| range, pitch range, face_frac, face_y, dof)
    ('threequarter', 0.35, (28.0, 38.0), (-4.0, 10.0), 0.36, 0.45, True),
    ('profile', 0.25, (72.0, 85.0), (-3.0, 6.0), 0.33, 0.44, False),
    ('high', 0.20, (0.0, 30.0), (14.0, 26.0), 0.36, 0.46, True),
    ('low', 0.20, (0.0, 30.0), (-16.0, -8.0), 0.36, 0.43, True))
R3B_CAM2_TRAIN = (41100, 44699)
R3B_CAM2_TRAIN_FROM = 42893                             # the train block's second half (manifest index 1711 on)
R3B_CAM2_COIN = ((40400, 40759), (40800, 41059))        # test short, test full: half v1, half v2


# Round A (24 Nov, the user: "the person in the photo may also be offset in the image just like a real person could
# be in a photo"). People numbered from ROUND_A_FROM_K on take camera draw 'a': the main photo's face sits off the
# middle, loose to tight, sometimes rolled, at a wider yaw; the second photo has six kinds. Everything is a camera
# slot (set_view, set_framing), so the shot record is the true capture; no pixel is moved afterwards.
#   main photo yaw: (share, |yaw| lo, hi); over FRONT_MAX_YAW the face rows of compare_shape refuse (a real reason:
#   the build then makes no measured face edit). 40..70 stays out (the held-out view band and its margin).
ROUND_A_FROM_K = 50000
ROUND_A_MAIN_MAX_YAW = 39.0
ROUND_A_CAM = {
    'yaw': ((0.65, 0.0, 18.0), (0.25, 18.0, 25.0), (0.10, 26.0, 39.0)),
    'pitch': (-10.0, 14.0), 'focal_mm': R3B_CAM['focal_mm'],
    'face_frac': ((0.20, 0.20, 0.28), (0.50, 0.28, 0.44), (0.30, 0.44, 0.62)),     # loose, normal, tight
    'offset_x': ((0.50, 0.0, 0.05), (0.35, 0.05, 0.18), (0.15, 0.18, 0.28)),      # |offset|; the side is a coin
    'face_y': ((0.50, 0.40, 0.50), (0.25, 0.32, 0.40), (0.25, 0.50, 0.58)),
    'roll': (0.30, 6.0),                                                         # share of photos, +-degrees
    'ev_offset': (0.35, 0.3, 1.0, 0.5)}      # share of people, |EV| lo, hi when brighter, hi when darker (24 Nov:
#                                              a face in a dim place at -0.6 EV could not be read)
ROUND_A_DARK_GREY = 0.25                     # a studio backdrop under this grey level takes no darker exposure
EV_ZERO_ENV = 'R3A_EV_ZERO'                  # a JSON file of people whose main photo failed the draw-time look at the
#                                              drawn offset. A list: no readable face, their redraw is metered
#                                              (offset 0). A dict {person: EV}: the offset their redraw takes (a face
#                                              under ROUND_A_FACE_FLOOR is lifted). Counted by the check.
ROUND_A_FACE_FLOOR = (0.018, 0.022)          # the face's median linear luminance in a main photo: under the first
#                                              (below every photo of the first sheet but one: deep skin under the
#                                              top-light rig on the dark backdrop, 0.013) the exposure is raised to
#                                              reach the second. The meter reads a grey card, not the face.
# The draw-time lift (coordinator's ruling (c), 25 Nov, from the face levels of 121 main photos: only the deep tone
# class is ever near the floor: 5 of its 37 people would fall under it at -0.5 EV, one is under it at 0 EV in the
# studio). A person of ROUND_A_LIFT_TONE never draws a darker offset, and draws at least ROUND_A_DEEP_LIFT's offset
# in that class of place. Every Round A person but those of ROUND_A_LIFT_DRAWN_BEFORE: the two blocks drawn and
# rendered before the rule (the contact sheets' dev50000-dev50029 and the box rehearsal's dev50200-dev50299) keep
# their draw; the production blocks (development dev50100-dev50159, evaluation, test and training, dev50300 on) all
# take it. A person of $R3A_EV_ZERO keeps that file's offset. The draw-time look at the main photos
# (ROUND_A_FACE_FLOOR) stays as the guard.
ROUND_A_LIFT_DRAWN_BEFORE = ((50000, 50029), (50200, 50299))
ROUND_A_LIFT_TONE = 'T4_deep'
ROUND_A_DEEP_LIFT = {'studio': 0.6, 'night': 0.1}
ROUND_A_S4 = (     # (kind, share, |yaw| range, pitch range, face_frac range, dof)
    ('threequarter', 0.25, (28.0, 39.0), (-4.0, 10.0), (0.28, 0.44), True),
    ('profile', 0.20, (71.0, 85.0), (-3.0, 6.0), (0.26, 0.40), False),
    ('high', 0.15, (0.0, 30.0), (14.0, 26.0), (0.28, 0.44), True),
    ('low', 0.15, (0.0, 30.0), (-16.0, -8.0), (0.28, 0.44), True),
    ('front2', 0.15, (0.0, 20.0), (-6.0, 10.0), (0.24, 0.55), True),
    ('threequarter_high', 0.10, (28.0, 39.0), (15.0, 24.0), (0.28, 0.44), True))
ROUND_A_S4_OFFSET, ROUND_A_S4_FACE_Y = 0.12, (0.38, 0.52)
# counters 100..: runner/r3a_expr.py takes 50 and 51 of the same stream, r3a_expr_block.py 60..71, r3a_round_a.py 130..
CTR.update({'ra_yaw_band': 100, 'ra_yaw': 101, 'ra_yaw_side': 102, 'ra_pitch': 103, 'ra_focal': 104,
            'ra_frac_band': 105, 'ra_frac': 106, 'ra_off_band': 107, 'ra_off': 108, 'ra_off_side': 109,
            'ra_fy_band': 110, 'ra_fy': 111, 'ra_roll_on': 112, 'ra_roll': 113, 'ra4_kind': 114,
            'ra4_yaw': 115, 'ra4_pitch': 116, 'ra4_side': 117, 'ra4_frac': 118, 'ra4_off': 119, 'ra4_fy': 120,
            'ra_ev_on': 121, 'ra_ev': 122, 'ra_ev_side': 123})


def round_a(pid):
    return str(pid).startswith('dev') and str(pid)[3:].isdigit() and int(str(pid)[3:]) >= ROUND_A_FROM_K


def band_draw(seed, pid, band_name, value_name, bands):
    """One value from [(share, lo, hi)]: the band by its share, then uniform within it."""
    u, acc = unit(seed, pid, CTR[band_name]), 0.0
    for share, lo, hi in bands:
        acc += share
        if u < acc:
            break
    return uniform(seed, pid, value_name, lo, hi)


def offset_max(face_frac):
    """The largest sideways offset that keeps the whole face in the frame: the head is about face_frac of the frame's
    width at 3:4 (its half 0.5 x face_frac), with 0.02 to spare."""
    return max(0.0, 0.48 - 0.5 * float(face_frac))


def round_a_main(seed, pid):
    """{call: kwargs} updates of the main photo's camera slots under draw 'a'."""
    rc = ROUND_A_CAM
    side = lambda name: 1.0 if unit(seed, pid, CTR[name]) < 0.5 else -1.0          # noqa: E731
    fm = rc['focal_mm']
    frac = round(band_draw(seed, pid, 'ra_frac_band', 'ra_frac', rc['face_frac']), 2)
    off = min(band_draw(seed, pid, 'ra_off_band', 'ra_off', rc['offset_x']), offset_max(frac))
    roll = uniform(seed, pid, 'ra_roll', -rc['roll'][1], rc['roll'][1]) if unit(seed, pid, CTR['ra_roll_on']) < rc['roll'][0] else 0.0
    return {'camera.set_view': {'yaw_deg': round(side('ra_yaw_side') * band_draw(seed, pid, 'ra_yaw_band', 'ra_yaw', rc['yaw']), 1),
                                'pitch_deg': round(uniform(seed, pid, 'ra_pitch', *rc['pitch']), 1), 'roll_deg': round(roll, 1)},
            'camera.set_lens': {'focal_mm': fm[min(int(unit(seed, pid, CTR['ra_focal']) * len(fm)), len(fm) - 1)]},
            'camera.set_framing': {'face_frac': frac, 'offset_x': round(side('ra_off_side') * off, 2),
                                   'face_y': round(band_draw(seed, pid, 'ra_fy_band', 'ra_fy', rc['face_y']), 2)}}


def round_a_second(seed, pid):
    """(kind, {call: kwargs} updates) of the second photo's camera slots under draw 'a'."""
    u, acc = unit(seed, pid, CTR['ra4_kind']), 0.0
    for kind, share, yr, pr, fr, dof in ROUND_A_S4:
        acc += share
        if u < acc:
            break
    side = 1.0 if unit(seed, pid, CTR['ra4_side']) < 0.5 else -1.0
    frac = round(uniform(seed, pid, 'ra4_frac', *fr), 2)
    off = min(ROUND_A_S4_OFFSET, offset_max(frac))
    return kind, {'camera.set_view': {'yaw_deg': round(side * uniform(seed, pid, 'ra4_yaw', *yr), 1),
                                      'pitch_deg': round(uniform(seed, pid, 'ra4_pitch', *pr), 1)},
                  'camera.set_aperture': {'dof': dof},
                  'camera.set_framing': {'face_frac': frac, 'offset_x': round(uniform(seed, pid, 'ra4_off', -off, off), 2),
                                         'face_y': round(uniform(seed, pid, 'ra4_fy', *ROUND_A_S4_FACE_Y), 2)}}


def round_a_ev(seed, pid):
    """The exposure offset of a person's photos under draw 'a' (EV; 0.0 for most): until Round A every photo was
    metered on the face to one level, within -0.2 .. +0.5 EV of noise."""
    share, lo, hi, hi_dark = ROUND_A_CAM['ev_offset']
    fix = ev_zero()
    if pid in fix:
        return fix[pid]
    if unit(seed, pid, CTR['ra_ev_on']) >= share:
        return 0.0
    if unit(seed, pid, CTR['ra_ev_side']) < 0.5:
        return round(uniform(seed, pid, 'ra_ev', lo, hi), 1)
    return -round(uniform(seed, pid, 'ra_ev', lo, hi_dark), 1)


def round_a_lift(pid, ev, tone, cls):
    """The exposure offset after the deep-tone rule (ROUND_A_DEEP_LIFT's note). tone None: no rule (a caller that
    draws the place alone)."""
    if tone != ROUND_A_LIFT_TONE or not round_a(pid) or pid in ev_zero() or \
            any(lo <= int(str(pid)[3:]) <= hi for lo, hi in ROUND_A_LIFT_DRAWN_BEFORE):
        return ev
    return round(max(float(ev), 0.0, ROUND_A_DEEP_LIFT.get(cls, 0.0)), 1)


_EV_ZERO = {}


def ev_zero():
    """{person: EV} of $R3A_EV_ZERO (a JSON list of person ids: 0.0 each; or a dict of offsets; unset: nobody), read
    once per file."""
    path = os.environ.get(EV_ZERO_ENV)
    if not path:
        return {}
    if path not in _EV_ZERO:
        with open(path) as f:
            got = json.load(f)
        if isinstance(got, list):
            got = {x: 0.0 for x in got}
        if not (isinstance(got, dict) and all(isinstance(k, str) and isinstance(v, (int, float)) and
                                              not isinstance(v, bool) and -0.5 <= v <= 2.0 for k, v in got.items())):
            raise TargetError(f'{EV_ZERO_ENV}: {path} is not a JSON list of person ids or a dict of EV offsets')
        _EV_ZERO[path] = {k: round(float(v), 1) for k, v in got.items()}
    return _EV_ZERO[path]


def dark_studio(rec):
    """An environment record of the studio rig on a backdrop darker than ROUND_A_DARK_GREY."""
    if rec.get('source') != 'rig':
        return False
    grey = [c['args'].get('level') for c in rec.get('calls') or () if c.get('tool') == 'env.world_grey']
    return bool(grey) and float(grey[-1]) < ROUND_A_DARK_GREY


def cam_draw(seed, pid):
    """'v1', 'v2' or 'a': which camera draw a person's photos take (R3B_CAM2's note; ROUND_A_CAM's)."""
    if round_a(pid):
        return 'a'
    n = int(pid[3:]) if pid.startswith('dev') and pid[3:].isdigit() else -1
    if R3B_CAM2_TRAIN[0] <= n <= R3B_CAM2_TRAIN[1]:
        return 'v2' if n >= R3B_CAM2_TRAIN_FROM else 'v1'
    if any(lo <= n <= hi for lo, hi in R3B_CAM2_COIN):
        return 'v2' if unit(seed, pid, CTR['r3b_cam_mode']) < 0.5 else 'v1'
    return 'v1'
# R3b: every redness region's share is drawn in 0 .. R3B_REDNESS_MAX. R3a drew 0.15 .. 0.45 on all five regions, and
# the regions are UV boxes with a narrow feather: that showed as hard-edged red rectangles (and off-colour blobs on
# light tones). Capped, not fixed: the boxes themselves are unchanged.
R3B_REDNESS_MAX = 0.10
LIGHTER, WARMER, SCLERA = (-0.08, 0.08), (-0.05, 0.05), (0.85, 1.05)
# R3b next draw. The first R3b draw took the skin texture uniformly over the 153 indices: 65 % of the people
# got a low-wrinkle texture, and only 41 % of those passed the adult check (rule R3b-A; medium 82 %, high 94 %; 540
# people). The texture is now drawn by its wrinkle level (Epic's attribute, skin_find's table) with these shares,
# uniformly within the level. Label-free as before: no label of the person, only the texture's own attribute.
R3B_WRINKLE_SHARES = (('Low', 0.45), ('Medium', 0.30), ('High', 0.25))
CTR.update({'r3b_skin_level': 30, 'r3b_skin_pick': 31})
# R3b next draw: no pale iris on tan and deep skin (the prior allows a few): an iris whose melanin (od550) is under
# the tone's floor is drawn again from the same sampler (up to R3B_IRIS_TRIES salts), so its rows stay coherent.
R3B_IRIS_FLOOR = {'T3_tan': 0.6, 'T4_deep': 1.5}
R3B_IRIS_TRIES = 40
# Who takes these rules: the people numbered from here on. The hair and iris rows of a person are drawn again from the
# seed whenever they are read (r3b_rows), so the people of the 21 Nov draw (dev31000-dev32029, whose photos exist)
# must keep the rules their photos were made with. The next draw's blocks start at or above this number.
R3B_V3_FROM_K = 33000


def r3b_v3(pid):
    return int(str(pid)[3:]) >= R3B_V3_FROM_K
MH_LIB_DEFAULT = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'       # scene_server/backend.py's MH_LIB
NOT_STEPPED = ('skin.set_oiliness', 'skin.set_detail', 'skin.set_redness')   # the oracle steps none of them

PATHS = {'split_guard': os.path.join(ROOT, 'photoreal', 'split_guard.py'),
         'skin': os.path.join(ROOT, 'scene_server', 'prim', 'skin.py'),
         'camera': os.path.join(ROOT, 'scene_server', 'prim', 'camera.py'),
         'eyes': os.path.join(ROOT, 'scene_server', 'prim', 'eyes.py'),
         'hair': os.path.join(ROOT, 'scene_server', 'prim', 'hair.py'),
         'skin_find': os.path.join(ROOT, 'scene_server', 'prim', 'skin_find.py'),
         'hdri_rule': os.path.join(ROOT, 'design', 'primitives', 'serverlib', 'hdri_rule.py'),
         'mhc_spec': os.path.join(ROOT, 'mh_character', 'mhc_spec.py'),
         'env_draw': os.path.join(ROOT, 'mh_env', 'env_draw.py')}
CODE = ('runner/r3a_target.py', 'runner/r3a_faces.py', 'runner/r3a_gate.py', 'runner/r3a_markers.py',
        'photoreal/split_guard.py', 'scene_server/prim/skin.py', 'scene_server/prim/camera.py',
        'scene_server/prim/eyes.py', 'design/primitives/serverlib/hdri_rule.py', 'mh_character/mhc_spec.py',
        'mh_env/env_draw.py', 'mh_trial/scale/identity_spec.py', 'mh_trial/scale/identity_spec_v2.py',
        'mh_trial/scale/identity_spec_v21.py', 'mh_trial/scale/mesh_guard_v21.py', 'scene_server/facelib.py',
        'runner/r3a_reach.py', 'runner/r3a_start.py', 'scene_server/placed_guard.py')
# Builder files this repository does not ship: a load or pin of one is refused by name (need_file).
UNSHIPPED = {'mh_character/mhc_spec.py': 'the older character generator (its shot sampler, sample_shots)'}
REACH_PY = os.path.join(HERE, 'r3a_reach.py')
REACH_VERSION = 'r3a_reach_v2'
REACH_STOP_EXIT = 5
STOP_FILE = 'STOPPED.json'
T_START_POOL_SHA = F.T_START_POOL_SHA                      # the start slot's state (S2 pin: bb90cafa...)


class TargetError(RuntimeError):
    """The builder stops (fail closed); the reason names no HDRI id and no run ID."""


class BlockStopped(TargetError):
    """The block's reachability count flags a target (coordinator ruling): the manifest is written with
    'stopped', nothing is dropped or replaced, and the coordinator rules."""


class ReachRunner:
    """The block's reachability count (runner/r3a_reach.py, its own scene-style process under a label-open audit
    hook): the start face is the pooled mean (T-START), written once to <cache_dir>/pool_mean_state.json; the guard's
    per-feature edges are cached once per start face and key: <cache_dir>/start_<sha16>/ holds the start state and
    r3a_reach.py's key_<sha16>/ folders (the key: start sha, guard pins, api ranges, grid and the code shas), not per
    target. The child runs with one BLAS thread (BLAS1)."""

    def __init__(self, cache_dir, timeout=3600):
        self.cache_dir, self.timeout = os.path.abspath(cache_dir), timeout

    def start(self, sampler):
        state = F.start_state(sampler)                  # S2: the start slot (the pooled mean until a start person)
        F.admit_start_slot(state, sampler.inputs)
        ssha = F.state_sha256(state)
        d = os.path.join(self.cache_dir, f'start_{ssha[:16]}')
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, 'pool_mean_state.json')
        write_once(path, F.canonical_bytes(state))
        return path, ssha

    def __call__(self, people_path, sampler):
        import subprocess
        start, ssha = self.start(sampler)
        p = subprocess.run([sys.executable, '-I', '-B', REACH_PY, '--people', people_path, '--start', start,
                            '--cache-dir', os.path.dirname(start)], capture_output=True, text=True,
                           timeout=self.timeout, stdin=subprocess.DEVNULL,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **BLAS1))
        if p.returncode != 0:
            raise TargetError(f'the reachability count failed (exit {p.returncode}): {p.stderr[-1500:]}')
        res = json.loads(p.stdout.strip().splitlines()[-1])
        if res.get('start_sha256') != ssha:
            raise TargetError('the reachability count ran on another start face')
        return res


def write_once(path, data):
    """Write bytes once (part 3 review M2): created with write_excl (O_EXCL and O_NOFOLLOW: no check-then-write race, no
    temp file, never through a link). If the path exists already it must be a regular file, opened with O_NOFOLLOW,
    holding the same bytes (a byte-identical rerun succeeds); anything else refuses and nothing is written."""
    try:
        write_excl(path, data)
        return
    except FileExistsError:
        pass
    try:
        with open(path, 'rb', opener=nofollow) as f:
            same = stat.S_ISREG(os.fstat(f.fileno()).st_mode) and f.read() == data
    except OSError:
        raise TargetError(f'{os.path.basename(path)} exists and is not a plain file; never overwritten') from None
    if not same:
        raise TargetError(f'{os.path.basename(path)} exists with other bytes; never overwritten')


def nofollow(path, flags):
    """open()'s opener: never through a link (O_NOFOLLOW), never blocked by a FIFO (O_NONBLOCK). A directory or a
    link refuses (OSError) and open() itself closes what it opened."""
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)


def write_excl(path, data):
    """Create a file that must not exist yet (O_EXCL, O_NOFOLLOW): never replaced, never written through a link."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW)
    with os.fdopen(fd, 'wb') as f:
        f.write(data)


def blas_runtime():
    """{'threads', 'core', 'lib'} of the OpenBLAS this process mapped (backend.blas_runtime's method, ctypes on the
    library numpy loaded; None where unknown)."""
    import ctypes
    out = {'threads': None, 'core': None, 'lib': None}
    try:
        with open('/proc/self/maps') as f:
            libs = sorted({ln.split(None, 5)[5].strip() for ln in f if len(ln.split(None, 5)) == 6
                           and 'openblas' in os.path.basename(ln.split(None, 5)[5]).lower()})
    except OSError:
        return out
    for path in libs:
        try:
            lib = ctypes.CDLL(path)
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


def determinism():
    """Where the draw's numbers were computed (SHOULD 5): the BLAS corename and threads, the thread variables and the
    CPU model."""
    import platform
    import numpy as np
    cpu = None
    try:
        with open('/proc/cpuinfo') as f:
            cpu = next((ln.split(':', 1)[1].strip() for ln in f if ln.startswith('model name')), None)
    except OSError:
        pass
    return {'blas': blas_runtime(), 'numpy': np.__version__, 'python': platform.python_version(), 'cpu_model': cpu,
            'env': {k: os.environ.get(k) for k in sorted(BLAS1) + ['OPENBLAS_CORETYPE', 'NPY_DISABLE_CPU_FEATURES']}}


def check_draw_dir(block_dir, pid):
    """The manifest of a finished, unstopped draw folder, read from the folder itself (review MUST 1). Refused, in this
    order: the folder's stop marker (BlockStopped), no finished draw (manifest.json), a manifest that says stopped or
    has no clean reachability count (BlockStopped). pid names who asked, in the messages (r3a_render.run: 'render')."""
    d = os.path.abspath(block_dir)
    if os.path.lexists(os.path.join(d, STOP_FILE)):
        raise BlockStopped(f'{pid}: its block folder holds the stop marker; nothing is handed out before the '
                           f'coordinator rules')
    mp = os.path.join(d, 'manifest.json')
    if not os.path.isfile(mp):
        raise TargetError(f'{pid}: the block folder holds no finished draw (manifest.json)')
    with open(mp, 'rb') as f:
        mfst = json.loads(f.read())
    reach = mfst.get('reach')
    if mfst.get('stopped') or not isinstance(reach, dict) or reach.get('n_flagged') != 0:
        raise BlockStopped(f'{pid}: its block\'s draw is stopped or has no clean reachability count')
    return mfst


def check_block_dir(block_dir, pid, rec=None):
    """(manifest, row) of person pid in a draw folder, read from the folder itself (review MUST 1). Refused, in this
    order: check_draw_dir's refusals, the person not in the draw; with rec: rec is not the folder's own target.json
    for pid, or the folder's state.json is not rec's pinned face sha (SHOULD 5)."""
    d = os.path.abspath(block_dir)
    mfst = check_draw_dir(d, pid)
    row = next((r for r in mfst.get('people') or [] if r.get('person_id') == pid), None)
    if row is None:
        raise TargetError(f'{pid}: not in this block folder\'s draw')
    if rec is not None:
        with open(os.path.join(d, row['dir'], 'target.json'), 'rb') as f:
            own = json.loads(f.read())
        if own != rec:
            raise TargetError(f'{pid}: the record is not the block folder\'s own target.json')
        sha = rec['meta']['face_state_sha256']
        if (row['face_state_sha256'], row['recipe_sha256']) != (sha, rec['meta']['recipe_sha256']):
            raise TargetError(f'{pid}: the record is not the manifest\'s row')
        if sha256_file(os.path.join(d, row['dir'], 'state.json')) != sha:
            raise TargetError(f'{pid}: state.json is not the record\'s pinned face sha256')
    return mfst, row


def reach_summary(res, pids):
    """The manifest's reachability block: counts, the flagged people and (feature, sign) pairs; never a face number.
    Refuses a result that opened a label file, counted other people or is not r3a_reach_v2's."""
    if res.get('version') != REACH_VERSION:
        raise TargetError(f'the reachability count is {res.get("version")!r}, not {REACH_VERSION}')
    if res.get('flagged_opens') != 0:
        raise TargetError('the reachability count opened a label file (R-1); refused')
    if res.get('n_targets') != len(pids):
        raise TargetError(f'the reachability count read {res.get("n_targets")} targets, not {len(pids)}')
    flagged = res.get('flagged')
    if not isinstance(flagged, list) or any(not isinstance(x, dict) or x.get('person_id') not in pids
                                            for x in flagged):
        raise TargetError('the reachability count flags someone outside the block')
    people = sorted({x['person_id'] for x in flagged})
    if res.get('n_flagged') != len(people):
        raise TargetError('the reachability count\'s n_flagged is not its flagged people')
    return {'version': res['version'], 'guard': res['guard'], 'start_sha256': res['start_sha256'],
            'edges_key_sha256': res['edges_key_sha256'], 'n_targets': res['n_targets'], 'n_flagged': len(people),
            'flagged_people': people,
            'flagged_pairs': [{'person_id': x['person_id'], 'feature': x['feature'], 'sign': x['sign']}
                              for x in flagged],
            'gaps_outside_api_range': res['gaps_outside_api_range'], 'flagged_opens': 0,
            'rule': 'flags only: no target is dropped or replaced; any flag stops the block (the coordinator rules)'}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha_of(obj):
    return hashlib.sha256(canon(obj)).hexdigest()


_MODS = {}


def dep(name):
    """A dependency loaded by path under a private name (sys.path is not changed for scene_server; hdri_rule is
    registered as 'hdri_rule' so prim/camera's own `import hdri_rule` finds the same module)."""
    if name in _MODS:
        return _MODS[name]
    if name == 'camera':
        dep('hdri_rule')
    if name == 'hdri_rule' and 'hdri_rule' in sys.modules:
        m = sys.modules['hdri_rule']
        if os.path.realpath(m.__file__) != os.path.realpath(PATHS['hdri_rule']):
            raise TargetError('another hdri_rule module is loaded')
        _MODS[name] = m
        return m
    mod_name = 'hdri_rule' if name == 'hdri_rule' else f'r3a_dep_{name}'
    m = sys.modules.get(mod_name)
    if name == 'split_guard' and m is not None:      # r3a_faces._split_guard loaded it first (a scene process): one
        if os.path.realpath(m.__file__) != os.path.realpath(PATHS[name]):            # module, one LEDGER
            raise TargetError('another split_guard module is loaded')
        _MODS[name] = m
        return m
    spec = importlib.util.spec_from_file_location(mod_name, need_file(os.path.relpath(PATHS[name], ROOT)))
    m = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = m
    spec.loader.exec_module(m)
    _MODS[name] = m
    return m


def read_run_id(path):
    """The run ID from its file (never echoed). A file that holds no single token is refused without its text."""
    with open(path, encoding='utf-8') as f:
        txt = f.read().strip()
    if not re.fullmatch(r'[0-9a-f]{8,64}', txt):
        raise TargetError('the run-ID file does not hold one run ID (hex)')
    return txt


def need_file(rel):
    """A builder file by its repository path, or a TargetError naming it when this copy does not have it."""
    path = os.path.join(ROOT, rel)
    if not os.path.isfile(path):
        what = UNSHIPPED.get(rel)
        raise TargetError(f'needs {rel}' + (f' ({what}), which this repository does not ship' if what else
                                            ', which is not in this copy'))
    return path


def code_shas():
    return {p: sha256_file(need_file(p)) for p in CODE}


# --------------------------------------------------------------------------------------------- the spec stream
def unit(seed, pid, counter):
    """u in [0, 1): counter-mode SHA-256 over (SPEC_DOMAIN, seed, pid, counter)."""
    b = pid.encode()
    h = hashlib.sha256(SPEC_DOMAIN + struct.pack('<Q', int(seed)) + struct.pack('<I', len(b)) + b
                       + struct.pack('<I', int(counter))).digest()
    return int.from_bytes(h[:8], 'little') / 2.0 ** 64


def uniform(seed, pid, name, lo, hi):
    return round(lo + (hi - lo) * unit(seed, pid, CTR[name]), 4)


def middle_half(rng):
    lo, hi = rng
    q = (hi - lo) / 4.0
    return lo + q, hi - q


_SKIN_TABLE = []


def skin_table():
    """skin_find's table of the skin library ($CHARGEN_MH_LIB, else the laptop's): Epic's levels per texture index."""
    if not _SKIN_TABLE:
        root = os.path.join(os.environ.get('CHARGEN_MH_LIB') or MH_LIB_DEFAULT, 'skins2k')
        _SKIN_TABLE.append(dep('skin_find').load_table(root))
    return _SKIN_TABLE[0]


def wrinkle_level(index):
    return skin_table()[int(index)]['wrinkles']


def r3b_skin_index(seed, pid):
    """The texture index of the R3b draw: a wrinkle level by R3B_WRINKLE_SHARES, then one of its indices."""
    u, acc, level = unit(seed, pid, CTR['r3b_skin_level']), 0.0, R3B_WRINKLE_SHARES[-1][0]
    for name, share in R3B_WRINKLE_SHARES:
        acc += share
        if u < acc:
            level = name
            break
    ids = [r['index'] for r in skin_table() if r['wrinkles'] == level]
    if not ids:
        raise TargetError(f'no skin texture with wrinkle level {level}')
    return ids[min(int(unit(seed, pid, CTR['r3b_skin_pick']) * len(ids)), len(ids) - 1)]


def skin_spec(seed, pid):
    SK = dep('skin')
    if tuple(SK.tones_active()) != TONES:
        raise TargetError(f'skin tones_active() is not T1-T4 (R-2 scope: no deep tone)')
    index, tone = SK.skin_draw(seed, f'r3a_target/{pid}')
    if r3b_v3(pid):
        # R3b next draw: by wrinkle level (the tone as before)
        index = r3b_skin_index(seed, pid)
    oil, det, red = middle_half(SK.RANGES['oiliness']), middle_half(SK.RANGES['detail']), (0.0, R3B_REDNESS_MAX)
    calls = [('skin.set_texture', {'index': int(index)}), ('skin.set_tone', {'tone': tone}),
             ('skin.set_tone_offset', {'lighter_share': uniform(seed, pid, 'lighter_share', *LIGHTER),
                                       'warmer_share': uniform(seed, pid, 'warmer_share', *WARMER)}),
             ('skin.set_oiliness', {'share': uniform(seed, pid, 'oiliness', *oil)}),
             ('skin.set_detail', {'strength': uniform(seed, pid, 'detail', *det)})]
    calls += [('skin.set_redness', {'region': r, 'share': uniform(seed, pid, f'redness_{r}', *red)})
              for r in REDNESS_REGIONS]
    for n, kw in calls:                                   # api.json's args and ranges (prim/skin's tables)
        if tuple(kw) != tuple(SK.ARGS[n]):
            raise TargetError(f'{n}: args {tuple(kw)} are not api.json\'s {SK.ARGS[n]}')
    return {'calls': [[n, kw] for n, kw in calls], 'start_draw': SK.start_record(seed, f'r3a_target/{pid}'),
            'ranges': {'lighter_share': list(LIGHTER), 'warmer_share': list(WARMER), 'oiliness': list(oil),
                       'detail': list(det), 'redness': list(red)},
            'oracle_does_not_step': list(NOT_STEPPED)}


def eyes_spec(seed, pid):
    EY = dep('eyes')
    g = uniform(seed, pid, 'sclera_gain', *SCLERA)
    lo, hi = EY.RANGES['sclera_gain']
    if not lo <= g <= hi:
        raise TargetError('sclera gain outside its api range')
    return {'calls': [['eyes.set_sclera_brightness', {'gain': g}]], 'iris': 'none (not scored)',
            'occlusion': 'default (no call)'}


def shot_specs(seed, pid):
    """[shot spec] of the kept pilot shots, each with its P4 slots, view, tier, expression and H3 zone."""
    MS, CAM = dep('mhc_spec'), dep('camera')
    out = []
    draw = cam_draw(seed, pid)
    v2 = draw == 'v2'
    rc = R3B_CAM2 if v2 else R3B_CAM
    for sh in MS.sample_shots(seed, pid):
        key = sh['name'][:2]
        if key not in KEEP_SHOTS:
            continue
        if sh['expression']['name'] != 'neutral':
            if key == 's5':
                continue
            raise TargetError(f'{pid}: shot {key} is not neutral')
        c = sh['camera']
        slots = {'camera.set_view': {'yaw_deg': float(c['yaw']), 'pitch_deg': float(c['pitch']),
                                     'roll_deg': float(c.get('roll', 0.0))},
                 'camera.set_lens': {'focal_mm': float(c['focal_mm'])},
                 'camera.set_aperture': {'fstop': float(c['fstop']), 'dof': bool(c['dof'])},
                 'camera.set_framing': {'face_frac': float(c['face_frac']), 'face_y': float(c['face_y']),
                                        'offset_x': float(c.get('offset_x', 0.0))}}
        name = sh['name']
        if draw == 'a' and key in ('s1', 's4'):           # Round A: ROUND_A_CAM's note
            if key == 's1':
                up = round_a_main(seed, pid)
            else:
                kind, up = round_a_second(seed, pid)
                name = f's4_{kind}_neutral_' + name.rsplit('_', 1)[1]
            for call, kw in up.items():
                slots[call].update(kw)
        elif key == 's1':                                 # R3b: a small yaw and pitch, the lens and the framing
            fm = rc['focal_mm']
            slots['camera.set_view'].update(yaw_deg=round(uniform(seed, pid, 'r3b_cam_yaw', *rc['yaw']), 1),
                                            pitch_deg=round(uniform(seed, pid, 'r3b_cam_pitch', *rc['pitch']), 1))
            slots['camera.set_lens']['focal_mm'] = fm[min(int(unit(seed, pid, CTR['r3b_cam_focal']) * len(fm)),
                                                          len(fm) - 1)]
            slots['camera.set_framing']['face_frac'] = round(uniform(seed, pid, 'r3b_cam_frac',
                                                                     *rc['face_frac']), 2)
        if key == 's4' and v2:                            # camera v2: the extra photo's kind, side and angles are drawn
            u, acc = unit(seed, pid, CTR['r3b_cam4_kind']), 0.0
            for kind, share, yr, pr, frac, fy, dof in R3B_CAM2_S4:
                acc += share
                if u < acc:
                    break
            side = 1.0 if unit(seed, pid, CTR['r3b_cam4_side']) < 0.5 else -1.0
            slots['camera.set_view'].update(yaw_deg=round(side * uniform(seed, pid, 'r3b_cam4_yaw', *yr), 1),
                                            pitch_deg=round(uniform(seed, pid, 'r3b_cam4_pitch', *pr), 1))
            slots['camera.set_aperture']['dof'] = dof
            slots['camera.set_framing'].update(face_frac=frac, face_y=fy)
            name = f's4_{kind}_neutral_' + name.rsplit('_', 1)[1]
        cs = dict(CAM.DEFAULTS)
        for kw in slots.values():
            cs.update(kw)
        bad = CAM.check_slots(cs)                         # a problem string, or None
        if bad:
            raise TargetError(f'{pid} {key}: {bad}')
        z, m = CAM.check_zone(cs['yaw_deg'], cs['pitch_deg'], 'generator', f'{pid} {key}')
        out.append({'shot': key, 'pilot_name': name, 'slots': slots, 'view': 'front', 'tier': 'P2',
                    'expression': 'neutral', 'mask_source': 'none',
                    'h3': {'zone': z, 'margin_deg': None if m is None else round(float(m), 3)}})
    # Round A: the main photo may be turned up to ROUND_A_MAIN_MAX_YAW; over FRONT_MAX_YAW the measure refuses it
    top = ROUND_A_MAIN_MAX_YAW if draw == 'a' else FRONT_MAX_YAW
    if not out or out[0]['shot'] != 's1' or abs(out[0]['slots']['camera.set_view']['yaw_deg']) > top:
        raise TargetError(f'{pid}: no front ref1 (s1 with |yaw| <= {top:g})')
    for i, s in enumerate(out, 1):
        s['ref'] = f'ref{i}'
    return out


def env_spec(seed, pid, cam_yaw=0.0, cam_pitch=3.0, tone=None):
    """PROVISIONAL stand-in until P26b's dataset-mode draw: one environment per target."""
    ED, HR = dep('env_draw'), dep('hdri_rule')
    ids = HR.drawable_ids()
    if not ids:
        raise TargetError('no drawable HDRI (the H3 registration cannot be checked: fail closed)')
    classes = set(ids.values())
    h = hashlib.sha256(SPEC_DOMAIN + b'env\x00' + struct.pack('<Q', int(seed)) + pid.encode()).digest()
    rng = random.Random(int.from_bytes(h[:8], 'little'))
    cls = ED.class_draw(rng, exclude=tuple(k for k in ED.CLASS_WEIGHTS if k not in classes))
    rec = ED.environment_draw(cls, rng, cam_yaw=cam_yaw, cam_pitch=cam_pitch, available=set(ids), on_missing='redraw')
    if rec.get('source') == 'hdri':
        hid = rec['hdri_id']
        md5 = (rec['provenance'].get('hdri') or {}).get('md5')
        held, _why = HR.reserved(hid)
        ok, _why2 = HR.drawable(hid, md5=md5)
        if held or not ok:
            raise TargetError(f'{pid}: the drawn HDRI is reserved or not drawable (exit 11/12)')
    if round_a(pid):                                      # Round A: a share of people is photographed over- or under-exposed
        ev = round_a_ev(seed, pid)
        if ev < 0 and dark_studio(rec):                   # never darker on the dark grey backdrop (coordinator)
            ev = 0.0
        ev = round_a_lift(pid, ev, tone, cls)             # the deep tone class: tone = the person's skin tone
        if ev:
            rec['calls'] = list(rec['calls']) + [{'tool': 'camera.ev_offset', 'args': {'ev': ev}}]
    return {'provisional': 'stand-in until P26b\'s dataset-mode draw (Q8)', 'class': cls, 'source': rec.get('source'),
            'record': rec, 'record_sha256': sha_of(rec)}


# --------------------------------------------------------------------------------------------- the builder
class LedgerRefused(TargetError):
    """split_guard refuses the person now (refused, retired, a spare, another block, a closed claim, a wrong run)."""


class Ledger:
    """An R3a block's ledger, read through split_guard only (claim, close and refuse are never called here). The run ID
    is read from its file and kept private: a split_guard message that quotes it is scrubbed before it is raised."""

    def __init__(self, block, runid_file, ledger_path):
        self.SG = dep('split_guard')
        self.block, self.path = block, os.path.abspath(ledger_path)
        self._run = read_run_id(runid_file)                  # private: never printed, logged or recorded
        b = self.SG._named(self.SG._load(self.path), block)
        if b['kind'] not in M.BLOCK_KINDS:
            raise TargetError(f'{block} is not an r3a block')
        self.kind, self.entry = b['kind'], b

    def _scrub(self, e):
        return str(e).replace(self._run, '<run ID>')

    def people(self, first=None):
        if first is not None and (isinstance(first, bool) or not isinstance(first, int) or first < 1):
            raise TargetError(f'first must be a whole number of at least 1, not {first!r}')
        listed = self.SG.admitted(self.block, ledger_path=self.path)
        return listed if first is None else listed[:first]

    def held_by(self, pid):
        """Who holds a refused person's place now (split_guard.replacement), in words."""
        try:
            r = self.SG.replacement(pid, ledger_path=self.path)
        except self.SG.SplitGuardError:
            return 'it has not been refused'
        except self.SG.BlockStop:
            return 'its block has stopped'
        return 'nobody holds its place' if r is None else f'{r} holds its place now'

    def check(self, pid):
        """(seed, k): check_seed, then check_use(pid, purpose = the block's kind, test R3a:v1, the run ID, block).
        LedgerRefused names why and who holds the person's place; BlockStop passes through (stop and report)."""
        SG = self.SG
        try:
            split, k = SG.parse_id(pid)
            seed = SG.seed_of(split, k)
            SG.check_seed(pid, seed)
            b = SG.check_use(pid, self.kind, test=M.TEST, ledger_path=self.path, run=self._run, block=self.block)
        except SG.SplitGuardError as e:
            raise LedgerRefused(f'split_guard refuses {pid}: {self._scrub(e)}; {self.held_by(pid)}') from None
        except SG.BlockStop as e:
            raise SG.BlockStop(self._scrub(e)) from None
        if b is None or b['block'] != self.entry['block'] or b['kind'] != self.kind:
            raise LedgerRefused(f'{pid}: split_guard placed it outside {self.block}')
        return seed, k


class Builder:
    """One block's draw. ledger_path: the ledger split_guard reads (the real one, read-only, or a test's temp copy)."""

    def __init__(self, block, runid_file, ledger_path, out, sampler=None, inputs=None, guard=None, reach=None,
                 pool=None):
        self.ledger = Ledger(block, runid_file, ledger_path)
        self.block, self.kind, self.out = block, self.ledger.kind, os.path.abspath(out)
        # the reachability count; default: r3a_reach.py, edges cached beside the block's folder
        self.reach = reach if reach is not None else ReachRunner(
            os.path.join(os.path.dirname(self.out), 'r3a_reach_cache'))
        if sampler is None:
            inputs = inputs or F.Inputs()
            # pool (R3b): the pool setting people are drawn from (r3a_faces.POOLS; None: the pinned pool, as R3a)
            sampler = F.PoolSampler(inputs, guard if guard is not None else F.SharedMeshGuard(inputs),
                                    pool_doc=None if pool is None else F.pool_doc_of(pool))
        self.sampler = sampler
        self.code = code_shas()

    def people(self, first=None):
        return self.ledger.people(first)

    def check(self, pid):
        return self.ledger.check(pid)

    def draw(self, pid):
        """The target of one person: (record, state). Nothing is drawn before check() passes."""
        seed, k = self.check(pid)
        state, info = self.sampler.draw(pid, seed, k)
        F.admit_draw(self.sampler, pid, seed, k, state)
        face_sha = F.state_sha256(state)
        face_ref = {'library': F.LIBRARY_NAME, 'id': pid, 'sha256': face_sha}
        skin, eyes = skin_spec(seed, pid), eyes_spec(seed, pid)
        env = env_spec(seed, pid, tone=next(kw['tone'] for n, kw in skin['calls'] if n == 'skin.set_tone'))
        shots = shot_specs(seed, pid)
        recipe = {'face': face_ref, 'skin': skin, 'eyes': eyes, 'env': env, 'shots': shots, 'code': self.code}
        rec = {'version': VERSION, 'person_id': pid, 'block': self.block, 'kind': self.kind, 'k': k, 'seed': seed,
               'licence_tag': M.LICENCE_TAG,
               'meta': M.meta(person_id=pid, k=k, face_state_sha256=face_sha, recipe_sha256=sha_of(recipe),
                              attempts=info['attempts'], refused=info['refused'], guard=info['guard'],
                              test=M.TEST, run_id=RUNID_NOTE),
               'face': {'ref': face_ref, 'state_file': 'state.json', 'level': F.LEVEL},
               'skin': skin, 'eyes': eyes, 'env': env, 'shots': shots, 'code': self.code,
               'inputs': dict(self.sampler.inputs.pins, mesh_guard=getattr(self.sampler.guard, 'pins', None)),
               'scope': {'in': list(M.SCOPE_IN), 'out': list(M.SCOPE_OUT)}}
        M.check(rec)
        F.no_labels(rec, pid)
        return rec, state

    def write(self, pid, rec, state):
        d = os.path.join(self.out, pid)
        os.makedirs(d, exist_ok=True)
        for name, data in (('state.json', F.canonical_bytes(state)), ('target.json', canon(rec))):
            p = os.path.join(d, name)
            if os.path.exists(p):
                with open(p, 'rb') as f:
                    if f.read() != data:
                        raise TargetError(f'{pid}/{name} exists with other bytes; never overwritten')
                continue
            with open(p + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(p + '.tmp', p)

    def draw_block(self, first=None, write=True):
        """The draw manifest of the block's list (first N people), stamped not_for_use, with the block's reachability
        count when written (reach_people.json, reach.json). Any flagged target: the manifest says 'stopped' and
        BlockStopped is raised after it is written; no target is dropped or replaced. Review MUST 1: a folder holds
        one draw; its stop marker (write-once) and its manifest are never replaced, and a folder holding either
        refuses any later draw before anything is drawn."""
        if write:
            if os.path.lexists(os.path.join(self.out, STOP_FILE)):
                raise BlockStopped(f'{self.block}: this draw folder holds the stop marker; a later draw never clears '
                                   f'it (the coordinator rules)')
            if os.path.lexists(os.path.join(self.out, 'manifest.json')):
                raise TargetError(f'{self.block}: this draw folder holds a finished draw; draw into a new --out')
        rows, recs = [], []
        for pid in self.people(first):
            rec, state = self.draw(pid)
            if write:
                self.write(pid, rec, state)
            recs.append(rec)
            rows.append({'person_id': pid, 'k': rec['k'], 'seed': rec['seed'],
                         'face_state_sha256': rec['meta']['face_state_sha256'],
                         'recipe_sha256': rec['meta']['recipe_sha256'], 'dir': pid})
        mfst = {'version': MANIFEST_VERSION, 'not_for_use': NOT_FOR_USE, 'block': self.block, 'kind': self.kind,
               'test': M.TEST, 'run_id': RUNID_NOTE, 'licence_tag': M.LICENCE_TAG, 'meta': M.meta(),
               'people': rows, 'summary': summary(recs), 'code': self.code,
               'inputs': recs[0]['inputs'] if recs else None, 'reach': None, 'determinism': determinism()}
        if write:
            pids = [r['person_id'] for r in rows]
            os.makedirs(self.out, exist_ok=True)
            pp = os.path.join(self.out, 'reach_people.json')
            write_once(pp, canon({'block': self.block, 'people': rows}))
            res = self.reach(pp, self.sampler)
            mfst['reach'] = reach_summary(res, pids)
            res = {k: v for k, v in res.items() if k != 'edges_cached'}
            write_once(os.path.join(self.out, 'reach.json'), canon(res))
            if mfst['reach']['n_flagged']:
                mfst['stopped'] = {'by': 'reach', 'n_flagged': mfst['reach']['n_flagged'],
                                  'note': 'stop and report: the coordinator rules; no target dropped or replaced'}
                try:                                 # the sticky stop, before the manifest (MUST 1)
                    write_excl(os.path.join(self.out, STOP_FILE),
                               canon({'block': self.block, 'by': 'reach', 'flagged_people':
                                      mfst['reach']['flagged_people'], 'n_targets': len(rows)}))
                except FileExistsError:
                    pass                             # an earlier stop stays as it is
        F.no_labels(mfst, 'manifest')
        if write:
            try:
                write_excl(os.path.join(self.out, 'manifest.json'), canon(mfst))
            except FileExistsError:
                raise TargetError(f'{self.block}: manifest.json appeared during the draw; never overwritten') from None
            if mfst.get('stopped'):
                raise BlockStopped(f'{self.block}: the reachability count flags {mfst["reach"]["n_flagged"]} of '
                                   f'{len(rows)} targets; the block stops (the coordinator rules)')
        return mfst, recs


def summary(recs):
    """Summary numbers only (no HDRI id, no per-person face numbers)."""
    from collections import Counter
    att = Counter()
    ref = Counter()
    for r in recs:
        for step, n in r['meta']['attempts'].items():
            att[f'{step}_extra_attempts'] += n - 1
        for step, d in r['meta']['refused'].items():
            for why, n in d.items():
                ref[f'{step}:{why}'] += n
    tones = Counter(next(kw['tone'] for n, kw in r['skin']['calls'] if n == 'skin.set_tone') for r in recs)
    shots = Counter('+'.join(s['shot'] for s in r['shots']) for r in recs)
    s4 = Counter(s['pilot_name'].split('_')[1] for r in recs for s in r['shots'] if s['shot'] == 's4')
    env = Counter(f'{r["env"]["class"]}/{r["env"]["source"]}' for r in recs)
    zones = Counter(s['h3']['zone'] for r in recs for s in r['shots'])
    faces = [r['meta']['face_state_sha256'] for r in recs]
    recipes = [r['meta']['recipe_sha256'] for r in recs]
    return {'n_targets': len(recs), 'extra_attempts': dict(att), 'refusals': dict(ref), 'tones': dict(sorted(tones.items())),
            'shot_sets': dict(shots), 's4_angles': dict(s4), 'env_class_source': dict(sorted(env.items())),
            'h3_zones': dict(zones), 'front_ref1': sum(r['shots'][0]['shot'] == 's1' and abs(
                r['shots'][0]['slots']['camera.set_view']['yaw_deg']) <= FRONT_MAX_YAW for r in recs),
            'unique_face_sha256': len(set(faces)), 'unique_recipe_sha256': len(set(recipes)),
            'refs_total': sum(len(r['shots']) for r in recs)}


# --------------------------------------------------------------------------------------------- the screen and release
def people_row(rec, image_sha256s):
    """screen.py's people row of one target: {person_id, population, block, library, cell None, k, face_sha256,
    recipe_sha256, shots [{shot, image_sha256}]}: one shot per ref, with the sha256 of the bytes the agent sees."""
    if len(image_sha256s) != len(rec['shots']):
        raise TargetError(f'{rec["person_id"]}: {len(image_sha256s)} images for {len(rec["shots"])} refs')
    return {'person_id': rec['person_id'], 'population': M.POPULATION, 'block': rec['block'], 'cell': None,
            'library': M.library(), 'k': rec['k'], 'face_sha256': rec['meta']['face_state_sha256'],
            'recipe_sha256': rec['meta']['recipe_sha256'],
            'shots': [{'shot': s['ref'], 'image_sha256': h} for s, h in zip(rec['shots'], image_sha256s)]}


# the pooled mean's screening set (design note Q13): 4 tones x 8 texture indices evenly spaced over 0-152, front view,
# the default camera, the episode's start environment
POOL_TEXTURES = (22, 43, 65, 87, 109, 130, 152)     # R3b, 22 Nov: exactly prim/skin.START_TEXTURES (pool_screen_shots)
POOL_ENV = {'kind': 'episode start environment',            # the lift turn (ruling 1): named, not provisional
            'rows': 'scene_server/episode.start_calls of each shot\'s skin rows on the render session\'s built parts '
                    '(r3a_render.pool_start_rows: the start defaults and the env start rig)'}


def pool_screen_shots():
    """The pooled mean's screening shots: [{ref, skin calls, camera slots (defaults: front), h3}] (32)."""
    SK, CAM = dep('skin'), dep('camera')
    if tuple(SK.tones_active()) != TONES:
        raise TargetError('skin tones_active() is not T1-T4 (R-2 scope: no deep tone)')
    if tuple(SK.START_TEXTURES) != POOL_TEXTURES or tuple(SK.START_TONES) != TONES:
        raise TargetError('the screening shots are not the start looks a build can draw (prim/skin.START_TEXTURES)')
    if not all(0 <= i < SK.N_INDEX for i in POOL_TEXTURES):
        raise TargetError('a screening texture index is outside the skin library')
    cs = dict(CAM.DEFAULTS)
    bad = CAM.check_slots(cs)
    if bad:
        raise TargetError(f'r3a_pool_mean: {bad}')
    z, m = CAM.check_zone(cs['yaw_deg'], cs['pitch_deg'], 'generator', 'r3a_pool_mean front')
    out = []
    for tone in TONES:
        for i in POOL_TEXTURES:
            out.append({'ref': f'pool_{tone[:2]}_{i:03d}', 'view': 'front', 'expression': 'neutral',
                        'skin': [['skin.set_texture', {'index': i}], ['skin.set_tone', {'tone': tone}]],
                        'slots': {k: cs[k] for k in ('yaw_deg', 'pitch_deg', 'roll_deg', 'focal_mm', 'fstop', 'dof',
                                                     'face_frac', 'face_y', 'offset_x')},
                        'h3': {'zone': z, 'margin_deg': None if m is None else round(float(m), 3)}})
    return out


def pool_record(sampler, code=None, person=None):
    """(record, state) of the start slot (r3a_faces.start_state, admitted: the pooled mean, or with a start person
    pinned or given (an S2 candidate) start_of that person), with its screening shots. Its PASS row (population
    r3a_pool_mean) is what start_face_ref needs."""
    state = F.start_state(sampler, person)
    F.admit_start_slot(state, sampler.inputs, sampler.pool_doc, person)   # a v2 sampler's own pool (S1 enabler)
    face_sha = F.state_sha256(state)
    face_ref = {'library': F.LIBRARY_NAME, 'id': F.POOL_MEAN_FACE, 'sha256': face_sha}
    code = code or code_shas()
    shots = pool_screen_shots()
    recipe = {'face': face_ref, 'shots': shots, 'env': POOL_ENV, 'code': code}
    rec = {'version': VERSION, 'person_id': M.POOL_MEAN_ID, 'face_id': F.POOL_MEAN_FACE, 'licence_tag': M.LICENCE_TAG,
           'meta': M.meta(person_id=M.POOL_MEAN_ID, face_state_sha256=face_sha, recipe_sha256=sha_of(recipe)),
           'face': {'ref': face_ref, 'state_file': 'state.json', 'level': state['level']},
           'shots': shots, 'env': POOL_ENV, 'code': code,
           'scope': {'in': list(M.SCOPE_IN), 'out': list(M.SCOPE_OUT)}}
    M.check(rec)
    F.no_labels(rec, 'pool_mean')
    return rec, state


def pool_people_row(rec, image_sha256s):
    """screen.py's row of the pooled mean (population r3a_pool_mean, no block, no cell, k None)."""
    if len(image_sha256s) != len(rec['shots']):
        raise TargetError(f'r3a_pool_mean: {len(image_sha256s)} images for {len(rec["shots"])} shots')
    return {'person_id': M.POOL_MEAN_ID, 'population': M.POOL_MEAN_POPULATION, 'block': None, 'cell': None,
            'library': M.library(), 'k': None, 'face_sha256': rec['meta']['face_state_sha256'],
            'recipe_sha256': rec['meta']['recipe_sha256'],
            'shots': [{'shot': s['ref'], 'image_sha256': h} for s, h in zip(rec['shots'], image_sha256s)]}


def _not_for_use(obj):
    return isinstance(obj, dict) and 'not_for_use' in obj


NO_IMAGES = object()     # admit_release's refs for small_start: no image is handed out (ruling 2)


def admit_release(rec, refs, gate, ledger, block_dir):
    """release_target's admission of one drawn target, shared by small_start and target_table (part 3: the same
    refusals, in the same order). block_dir: the draw folder the record came from, read here (review MUST 1): its
    stop marker or a stopped draw refuses (BlockStopped) before anything else, and rec must be its own target.json
    with state.json at the pinned sha (check_block_dir). Then refused (LedgerRefused, GateRefused, TargetError) unless
    split_guard still admits the person for its block now (check_use with the run ID; a person refused for any reason,
    retired or a spare is refused, and the message names who holds its place: D2), and only then the gate finds the
    person's PASS row covering every image handed out. A record stamped not_for_use is never released. refs: the refs
    handed out with it, a list with one per shot in ref order, or NO_IMAGES when none is (small_start: the gate's row
    is still needed, with an explicit empty image list). Each handed-out ref is bound to its record shot (part 3
    review S4): its 'shot' label is that shot's ref, and the gate row screened its image as that ref (screen.py keeps
    each shot's 'shot', people_row's ref name), so an image swapped between refs is refused. Returns the gate row."""
    pid = rec.get('person_id') if isinstance(rec, dict) else None
    check_block_dir(block_dir, pid, rec)
    if _not_for_use(rec):
        raise TargetError(f'{pid}: a not_for_use record is never released')
    if not isinstance(gate, GATE.Gate):
        raise GATE.GateRefused('release needs the sha-pinned R3a G14 table and report (r3a_gate.Gate)')
    if not isinstance(ledger, Ledger) or ledger.block != rec.get('block'):
        raise LedgerRefused(f'{rec.get("person_id")}: release needs the ledger of the target\'s own block')
    M.check(rec)
    seed, k = ledger.check(rec['person_id'])
    if (seed, k) != (rec['seed'], rec['k']):
        raise TargetError(f'{rec["person_id"]}: the record\'s seed or k is not split_guard\'s')
    if refs is not NO_IMAGES and not isinstance(refs, (list, tuple)):
        raise TargetError(f'{rec["person_id"]}: release hands out its refs: a list, one per shot')
    if refs is not NO_IMAGES and len(refs) != len(rec['shots']):
        raise TargetError(f'{rec["person_id"]}: {len(refs)} refs for {len(rec["shots"])} shots')
    images = [] if refs is NO_IMAGES else [r['image_sha256'] for r in refs]
    row = gate.check(GATE.PERSON, {'person_id': rec['person_id'], 'block': rec['block'],
                                   'face_sha256': rec['meta']['face_state_sha256'],
                                   'recipe_sha256': rec['meta']['recipe_sha256'], 'image_sha256': images})
    for s, r in zip(rec['shots'], [] if refs is NO_IMAGES else refs):
        if r.get('shot') != s['ref']:
            raise TargetError(f'{rec["person_id"]}: ref {s["ref"]} is handed out as {str(r.get("shot"))[:20]!r}')
        screened = {x.get('shot') for x in row['shots'] if x['image_sha256'] == r['image_sha256']
                    and x.get('verdict') == GATE.PASS}
        if screened != {s['ref']}:
            raise TargetError(f'{rec["person_id"]}: the image handed out as {s["ref"]} was screened as another shot '
                              f'(its G14 row)')
    return row


RELEASE_REF_KEYS = ('image_id', 'view', 'size', 'file', 'shot', 'image_sha256')


def release_target(rec, refs, gate, ledger, block_dir):
    """The runner-facing bundle of one target: {person_id, meta, licence_tag, refs}. refs: [{image_id, view, size, file,
    shot, image_sha256}] in ref order, one per shot (a list). Refused unless admit_release admits it (the draw folder
    first, the ledger, then the gate's PASS row covering every image handed out, each image bound to its ref). Each
    ref keeps RELEASE_REF_KEYS, its image_sha256 included (P24c, 17 Nov: in mode r3a the runner refuses a ref without
    it, checks the published file against it and publishes the bytes verbatim); meta names the block (meta.block)."""
    admit_release(rec, None if refs is NO_IMAGES else refs, gate, ledger, block_dir)
    return {'person_id': rec['person_id'], 'licence_tag': M.LICENCE_TAG,
            'meta': M.meta(person_id=rec['person_id'], block=rec['block'],
                           face_state_sha256=rec['meta']['face_state_sha256'],
                           recipe_sha256=rec['meta']['recipe_sha256'], adult_table_sha256=gate.sha256,
                           adult_report_sha256=gate.report_sha256),
            'refs': [{k2: r[k2] for k2 in RELEASE_REF_KEYS} for r in refs]}


def start_face_ref(pool_rec, gate, ledger, pid, block_dir):
    """The pooled-mean start's face ref {library, id, sha256} for person pid's episode: pid's draw folder must hold no
    stop marker and a finished, clean draw with pid in it (review MUST 1), the pooled mean must be T-START's
    (T_START_POOL_SHA), split_guard must still admit pid for the ledger's block (D2), and the gate must find the
    r3a_pool_mean PASS row."""
    check_block_dir(block_dir, pid)
    if _not_for_use(pool_rec):
        raise TargetError('a not_for_use pooled mean is never handed out')
    if not isinstance(pool_rec, dict) or (pool_rec.get('meta') or {}).get('face_state_sha256') != T_START_POOL_SHA:
        raise TargetError('the start is not the pinned start (T_START_POOL_SHA, bb90cafa...); a changed start needs a '
                          'new pin')
    if not isinstance(gate, GATE.Gate):
        raise GATE.GateRefused('the start needs the sha-pinned R3a G14 table and report of the pooled mean '
                               '(r3a_gate.Gate)')
    if not isinstance(ledger, Ledger):
        raise LedgerRefused(f'{pid}: the start needs the ledger of the episode person\'s block')
    M.check(pool_rec)
    ledger.check(pid)
    gate.check(GATE.POOL_MEAN, {'face_sha256': pool_rec['meta']['face_state_sha256'],
                                'recipe_sha256': pool_rec['meta']['recipe_sha256']})
    return {'library': F.LIBRARY_NAME, 'id': F.POOL_MEAN_FACE, 'sha256': pool_rec['meta']['face_state_sha256']}


# --------------------------------------------------------------------------------------------- server rows (part 3)
LIGHT_ARGS = ('kind', 'azimuth_deg', 'elevation_deg', 'distance_m', 'size_m', 'power_w', 'colour_k', 'reference_k',
              'name')
CAMERA_CALLS = TT.CAMERA_CALLS
ENV_NOTE = ('PROVISIONAL (Q8): the stand-in environment until P26b\'s dataset-mode draw; a drawn HDRI needs a server '
            'that catalogues it (P3)')


def env_rows(record):
    """[{name, args}] of an env_draw record: the PROVISIONAL map (Q8; P26b's dataset-mode draw replaces the stand-in
    env and this map) of its record calls to the server's primitives, shared by r3a_render, small_start and the
    target table:
      env.lights_clear       -> env.clear_lights
      env.hdri               -> env.set_hdri(hdri_id, rotation_deg, strength)
      env.light              -> env.add_light(LIGHT_ARGS); colour_model is not sent; an rgb that is not white with no
                                colour_k is sent as gel_rgb (mh_env's light colour as given)
      env.world_grey         -> env.set_grey_world(level, rgb)
      camera.white_balance   -> camera.set_white_balance(kelvin, tint_offset)
      camera.ev_offset       -> camera.set_ev_offset(ev) (Round A: on top of the server's own metering)
      camera.exposure        -> not sent: the server meters every render itself
    Any other tool refuses (TargetError). None in a record is the server's default (colour_k 'white', reference_k and
    kelvin 'scene'): never sent."""
    out = []
    for c in record.get('calls') or []:
        tool, a = c.get('tool'), dict(c.get('args') or {})
        if tool == 'env.lights_clear':
            out.append(('env.clear_lights', {}))
        elif tool == 'env.hdri':
            out.append(('env.set_hdri', {k: a[k] for k in ('hdri_id', 'rotation_deg', 'strength') if k in a}))
        elif tool == 'env.light':
            kw = {k: a[k] for k in LIGHT_ARGS if k in a}
            rgb = a.get('rgb')
            if a.get('colour_k') is None and rgb is not None and [float(x) for x in rgb] != [1.0, 1.0, 1.0]:
                kw['gel_rgb'] = [float(x) for x in rgb]
            out.append(('env.add_light', kw))
        elif tool == 'env.world_grey':
            out.append(('env.set_grey_world', {k: a[k] for k in ('level', 'rgb') if k in a}))
        elif tool == 'camera.white_balance':
            out.append(('camera.set_white_balance', {k: a[k] for k in ('kelvin', 'tint_offset') if k in a}))
        elif tool == 'camera.ev_offset':                  # Round A (round_a_ev): the photo's exposure offset
            out.append(('camera.set_ev_offset', {'ev': a['ev']}))
        elif tool == 'camera.exposure':
            continue
        else:
            raise TargetError(f'env record: tool {str(tool)[:40]!r} has no server primitive in this map')
    return [{'name': n, 'args': {k: v for k, v in kw.items() if v is not None}} for n, kw in out]


def camera_rows(shot):
    """The four camera slot calls of a target shot (shot_specs: {'slots': {call: kwargs}}), in CAMERA_CALLS order."""
    if set(shot['slots']) != set(CAMERA_CALLS):
        raise TargetError(f'shot {shot.get("ref")}: slots {sorted(shot["slots"])}, not the four camera calls')
    return [{'name': n, 'args': dict(shot['slots'][n])} for n in CAMERA_CALLS]


R3B_IRIS_ROWS = ('eyes.set_iris_melanin', 'eyes.set_iris_pheomelanin', 'eyes.set_iris_scatter')
R3B_SALT = 'r3b_target'


def r3b_rows(rec):
    """R3b: the person's hair and iris rows, drawn here from the record's own seed, id and skin tone and
    nothing else (label-free: no label of the person): prim/hair.draw (a style of this process's lane or no hair, a colour of
    the tone's natural-colour table; the brows follow the hair colour on the server) and prim/eyes.draw_iris's
    melanin, pheomelanin and scatter rows (the three the model sets; ring, limbal ring and pattern stay at their
    defaults, so a full example can reproduce the target). A record that carries its own 'hair' block keeps it. The
    R3a target files are not changed: every reader of character_rows (the refs' render, small_start, the target table)
    gets these rows with them."""
    HR, EY = dep('hair'), dep('eyes')
    pid, seed = rec['person_id'], int(rec['seed'])
    tone = next(kw['tone'] for n, kw in rec['skin']['calls'] if n == 'skin.set_tone')
    if isinstance(rec.get('hair'), dict):
        hair = [(n, dict(kw)) for n, kw in rec['hair']['calls']]
    else:
        index = next(kw['index'] for n, kw in rec['skin']['calls'] if n == 'skin.set_texture')
        hair = HR.draw_calls(HR.draw(seed, pid, tone, wrinkles=wrinkle_level(index) if r3b_v3(pid) else None))
    floor = R3B_IRIS_FLOOR.get(tone, 0.0) if r3b_v3(pid) else 0.0
    for a in range(R3B_IRIS_TRIES):                       # the first try is the earlier draw's salt, unchanged
        drawn = EY.draw_iris(seed, f'{R3B_SALT}/{pid}' + (f'/a{a}' if a else ''), tone)
        if dict(drawn)['eyes.set_iris_melanin']['od550'] >= floor:
            break
    else:
        raise TargetError(f'{pid}: no iris over the tone\'s pigment floor in {R3B_IRIS_TRIES} draws')
    iris = [(n, kw) for n, kw in drawn if n in R3B_IRIS_ROWS]
    return [{'name': n, 'args': dict(kw)} for n, kw in hair + iris]


def character_rows(rec):
    """The skin calls, the eyes calls, then R3b's hair and iris rows (r3b_rows) of a target record, as [{name, args}]
    (one cell after the face load)."""
    return [{'name': n, 'args': dict(kw)} for n, kw in list(rec['skin']['calls']) + list(rec['eyes']['calls'])] + \
        r3b_rows(rec)


def face_fit_rows(block_dir, pid, face_sha256):
    """R3b: [{name, args}] of the person's fitted face.adjust_* calls (runner/r3a_facefit.py's face_fit.json in the
    draw folder), or None when the draw folder has no fit file."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('r3a_facefit', os.path.join(HERE, 'r3a_facefit.py'))
    FF = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(FF)
    try:
        got = FF.load(block_dir, pid, face_sha256)
    except ValueError as e:
        raise TargetError(str(e)) from None
    return None if got is None else [{'name': f'face.adjust_{n}', 'args': {'delta_mm': x}} for n, x in got]


def block_record(block_dir, pid):
    """(target record, manifest row) of person pid, read from the draw folder (check_block_dir first: the stop
    marker, a finished clean draw, the person in it)."""
    _mfst, row = check_block_dir(block_dir, pid)
    with open(os.path.join(os.path.abspath(block_dir), row['dir'], 'target.json'), 'rb') as f:
        return json.loads(f.read()), row


SMALL_START_VERSION = 'r3a_small_start_v1'


def setup_sha256(setup):
    """The setup rows' sha256 in R2g-a's canonical form: json.dumps(setup, sort_keys=True,
    separators=(',', ':'), ensure_ascii=False) encoded as UTF-8 (NaN or Infinity refuses: allow_nan=False)."""
    return hashlib.sha256(json.dumps(setup, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def small_start(pid, gate, ledger, block_dir, ref='ref1'):
    """R2g-a's small-task start (coordinator): the person's own released state. The record is read from the
    draw folder (block_record) and admitted as release_target admits it (admit_release, with no image handed out:
    small tasks hand out no reference image, ruling 2). Returns {version, person_id, block, face {library, id,
    sha256} (the face ref for P24c's trusted r3a_start_face op, ruling 1: never a setup row), face_state_sha256,
    recipe_sha256, ref, setup [{name, args}]: the turn -1 rows (character_rows, env_rows, then the ref's camera_rows),
    setup_sha256 (setup_sha256(): R2g-a's canonical form), env_note, registry_entry {pid: {path, sha256, block,
    recipe_sha256}} (r3a_small's authority), licence_tag, meta (with meta.block, the block id: P24c)}.
    Label-free: no label file is read, and the result carries no label key."""
    rec, row = block_record(block_dir, pid)
    admit_release(rec, NO_IMAGES, gate, ledger, block_dir)
    shot = next((s for s in rec['shots'] if s.get('ref') == ref), None)
    if shot is None:
        raise TargetError(f'{pid}: the target has no shot {str(ref)[:20]!r}')
    sha, rsha = rec['meta']['face_state_sha256'], rec['meta']['recipe_sha256']
    face = {'library': F.LIBRARY_NAME, 'id': pid, 'sha256': sha}
    if rec['face']['ref'] != face:
        raise TargetError(f'{pid}: the record\'s face ref is not its R3a face at its pinned sha256')
    setup = character_rows(rec) + env_rows(rec['env']['record']) + camera_rows(shot)
    out = {'version': SMALL_START_VERSION, 'person_id': pid, 'block': rec['block'], 'face': face,
           'face_state_sha256': sha, 'recipe_sha256': rsha, 'ref': ref, 'setup': setup,
           'setup_sha256': setup_sha256(setup),
           'env_note': ENV_NOTE,
           'registry_entry': {pid: {'path': os.path.join(os.path.abspath(block_dir), row['dir'], 'state.json'),
                                    'sha256': sha, 'block': rec['block'], 'recipe_sha256': rsha}},
           'licence_tag': M.LICENCE_TAG,
           'meta': M.meta(person_id=pid, block=rec['block'], face_state_sha256=sha, recipe_sha256=rsha,
                          adult_table_sha256=gate.sha256, adult_report_sha256=gate.report_sha256)}
    F.no_labels(out, pid)
    return out


def target_table(block_dir, gate, ledger, released):
    """P25's target table of one block (r3a_target_table: format, rulings 3 and 4): released {person_id: refs}, refs
    as release_target takes them (one per shot, in ref order, each ref's 'shot' its record shot's ref name). Every
    person is admitted as release_target admits it (admit_release, the refs' images included), in the draw manifest's
    order, each image bound to its ref by the gate row (review S4); the table is checked (TT.check_table: label keys,
    a person or refs listed twice) before it is written once to <block_dir>/target_table.json (write_once: O_EXCL and
    O_NOFOLLOW; an existing file with other bytes refuses) and read back through TargetTable before it is returned.
    Returns (path, sha256): the pin for the run's privileged inputs."""
    d = os.path.abspath(block_dir)
    if not isinstance(released, dict) or not released:
        raise TargetError('the target table needs the released people and their refs')
    mfst_path = os.path.join(d, 'manifest.json')
    rows = []
    for pid in [r['person_id'] for r in check_block_dir(d, next(iter(released)))[0]['people']]:
        if pid not in released:
            continue
        rec, mrow = block_record(d, pid)
        refs = released[pid]
        if refs is NO_IMAGES:
            raise TargetError(f'{pid}: the target table lists the refs handed out, a list, one per shot')
        admit_release(rec, refs, gate, ledger, d)                 # each image bound to its ref (S4)
        out_refs = []
        for s, r in zip(rec['shots'], refs):
            out_refs.append({'ref': s['ref'], 'shot': s['shot'], 'image_sha256': r['image_sha256'],
                             'view': r['view'], 'size': r['size'], 'tier': s['tier'], 'camera': camera_rows(s)})
        sha = rec['meta']['face_state_sha256']
        rows.append({'person_id': pid,
                     'face': {'library': F.LIBRARY_NAME, 'face_id': pid, 'face_state_sha256': sha},
                     'recipe_sha256': rec['meta']['recipe_sha256'],
                     'state_file': {'path': f'{mrow["dir"]}/state.json', 'sha256': sha},
                     'character': character_rows(rec), 'env': env_rows(rec['env']['record']), 'refs': out_refs,
                     'refs_sha256': TT.refs_sha256([r['image_sha256'] for r in out_refs])})
        fit = face_fit_rows(d, pid, sha)                  # R3b: the fitted face.adjust_* deltas, when the draw has them
        if fit is not None:
            rows[-1]['face_fit'] = fit
    missing = sorted(set(released) - {r['person_id'] for r in rows})
    if missing:
        raise TargetError(f'{len(missing)} released people are not in this draw folder')
    table = {'version': TT.VERSION, 'block': ledger.block, 'test': M.TEST, 'licence_tag': M.LICENCE_TAG,
             'draw_manifest_sha256': sha256_file(mfst_path), 'adult_table_sha256': gate.sha256,
             'adult_report_sha256': gate.report_sha256, 'env_note': ENV_NOTE, 'rows': rows,
             'code': dict(code_shas(), **{'runner/r3a_target_table.py': sha256_file(TT.__file__)})}
    try:
        TT.check_table(table)
    except TT.TargetTableRefused as e:
        raise TargetError(f'the target table: {e}') from None
    path = os.path.join(d, TT.FILE)
    data = canon(table)
    write_once(path, data)
    sha = hashlib.sha256(data).hexdigest()
    TT.TargetTable(path, sha)
    return path, sha


PEOPLE_KINDS = ('full', 'small')


def n_spares(n):
    """ceil(0.2 x n) in whole numbers (no float rounding): the spares that follow a family's n people."""
    return (n + 4) // 5


def people(kind, block_dir, n, gate, ledger, table=None):
    """R2g-a's people of one block (coordinator, spares ruling corrected 17 Nov): {'list': the first n
    admissible people in the draw manifest's order, 'spares': the next admissible people, up to n_spares(n) =
    ceil(0.2 x n) (a stock that can run short: possibly fewer, possibly none), 'spares_short': n_spares(n) minus the
    spares returned, 'skipped': {'split_guard', 'gate', 'table'}: the people of the manifest not admitted, by cause}.
    n is R2g-a's pre-registered R3A_MIX count for the kind and the block.
    Admissible means admit_release-clean now: kind 'small' with no image handed out (NO_IMAGES, as small_start);
    kind 'full' with the refs of the person's row in the block's sha-pinned target table (table: an
    r3a_target_table.TargetTable of this draw folder, at this gate's pins; full targets come only from its rows), a
    person without a row not being released. Every person of the manifest is checked: only split_guard's refusal of a
    person (LedgerRefused) or the gate's (GateRefused) skips it; anything else, for anyone, refuses the call (a stop
    marker or stopped draw, a record or state file that is not the manifest's, a not_for_use record, an image screened
    as another shot). Refused (TargetError) only when fewer than n people are admissible. Per kind a person appears
    once (the manifest lists each person once); a person may be returned for both kinds (R2g-a enforces the cross-kind
    limit). Label-free and deterministic: the order is the manifest's, there is no draw, and only the draw folder, the
    ledger and the gate are read."""
    if kind not in PEOPLE_KINDS:
        raise TargetError(f'people: kind {str(kind)[:20]!r} is not one of {", ".join(PEOPLE_KINDS)}')
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise TargetError(f'people: n must be a whole number of at least 1, not {str(n)[:20]!r}')
    d = os.path.abspath(block_dir)
    mfst = check_draw_dir(d, f'people({kind})')
    pids = [r.get('person_id') for r in mfst.get('people') or []]
    if len(set(pids)) != len(pids):
        raise TargetError('people: the draw manifest lists a person twice')
    if not isinstance(gate, GATE.Gate):
        raise GATE.GateRefused('people needs the sha-pinned R3a G14 table and report (r3a_gate.Gate)')
    if not isinstance(ledger, Ledger) or ledger.block != mfst.get('block'):
        raise LedgerRefused('people needs the ledger of the draw folder\'s own block')
    if kind == 'small' and table is not None:
        raise TargetError('people(small): small tasks are not in the target table; pass no table')
    if kind == 'full':
        if not isinstance(table, TT.TargetTable):
            raise TargetError('people(full): full targets come only from the block\'s sha-pinned target table '
                              '(r3a_target_table.TargetTable)')
        if os.path.realpath(table.dir) != os.path.realpath(d) or \
                table.obj['draw_manifest_sha256'] != sha256_file(os.path.join(d, 'manifest.json')):
            raise TargetError('people(full): the target table is not this draw folder\'s')
        if (table.obj['adult_table_sha256'], table.obj['adult_report_sha256']) != (gate.sha256, gate.report_sha256):
            raise TargetError('people(full): the target table was written under another G14 table or report')
    ok, skipped = [], {'split_guard': 0, 'gate': 0, 'table': 0}
    first = None
    for pid in pids:
        rec, _row = block_record(d, pid)
        if kind == 'small':
            refs = NO_IMAGES
        elif pid in table.by_person:
            refs = [{'shot': r['ref'], 'image_sha256': r['image_sha256']} for r in table.by_person[pid]['refs']]
        else:
            check_block_dir(d, pid, rec)                        # not released, but its folder is still checked
            skipped['table'] += 1
            continue
        try:
            admit_release(rec, refs, gate, ledger, d)
        except LedgerRefused as e:
            skipped['split_guard'] += 1
            first = first or str(e)
            continue
        except GATE.GateRefused as e:
            skipped['gate'] += 1
            first = first or str(e)
            continue
        ok.append(pid)
    if len(ok) < n:
        raise TargetError(f'people({kind}): {len(ok)} admissible people in the block, fewer than n = {n}; not '
                          f'admitted: {skipped["split_guard"]} by split_guard, {skipped["gate"]} by the gate, '
                          f'{skipped["table"]} not in the target table' + (f' (first: {first[:200]})' if first else ''))
    spares = ok[n:n + n_spares(n)]
    return {'list': ok[:n], 'spares': spares, 'spares_short': n_spares(n) - len(spares), 'skipped': dict(skipped)}


# --------------------------------------------------------------------------------------------- the face check
def library_faces(rows):
    """({face id}, {state sha256}) of a library manifest {path relative to the root: sha256}: the state files' rows."""
    ids, shas = set(), set()
    for rel, h in (rows or {}).items():
        if os.path.basename(rel) == 'state.json':
            ids.add(os.path.basename(os.path.dirname(rel)))
            shas.add(h)
    return ids, shas


def face_check(manifests, v21_manifest_rows=None):
    """Within and across blocks (design note 6.7), each checked on its own: no (library, id) twice, no face state
    sha256 twice, no id equal to a v21 library face id and no state sha256 equal to a v21 library state file's.
    Returns counts only; raises TargetError on a collision (stop and report)."""
    seen, ids, n = {}, set(), 0
    lib_ids, lib_shas = library_faces(v21_manifest_rows)
    for path in manifests:
        with open(path, 'rb') as f:
            mfst = json.loads(f.read())
        for row in mfst['people']:
            n += 1
            pid = row['person_id']
            key = (F.LIBRARY_NAME, pid)
            if key in ids:
                raise TargetError(f'{pid}: listed twice across the manifests')
            ids.add(key)
            if pid in lib_ids:
                raise TargetError(f'{pid}: the id of a v21 library face')
            s = row['face_state_sha256']
            if s in seen:
                raise TargetError(f'{pid}: the same face state as {seen[s]}')
            seen[s] = pid
            if s in lib_shas:
                raise TargetError(f'{pid}: the face state equals a v21 library state file')
    return {'people': n, 'manifests': len(manifests), 'unique_face_states': len(seen),
            'library_faces_checked': len(lib_shas), 'collisions': 0}


# --------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(prog='r3a_target.py')
    sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('draw')
    d.add_argument('--block', required=True)
    d.add_argument('--runid-file', required=True)
    d.add_argument('--out', required=True)
    d.add_argument('--ledger', default=None, help='the ledger split_guard reads (default: the repository\'s)')
    d.add_argument('--first', type=int, default=None)
    d.add_argument('--pool', default=None, choices=F.POOLS,
                   help='R3b: the base-head pool people are drawn from: pass3 (default: the pinned pool of the 3 '
                        'presets, as R3a) or all28 (every free MetaHuman preset)')
    d.add_argument('--reach-cache', default=None,
                   help='the reachability edges cache (default: r3a_reach_cache beside --out)')
    fc = sub.add_parser('facecheck')
    fc.add_argument('--manifest', nargs='+', required=True)
    fc.add_argument('--no-library', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd == 'draw':
        ledger = a.ledger or dep('split_guard').LEDGER
        if os.path.realpath(a.out).startswith(os.path.realpath(ROOT) + os.sep):
            raise TargetError('--out must lie outside the repository (per-person records stay on D:)')
        b = Builder(a.block, a.runid_file, ledger, a.out,
                    reach=ReachRunner(a.reach_cache) if a.reach_cache else None, pool=a.pool)
        try:
            mfst, _recs = b.draw_block(first=a.first)
        except BlockStopped as e:
            print(json.dumps({'manifest': os.path.join(a.out, 'manifest.json'), 'stopped': str(e)}))
            return REACH_STOP_EXIT
        print(json.dumps({'manifest': os.path.join(a.out, 'manifest.json'), 'manifest_sha256': sha_of(mfst),
                          'not_for_use': True, 'summary': mfst['summary'], 'reach': mfst['reach']}))
        return 0
    if a.cmd == 'facecheck':
        rows = None if a.no_library else F.Inputs().libs.library(F.LIBRARY_NAME).manifest()
        print(json.dumps(face_check(a.manifest, rows)))
        return 0
    return 2


if __name__ == '__main__':
    sys.exit(main())
