"""oracle_r2: the one scripted solver (gate G20), R3a edition (package R2h-a, 16 Nov 2026; fix round 1 after
the review of 11:38).

What it is. A POLICY over the step API (r1_codeact/session_protocol.py's request to stream G: begin / next_request /
act_model / finish). Each turn it writes one CodeAct cell (cell_formatter's Call, Ref, Expr and Lit, plus
oracle_cells' C5 statements) or submit. It reads only what the model would see: the task text and the printed tool
results. It holds no world, target, document or forked probe. Every numeric decision is a C5 code conditional the
kernel evaluates:
    if abs(<difference of printed results>) > K * <printed noise>:
with K from oracle_tables (PREREG_R3a's k table; stand-in 2.0 until pinned). No thoughts are written: cells only.

R3a scope (rulings R-1, R-5 with cut C, Q5-Q8 of 09:17, the 09:17 match: change, the 09:5x skin ruling, 11:38,
fix1b of 12:58 / 13:0x):
  Step sizes are measured, never assumed (fix1b): every correction is base + (wanted - measured) / slope, with the
  slope of that argument against that measure taken on the real server by oracle_conventions.py (oracle_tables
  'slope:' constants; stand-ins until pinned), and clipped to the argument's api range. clip_hits() counts the
  corrections that ended on a range bound (the builder's report; the sclera's 0.7-1.1 reaches only about -11 to +3
  L* from gain 1.0).
  - face: per-feature cg.face.adjust_<f> from compare_shape, gated at K x se_mm; delta = (target - current) /
    slope_f; one gated correction and one verify. Never face.fit_measured and never face.start_from (R-1:
    label-free starts). A compare_shape print with no feature row the oracle can read ends the episode as
    oracle_failed (MUST 2: never a kept zero-edit episode).
  - skin: the tone offset is reset to its api default (0, 0) before the trials (fix1b item 5: the start's offset
    must not bias the pick); every skin.set_tone enum value (api.json's order) on a P1 match:ref1 render, the argmin
    of compare_colour(cheeks).de2000 in code (a tie goes to the first tone); then a gated set_tone_offset from 0 by
    the measured slopes (lighter_share from dL, warmer_share from db); one verify. The texture index stays the
    start's: no set_texture (refused in full plans), no find('skin') (a known oracle limit, recorded in PREREG_R3a).
  - eyes: the sclera only: a gated set_sclera_brightness from compare_colour(region='sclera'), based on the
    printed current gain (doc.get, SHOULD 4), stepped by the measured slope (P5: about 34 dL per unit gain, not
    linear in L*), clipped to 0.7-1.1. No iris row anywhere, no set_pupil_diameter.
  - env: find('hdri') with the light words of the task text (SHOULD 5: derived from the task, case and '_' / ' '
    normalised, and asserted to appear in it); the trials take the first min(3, len(h)) entries (len(h) is printed);
    the pick is the argmin of |d key_fill_ratio| (R2h-real, 21 Nov: the real measure.light serves key_az_deg,
    key_fill_ratio and fit_r2, and key_el_deg is always None; the azimuth is corrected by the rotation; a tie goes
    to the first); a gated rotation fix (the azimuth difference folded to [-180, 180), divided by the measured
    slope); one verify.
  - camera: set_view's yaw and roll from measure.camera_pose(ref1) (R2h-real: the real camera_pose serves yaw_deg
    and roll_deg; pitch_deg, distance_m and focal_mm are always None, so the pitch and the lens stay the start's: no
    set_lens, no pitch argument); a gated yaw fix (divided by the measured slope) from the pose of a render in the
    agent's own view (oracle_conventions.py checks on the real server that 'front' follows set_view with a slope
    within max(2 se, 0.03) of 1).
  - a measure that may refuse (R2h-real): the real measure.light refuses a face whose shading does not fit one key
    light (about a third of weak or back-lit images), with a ChargenError. Every measure.light call, and the
    camera_pose of the agent's own renders, stands in a Try (oracle_cells): the refusal is caught in the cell, the
    cell commits, and it prints `not_measured <var>`. The policy reads those lines (what the model sees) and writes
    no later statement that reads that variable (absent_problems checks it): without the reference's light there
    are no trials to rank, so the first listed HDRI is set at rotation 0 (one render, for the yaw gate) and nothing
    else of the light is touched; a trial without a reading stands as float("inf") in the pick; with no trial read
    there is no pick and no rotation gate; without the front pose there is no yaw gate. The reference's pose
    (ref1), the compare_* measures and doc.get are plain calls: a reference without a readable face cannot be
    matched, and such an episode ends oracle_failed as before.
    Every compare_* call reads a match:ref1 render (S57: the reference's camera, env and ev).
  - no hair, brows, lashes, beard, makeup, top or expr op; no fork, no fault kind (cut C); undo only as instructed
    (small tasks: undo_replace).
The phases run in a fixed order with a fixed cell count (light first, PLAN_r2_v2 2(f)):
    0 look  1 camera+find  2 env trials  3 env choose+gates+verify  4 skin trials  5 skin choose+gate+verify
    6 face measure  7 face and sclera gates  8 verify  9 submit
Render units: 3 + 1 + 4 + 1 + 4 + 4 = 17 of the 24 budget (15 when the reference's light is not measured). Turns: 10
(cap 20). Every argument computed in a cell is
bounded to api.json's range of that argument (Clip). The HDRI turn follows P3: +t moves every direction to
azimuth + t, so with rotation 0 set on every trial and on the pick, the fix is ((az_ref - az_now) folded to
[-180, 180)) / slope % 360, in [0, 360).
Sizes still assumed, not measured (fix1b list): set_view's roll is set 1:1 from camera_pose(ref1) with no fix step
(the pitch and the lens are not set: not measured); the tone offset's cross terms (lighter_share on db, warmer_share on dL) are taken
as 0; the sclera is one linear slope about gain 1.0 (P5: not linear in L*; one step, then the verify shows the rest);
the cheeks dE2000 gate's noise is the lighter_share sweep's dL residual sd (oracle_noise_calib; a labelled proxy,
13:0x item 4).
Picks (ArgMin) and gates use the values in the kernel at full precision; the prints show 4 significant digits.

Stopping rule. Nothing loops on a result or on tokens. A cell that fails (ok False) is sent once more, unchanged (a
cell is a transaction: a failed cell changed nothing); a second failure, a retry that would take the planned render
units past the budget, an empty listing, an unreadable compare_shape print, a refused submit (MUST 1) or the turn cap
ends the episode with status 'oracle_failed' (submit is sent when the episode can still take it; the record is never
kept). A gate that does not fire leaves its part as it is. info() and the record carry n_retries (SHOULD 13).

C13. The record's LFM3 token count (plans.local_tokens over the messages, images at their smart_resize counts) is
measured after the episode and stored with c13_ok = n <= 16,000. The oracle never truncates and never changes a tier,
a view or a step to fit. C13Counter recounts the exported record, refuses records over the bound, and latches a stop:
from 50 episodes of a stratum when its refusals pass 2 %; below 50, at its second refusal (fix1b item 6).
"""
import json
import math
import os
import random
import re

from . import r2_inputs as INP
from . import oracle_tables as TB
from .oracle_cells import (K, Abs, AngAbs, Clip, Mod, ArgMin, At, Assign, If, Print, PrintLen, Call, Ref, Expr, Lit,
                           Given, Str, Word, Int, Try, NoReading, NOT_MEASURED, api_enum, api_range, format_step,
                           calls_of, reads, c5_problems, given_problems)
from .plans import render_calls, local_tokens, parses

VERSION = 'oracle_r2 fit.5'            # fit.5 (the tight hair length): the read words are tight-crop, tight-longer, loose and none (measure.hair reads tight hair's length: a close crop or longer), and the entry's hair_read names a style for each of the three hair words; fit.4 (the hair read): where the entry carries hair_read, the opening look cell reads the main photo's hair texture (measure.hair: tight, loose or none) and the shot cell lists that class's styles (find hair_style, query = the read); the looks cell grows the entry's style for the read (the true style when the read is its class, else the read class's nearest in length); a read of none on hair, or of hair on none, fails the build; a refused read lists by the fit.3 query; fit.3 (the fitter tool reads expressions): measure.face_fit(images=[...]) with no rest or exclude (the tool reads each photo's expression itself and says so per photo); no colour compare at all where the notes say the light was not noted (it refuses those photos); the opening look cell lists the hair styles (find hair_style, the entry's hair_query: the style's group and length) before grow_style names one; fit.2 (GATE C's rehearsal): a photo face_fit refuses as showing no face
#                                       is dropped and the fit called again, as a turned one; fit.1 (the fitter round): where the entry says face: fit, the face is one measure.face_fit over the photos (the photos at rest held at rest, a posed photo's mouth left out; a photo turned past the fit's limit dropped as its refusal says; one refit without a later photo the fit printed far off), face.set_shape of its weights, and half of the read-out's gap from the fit's own reading as face.adjust_* on top (no compare_shape table); rb.2 (after the rehearsal): the place fit (every listed place of the kind over the pages read; a half turn where the photo's key is behind the head; a key near the measure's floor agrees with no key; PLACE_MOVES), expr.reset in the last look where the main photo is at rest (expr_reset); rb.1 (Round B): the read-out asked for each later photo in turn (face_refs) where it refuses the main one; a control the read-out set is not stepped again by the pair table; the camera pitch read from the photo where the notes hide it; a side-only light reading (one light at 45 to that side; the place fit); the face edits from measure.face_points' rows where the entry says face: readout (no fitted value written); ra.2: a place that was not noted is fitted to the photo's light (own view, the light measure; turned, or another of the kind), every Round A build ends on a look at its own view; ra.1 (Round A): notes with "not noted" facts, the framing read from the photo, the place looked up by kind or by kind and word, no colour compare without light notes, a refused face measure handed on (second photo or no measured edit); r3b.16: the expression's picture like with like; r3b.15: the expression stage; r3b.14: check-and-fix, planted faults; r3b.8: reactive full builds; r3b.5: soft readings in truth builds; r3b.4: a slip and its repair; r3b.3: script tasks, plain words; r3b.2: the truth steps; r3b.1: the looks step
TOKEN_BOUND = 16_000                  # C13: LFM3 tokens per kept full episode (reward_v2 TOKENS_FREE)
REFUSAL_STOP = 0.02                   # C13: generation stops when refusals exceed 2 % of a stratum (n >= 50)
REFUSAL_MIN_N = 50                    # fix1b item 6: below 50 episodes the rate does not apply ...
REFUSAL_SMALL_N_STOP = 2              # ... and the stratum stops at its second refusal
BUDGET = 24                           # render units (api.json; SPEC v3 D3)
TURN_CAP_FULL = 20                    # registered
TIER_UNITS = {'P0': 0.25, 'P1': 1, 'P2': 4}
TOP_K = 3                             # the best of the top 3 (PLAN_r2_v2 2(f); D7's look rule)
FRONT_REF = 'ref1'                    # the front reference: every compare_* reads it (compare_shape is front-only)
MATCH = 'match:' + FRONT_REF          # S57: the current head under the reference's camera, env and ev (P4)
AGENT_VIEW = 'front'                  # a render in the agent's own camera and env (P4: set_view's yaw + 0)
FACE_FEATURES = ('jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width',
                 'eye_height', 'upper_lip_height', 'lower_lip_height', 'brow_height')   # compare_shape's 10 named
BASE_ROWS = ('eyes.set_sclera_brightness', 'skin.set_tone_offset')   # read (doc.get) and printed before any edit
assert all(f'slope: face.adjust_{f}.delta_mm current_mm' in TB.CONSTANTS for f in FACE_FEATURES)
LISTED = 'listed'                     # the camera cell prints `listed <len(h)>`

# ------------------------------------------------------------------------------------------------ R3a scope guard
SKIN_OPS = ('skin.set_texture', 'skin.set_tone', 'skin.set_tone_offset', 'skin.set_oiliness', 'skin.set_redness',
            'skin.set_detail')
IRIS_OPS = ('eyes.set_iris_melanin', 'eyes.set_iris_pheomelanin', 'eyes.set_iris_scatter')       # R3b
EYES_OPS = ('eyes.set_sclera_brightness',) + IRIS_OPS                        # R3b: the sclera and three iris rows
HAIR_OPS = ('hair.grow_style', 'hair.set_colour', 'hair.remove')             # R3b: the hair part's three calls
EXPR_OPS = ('expr.set', 'expr.blink', 'expr.open_jaw', 'expr.set_gaze', 'expr.reset')   # expressions
EXPR_VIEW_KINDS = ('close', 'threequarter', 'face')   # the expression stage's picture: a photo's camera, or the
EXPR_FACE_FRAC = 0.6                  # build's own camera framed this closely (the system text states the number)
EXPR_VIEW_KINDS_MAIN = ('close', 'threequarter', 'far')    # Round A: the main photo shows it ('far': neither)
LOOKS_OPS = HAIR_OPS + IRIS_OPS       # what the full plan's looks step copies from the target's true values
ENV_OPS = ('env.set_hdri', 'env.add_light', 'env.remove_light', 'env.clear_lights', 'env.set_grey_world')
CAMERA_OPS = ('camera.set_view', 'camera.set_lens', 'camera.set_aperture', 'camera.set_framing',
              'camera.set_white_balance', 'camera.set_ev_offset')
MEASURES = ('measure.face_points', 'measure.face_fit', 'measure.compare_edit', 'measure.compare_shape', 'measure.skin_colour',
            'measure.compare_colour', 'measure.light', 'measure.camera_pose', 'measure.expression',
            'measure.skin_detail', 'measure.segment', 'measure.hair')       # P12-P14 without iris; fit.4: the hair read
STATE_OPS = ('doc.undo', 'doc.get', 'doc.show', 'doc.checkpoint', 'doc.restore', 'doc.export')
SESSION_OPS = ('render', 'show', 'zoom', 'find', 'budget')
FIND_KINDS = ('hdri', 'skin', 'hair_style')   # R3b reactive builds look the skin texture up; fit.3: the hair styles
REFUSED = {'face.fit_measured': 'no fit-and-keep in R3a (R-5)', 'face.start_from': 'label-free starts (R-1)',
           'face.mix_region': 'refused on every face (R2 ruling (f))', 'face.reset_region': 'mix only',
           'eyes.set_pupil_diameter': 'M1b, out of R3a'}
REFUSED_NS = ('brows', 'lashes', 'beard', 'makeup', 'top', 'world', 'shot')
FULL_REFUSED = {'skin.set_texture': 'the start\'s texture is kept in full episodes (16 Nov 09:5x)',
                'doc.undo': 'undo only as instructed (R-5): small tasks'}


def op_problem(name, kw=None):
    """Why a call may not stand in an R3a oracle cell, or None."""
    if name in REFUSED:
        return f'{name}: {REFUSED[name]}'
    ns = name.split('.', 1)[0]
    if ns in REFUSED_NS:
        return f'{name}: the {ns} namespace is out of R3a'
    if name.startswith('eyes.') and name not in EYES_OPS:
        return f'{name}: not an R3b eyes row (the sclera, iris melanin, pheomelanin and scatter)'
    if ns == 'hair':
        return None if name in HAIR_OPS else f'{name}: not an R3b hair call (grow_style, set_colour, remove)'
    if ns == 'expr':
        return None if name in EXPR_OPS else f'{name}: not a served expression call (set, blink, open_jaw, ' \
                                             f'set_gaze, reset)'
    if name.startswith('measure.') and name not in MEASURES:
        return f'{name}: not an R3a measure (no iris or brows measure)'
    if name.startswith('face.'):
        return None if name.startswith('face.adjust_') or name == SHAPE_OP else f'{name}: not an R3a face op'
    if name in SKIN_OPS + EYES_OPS + ENV_OPS + CAMERA_OPS + MEASURES + STATE_OPS:
        return None
    if name in SESSION_OPS:
        if name == 'find' and (kw or {}).get('kind') not in FIND_KINDS:
            return f'find(kind={(kw or {}).get("kind")!r}): R3a finds {FIND_KINDS} only'
        return None
    if name.startswith('doc.') or name.startswith('generator'):
        return f'{name}: generator-only or not a served doc op'
    return f'{name}: not an R3a op'


def scope_problems(plan):
    out = []
    for i, step in enumerate(plan):
        for c in calls_of(step):
            why = op_problem(c.name, c.kw)
            if why:
                out.append(f'step {i}: {why}')
    return out


def units_of(step):
    """Render units a step spends (views x tier), If bodies included."""
    return sum(TIER_UNITS[c.kw.get('tier', 'P1')] * len(c.kw.get('views', [AGENT_VIEW]))
               for c in calls_of(step) if c.name == 'render')


# ------------------------------------------------------------------------------------------------ the light query
def task_text(task):
    """The text of a task's content (a str, or a list of a text item and image items)."""
    if isinstance(task, str):
        return task
    return '\n'.join(x.get('text', '') for x in (task or []) if isinstance(x, dict) and x.get('type') == 'text')


def norm(s):
    """Case and '_' / ' ' normalised (P3 normalises find('hdri') queries the same way)."""
    return ' '.join(str(s).lower().replace('_', ' ').split())


_LIGHT_RES = (re.compile(r'\(([a-z0-9 ]+?) light\)'), re.compile(r'\bunder (?:an? |the )?([a-z0-9 ]+?) light\b'),
              re.compile(r'\((studio)\)'))


def light_query(task):
    """The light words of the task text (SHOULD 5): '(park nature light)' or 'under park nature light' -> 'park
    nature'; '(studio)' -> 'studio'. ValueError when the text names no light. The query is normalised and appears in
    the normalised task text."""
    t = norm(task_text(task))
    for rx in _LIGHT_RES:
        m = rx.search(t)
        if m:
            q = m.group(1).strip()
            if q and q in t:
                return q
    raise ValueError('the task text names no light (expected "(<words> light)" or "under <words> light")')


# ------------------------------------------------------------------------------------------------ the plan
def _d(a, b):
    return Expr('-', a, b)


def _view(yaw):
    """camera.set_view's arguments: the given yaw and the reference's roll, each bounded to its api range. The pitch
    is left out (R2h-real: the real camera_pose never measures it; an argument left out keeps its value)."""
    return {'yaw_deg': Clip(yaw, 'camera.set_view', 'yaw_deg'),
            'roll_deg': Clip(Ref('p1', 'roll_deg'), 'camera.set_view', 'roll_deg')}


ROT0 = 'api default: env.set_hdri.rotation_deg'      # set_hdri keeps a rotation it is not given (KEEP): pass 0
REF_LIGHT, REF_POSE = 'l1', 'p1'
TRIAL_KEY = 'key_fill_ratio'          # R2h-real: the light reading the env pick ranks the trials by (see env_choose_step)


def _lh(j):
    return f'lh{j}'


def look_step():
    """The reference's pose and light, and the current sclera gain and tone offset (the bases of their gated
    corrections; SHOULD 4: no assumed defaults). The light is a Try: the real measure.light refuses a face whose
    shading does not fit one key light (about a third of weak or back-lit images)."""
    return [Call('measure.camera_pose', {'image': FRONT_REF}, assign=REF_POSE),
            Try(Call('measure.light', {'image': FRONT_REF}, assign=REF_LIGHT)),
            Call('doc.get', {'call': BASE_ROWS[0]}, assign='gs'),
            Call('doc.get', {'call': BASE_ROWS[1]}, assign='ts')]


def camera_step(query):
    """The view from the reference's measured yaw and roll. No set_lens: the real camera_pose measures no focal
    length (always None), so the lens stays the start's."""
    return [Call('camera.set_view', _view(Ref(REF_POSE, 'yaw_deg'))),
            Call('find', {'kind': 'hdri', 'query': str(query)}, assign='h'),
            PrintLen('h', LISTED)]


def env_trials(listed, absent=()):
    """How many of the listing's entries the env trials take: min(TOP_K, listed) when the reference's light was
    read; 1 (the first entry for the task's light words) when it was not: nothing can rank the trials then."""
    return 1 if REF_LIGHT in absent else min(TOP_K, int(listed))


def env_trials_step(n=TOP_K, absent=()):
    """Each trial HDRI at rotation 0 on a render in the agent's own view. With the reference's light read, each
    render's light is measured (a Try). Without it (l1 absent), n is 1 and no light is measured."""
    ranked = REF_LIGHT not in absent
    if not ranked and n != 1:
        raise ValueError('without the reference\'s light the env step takes the first listed entry only')
    out = []
    for j in range(n):
        out += [Call('env.set_hdri', {'hdri_id': At('h', j, 0), 'rotation_deg': Lit(0.0, ROT0)}),
                Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign=f'rh{j}')]
        if ranked:
            out.append(Try(Call('measure.light', {'image': Ref(f'rh{j}', 0)}, assign=_lh(j))))
    out.append(Try(Call('measure.camera_pose', {'image': Ref('rh0', 0)}, assign='ph')))
    return out


def env_choose_step(n=TOP_K, absent=()):
    """The pick: the argmin of |d key_fill_ratio| over the trials whose light was read (R2h-real: the real
    measure.light serves no elevation, key_el_deg is always None; the key/fill ratio is the printed reading that the
    rotation does not set, and the azimuth is then corrected by the rotation; a tie goes to the first; a trial
    without a reading stands as float("inf")). Then the rotation gate: P3's convention: +t turns the HDRI so
    every direction moves to azimuth + t, so rot_new = (rot_old + (az_ref - az_now)) mod 360 in [0, 360) (rot_old =
    0: the trials and the pick are set with rotation_deg 0, never kept from an earlier state). Azimuth differences
    are folded onto the circle (AngAbs). Then the camera's yaw gate, and one verify render.
    Absent readings (the policy reads `not_measured <var>` lines): without l1, or with no trial read, there is no
    pick and no rotation gate (the env stays as the trials step left it); without ph, no yaw gate; the verify's
    light is measured only when l1 was read."""
    have = [j for j in range(n) if _lh(j) not in absent] if REF_LIGHT not in absent else []
    out = []
    if have:
        err = [Abs(_d(Ref(_lh(j), TRIAL_KEY), Ref(REF_LIGHT, TRIAL_KEY))) if j in have else NoReading()
               for j in range(n)]
        az = (Ref('lc', 'key_az_deg'), Ref(REF_LIGHT, 'key_az_deg'))
        half, turn = K('unit: degrees per half turn'), K('unit: degrees per turn')
        turn_by = Expr('/', Expr('-', Mod(Expr('+', _d(az[1], az[0]), half), turn), half),
                       K('slope: env.set_hdri.rotation_deg key_az_deg'))     # folded to [-180, 180), then / slope
        out += [Assign('eh', err),
                Assign('hv', At('h', ArgMin('eh'), 0)),
                Assign('lc', At([Ref(_lh(j)) if j in have else None for j in range(n)], ArgMin('eh'))),
                Call('env.set_hdri', {'hdri_id': Ref('hv'), 'rotation_deg': Lit(0.0, ROT0)}),
                If(AngAbs(_d(*az)), Expr('*', K('k: env.rotation'), K('noise: measure.light.key_az_deg')),
                   [Call('env.set_hdri', {'hdri_id': Ref('hv'), 'rotation_deg': Mod(turn_by, turn)})])]
    if 'ph' not in absent:
        out.append(If(Abs(_d(Ref('ph', 'yaw_deg'), Ref(REF_POSE, 'yaw_deg'))),
                      Expr('*', K('k: camera.view'), K('noise: measure.camera_pose.yaw_deg')),
                      [Call('camera.set_view', _view(Expr('+', Ref(REF_POSE, 'yaw_deg'), Expr(
                          '/', _d(Ref(REF_POSE, 'yaw_deg'), Ref('ph', 'yaw_deg')),
                          K('slope: camera.set_view.yaw_deg yaw_deg')))))]))
    out.append(Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign='rv'))
    if REF_LIGHT not in absent:
        out.append(Try(Call('measure.light', {'image': Ref('rv', 0)}, assign='lv')))
    out.append(Try(Call('measure.camera_pose', {'image': Ref('rv', 0)}, assign='pv')))
    return out


def tones():
    """skin.set_tone's enum, in api.json's order (the whole enum is trialled: ruling of 16 Nov on P6's format)."""
    return api_enum('skin.set_tone', 'tone')


def skin_trials_step():
    """Every tone of the enum on a P1 match:ref1 render, each compared with ref1's cheeks. The texture index is the
    start's (no set_texture, no find('skin'): find's text has no measured basis to choose by). The tone offset is first
    reset to its api default (fix1b item 5), so the start's offset does not bias the pick."""
    out = [Call('skin.set_tone_offset', {a: Lit(0.0, f'api default: skin.set_tone_offset.{a}') for a in OFFSET_ARGS})]
    for j, t in enumerate(tones()):
        out += [Call('skin.set_tone', {'tone': t}),
                Call('render', {'views': [MATCH], 'tier': 'P1'}, assign=f'rs{j}'),
                Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref(f'rs{j}', 0), 'region': 'cheeks'},
                     assign=f'cs{j}')]
    return out


OFFSET_ARGS = ('lighter_share', 'warmer_share')


def _offset(arg, key):
    """The tone offset's new value: from the reset value (the api default, 0) by the printed difference over the
    measured slope, clipped to the api range."""
    return Clip(Expr('-', Lit(0.0, f'api default: skin.set_tone_offset.{arg}'),
                     Expr('/', Ref('cc', key), K(f'slope: skin.set_tone_offset.{arg} {key}'))),
                'skin.set_tone_offset', arg)


def skin_choose_step():
    n = len(tones())
    return [Assign('es', [Ref(f'cs{j}', 'de2000') for j in range(n)]),
            Assign('tv', At(tones(), ArgMin('es'))),
            Assign('cc', At([Ref(f'cs{j}') for j in range(n)], ArgMin('es'))),
            Call('skin.set_tone', {'tone': Ref('tv')}),
            If(Abs(Ref('cc', 'de2000')), Expr('*', K('k: skin.tone_offset'),
                                              K('noise: measure.compare_colour.de2000.cheeks')),
               [Call('skin.set_tone_offset', {
                   'lighter_share': _offset('lighter_share', 'dL'),
                   'warmer_share': _offset('warmer_share', 'db')})]),
            Call('render', {'views': [MATCH], 'tier': 'P1'}, assign='rw'),
            Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref('rw', 0), 'region': 'cheeks'},
                 assign='cw')]


def face_measure_step():
    return [Call('render', {'views': [MATCH], 'tier': 'P2'}, assign='rf', show=True),
            Call('measure.compare_shape', {'refs': [FRONT_REF], 'renders': Ref('rf')}, assign='s'),
            Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref('rf', 0), 'region': 'sclera'},
                 assign='ce')]


def face_edit_step(features, sclera=True):
    """The gated edits: one C5 conditional per feature compare_shape printed (a weak feature is not printed, so it
    gets no edit), then the sclera gate (based on the printed current gain). Features outside FACE_FEATURES are
    refused."""
    out = []
    for f in features:
        if f not in FACE_FEATURES:
            raise ValueError(f'{f}: not one of compare_shape\'s 10 named features with an adjust op')
        d = _d(Ref('s', f, 'target_mm'), Ref('s', f, 'current_mm'))
        step = Expr('/', d, K(f'slope: face.adjust_{f}.delta_mm current_mm'))
        out.append(If(Abs(d), Expr('*', K('k: face.adjust'), Ref('s', f, 'se_mm')),
                      [Call(f'face.adjust_{f}', {'delta_mm': Clip(step, f'face.adjust_{f}', 'delta_mm')})]))
    if not sclera:                    # R3b truth: the sclera gain is the target's own (truth_skin_step)
        return out
    out.append(If(Abs(Ref('ce', 'dL')), Expr('*', K('k: eyes.sclera'), K('noise: measure.compare_colour.dL.sclera')),
                  [Call('eyes.set_sclera_brightness', {'gain': Clip(Expr(
                      '-', Ref('gs', 'gain'),
                      Expr('/', Ref('ce', 'dL'), K('slope: eyes.set_sclera_brightness.gain dL'))),
                      'eyes.set_sclera_brightness', 'gain')})]))
    return out


def looks_step(looks):
    """R3b (the coordinator's decision): the hair and iris rows, copied from the target's true values. This
    one step reads the truth (the task's item['oracle']['looks']: the target-table row's hair and iris rows), not a
    measure: there is no hair or iris measure in R3b, and the model learns to read the style, the hair colour and the
    eye colour from the reference photos. looks: [(name, kwargs)] of LOOKS_OPS calls, in the table's order; None or
    empty writes no call (a target without the rows)."""
    out = []
    for n, kw in looks or ():
        if n not in LOOKS_OPS:
            raise ValueError(f'{n}: not a looks row (the hair and iris calls)')
        out.append(Call(n, {k: _true(v) for k, v in kw.items()}))
    return out


# ------------------------------------------------------------------------------------------------ R3b truth steps
# R3b (21 Nov; the coordinator's ruling after the review of R3a's full builds: the measured solver never set the
# target's skin set, missed the tone in 8 of 38 and added no light, so the "finished" head did not look like the
# reference photo). With a truth (the target-table row's camera, env and skin rows) the camera, the light and the skin
# are WRITTEN FROM THE TRUE VALUES, and each is then rendered and measured against the reference, so the cells still
# read as look, act, check. The face keeps its measure-and-adjust loop. None of these steps is statically checked for
# the no-Given and literal rules (they are true values by design); the op scope still is.
TRUTH_OPS = {'camera': ('camera.set_view', 'camera.set_lens', 'camera.set_aperture', 'camera.set_framing'),
             'env': ENV_OPS + ('camera.set_white_balance', 'camera.set_ev_offset'),    # the offset: Round A
             'skin': SKIN_OPS + ('eyes.set_sclera_brightness',)}


def _true(v):
    # r3b.7: numbers inside a list too (env.set_grey_world rgb, env.add_light gel_rgb): the cell formatter refuses a
    # bare number at any depth, and 121 of the 540 train full builds carry such a row (first seen on the box).
    if isinstance(v, (list, tuple)):
        return [_true(x) for x in v]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return v
    return Given(v, 'target')


def truth_calls(part, rows):
    out = []
    for n, kw in rows or ():
        if n not in TRUTH_OPS[part]:
            raise ValueError(f'{n}: not a {part} row of the truth')
        out.append(Call(n, {k: _true(v) for k, v in kw.items()}))
    return out


def check_truth(truth):
    """{camera, env, skin: [(name, kwargs)], face: [(face.adjust_<f>, {delta_mm})] (optional)} or None; camera, env
    and skin each have a row (an empty env is a refusal). face: the fitted deltas of runner/r3a_facefit.py (the
    face.adjust_* deltas that bring the start head nearest the person's true face); empty or absent keeps the
    measure-and-adjust gates."""
    if truth is None:
        return None
    if not (isinstance(truth, dict) and set(TRUTH_OPS) <= set(truth) <= set(TRUTH_OPS) | {'face', 'expr', 'expr_view'}):
        raise ValueError(f'truth is {{{", ".join(TRUTH_OPS)}, face, expr, expr_view}}')
    out = {k: [(str(n), dict(kw)) for n, kw in truth[k]] for k in TRUTH_OPS}
    for k in TRUTH_OPS:
        if not truth_calls(k, out[k]):
            raise ValueError(f'truth: no {k} row')
    out['face'] = [(str(n), dict(kw)) for n, kw in truth.get('face') or ()]
    truth_face_step(out)
    if truth.get('expr'):                 # expressions: the photos' expression, one named call
        out['expr'] = [(str(n), dict(kw)) for n, kw in truth['expr']]
        truth_expr_step(out)
        view = truth.get('expr_view') or [None, 'face']
        main = view[0] == FRONT_REF if isinstance(view, (list, tuple)) and len(view) == 2 else False
        if main and view[1] in EXPR_VIEW_KINDS_MAIN:      # Round A: the main photo itself shows the expression
            pass
        elif not (isinstance(view, (list, tuple)) and len(view) == 2 and view[1] in EXPR_VIEW_KINDS and
                  (view[0] is None) == (view[1] == 'face') and
                  (view[0] is None or re.fullmatch(r'ref[2-9]', str(view[0])))):
            raise ValueError('truth: expr_view is [a photo after the main one, close or threequarter] or [None, face]')
        out['expr_view'] = (view[0], view[1])
    elif truth.get('expr_view'):
        raise ValueError('truth: expr_view without expr')
    return out


EXPR_ROW_ARGS = {'expr.set': ('name', 'intensity'), 'expr.open_jaw': ('mm',), 'expr.blink': ('amount',),
                 'expr.set_gaze': ('yaw_deg', 'pitch_deg')}


def truth_expr_step(truth):
    """The pose the photos show: one cg.expr.set call with its name and intensity, written from the true values like
    the camera and the skin; Round A: or the dials (open_jaw, blink, set_gaze), each call at most once."""
    rows = truth.get('expr') or []
    names = [n for n, _kw in rows]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)    # noqa: E731
    ok = 1 <= len(rows) <= len(EXPR_ROW_ARGS) and len(set(names)) == len(names) and \
        all(n in EXPR_ROW_ARGS and set(kw) == set(EXPR_ROW_ARGS[n]) for n, kw in rows)
    for n, kw in rows if ok else ():
        if n == 'expr.set':
            ok = ok and isinstance(kw['name'], str) and num(kw['intensity']) and 0.0 < float(kw['intensity']) <= 1.0
        else:
            ok = ok and all(num(v) for v in kw.values())
    if not ok:
        raise ValueError('truth: expr is one expr.set(name, intensity) row and/or dial rows, each call once')
    return [Call(n, {a: kw[a] if a == 'name' else _true(float(kw[a])) for a in EXPR_ROW_ARGS[n]}) for n, kw in rows]


def truth_face_step(truth):
    """The fitted face deltas, one face.adjust_<feature> call each, in the given order."""
    out = []
    for n, kw in truth['face']:
        if not n.startswith('face.adjust_') or set(kw) != {'delta_mm'}:
            raise ValueError(f'{n}: not a face.adjust_<feature>(delta_mm) row')
        out.append(Call(n, {'delta_mm': Given(float(kw['delta_mm']), 'target')}))
    return out


def truth_camera_step(truth):
    """The reference's camera: the view, the lens, the aperture and the framing, as the photo was taken."""
    return truth_calls('camera', truth['camera'])


def truth_env_step(truth):
    """The reference's light (the environment, its rotation and strength, the added lights, the white balance), then
    one render in the agent's own view, shown, with its light and pose measured (each a Try)."""
    return truth_calls('env', truth['env']) + [
        Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign='rh0', show=True),
        Try(Call('measure.light', {'image': Ref('rh0', 0)}, assign='lv')),
        Try(Call('measure.camera_pose', {'image': Ref('rh0', 0)}, assign='pv'))]


def truth_skin_step(truth):
    """The reference's skin (texture set, tone, tone offset, oiliness, detail, redness) and sclera gain, then one
    match:ref1 render, shown, compared with ref1's cheeks."""
    return truth_calls('skin', truth['skin']) + [
        Call('render', {'views': [MATCH], 'tier': 'P1'}, assign='rw', show=True),
        Try(Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref('rw', 0), 'region': 'cheeks'},
                 assign='cw'))]


# R3b (after the first model's live tests): a share of the full builds make one wrong step and repair it, so
# that not every build is the same fixed sequence and the model sees "look at the picture, find the fault, fix it".
# slip = {'part': 'env' | 'skin' | 'looks', 'call': a row's call, 'arg': its argument, 'wrong': the wrong value}. The
# part's step is written with the wrong value (the looks step then ends with a picture, so the fault is seen); the next
# cell sets the true value again and takes the part's picture (and reading) once more.
SLIP_PHASE = {'env': 'env_trials', 'skin': 'skin_trials', 'looks': 'looks'}


def slip_rows(rows, slip):
    """(rows with the slip's wrong value, the true row). The slip names the first row of its call."""
    k = next((i for i, (n, kw) in enumerate(rows) if n == slip['call'] and slip['arg'] in kw), None)
    if k is None:
        raise ValueError(f'slip: no {slip["call"]}({slip["arg"]}) row')
    if rows[k][1][slip['arg']] == slip['wrong'] or type(rows[k][1][slip['arg']]) is not type(slip['wrong']):
        raise ValueError('slip: the wrong value is another value of the same type')
    out = [(n, dict(kw)) for n, kw in rows]
    out[k][1][slip['arg']] = slip['wrong']
    return out, (rows[k][0], dict(rows[k][1]))


def check_slip(slip, truth, looks):
    """The slip as {'part', 'call', 'arg', 'wrong', 'true': the true row}, with the wrong rows; None without one."""
    if slip is None:
        return None, truth, looks
    if truth is None or not (isinstance(slip, dict) and set(slip) == {'part', 'call', 'arg', 'wrong'}
                             and slip['part'] in SLIP_PHASE):
        raise ValueError('slip is {part: env|skin|looks, call, arg, wrong} of a truth build')
    if slip['part'] == 'looks':
        wrong, true = slip_rows(looks, slip)
        looks_step(wrong)
        return dict(slip, true=true), truth, wrong
    wrong, true = slip_rows(truth[slip['part']], slip)
    return dict(slip, true=true), dict(truth, **{slip['part']: wrong}), looks


def slip_look():
    """The picture a slipped looks step ends with."""
    return [Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign='rk', show=True)]


def slip_fix_step(slip):
    """The repair cell: the true row again, then the part's picture (and reading) once more."""
    n, kw = slip['true']
    call = Call(n, {k: _true(v) for k, v in kw.items()})
    if slip['part'] == 'env':
        return [call, Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign='rh1', show=True),
                Try(Call('measure.light', {'image': Ref('rh1', 0)}, assign='lv1'))]
    if slip['part'] == 'skin':
        return [call, Call('render', {'views': [MATCH], 'tier': 'P1'}, assign='rw1', show=True),
                Try(Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref('rw1', 0), 'region': 'cheeks'},
                         assign='cw1'))]
    return [call, Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign='rk1', show=True)]


# R3b: the tier of a truth build's two match renders. P2 as R3a; CHARGEN_ORACLE_MATCH_TIER=P1 for a machine too small
# for P2 hair (the laptop's three examples). The plan's cells say the tier, so a record shows which it was.
MATCH_TIER_ENV = 'CHARGEN_ORACLE_MATCH_TIER'


def match_tier():
    t = os.environ.get(MATCH_TIER_ENV) or 'P2'
    if t not in ('P1', 'P2'):
        raise ValueError(f'{MATCH_TIER_ENV} is P1 or P2')
    return t


def truth_face_measure_step(fitted=False):
    """The face reading before the face edits. fitted (the truth carries face rows): a reading that cannot be taken
    on this photo does not stop the build (a Try); without them the edits read it, so it stays required."""
    m = Call('measure.compare_shape', {'refs': [FRONT_REF], 'renders': Ref('rf')}, assign='s')
    return [Call('render', {'views': [MATCH], 'tier': match_tier()}, assign='rf', show=True), Try(m) if fitted else m]


def verify_step(tier='P2', soft=False):
    """The last look and its three readings. soft (a truth build, R3b): each reading is a Try, so a photo on which a
    reading cannot be taken (too few sclera pixels, no face points) still gives a kept example."""
    ms = [Call('measure.compare_shape', {'refs': [FRONT_REF], 'renders': Ref('rz')}, assign='sz'),
          Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref('rz', 0), 'region': 'cheeks'}, assign='cz'),
          Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref('rz', 0), 'region': 'sclera'}, assign='cez')]
    return [Call('render', {'views': [MATCH], 'tier': tier}, assign='rz', show=True)] + [
        Try(m) if soft else m for m in ms]


PHASES = ('look', 'camera', 'env_trials', 'env_choose', 'skin_trials', 'skin_choose', 'face_measure', 'face_edit',
          'looks', 'verify')
FACE_EDIT = PHASES.index('face_edit')
LOOKS = PHASES.index('looks')         # R3b: after the face is set, before the final render (never statically checked)


def full_plan(query, nh=TOP_K, features=FACE_FEATURES, absent=(), looks=None, truth=None):
    """The whole plan (a list of steps) for one full episode. query: the task's light words; nh: how many of
    find('hdri')'s listed entries the env trials take (env_trials: at most TOP_K; the policy reads `listed <n>`);
    features: the compare_shape features the face_measure step printed (the policy reads them from that step's tool
    text); absent: the Try variables whose measure printed `not_measured` (the policy reads them; a step writes no
    statement that reads one). The defaults give the largest plan, the one the static checks bound."""
    if truth is not None:             # R3b: the same ten phases; a phase with nothing to do is an empty step (no cell)
        return [look_step(), truth_camera_step(truth), truth_env_step(truth), [], truth_skin_step(truth), [],
                truth_face_measure_step(fitted=bool(truth.get('face'))),
                truth_face_step(truth) if truth.get('face') else face_edit_step(features, sclera=False),
                looks_step(looks), verify_step(match_tier(), soft=True)]
    if not 1 <= nh <= TOP_K:
        raise ValueError(f'nh {nh}: 1..{TOP_K} trials')
    return [look_step(), camera_step(query), env_trials_step(nh, absent), env_choose_step(nh, absent),
            skin_trials_step(), skin_choose_step(), face_measure_step(), face_edit_step(features),
            looks_step(looks), verify_step()]


def absent_problems(plan, absent):
    """A statement that reads a variable whose measure was not served (fail closed: the policy never writes one). A
    Try that assigns the variable again is not a read."""
    out = []
    for i, step in enumerate(plan):
        for s_ in step:
            bad = sorted(reads(s_) & set(absent))
            if bad:
                out.append(f'step {i}: a statement reads {bad}, which printed {NOT_MEASURED}')
    return out


# Literal text arguments a full plan may write (SHOULD 3: a string literal must not carry a hidden choice). Each is
# a protocol choice the model reads in the docs (which reference, view, tier, region, listing kind, base row), the
# task's light words, or one value of a full api enum sweep (every value in api.json's order, in one cell).
LITERALS = {'image': (FRONT_REF,), 'ref': (FRONT_REF,), 'refs': ([FRONT_REF],), 'views': ([AGENT_VIEW], [MATCH]),
            'tier': ('P1', 'P2'), 'region': ('cheeks', 'sclera'), 'kind': FIND_KINDS, 'call': BASE_ROWS}
SWEEPS = {('skin.set_tone', 'tone'): tones}


def literal_problems(plan, query=None):
    """Text or number literals in a full plan's call arguments that are not allowed (SHOULD 3)."""
    out = []
    for i, step in enumerate(plan):
        swept = {}
        for c in calls_of(step):
            for k, v in c.kw.items():
                if (c.name, k) in SWEEPS and isinstance(v, str):
                    swept.setdefault((c.name, k), []).append(v)
        for key, vals in swept.items():
            if vals != SWEEPS[key]():
                out.append(f'step {i}: {key[0]}.{key[1]} literals {vals} are not the full api enum sweep')
        for c in calls_of(step):
            for k, v in c.kw.items():
                if (c.name, k) in SWEEPS and isinstance(v, str):
                    continue
                if c.name == 'find' and k == 'query':
                    if not isinstance(v, str) or (query is not None and v != query):
                        out.append(f'step {i}: find query {v!r} is not the task\'s light words {query!r}')
                    continue
                if isinstance(v, (str, list)):
                    if v not in LITERALS.get(k, ()):
                        out.append(f'step {i}: {c.name}({k}={v!r}): a literal that is not a protocol value')
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    out.append(f'step {i}: {c.name}({k}={v!r}): a bare number (a K, a Lit or a print only)')
    return out


def _children(x):
    """The value nodes directly under x (an Expr, Abs, Clip, Mod, Str, Word, Int, At, list or If; Ref, K, Lit and
    ArgMin are leaves). An At's str base is a variable name, not a literal, so it is not a child."""
    if isinstance(x, Expr):
        return [x.a, x.b]
    if isinstance(x, Mod):
        return [x.x, x.m]
    if isinstance(x, (Abs, Clip, Str, Word, Int)):
        return [x.x]
    if isinstance(x, NoReading) or x is None:
        return []
    if isinstance(x, At):
        return ([] if isinstance(x.base, str) else [x.base]) + list(x.path)
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, If):
        return [x.lhs, x.rhs]
    return []


def _values(step):
    """(where, value, top) of every value a step writes: each Assign value, each If's two sides and every call
    argument (top = True for a call argument or an item of a list argument: literal_problems' rules hold there; the
    top-level text literals are skipped here)."""
    for s in step:
        if isinstance(s, Assign):
            yield s.var, s.value, False
        elif isinstance(s, If):
            yield 'if', s.lhs, False
            yield 'if', s.rhs, False
    for c in calls_of(step):
        for k, v in c.kw.items():
            if isinstance(v, (list, tuple)):
                for y in v:
                    if not isinstance(y, str):
                        yield f'{c.name}({k})', y, True
            elif not isinstance(v, str):
                yield f'{c.name}({k})', v, True


def _is_int(p):
    return isinstance(p, int) and not isinstance(p, bool)


def render_handles(plan):
    """The variables a render Call assigns (image handle lists): with h, the only names a Ref may index by position
    (fix1d, N-a rule 2)."""
    return {c.assign for step in plan for c in calls_of(step) if c.name == 'render' and c.assign}


def nested_literal_problems(plan, nh=None):
    """S4 of the fix1b check and N-a of the fix1c check (fix1d). In every value a step writes:
      - no text literal below the top level of an argument (in an Assign, an At base, a Str / Word / Int, an Expr),
        except an At base that is one full api enum sweep (the tone pick);
      - no bare int or float below the top level (N-a rule 3: an Expr operand, an Assign or If value, a list item
        of an Assign): a number comes from K, Lit or Given only. Path items of a Ref or an At are indexes, not values:
        the index rules below govern them;
      - every index into the find listing 'h', by At('h', ...) or Ref('h', ...) alike, is either the trials' own
        position (ints 0..nh-1, each once, in the one trials step) or an ArgMin, with the id column 0 after it;
      - every other At (a sweep, a list of trial Refs, a variable) takes an ArgMin first, then str keys only (N-a
        rule 1: a positional pick is a hidden choice, aliased or not); an At over a sweep takes the ArgMin alone;
      - a Ref indexes by an int only into a render handle (N-a rule 2)."""
    out = []
    sweeps = [list(f()) for f in SWEEPS.values()]
    handles = render_handles(plan)
    trial_steps = []
    for i, step in enumerate(plan):
        ints = []
        stack = list(_values(step))
        while stack:
            where, x, top = stack.pop()
            if isinstance(x, str):
                out.append(f'step {i}: {where}: a nested text literal {x!r}')
                continue
            if isinstance(x, (int, float)) and not top:
                out.append(f'step {i}: {where}: a nested bare number {x!r} (a number is a K, a Lit or a Given)')
                continue
            if isinstance(x, (At, Ref)) and (x.base if isinstance(x, At) else x.var) == 'h':
                first, rest = (x.path[0] if x.path else None), list(x.path[1:])
                if _is_int(first):
                    ints.append(first)
                elif not (isinstance(x, At) and isinstance(first, ArgMin)):
                    out.append(f'step {i}: {where}: an index into h that is not a trial position or an ArgMin')
                if rest != [0]:
                    out.append(f'step {i}: {where}: h[...] must take the id column 0, not {rest!r}')
                continue
            if isinstance(x, At):
                sweep = isinstance(x.base, (list, tuple)) and all(isinstance(y, str) for y in x.base)
                if sweep and list(x.base) not in sweeps:
                    out.append(f'step {i}: {where}: an At over text literals {x.base!r} that is not a full api sweep')
                path = list(x.path)
                if not (path and isinstance(path[0], ArgMin) and all(isinstance(p, str) for p in path[1:])
                        and not (sweep and len(path) > 1)):
                    out.append(f'step {i}: {where}: an At not on h takes an ArgMin first, then str keys only'
                               f'{" (a sweep: the ArgMin alone)" if sweep else ""}')
                if not sweep and not isinstance(x.base, str):
                    stack.append((where, x.base, False))
                continue
            if isinstance(x, Ref):
                if any(_is_int(p) for p in x.path) and x.var not in handles:
                    out.append(f'step {i}: {where}: Ref {x.var!r} indexed by position (only a render handle or h)')
                continue
            stack += [(where, y, False) for y in _children(x)]
        if ints:
            trial_steps.append(i)
            if sorted(ints) != list(range(len(ints))):
                out.append(f'step {i}: h indices {sorted(ints)} are not the trial positions 0..n-1')
            if nh is not None and len(ints) != nh:
                out.append(f'step {i}: {len(ints)} indexed trials, not the {nh} the listing allows')
    if len(trial_steps) > 1:
        out.append(f'h is indexed by position in steps {trial_steps}: only the trials step may')
    return out


def unit_problems(plan):
    """N3 of the fix1b check: a K('unit: ...') is a modulus or the half-turn of the fold, never a step size: it may
    stand only as a Mod's modulus, as the + operand of the Expr a Mod reduces, or as the - operand after a Mod."""
    out = []
    for i, step in enumerate(plan):
        stack = [(w, v, None, None) for w, v, _ in _values(step)]
        while stack:
            where, x, parent, grand = stack.pop()
            if isinstance(x, K) and x.kind == 'unit':
                modulus = isinstance(parent, Mod) and x is parent.m
                shift = (isinstance(parent, Expr) and parent.op == '+' and x is parent.b and isinstance(grand, Mod)
                         and parent is grand.x)
                unshift = isinstance(parent, Expr) and parent.op == '-' and x is parent.b and isinstance(parent.a, Mod)
                if not (modulus or shift or unshift):
                    out.append(f'step {i}: {where}: {x.name!r} is used outside a modulus or the fold')
                continue
            stack += [(where, y, x, parent) for y in _children(x)]
    return out


def truth_plan_problems(plan, absent=()):
    """The checks of a truth plan (R3b): the op scope, no read of an absent reading, the budget and the turn cap. The
    no-Given, literal and unit rules do not apply: its values are the target's true ones by design."""
    out = scope_problems(plan) + absent_problems(plan, absent)
    u = sum(units_of(s) for s in plan)
    if u > BUDGET:
        out.append(f'the plan spends {u} render units, over the budget {BUDGET}')
    if len([s for s in plan if s]) + 1 > TURN_CAP_FULL:
        out.append('over the turn cap')
    return out


def plan_problems(plan, query=None, nh=None, absent=()):
    """The static checks every full plan passes before a cell is written: R3a scope (with the full-plan refusals),
    C5 (oracle_cells), no Given, the literal rules (top level and nested, the h indices), the unit rule, no read of
    an absent reading, budget and turn cap."""
    looks = plan[LOOKS] if len(plan) == len(PHASES) else []       # R3b: the looks step copies true values (Given,
    probs = [f'step {LOOKS}: {c.name}: not a looks row' for c in calls_of(looks) if c.name not in LOOKS_OPS]
    plan = [([] if i == LOOKS and len(plan) == len(PHASES) else s) for i, s in enumerate(plan)]   # text literals)
    out = probs + scope_problems(plan) + absent_problems(plan, absent)
    out += [f'step {i}: {c.name}: {FULL_REFUSED[c.name]}' for i, step in enumerate(plan) for c in calls_of(step)
            if c.name in FULL_REFUSED]
    out += c5_problems(plan) + given_problems(plan) + literal_problems(plan, query)
    out += nested_literal_problems(plan, nh) + unit_problems(plan)
    u = sum(units_of(s) for s in plan)
    if u > BUDGET:
        out.append(f'the plan spends {u} render units, over the budget {BUDGET}')
    if len(plan) + 1 > TURN_CAP_FULL:
        out.append(f'{len(plan) + 1} turns, over the cap {TURN_CAP_FULL}')
    return out


# ------------------------------------------------------------------------------------------------ reading tool text
# A feature row: `<feature>: ... target_mm=...` (P13's per-feature line) or `'<feature>': {... 'target_mm': ...}`
# (a dict print), target_mm in the same line and brace group. A note line that names a feature does not count.
_FEAT_RE = {f: re.compile(r'(?:^|[\s{,(])[\'"]?' + f + r'[\'"]?\s*[:=]\s*\{?[^\n{}]*\btarget_mm\b', re.M)
            for f in FACE_FEATURES}
_LISTED_RE = re.compile(r'^\s*[\'"]?' + LISTED + r'[\'"]?\s+(\d+)\s*$', re.M)


_ABSENT_RE = re.compile(r'^' + NOT_MEASURED + r' ([A-Za-z_]\w*)\s*$', re.M)


def not_measured(text):
    """The variables a cell's Try statements printed as `not_measured <var>` (the measure refused the image)."""
    return tuple(dict.fromkeys(_ABSENT_RE.findall(text or '')))


def listed_count(text):
    """The listing length the camera cell printed (`listed <n>`), or None."""
    m = _LISTED_RE.findall(text or '')
    return int(m[-1]) if m else None


# The table form (P13, 16 Nov: every R3a face, since fit_measured refuses it and the value has no fit_args row, so
# the rows are uniform): proto measure_text prints a header
#   '<head>: d[name][key]; numbers: <column> <column> ...[; flags shown when True: <flag> ...]'
# then one '<name>: <value> <value> ...[ <flag> ...]' row per feature: the values in the header's column order (every
# non-bool key is listed under 'numbers:', so 'form' holds a word), then the True flags by name in header order.
_TABLE_HEAD_RE = re.compile(r'^.*?: d\[name\]\[key\]; numbers: ([^;\n]*?)'
                            r'(?:; flags shown when True: ([^;\n]*?))?[ \t]*$')
_TABLE_ROW_RE = re.compile(r'^([A-Za-z_]\w*): (.*)$')
_NUMBER_TOKEN_RE = re.compile(r'^[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$')
TABLE_NUMBERS = ('target_mm', 'se_mm', 'current_mm')     # the columns the face step reads: numbers or no feature row


def table_number(token):
    """A table cell as a finite float (an integer prints without a point: 30), else None ('None', 'nan', a word)."""
    if not _NUMBER_TOKEN_RE.match(token):
        return None
    x = float(token)
    return x if math.isfinite(x) else None


def table_rows(text):
    """The table form's rows under every header that names target_mm: ({name: {column: value}}, problems). A
    TABLE_NUMBERS column holds a float or None (not a number); any other column holds its token; a True flag shows
    as {flag: True}. The rows are the lines right after the header shaped '<name>: ...'; the first other line ends
    them. Fail closed (problems, and no rows at all): a header without rows or with a repeated column, a row whose
    value count is not the header's column count (the True flags aside), or a row name given twice."""
    lines = (text or '').split('\n')
    rows, probs = {}, []
    for i, line in enumerate(lines):
        m = _TABLE_HEAD_RE.match(line)
        if not m:
            continue
        cols, flags = m.group(1).split(), (m.group(2) or '').split()
        if 'target_mm' not in cols:
            continue                                    # not a compare_shape table: no feature row from it
        if len(set(cols)) != len(cols) or set(cols) & set(flags):
            probs.append(f'table header {m.group(1)!r}: a column is named twice')
            continue
        n_rows = 0
        for row in lines[i + 1:]:
            r = _TABLE_ROW_RE.match(row)
            if not r:
                break
            n_rows += 1
            name, toks = r.group(1), r.group(2).split()
            vals, tail = toks[:len(cols)], toks[len(cols):]
            it = iter(flags)
            if len(vals) != len(cols) or not all(t in it for t in tail):
                probs.append(f'{name}: {len(toks)} values for the {len(cols)} columns {" ".join(cols)}')
                continue
            if name in rows:
                probs.append(f'{name}: two rows')
                continue
            row_d = dict(zip(cols, vals))
            rows[name] = dict({c: (table_number(v) if c in TABLE_NUMBERS else v) for c, v in row_d.items()},
                              **{t: True for t in tail})
        if not n_rows:
            probs.append(f'table header {m.group(1)!r}: no rows under it')
    return ({}, probs) if probs else (rows, [])


def feature_rows(text):
    """(the FACE_FEATURES a printed compare_shape result shows as feature rows, why none). Two print forms (proto
    measure_text, P13 16 Nov):
      key=value  'jaw_width: target_mm=29.35 se_mm=4.9 current_mm=30 form=pair' (where a fit is served: the value has
                 a fit_args row, so the rows are not uniform): a row with target_mm on its line (_FEAT_RE, as before);
      table      the header '...: d[name][key]; numbers: target_mm se_mm current_mm form', then
                 'jaw_width: 29.35 4.9 30 pair' (every R3a face): table_rows, mapped by the header's column order; a
                 row is a feature row when every TABLE_NUMBERS column it has is a number.
    Fail closed (no feature row: the no_feature_row path): both forms in one text, or any table_rows problem."""
    text = text or ''
    kv = tuple(f for f in FACE_FEATURES if _FEAT_RE[f].search(text))
    heads = [m for m in map(_TABLE_HEAD_RE.match, text.split('\n')) if m and 'target_mm' in m.group(1).split()]
    if kv and heads:
        return (), ['mixed print forms: key=value feature rows and a table header in one result']
    if not heads:
        return kv, ([] if kv else ['no key=value feature row and no table header with target_mm'])
    rows, probs = table_rows(text)
    if probs:
        return (), probs
    got = tuple(f for f in FACE_FEATURES       # table_rows reads only tables with a target_mm column
                if f in rows and all(rows[f][c] is not None for c in TABLE_NUMBERS if c in rows[f]))
    return got, ([] if got else ['no table row with numbers in its target_mm, se_mm and current_mm columns'])


def printed_features(text):
    """The FACE_FEATURES a printed compare_shape result shows as feature rows (feature_rows: the key=value form or
    the table form; none if they mix or the table is malformed). If P13 or measure_text changes either form, these
    parsers change first."""
    return feature_rows(text)[0]


# ------------------------------------------------------------------------------------------------ the policy
def frozen_mode():
    """True when r2_inputs runs in frozen mode (after the C18 freeze: records may be kept)."""
    return INP.summary().get('mode') == 'frozen'


class OraclePolicy:
    """The oracle as the step API's model: next_turn(last) returns the raw assistant text of the next turn
    (render_calls markup: one python(code) cell, or submit), or None when the episode is over.
    last: {'ok': bool, 'text': str} of the previous turn's tool result (None before the first turn).
    task: the task content the model sees (its light words give the find query). close(last, stop) settles the
    status after the episode stops: the submit's result, or the stop (turn cap) without one."""

    def __init__(self, task, frozen=None, looks=None, truth=None, slip=None):
        self.frozen = frozen_mode() if frozen is None else bool(frozen)
        self.looks = [(str(n), dict(kw)) for n, kw in (looks or ())]     # R3b: the target's hair and iris rows
        looks_step(self.looks)
        self.truth = check_truth(truth)                       # R3b: the target's camera, env and skin rows, or None
        # R3b: one wrong step and its repair (None: a straight build); the plan is built from the wrong rows
        self.slip, self.truth, self.looks = check_slip(slip, self.truth, self.looks)
        self.fixed = self.slip is None
        probs = TB.problems(frozen=self.frozen)
        if probs:
            raise RuntimeError('oracle_r2 refuses: ' + '; '.join(probs))
        self.query = light_query(task)
        if self.query not in norm(task_text(task)):
            raise ValueError(f'the light query {self.query!r} is not in the task text')
        if self.truth is not None:
            static = truth_plan_problems(full_plan(self.query, looks=self.looks, truth=self.truth))
        else:
            static = plan_problems(full_plan(self.query), self.query, TOP_K)
        if static:
            raise RuntimeError('oracle_r2 plan problems: ' + '; '.join(static))
        self.steps = full_plan(self.query, truth=self.truth)[:2]   # the rest is built from the printed listing and rows
        self.i, self.retried, self.status, self.units, self.why = 0, False, 'running', 0.0, None
        self.cells, self.features, self.pending, self.nh = [], None, None, None
        self.submit_ok, self.absent = None, []
        self.log = []                                         # {'step', 'phase', 'retry', 'units'}

    def _emit_step(self, i, retry=False):
        step = self.steps[i]
        u = units_of(step)
        if self.units + u > BUDGET:
            return self._fail(f'step {i} ({PHASES[i]}) needs {u} units; {self.units} of {BUDGET} spent')
        self.units += u
        code = format_step(step)
        self.cells.append(code)
        self.pending = i
        self.log.append({'step': i, 'phase': PHASES[i], 'retry': retry, 'units': u})
        return render_calls([{'name': 'python', 'args': {'code': code}}])

    def _plan(self):
        whole = full_plan(self.query, self.nh or TOP_K, self.features or FACE_FEATURES, self.absent, self.looks,
                          self.truth)
        if self.slip and self.slip['part'] == 'looks' and whole[LOOKS]:
            whole[LOOKS] = whole[LOOKS] + slip_look()
        return whole

    def _emit_fix(self, i):
        step = slip_fix_step(self.slip)
        u = units_of(step)
        if self.units + u > BUDGET:
            return self._fail(f'the repair of step {i} needs {u} units; {self.units} of {BUDGET} spent')
        self.units += u
        code = format_step(step)
        self.cells.append(code)
        self.pending, self.fixed = ('fix', i), True
        self.log.append({'step': i, 'phase': PHASES[i] + '_fix', 'retry': False, 'units': u})
        return render_calls([{'name': 'python', 'args': {'code': code}}])

    def _submit(self):
        self.pending = 'submit'
        return render_calls([{'name': 'submit', 'args': {}}])

    def _fail(self, why):
        self.status, self.why = 'oracle_failed', why
        return self._submit()

    def _settle_submit(self, last):
        """MUST 1: the submit's own result decides; a refusal or failed rebuild is oracle_failed."""
        self.pending = None
        self.submit_ok = bool((last or {}).get('ok'))
        if self.status == 'running':
            if self.submit_ok:
                self.status = 'done'
            else:
                self.status, self.why = 'oracle_failed', f'submit refused: {str((last or {}).get("text"))[:200]}'

    def next_turn(self, last=None):
        if self.pending == 'submit':
            self._settle_submit(last)
            return None
        if self.status != 'running':
            return None
        if isinstance(self.pending, tuple):                   # the repair cell's result
            if not (last or {}).get('ok'):
                return self._fail(f'the repair of step {self.pending[1]} failed')
            self.pending = None
        elif self.pending is not None:
            i = self.pending
            if not (last or {}).get('ok'):
                row = missing_start_row((last or {}).get('text'))
                if row:                              # deterministic: no retry, never a guessed base (13:0x, 15:1x)
                    return self._fail(f'start row missing: {row} (doc.get refused; R3a starts set it)')
                if self.retried:
                    return self._fail(f'step {i} ({PHASES[i]}) failed twice')
                self.retried = True
                return self._emit_step(i, retry=True)
            self.retried = False
            text = (last or {}).get('text', '')
            made = {c.assign for s_ in self.steps[i] if isinstance(s_, Try) for c in [s_.call]}
            self.absent += [v for v in not_measured(text) if v in made and v not in self.absent]
            if PHASES[i] == 'camera' and self.truth is None:
                n = listed_count(text)
                if not n:
                    return self._fail(f'find listed {n} HDRIs')
                self.nh = env_trials(n, self.absent)
            if PHASES[i] == 'face_measure':
                self.features, why = feature_rows(text)
                if not self.features and self.truth is not None and self.truth.get('face'):
                    self.features = []               # R3b: the fitted face rows need no reading
                elif not self.features:
                    return self._fail('compare_shape printed no feature row the oracle reads (MUST 2: no zero-edit '
                                      'episode): ' + '; '.join(why)[:300])
            self.i = i + 1
            if 1 < self.i < len(PHASES):             # the next step, from what was printed so far
                whole = self._plan()
                self.steps = self.steps[:self.i] + [whole[self.i]]
                while self.i < len(PHASES) - 1 and not whole[self.i]:    # a phase with nothing to do: no empty cell
                    self.i += 1
                    self.steps.append(whole[self.i])
                if self.truth is not None:
                    probs = truth_plan_problems(self.steps + whole[self.i + 1:], self.absent)
                elif self.features is not None:      # from the face rows on, the rest of the plan is fixed: check it
                    probs = plan_problems(self.steps + whole[self.i + 1:], self.query, self.nh, self.absent)
                else:
                    probs = absent_problems(self.steps, self.absent)
                if probs:
                    return self._fail('; '.join(probs))
            if not self.fixed and PHASES[i] == SLIP_PHASE[self.slip['part']]:
                return self._emit_fix(i)                     # the fault was in this step's picture: repair it now
        if self.i >= len(PHASES):
            return self._submit()
        return self._emit_step(self.i)

    def close(self, last=None, stop=None):
        """After the episode stops: settle a pending submit with its result; any other stop (the turn cap, a stop
        without a submit) is oracle_failed."""
        if self.pending == 'submit':
            self._settle_submit(last)
        elif self.status == 'running':
            self.status, self.why = 'oracle_failed', f'stopped without a submit ({stop})'

    def info(self):
        return {'oracle': VERSION, 'status': self.status, 'why': self.why, 'fail_kind': fail_kind(self.why),
                'units': self.units,
                'trials': {'hdri': self.nh, 'tone': len(tones())}, 'light_query': self.query,
                'not_measured': list(self.absent),
                'features_printed': list(self.features) if self.features is not None else None,
                'cells': len(self.cells), 'steps': list(self.log),
                'n_retries': sum(1 for s in self.log if s['retry']), 'submit_ok': self.submit_ok,
                'tables_standin': TB.STANDIN, 'frozen': self.frozen, 'truth': self.truth is not None,
                # R3b: the wrong step's cell number (0-based; a trainer may give that one cell no loss) and its repair
                'slip': None if self.slip is None else dict(
                    {k: self.slip[k] for k in ('part', 'call', 'arg', 'wrong')},
                    cell=next((k for k, s_ in enumerate(self.log) if s_['phase'] == SLIP_PHASE[self.slip['part']]
                               and not s_['retry']), None),
                    fixed=any(s_['phase'].endswith('_fix') for s_ in self.log))}


# ------------------------------------------------------------------------------------------------ R3b reactive builds
# 22 Nov 2026 (the coordinator's order after the second model's live tests: it copied fixed steps well, filled stock
# numbers for what no photo shows, and submitted with gaps printed). A reactive build acts on what it prints:
#   look     the reference's pose; the skin look-up (find kind 'skin' with the levels the photo shows); the place
#            look-up when the capture notes give the place in words only
#   shot     the camera and the light from the task's capture notes (the yaw from the pose reading), one picture
#   looks    hair and eye rows (no hair seed: it only moves strands), one picture
#   skin     the skin rows, a match picture, the cheek colour gap; while the gap is over SKIN_GATE (at most
#            SKIN_ROUNDS times): a fix cell computed from the printed gap (tone offsets, or one tone class when the
#            offsets cannot reach), a picture and the gap again
#   face     a match picture and the shape table; an edit cell for every feature whose printed gap is over FACE_GATE
#            standard errors (delta = target - current, written as that expression) plus the fitted values of the
#            features the table does not report, then a picture, the table and the cheek gap again; if a gap is still
#            over the gate, one more fix cell (face and tone offsets) and a last reading; then submit
# A fix cell is written only after a result that printed its gap, and every number in it comes from that result.
# The hair is on before the skin and face readings: the box records of 21 Nov show the cheek gap of TRUE skin values
# over 2 in 28 % of bald renders (to 17.9) and in 11 % with the hair on (median 0.64).
SKIN_GATE = 2.0                       # de2000 of the cheeks over which the skin is fixed
FIX_ROUNDS = 3                        # skin fix cells after the face edits (two tone classes and the offsets at most)
HAIR_NO_READ = ('twa_4c', 'fade_4c')
HAIR_READ_VAR = 'hr'                  # fit.4: measure.hair's result on the main photo (its texture word)
HAIR_WORDS = ('tight-crop', 'tight-longer', 'loose')    # fit.5: the read words of a head with hair (prim/hair READ_WORDS)
HAIR_READS = HAIR_WORDS + ('none',)
_HAIR_READ_RE = re.compile(r'^hair ' + FRONT_REF + r': texture=(tight-crop|tight-longer|loose|none)(?![\w-])', re.M)
OFFSET_MIN_EFFECT = 0.5               # an offset fix that would move the cheeks by less than this (L* + b*) is not written
TONE_STEP_DL = 6.5                    # |dL| over which the tone goes one class (a class is 11-16 L* on the maps; the
#                                       offsets reach +-2.7). First laptop builds, 22 Nov: a true skin read 4.1 and a
#                                       rule on the needed offset stepped the class and made it 7.8
# The rows of the printed shape table the edits follow. On 232 box builds of 21 Nov (first table against the values
# fitted to the true mesh): chin_height corr 0.84 / same sign 99 %, philtrum_length 0.59 / 96 %, upper_lip_height
# 0.76 / 91 %, lower_lip_height 0.81 / 96 %, each with a slope of 0.3-0.56 (so: half the gap). The other six rows do
# not predict the true edit (jaw_width, nose_length, eye_width, eye_height, brow_height: corr -0.19..0.20, nose and
# brow with the opposite sign in 88 %; eye_spacing: slope 0.11); they take the fitted values, as the features the
# table does not hold. Two of the first three laptop builds that followed all ten rows ended in the face guards.
HAIR_MEASURE = True                   # R3b: the looks cell prints the hair's colour gap against ref1 (compare_colour hair)
FACE_MEASURED = ('chin_height', 'philtrum_length', 'upper_lip_height', 'lower_lip_height')
FACE_STEP = 0.5                       # the share of a printed gap the one edit of a row takes
FACE_GATE = 1.0                       # x the printed se_mm: the rows edited. ONE edit per row and no second table: on
#                                       the 232 box builds half the gap at 1 se left the four rows 1.03 mm off the
#                                       fitted edit (2.32 with no edit); a second half step made it 1.22-1.46
FACE_DROPS = 3                        # edits the face guards may refuse in one cell (each is left out and the cell redone)
_REFUSED_EDIT_RE = re.compile(r'line \d+:\s+cg\.face\.adjust_(\w+)\(')
# fit.1 (the fitter round): the full-shape face (entry face: fit)
SHAPE_OP = 'face.set_shape'
FIT_VAR = 'f'
FIT_PCT_MAX = 4.0                     # a later photo the fit printed further off than this (% of the eye distance) is
#                                       left out of one refit (a bad look at it: the main photo always stays)
READ_BLEND = 0.5                      # the read-out's second opinion: half its gap from the fit's own reading (the
#                                       fitter gate's mean blend, 29 Nov: 1.39 vs 1.51 mm on the 124 dev and eval
#                                       people with a read-out)
_TURNED_RE = re.compile(r'face_fit: (?:(ref\d+) is turned too far|no face was found reliably in (ref\d+))')
_FIT_PHOTO_RE = re.compile(r'^photo\d: image=(\S+) yaw_deg=(\S+) expression=(\S+) fit_pct=(\S+) mouth_pct=(\S+)', re.M)
_FIT_MM_RE = re.compile(r'(\w+)=(-?[0-9.]+)')
# fit.3: face_fit's plain line per photo (proto/server.py fit_note): "ref1: at rest, held at rest" or "ref2: shows an
# expression (a smile; fitted as laugh), mouth left out"
_FIT_READ_RE = re.compile(r'^(ref\d+): (at rest|shows an expression)(?: \([^)]*\))?, (held at rest|mouth left out|'
                          r'mouth used)', re.M)


def _num_or_none(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None
REACTIVE_PHASES = ('look', 'look_place', 'shot', 'looks', 'skin', 'face_measure', 'face_measure2', 'face_seen',
                   'face_edit', 'fix', 'expr', 'place_turn', 'place_next', 'last_look')
_COLOUR_RE = re.compile(r'^compare_colour \S+ vs \S+: de2000=([-\d.]+) dL=([-\d.]+) da=([-\d.]+) db=([-\d.]+)', re.M)
_SKIN_ROW_RE = re.compile(r'^(skin_(\d{3})): index \d+: wrinkles (\w+), stubble (\w+), marks (\w+) ', re.M)
_SKIN_HEAD_RE = re.compile(r'^skin: \d+ indices have wrinkles (\w+), stubble (\w+), marks (\w+) ', re.M)
_SKIN_SHORT_RE = re.compile(r'^skin_(\d{3}): index \d+: wrinkle_abs ', re.M)
_HDRI_ROW_RE = re.compile(r'^(\S+): [^\n]* HDRI \(env\.set_hdri\)\s*$', re.M)
_POSE_RE = re.compile(r'^camera_pose \S+: yaw_deg=(\S+) ', re.M)
# Round A: a real photo comes with fewer facts, and a measure may refuse it for a real reason. The
# oracle entry of a Round A build carries 'round_a': True and
#   unknown     the capture facts its notes leave out (notes_r3b.UNKNOWN): 'framing' (set from the pose measure's
#               reading of ref1), 'lens' (not set), 'light' (no lamp row of the notes: the key side is measured on
#               ref1 and one light is put there; the colour compares refuse such a photo), 'pitch' (Round B: set
#               from the pose measure's pitch_deg of ref1; where that is None the camera's own pitch stays)
#   place       'kind' besides 'given' and 'words': the place is not noted, any place of the kind the photo shows
#               will do; place_kind is that kind as a listing prints it, place_seed the seed of the pick among the
#               listed places of the kind (never the first by habit), on a drawn later page in PLACE_PAGE_SHARE
#   shape_ref   a second photo with the mouth at rest and within the shape measure's yaw limit, or None: where the
#               main photo gives no face row, the rows are measured there; with neither, they are not edited
#   face        'readout' (Round B): the face edits are the rows measure.face_points prints for the main photo; where
#               it refuses that photo, for the first of face_refs (the build's later photos, in order: ['ref2', ...])
#               it answers; with no row, no control is edited
# A measure that refused is not asked again on the same photo, and no fix is written from a reading that is missing.
ROUND_A_UNKNOWN = ('framing', 'lens', 'light', 'pitch')
ROUND_A_LIGHT_ROWS = ('env.add_light', 'camera.set_white_balance', 'camera.set_ev_offset')
KEY_LIGHT = ('softbox', 20.0)         # the one light of a build whose notes give no lamp: kind, watts (the rest default)
# 25 Nov, the full run's first 147 builds: at 100 W the builds showed about twice the photo's side contrast (0.96 stops
# against 0.52 where the true record holds lamps, 2.05 against 1.00 where the place alone lights the face) and a frame
# 0.6 to 1.5 stops darker; 20 W is the value at which the two groups' expected errors balance (the rule is unchanged).
PLACE_PAGE_SHARE = 0.5                # 'kind' builds that read one later page of a long place listing before picking
FRAMING_KEYS = ('face_frac', 'face_y', 'offset_x')
# Round A, a place that was not noted (24 Nov, after the ten laptop builds: a seeded pick alone gave light unlike the
# photo's in 3 of 3): the build's own view is measured against the photo with the light measure. A key light on
# another side: the place is turned by the difference of the two key directions. One read as a key light and the
# other not: another listed place of that kind, at most PLACE_TRIES more.
PLACE_TRIES = 2
# rb.2 (the rehearsal: 9 of 18 such builds ended with light unlike the photo's). The other places are every
# listed place of the kind, over the first listing and a later page read. Where the photo's refusal is the 'little
# direct light' one (the key behind the head, or flat light) and the own view reads a key: the place is turned half
# round first. Against a photo with no key reading, an own-view key whose key_fill_ratio is within KEY_NEAR times the
# measure's floor for its azimuth (KEY_FLOOR: light.py's RATIO_MIN up to BACK_AZ_DEG, RATIO_CLEAR beyond) agrees:
# the measure itself would refuse it a little lower. Turns and other places together: at most PLACE_MOVES a build
# (a move is one cell, about 550 tokens of the record), and after the last look none once the build has
# PLACE_LAST_CELLS cells (the rehearsal's records: about 6,500 tokens + 520 a cell, the trainer takes 16,000).
PLACE_MOVES = 3
PLACE_LAST_CELLS = 15
PLACE_HALF_TURN = 180.0
KEY_NEAR = 1.25
KEY_FLOOR = (1.5, 3.0, 90.0)           # scene_server/measure/light.py: RATIO_MIN, RATIO_CLEAR, BACK_AZ_DEG
KEY_SIDE_TOL = 40.0                    # two key directions within this many degrees are on the same side
# Round B: the light measure answers more photos: a weaker key in front (azimuth and ratio), and where no
# one key fits, the side of the brighter cheek alone (key_az_deg None, key_side left / right: the subject's, as the
# azimuth's sign). A side-only reading stands for a light KEY_SIDE_AZ to that side; a key within KEY_FRONT of the
# front is on neither side.
KEY_SIDE_AZ = 45.0
KEY_FRONT = 15.0
LIGHT_SOFT = ('does not fit one key light', 'little direct light')      # the light measure's two "no one key" texts
LIGHT_BEHIND = LIGHT_SOFT[1]           # ... the one that says the key is behind the head (or the light is flat)
EXPR_REST_SAY = 'The main photo shows the face at rest.'     # rb.2: before expr.reset in the last look (expr_reset)
PLACE_SAY = {'turn': 'The key light is on another side than in the photo.',
             'behind': 'In the photo the key light is behind the head; here it is in front.',
             'harder': 'The light here is harder than in the photo.',
             'only': 'The light here is harder than in the photo, and no other place of the kind is listed.',
             'softer': 'The light here is softer than in the photo.'}
_LIGHT_ROW_RE = re.compile(r'^light \S+: key_az_deg=(-?[\d.]+|None) (?:[^\n]*?key_fill_ratio=([\d.]+|None))?'
                           r'(?:[^\n]*? key_side=(\w+))?', re.M)
LIGHT_NOT_NOTED = 'was not noted'     # the words of the colour compare's refusal of a photo without light notes
_POSE_ROW_RE = re.compile(r'^camera_pose \S+: (.*)$', re.M)
_HDRI_KIND_RE = re.compile(r'^(\S+): (\S+) HDRI \(env\.set_hdri\)\s*$', re.M)
_MORE_RE = re.compile(r'^\.\.\.: (\d+) more; ', re.M)
_SHAPE_REF_RE = re.compile(r'ref[2-9]')


def light_state(text, var):
    """What a cell printed for the light reading it assigned to var: ('key', azimuth, key_fill_ratio or None) when
    the measure read a key light, ('side', 'left' | 'right') when it read the brighter side alone (Round B: key_az_deg
    None), ('soft', 'behind' | 'nokey') when it refused because no one key light lights the face ('behind': the
    LIGHT_BEHIND text, back or flat light; 'nokey': the shading fits no one key), None when the picture gave no
    reading (no face, too few skin pixels, no light line)."""
    text = text or ''
    m = re.search(r'^' + NOT_MEASURED + ' ' + re.escape(var) + r'[ \t]*\n(.*)$', text, re.M)
    if m:                                 # the refusal's own words are the line after it
        return ('soft', 'behind' if LIGHT_BEHIND in m.group(1) else 'nokey') if any(
            w in m.group(1) for w in LIGHT_SOFT) else None
    if var in not_measured(text):
        return None
    m = _LIGHT_ROW_RE.findall(text)
    if not m:
        return None
    az, ratio, side = m[-1]
    if az != 'None':
        return ('key', float(az), float(ratio) if ratio not in ('', 'None') else None)
    return ('side', side) if side in ('left', 'right') else None


def light_side(a):
    """'left' / 'right' of a key or side reading, None of a key within KEY_FRONT of the front and of a soft one."""
    if a is None or a[0] == 'soft':
        return None
    if a[0] == 'side':
        return a[1]
    return None if abs(a[1]) < KEY_FRONT else 'left' if a[1] > 0 else 'right'


def light_az(a, ref):
    """The azimuth a key or side reading stands for, as a cell writes it: the reading's own key_az_deg (ref), or
    KEY_SIDE_AZ to the side read."""
    return ref if a[0] == 'key' else Given(KEY_SIDE_AZ if a[1] == 'left' else -KEY_SIDE_AZ, 'key side')


def key_near(a):
    """A key reading whose key_fill_ratio is within KEY_NEAR times the measure's floor for its azimuth."""
    if a is None or a[0] != 'key' or len(a) < 3 or a[2] is None:
        return False
    return a[2] <= KEY_NEAR * (KEY_FLOOR[0] if abs(a[1]) <= KEY_FLOOR[2] else KEY_FLOOR[1])


def key_back(a):
    """A key reading the measure puts behind the face plane (|key_az_deg| over KEY_FLOOR[2])."""
    return a is not None and a[0] == 'key' and abs(a[1]) > KEY_FLOOR[2]


def light_agree(a, b):
    """Two light_state readings (the photo's first): True, False, or None when one of them is no reading. A photo with
    no key and a view whose key is near none (key_near) agree. A key behind the face plane (key_back) and the
    LIGHT_BEHIND refusal agree, either way round (coordinator, 25 Nov: in both the face is lit softly, with no direct
    key; that the refusal's text also covers flat front light is accepted). Two keys agree within
    KEY_SIDE_TOL of each other. A key and a soft light differ. Round B, with a side-only reading among them: they
    differ only on opposite sides (the same light read in two views gives a side in one and none in the other as
    often as a side in both: 20 against 18 of the held-out pairs, never opposite sides)."""
    if a is None or b is None:
        return None
    if a[0] == 'soft' and key_near(b):                        # rb.2: the photo has no key, the view's is near none
        return True
    if (a == ('soft', 'behind') and key_back(b)) or (b == ('soft', 'behind') and key_back(a)):
        return True
    if a[0] == b[0] == 'key':
        return abs((a[1] - b[1] + 180.0) % 360.0 - 180.0) <= KEY_SIDE_TOL
    if 'soft' in (a[0], b[0]):
        return 'key' not in (a[0], b[0])
    sa, sb = light_side(a), light_side(b)
    return sa is None or sb is None or sa == sb


def pose_reading(text):
    """{key: float | None} of the first camera_pose line a result printed ({} without one)."""
    m = _POSE_ROW_RE.search(text or '')
    out = {}
    for tok in (m.group(1).split() if m else ()):
        k, _, v = tok.partition('=')
        try:
            out[k] = None if v == 'None' else float(v)
        except ValueError:
            return {}
    return out
REACTIVE_SLIPS = (('skin.set_tone', 'tone'), ('skin.set_tone_offset', 'lighter_share'),
                  ('skin.set_tone_offset', 'warmer_share'))


def _slope(arg, key):
    """The table slope of a tone offset, to 2 places (what the fix cell divides the printed gap by)."""
    return Given(round(float(TB.CONSTANTS[f'slope: skin.set_tone_offset.{arg} {key}']), 2), 'slope table')


def skin_levels(text):
    """[(index, (wrinkles, stubble, marks) in lower case)] of a printed find('skin') listing, in its order."""
    out = [(int(m.group(2)), tuple(x.lower() for x in m.group(3, 4, 5))) for m in _SKIN_ROW_RE.finditer(text or '')]
    head = _SKIN_HEAD_RE.search(text or '')
    if head:                      # a whole group: the head line has the levels, each short row an index
        lv = tuple(x.lower() for x in head.groups())
        out += [(int(m.group(1)), lv) for m in _SKIN_SHORT_RE.finditer(text)]
    return out


def skin_query_levels(query):
    """The (wrinkles, stubble, marks) levels a "<level> wrinkles <level> stubble <level> marks" query names."""
    w = str(query).split()
    out = {w[i + 1]: ('none' if w[i] == 'no' else w[i]) for i in range(0, len(w) - 1, 2)}
    if len(w) != 6 or set(out) != {'wrinkles', 'stubble', 'marks'}:
        raise ValueError(f'skin query {query!r}: "<level> wrinkles <level> stubble <level> marks"')
    return (out['wrinkles'], out['stubble'], out['marks'])


def readout_rows(text):
    """{control: edit_mm} of a printed face_points table (Round B: the face controls read from the photo; the header
    names edit_mm first), {} without one or with a row that does not read."""
    lines, out = (text or '').split('\n'), {}
    for i, line in enumerate(lines):
        m = _TABLE_HEAD_RE.match(line)
        cols = m.group(1).split() if m else []
        if cols[:1] != ['edit_mm']:
            continue
        for row in lines[i + 1:]:
            r = _TABLE_ROW_RE.match(row)
            if not r:
                break
            vals = r.group(2).split()
            try:
                out[r.group(1)] = float(vals[cols.index('edit_mm')])
            except (ValueError, IndexError):
                return {}
    return out


def colour_gap(text):
    """{de2000, dL, da, db} of the one compare_colour line a result printed, or None."""
    m = _COLOUR_RE.search(text or '')
    return dict(zip(('de2000', 'dL', 'da', 'db'), map(float, m.groups()))) if m else None


# R3b check-and-fix (22 Nov; the user: the model renders the head, looks at it next to the photos, sees what does not
# match and fixes it). A planted fault: one call of a stage's cell is written wrong (that cell gets no loss), the
# stage's picture shows it, and the NEXT cell says in one sentence what does not match, writes only the right call
# and shows the picture again. A build without a fault has no such cell: the fix never comes without its cause.
FAULT_STAGES = ('shot', 'looks', 'skin', 'face', 'expr')
FAULT_FACE = ('nose_width', 'jaw_width', 'nose_length')     # features the table does not print, seen from the front


def check_faults(faults):
    """[{stage, kind, call, set: {arg: wrong value} | swap: [name, kwargs] | add_mm (face), say}], one per stage."""
    out = []
    for f in faults or ():
        if not (isinstance(f, dict) and f.get('stage') in FAULT_STAGES and isinstance(f.get('call'), str)
                and isinstance(f.get('say'), str) and f['say'].strip() and '<' not in f['say'] and '\n' not in f['say']
                and sum(k in f for k in ('set', 'swap', 'add_mm')) == 1):
            raise ValueError('a planted fault is {stage, kind, call, set | swap | add_mm, say}')
        out.append(dict(f))
    if len({f['stage'] for f in out}) != len(out):
        raise ValueError('one planted fault per stage')
    return out


def check_reactive(oracle):
    """The task list's oracle entry of a reactive build: {looks, truth, plan: 'reactive', skin_query, place: 'given'
    | 'words', place_query (words only), slip (optional: one wrong skin value of the first guess), faults (optional:
    check_faults)}."""
    if not isinstance(oracle, dict) or oracle.get('plan') != 'reactive':
        raise ValueError('not a reactive build')
    truth = check_truth(oracle.get('truth'))
    if truth is None or not truth['face']:
        raise ValueError('a reactive build has the truth rows and the fitted face rows')
    looks = [(str(n), dict(kw)) for n, kw in oracle.get('looks') or ()]
    if any('seed' in kw for n, kw in looks):
        raise ValueError('a reactive build writes no hair seed')
    looks_step(looks)
    skin_query_levels(oracle.get('skin_query'))
    hq = oracle.get('hair_query')                         # fit.3: the hair styles listed before a style is named
    if hq is not None and not (isinstance(hq, str) and hq.strip() and '\n' not in hq
                               and any(n == 'hair.grow_style' for n, _kw in looks)):
        raise ValueError('hair_query is the words a hair style is looked up with (a build that grows a style) or absent')
    hr = oracle.get('hair_read')                          # fit.4: the style grown for each read word
    if hr is not None:
        style = next((kw.get('style') for n, kw in looks if n == 'hair.grow_style'), None)
        want = {'truth'} if style is None else {'truth'} | set(HAIR_WORDS)
        if not (isinstance(hr, dict) and set(hr) == want and hr['truth'] in HAIR_READS
                and (hr['truth'] == 'none') == (style is None)
                and (style is None or (hr[hr['truth']] == style and all(isinstance(hr[w], str) and hr[w]
                                                                        for w in HAIR_WORDS)))
                and (style is None or hq is not None)):
            raise ValueError('hair_read is {truth, tight-crop, tight-longer, loose} (the true class names the true '
                             'style; the build carries hair_query) or {truth: none} without a grown style')
    ra = bool(oracle.get('round_a'))
    places = ('given', 'words', 'kind') if ra else ('given', 'words')
    if oracle.get('place') not in places or (oracle['place'] != 'given') != bool(oracle.get('place_query')):
        raise ValueError('place is given, or words (kind in Round A) with a place_query')
    if oracle['place'] == 'kind' and not (isinstance(oracle.get('place_kind'), str) and oracle['place_kind']
                                          and isinstance(oracle.get('place_seed'), int)):
        raise ValueError('a place that is not noted carries place_kind and place_seed')
    if not ra and any(k in oracle for k in ('unknown', 'shape_ref', 'place_kind', 'place_seed')):
        raise ValueError('unknown, shape_ref, place_kind and place_seed are Round A keys (round_a: True)')
    unknown = oracle.get('unknown') or []
    if not isinstance(unknown, list) or set(unknown) - set(ROUND_A_UNKNOWN) or len(set(unknown)) != len(unknown):
        raise ValueError(f'unknown is a list of {", ".join(ROUND_A_UNKNOWN)}')
    if oracle.get('shape_ref') is not None and not (isinstance(oracle['shape_ref'], str)
                                                     and _SHAPE_REF_RE.fullmatch(oracle['shape_ref'])):
        raise ValueError('shape_ref is a later photo (ref2 ...)')
    if oracle.get('face') not in (None, 'readout', 'fit'):
        raise ValueError('face is readout (Round B: the face edits from measure.face_points\' rows), fit (the full '
                         'shape from measure.face_fit) or absent')
    later = oracle.get('face_refs') or []
    if not (isinstance(later, list) and all(isinstance(r, str) and _SHAPE_REF_RE.fullmatch(r) for r in later)
            and len(set(later)) == len(later)) or (later and oracle.get('face') not in ('readout', 'fit')):
        raise ValueError('face_refs lists the later photos (ref2 ...) of a face: readout or fit build')
    ff = oracle.get('face_fit')
    if ff is not None:
        names = ['ref1'] + list(later)
        if oracle.get('face') != 'fit' or not (isinstance(ff, dict) and set(ff) == {'rest', 'exclude'}) or \
                not all(isinstance(r, str) and r in names for r in ff['rest']) or \
                not all(isinstance(e, str) and e.count(':') == 1 and e.split(':')[0] in names for e in ff['exclude']):
            raise ValueError('face_fit is {rest, exclude} of the photos of a face: fit build (rest: photo names, '
                             'exclude: "<photo>:<region>")')
    if oracle.get('upload') not in (None, True) or (oracle.get('upload') and not (ra and set(unknown) == set(ROUND_A_UNKNOWN))):
        raise ValueError('upload is True (Round A: noted as a real upload, every capture fact not noted) or absent')
    if oracle.get('expr_reset') not in (None, True) or (oracle.get('expr_reset') and not ra):
        raise ValueError('expr_reset is True (Round A: the main photo is at rest, the expression a later photo\'s) or absent')
    slip = oracle.get('slip')
    if slip is not None:
        if not (isinstance(slip, dict) and set(slip) == {'part', 'call', 'arg', 'wrong'} and slip['part'] == 'skin'
                and (slip['call'], slip['arg']) in REACTIVE_SLIPS):
            raise ValueError('a reactive slip is one wrong skin tone or tone offset value')
        if 'light' in unknown:
            raise ValueError('a slip is repaired from the cheeks\' colour gap; without light notes that compare '
                             'refuses (plant the wrong tone as a fault of the skin stage instead)')
        wrong, true = slip_rows(truth['skin'], slip)
        truth, slip = dict(truth, skin=wrong), dict(slip, true=true)
    return truth, looks, slip


class ReactivePolicy:
    """The reactive build as the step API's model (the interface of OraclePolicy: next_turn, close, info)."""

    def __init__(self, oracle, frozen=None):
        self.frozen = frozen_mode() if frozen is None else bool(frozen)
        self.truth, self.looks, self.slip = check_reactive(oracle)
        self.faults, self.planted, self.say = check_faults(oracle.get('faults')), [], None
        self.oracle = oracle
        self.ra, self.unknown = bool(oracle.get('round_a')), tuple(oracle.get('unknown') or ())
        self.readout = oracle.get('face') == 'readout'      # Round B: face edits from the read-out's printed rows
        self.fitmode = oracle.get('face') == 'fit'          # fit.1: the full shape (measure.face_fit, face.set_shape)
        self.read = ()                                      # the controls the read-out's rows set in this build
        # Round A: the colour compare refused this photo; it is not asked again. fit.3: where the notes say the light
        # was not noted, it is never asked (it refuses every such photo; a real upload's notes say so)
        self.colour_off = bool(oracle.get('round_a')) and 'light' in (oracle.get('unknown') or ())
        probs = TB.problems(frozen=self.frozen)
        if probs:
            raise RuntimeError('oracle_r2 refuses: ' + '; '.join(probs))
        self.status, self.units, self.why = 'running', 0.0, None
        self.cells, self.log, self.submit_ok, self.pending = [], [], None, None
        self.retried, self.last_step, self.slip_cell, self.fixed = False, None, None, False
        self.face_fault = None
        self.note = {'skin_gaps': [], 'face_over': [], 'colour_final': None, 'texture': None, 'place': None,
                     'tone_steps': 0}
        if self.ra:
            self.note.update(unknown=list(self.unknown), place_mode=oracle['place'], shape=None, framing=None,
                             key_light=None, key_light_by=None, colour_refused=0, pitch=None)
        self.gen = self._run()
        self.sums, self.last_d, self.dropped = {}, {}, set()  # face feature -> the sum of its written deltas
        self.drops = 0
        self.trace = os.environ.get('CHARGEN_ORACLE_TRACE')   # a file: every cell and its answer (debug)

    # ---- the cells
    def _first(self, part, call):
        return next((dict(kw) for n, kw in self.truth[part] if n == call), None)

    def _try(self, call):
        return Try(call, why=self.ra)

    def _look(self):
        out = [Call('measure.camera_pose', {'image': FRONT_REF}, assign=REF_POSE)]
        if 'light' in self.unknown or self._fit():            # no lamp or no place in the notes: the photo's key light
            out.append(self._try(Call('measure.light', {'image': FRONT_REF}, assign=REF_LIGHT)))
        out.append(Call('find', {'kind': 'skin', 'query': str(self.oracle['skin_query'])}, assign='k'))
        if self.oracle['place'] != 'given':
            out.append(Call('find', {'kind': 'hdri', 'query': str(self.oracle['place_query'])}, assign='h'))
        if self.oracle.get('hair_read') is not None:        # fit.4: the hair texture read; the styles are listed in
            out.append(self._try(Call('measure.hair', {'image': FRONT_REF}, assign=HAIR_READ_VAR)))   # the next cell
        elif self.oracle.get('hair_query'):                 # fit.3: a style name is looked up before it is used
            out.append(Call('find', {'kind': 'hair_style', 'query': str(self.oracle['hair_query'])}, assign='hs'))
        return out

    def _hair_pick(self, text):
        """fit.4: (the hair look-up for the shot cell or None, a failure text or None) from the look cell's answer. The
        read is the word measure.hair printed for the main photo (fit.5: tight-crop, tight-longer, loose or none);
        refused: the fit.3 look-up (the style's group and length: what the photo shows). A read of the true class keeps
        the true style; of another class the entry's style for it (its nearest in length); none on hair, or hair on
        none, fails the build."""
        hr = self.oracle.get('hair_read')
        if hr is None:
            return None, None
        m = _HAIR_READ_RE.search(text or '')
        word, truth = (m.group(1) if m else None), hr['truth']
        self.note['hair_read'] = {'read': word or 'refused', 'truth': truth, 'changed': False}
        if word is None:
            if truth == 'none':
                return None, None
            return Call('find', {'kind': 'hair_style', 'query': str(self.oracle['hair_query'])}, assign='hs'), None
        if (word == 'none') != (truth == 'none'):
            return None, (f'the hair read says {word} on a head ' + ('without hair' if truth == 'none' else
                                                                     'with hair'))
        if word == 'none':
            return None, None
        style = hr[word]
        if word != truth:
            self.note['hair_read']['changed'] = True
            self.looks = [(n, dict(kw, style=style)) if n == 'hair.grow_style' else (n, kw) for n, kw in self.looks]
            # a planted wrong style that is now the grown one would plant nothing: that fault is not planted
            self.faults = [f for f in self.faults if not (f['stage'] == 'looks' and f['call'] == 'hair.grow_style'
                                                          and (f.get('set') or {}).get('style') == style)]
        return Call('find', {'kind': 'hair_style', 'query': Ref(HAIR_READ_VAR, 'texture')}, assign='hs'), None

    def _place_page(self, text):
        """Round A, a place that is not noted: in PLACE_PAGE_SHARE of the builds whose listing says more rows match,
        the cell that reads one later page (drawn from the entry's seed), or None."""
        self.place_rng = random.Random(int(self.oracle['place_seed']))
        m = _MORE_RE.search(text or '')
        n_page = len(_HDRI_KIND_RE.findall(text or ''))
        if not m or not n_page or self.place_rng.random() >= PLACE_PAGE_SHARE:
            return None
        pages = 1 + -(-int(m.group(1)) // n_page)
        return [Call('find', {'kind': 'hdri', 'query': str(self.oracle['place_query']),
                              'page': Given(self.place_rng.randint(2, pages), 'page')}, assign='h2')]

    def _shot(self, text, place_text=None):
        pose = pose_reading(text) if self.ra else {}
        m = _POSE_RE.search(text or '')
        yaw_read = bool(m) and m.group(1) != 'None'
        out = []
        for n, kw in self.truth['camera']:
            if self.ra and n == 'camera.set_lens' and 'lens' in self.unknown:
                continue                                      # not noted and in no picture: the camera's own lens
            if self.ra and n == 'camera.set_framing' and 'framing' in self.unknown:
                read = all(pose.get(k) is not None for k in FRAMING_KEYS)
                self.note['framing'] = 'read' if read else 'default'
                if read:                                      # the framing the pose measure read on the photo
                    out.append(Call(n, {k: Clip(Ref(REF_POSE, k), n, k) for k in FRAMING_KEYS}))
                continue
            kw = {k: _true(v) for k, v in kw.items()}
            if n == 'camera.set_view':                        # the yaw from the pose reading; no roll (its default)
                kw = {k: v for k, v in kw.items() if k == 'pitch_deg'}
                if self.ra and 'pitch' in self.unknown:       # Round B: not noted, so the pose measure's or none
                    read = pose.get('pitch_deg') is not None
                    self.note['pitch'] = 'read' if read else 'default'
                    kw = {'pitch_deg': Clip(Ref(REF_POSE, 'pitch_deg'), n, 'pitch_deg')} if read else {}
                if yaw_read:
                    kw['yaw_deg'] = Clip(Ref(REF_POSE, 'yaw_deg'), 'camera.set_view', 'yaw_deg')
                if self.ra and pose.get('roll_deg') is not None:      # Round A: a photo may be rolled a little
                    kw['roll_deg'] = Clip(Ref(REF_POSE, 'roll_deg'), 'camera.set_view', 'roll_deg')
                if not kw:                                    # nothing noted and nothing read: the view stays
                    continue
            out.append(Call(n, kw))
        dark = 'light' in self.unknown
        for n, kw in self.truth['env']:
            if dark and n in ROUND_A_LIGHT_ROWS:
                continue
            kw = {k: _true(v) for k, v in kw.items()}
            if n == 'env.set_hdri' and self.oracle['place'] == 'words':
                listed = [x for x in _HDRI_ROW_RE.findall(text or '')]
                if not listed:
                    return None
                true = self._first('env', 'env.set_hdri')['hdri_id']
                kw['hdri_id'] = true if true in listed else listed[0]
                self.note['place'] = 'true' if true in listed else 'first'
                if self.ra and (len(listed) != 1 or true not in listed):
                    return None                               # a cue is one that lists the photo's place alone
            if n == 'env.set_hdri' and self.oracle['place'] == 'kind':
                kind = self.oracle['place_kind']              # any listed place of the kind the photo shows
                listed = [i for i, c in _HDRI_KIND_RE.findall(place_text or text or '') if c == kind]
                if not listed:
                    return None
                pick = self.place_rng.choice(listed)                 # of the page read last, as before rb.2
                every = list(dict.fromkeys([i for i, c in _HDRI_KIND_RE.findall(text or '') if c == kind] + listed))
                self.place_listed, self.place_tried, self.place_turned = every, [pick], False
                self.note.update(place_turns=0, place_tries=0, place_light=None)
                kw = {'hdri_id': _true(pick)}                 # its turn and strength were not noted either
                self.note['place'] = 'true' if pick == self._first('env', 'env.set_hdri')['hdri_id'] else 'kind'
            out.append(Call(n, kw))
        if dark:
            st = light_state(text, REF_LIGHT)
            lit = st is not None and st[0] != 'soft'
            self.note['key_light'] = lit
            self.note['key_light_by'] = {'key': 'azimuth', 'side': 'side'}[st[0]] if lit else None
            if lit:                                           # one light on the side the photo's key light is on
                az = Clip(Ref(REF_LIGHT, 'key_az_deg'), 'env.add_light', 'azimuth_deg') if st[0] == 'key' else \
                    light_az(st, None)                        # Round B: the side alone was read
                out.append(Call('env.add_light', {
                    'kind': _true(KEY_LIGHT[0]), 'azimuth_deg': az, 'power_w': Given(KEY_LIGHT[1], 'key light')}))
        return out + self._shot_view('rh')

    def _shot_view(self, r):
        """The picture in the build's own camera and light, and the view's turn read from it (next to ref1's)."""
        out = [Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign=r, show=True),
               self._try(Call('measure.camera_pose', {'image': Ref(r, 0)}, assign='p' + r))]
        if self._fit():                                       # a place that was not noted: its light, next to ref1's
            out.append(self._try(Call('measure.light', {'image': Ref(r, 0)}, assign='l' + r)))
        return out

    def _fit(self):
        return self.ra and self.oracle['place'] == 'kind'

    def _place_fit(self, look, text, r):
        """A place that was not noted: the own view's light against the photo's (PLACE_TRIES' note), after the camera
        cell and again after the last look (the same loop, the same count of places). Each move is one cell with
        its sentence, the own view again and its light. note['place_light']: the last comparison ('agree', 'differ',
        'unread': one of the two pictures gave no reading)."""
        ref = light_state(look, REF_LIGHT)
        true = self._first('env', 'env.set_hdri')['hdri_id']
        last = r == 'rz'
        while True:
            own = light_state(text, 'l' + r)
            ok = light_agree(ref, own)
            self.note['place_light'] = {True: 'agree', False: 'differ', None: 'unread'}[ok]
            if ok is not False:
                return
            k = self.note['place_turns'] + self.note['place_tries']
            if k >= PLACE_MOVES or (last and len(self.cells) >= PLACE_LAST_CELLS):
                return                                        # rb.2: the record stays inside the trainer's length
            behind = ref == ('soft', 'behind') and own[0] == 'key' and not key_back(own)   # 'here it is in front'
            if not self.place_turned and (behind or (ref[0] != 'soft' and own[0] != 'soft')):
                turn = Given(PLACE_HALF_TURN, 'half turn') if behind else \
                    Mod(Expr('-', light_az(ref, Ref(REF_LIGHT, 'key_az_deg')),
                             light_az(own, Ref('l' + r, 'key_az_deg'))),
                        K('unit: degrees per turn'))          # +t moves every direction of the place to azimuth + t
                self.place_turned, r = True, f'rt{k}'
                self.note['place_turns'] += 1
                self.say = PLACE_SAY['behind' if behind else 'turn']
                text = yield 'place_turn', [Call('env.set_hdri', {'hdri_id': _true(self.place_tried[-1]),
                                                                  'rotation_deg': turn})] + self._shot_view(r)
                continue
            rest = [x for x in self.place_listed if x not in self.place_tried]
            if not rest and not self.place_turned and ref[0] == 'soft' and own[0] == 'key':
                # rb.2 (the laptop check's first build): the one listed place of the kind, a key where the photo has
                # none: the place's turn is the only thing left to try, once
                self.place_turned, r = True, f'rt{k}'
                self.note['place_turns'] += 1
                self.say = PLACE_SAY['only']
                text = yield 'place_turn', [Call('env.set_hdri', {
                    'hdri_id': _true(self.place_tried[-1]),
                    'rotation_deg': Given(PLACE_HALF_TURN, 'half turn')})] + self._shot_view(r)
                continue
            if self.note['place_tries'] >= PLACE_TRIES or not rest:
                return
            self.place_turned, r = False, f'rn{k}'
            self.say = PLACE_SAY['turn' if 'soft' not in (ref[0], own[0]) else
                                 'harder' if own[0] == 'key' else 'softer']
            self.place_tried.append(self.place_rng.choice(rest))
            self.note['place_tries'] += 1
            self.note['place'] = 'true' if self.place_tried[-1] == true else 'kind'
            text = yield 'place_next', [Call('env.set_hdri', {'hdri_id': _true(self.place_tried[-1])})
                                        ] + self._shot_view(r)

    def _colour_seen(self, text):
        """Round A: a colour compare that refused the photo because its light was not noted is not asked again."""
        if self.ra and not self.colour_off and LIGHT_NOT_NOTED in (text or '') and \
                any(v[:1] in 'ch' for v in not_measured(text)):
            self.colour_off = True
            self.note['colour_refused'] += 1
        return text

    def _looks(self):
        return looks_step(self.looks) + self._looks_view('rk')

    def _looks_view(self, r):
        """The picture under the reference's camera and light and, on a head with hair, the hair's colour gap."""
        out = [Call('render', {'views': [MATCH], 'tier': 'P1'}, assign=r, show=True)]
        style = next((kw.get('style') for n, kw in self.looks if n == 'hair.grow_style'), None)
        # 22 Nov: no hair colour compare on the two shortest styles (too few hair pixels: not measured in 3 of 5)
        if HAIR_MEASURE and style is not None and style not in HAIR_NO_READ and not self.colour_off:
            out.append(self._try(Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref(r, 0),
                                                                 'region': 'hair'}, assign='h' + r)))
        return out

    # ---- planted faults
    def _fault(self, stage):
        return next((f for f in self.faults if f['stage'] == stage), None)

    def _plant(self, step, f):
        """(the step with the fault's call written wrong, the true call), or (None, None) when the step has no such
        call (a view whose turn was not read keeps its cell)."""
        out, true = [], None
        for c in step:
            if true is None and isinstance(c, Call) and c.name == f['call'] and \
                    all(k in c.kw for k in f.get('set') or ()):
                true = c
                if 'swap' in f:
                    c = Call(f['swap'][0], {k: _true(v) for k, v in f['swap'][1].items()})
                else:
                    c = Call(c.name, dict(c.kw, **{k: _true(v) for k, v in f['set'].items()}))
            out.append(c)
        if any(isinstance(c, Call) and c.name == 'hair.remove' for c in out):
            # 22 Nov: a wrong cell that removes the hair (the planted "hair missing" fault) asks for no hair colour
            # compare: there is no hair to measure, the picture shows it, and the fix cell compares after growing
            out = [c for c in out if not (isinstance(c, Try) and c.call.name == 'measure.compare_colour'
                                          and c.call.kw.get('region') == 'hair')]
        return (out, true) if true is not None else (None, None)

    def _stage(self, phase, stage, step, again):
        """The stage's cell. With a planted fault: the cell with the wrong call, then the fix cell (the sentence, the
        true call, the picture again by again(name)). The stage's last answer text is returned."""
        f = self._fault(stage)
        wrong, true = self._plant(step, f) if f else (None, None)
        if wrong is None:
            return (yield phase, step)
        first = len(self.cells)
        yield phase, wrong
        fix = len(self.cells)
        self.say = f['say']
        text = yield 'fault_fix', [true] + again
        self.planted.append({'stage': stage, 'kind': f.get('kind'), 'call': f['call'],
                             'cells': list(range(first, fix)), 'fix_cell': len(self.cells) - 1})
        return text

    def _colour(self, r, c, tier='P1'):
        return [Call('render', {'views': [MATCH], 'tier': tier}, assign=r, show=True),
                Try(Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref(r, 0), 'region': 'cheeks'},
                         assign=c))]

    def _skin(self, look_text):
        want = skin_query_levels(self.oracle['skin_query'])
        listed = [i for i, lv in skin_levels(look_text) if lv == want]
        if not listed:
            return None
        true = self._first('skin', 'skin.set_texture')['index']
        index = true if true in listed else listed[0]
        self.note['texture'] = 'true' if true in listed else 'first'
        out = []
        for n, kw in self.truth['skin']:
            if n == 'eyes.set_sclera_brightness':             # no measure of it in this build: left at its default
                continue
            kw = dict(kw, index=index) if n == 'skin.set_texture' else kw
            if n == 'skin.set_tone':
                self.tone = kw['tone']
            if n == 'skin.set_tone_offset':
                self.offset = {a: float(kw[a]) for a in OFFSET_ARGS}
            out.append(Call(n, {k: _true(v) for k, v in kw.items()}))
        return out + [Call('render', {'views': [MATCH], 'tier': 'P1'}, assign='rw', show=True)]

    def _offset_fix(self, c, to):
        """The tone offsets from the printed gap: the read value minus the gap over the slope, in the api range."""
        return [Call('doc.get', {'call': 'skin.set_tone_offset'}, assign=to),
                Call('skin.set_tone_offset', {a: Clip(Expr('-', Ref(to, a), Expr('/', Ref(c, key), _slope(a, key))),
                                                       'skin.set_tone_offset', a)
                                              for a, key in zip(OFFSET_ARGS, ('dL', 'db'))})]

    def _track_offset(self, gap):
        for a, key in zip(OFFSET_ARGS, ('dL', 'db')):
            lo, hi = api_range('skin.set_tone_offset', a)
            s = round(float(TB.CONSTANTS[f'slope: skin.set_tone_offset.{a} {key}']), 2)
            self.offset[a] = min(hi, max(lo, self.offset[a] - gap[key] / s))

    def _slip_restore(self):
        """The fix of a planted wrong TONE CLASS (22 Nov, after the second rehearsal: 5 of 12 such builds never set
        the class back and moved only the offsets, to their limits): the class the task's photo has, written back."""
        n, kw = self.slip['true']
        self.tone = kw['tone']
        return [Call(n, {'tone': _true(kw['tone'])})]

    def _skin_fix(self, gap, k, tried=()):
        """One fix of the skin from the gap `c<k>` printed: one tone class when dL is over TONE_STEP_DL, else the
        offsets. None when the fix would change nothing: a class this build already tried is not set again (no
        going back and forth), and offsets at their limits are not written again."""
        c = f'c{k}'
        ts = tones()
        j = ts.index(self.tone) + (1 if gap['dL'] > 0 else -1)       # the render is lighter: one class darker
        if not (abs(gap['dL']) > TONE_STEP_DL and 0 <= j < len(ts) and ts[j] not in tried):
            before = dict(self.offset)
            fix = self._offset_fix(c, f'to{k}')
            self._track_offset(gap)
            moved = sum(abs(self.offset[a] - before[a]) * abs(float(TB.CONSTANTS[f'slope: skin.set_tone_offset.{a} {key}']))
                        for a, key in zip(OFFSET_ARGS, ('dL', 'db')))
            return fix if moved >= OFFSET_MIN_EFFECT else None
        if abs(gap['dL']) > TONE_STEP_DL and 0 <= j < len(ts):
            self.tone, self.offset = ts[j], {a: 0.0 for a in OFFSET_ARGS}
            self.note['tone_steps'] += 1
            fix = [Call('skin.set_tone', {'tone': ts[j]}),
                   Call('skin.set_tone_offset', {a: Lit(0.0, f'api default: skin.set_tone_offset.{a}')
                                                 for a in OFFSET_ARGS})]
        return fix

    def _face_measure(self, ref=FRONT_REF, r='rf', s='s'):
        return [Call('render', {'views': ['match:' + ref], 'tier': match_tier()}, assign=r, show=True),
                self._try(Call('measure.compare_shape', {'refs': [ref], 'renders': Ref(r)}, assign=s))]

    def _over(self, rows, gate):
        """The features whose printed gap is over gate x se_mm: {feature: target - current}."""
        out = {}
        for f in FACE_MEASURED:
            if f in self.dropped:
                continue
            r = rows.get(f)
            if r and all(r.get(c) is not None for c in TABLE_NUMBERS) and \
                    abs(r['target_mm'] - r['current_mm']) > gate * r['se_mm']:
                out[f] = r['target_mm'] - r['current_mm']
        return out

    def _edit(self, f, d, var):
        """face.adjust_<f> by the printed gap, as the expression; None when the sum of deltas would leave the range."""
        lo, hi = api_range(f'face.adjust_{f}', 'delta_mm')
        d = FACE_STEP * d
        if not lo < self.sums.get(f, 0.0) + d < hi:
            return None
        self.sums[f] = self.sums.get(f, 0.0) + d
        self.last_d[f] = d
        return Call(f'face.adjust_{f}', {'delta_mm': Expr('*', Given(FACE_STEP, 'step share'), Expr(
            '-', Ref(var, f, 'target_mm'), Ref(var, f, 'current_mm')))})

    def _readings(self, k):
        """The picture and the skin's colour gap after a change (the shape table is read once, before the edits)."""
        out = [Call('render', {'views': [MATCH], 'tier': 'P1'}, assign=f'rf{k}', show=True)]
        if not self.colour_off:
            out.append(self._try(Call('measure.compare_colour', {'ref': FRONT_REF, 'render': Ref(f'rf{k}', 0),
                                                                 'region': 'cheeks'}, assign=f'c{k}')))
        return out

    def _face_edit(self, rows, var='s'):
        """The first edits, as two steps: (the features the table does not print, by their fitted values: what the
        pictures show; a cell of face calls only, so an export can leave it out of the loss), (the printed rows over
        the gate by a share of their printed gap, then the readings). With no table at all, every fitted value."""
        seen = []
        over = self._over(rows, FACE_GATE)
        # Round B: a control the read-out set is not stepped again by the pair table's row. The read-out's error on the
        # four rows is 0.6-1.4 mm on held-out people, the pair row's se 0.95-3.92 mm, and in the laptop builds of 24 Nov
        # the second step moved the built head away from the true one (front gap 0.64 -> 0.89, 0.66 -> 0.70, 1.04 -> 1.04)
        over = {f: d for f, d in over.items() if f not in self.read}
        self.note['face_over'].append(len(over))
        ff = self._fault('face')
        if self.readout and ff:                               # Round B: a planted fault is a call of its own
            self.face_fault = ff['call'][len('face.adjust_'):]
            seen.append(Call(ff['call'], {'delta_mm': Given(float(ff['add_mm']), 'target')}))
        for n, kw in () if self.readout else self.truth['face']:      # Round B: no fitted value is written
            f = n[len('face.adjust_'):]
            if rows.get(f) and f in FACE_MEASURED:
                continue
            if self.ra and f in FACE_MEASURED:                  # Round A: a row no photo gave is not edited
                self.note.setdefault('face_unmeasured', []).append(f)
                continue
            d = float(kw['delta_mm'])
            ff = self._fault('face')
            if ff and ff['call'] == n:                          # planted: this feature lands add_mm off
                d, self.face_fault = round(d + float(ff['add_mm']), 2), f
            seen.append(Call(n, {'delta_mm': Given(d, 'target')}))
        return seen, [c for c in (self._edit(f, d, var) for f, d in over.items()) if c is not None] + self._readings(1)

    # ---- the run
    def _run(self):
        look = yield 'look', self._look()
        place_text = None
        if self.oracle['place'] == 'kind':
            page = self._place_page(look)
            if page is not None:
                place_text = yield 'look_place', page
        hair_find, hair_why = self._hair_pick(look)
        if hair_why is not None:
            self._fail(hair_why)
            return
        shot = self._shot(look, place_text)
        if shot is None:
            self._fail('find listed no place')
            return
        if hair_find is not None:                           # fit.4: the read class's styles, listed before the looks
            shot = [hair_find] + list(shot)
        text = yield from self._stage('shot', 'shot', shot, self._shot_view('rh2'))
        if self._fit():
            fixed = bool(self.planted) and self.planted[-1]['stage'] == 'shot'
            yield from self._place_fit(look, text, 'rh2' if fixed else 'rh')
        self._colour_seen((yield from self._stage('looks', 'looks', self._looks(), self._looks_view('rk2'))))
        skin = self._skin(look)
        if skin is None:
            self._fail('find listed no skin with the asked levels')
            return
        if self.slip is not None:
            self.slip_cell = len(self.cells)
        yield from self._stage('skin', 'skin', skin,
                               [Call('render', {'views': [MATCH], 'tier': 'P1'}, assign='rw2', show=True)])
        if self.fitmode:
            seen, edits = yield from self._shape_fit()
        else:
            seen, edits = yield from self._face_steps()
        first = len(self.cells)
        if seen:
            yield 'face_seen', seen
        mid = len(self.cells)
        text = self._colour_seen((yield 'face_edit', edits))
        yield from self._after_face(text, first, mid, look)

    def _readout(self):
        """Round B's read-out: the main photo's face_points rows, else the first later photo that gives rows
        ({control: edit_mm}, its variable)."""
        ref, var = FRONT_REF, 'fp'
        read = readout_rows((yield 'face_read', [self._try(Call('measure.face_points', {'image': ref},
                                                                assign=var))]))
        for k, later in enumerate(() if read else self.oracle.get('face_refs') or (), 2):
            ref, var = later, f'fp{k}'
            read = readout_rows((yield 'face_read2', [self._try(Call('measure.face_points', {'image': ref},
                                                                     assign=var))]))
            if read:
                break
        self.note['readout'] = ref if read else 'none'
        self.note['readout_rows'] = len(read)
        return read, var

    def _shape_fit(self):
        """fit.1: (seen, edits) of the full-shape face. One measure.face_fit over every photo (fit.3: the photos only;
        the tool reads each photo's expression: at rest, held at rest; a smile or parted lips, its mouth left out), refit
        once as its print says (a photo turned
        past the limit: without it; a later photo printed further off than FIT_PCT_MAX: without the worst), then
        face.set_shape of its weights in a cell of its own (the overlay images were shown with the fit). Then the
        read-out's rows: each control it gives moves by READ_BLEND x (edit_mm - the fit's fit_mm), the edits cell
        (with the readings after it). No fit: no shape, and the read-out's rows as Round B sets them."""
        refs = [FRONT_REF] + list(self.oracle.get('face_refs') or [])
        fitted, looked, drops = False, False, []
        while True:
            text = yield 'face_fit', [self._try(Call('measure.face_fit', {'images': list(refs)}, assign=FIT_VAR))]
            m = _TURNED_RE.search(text or '')
            drop = None
            bad = (m.group(1) or m.group(2)) if m else None
            if bad in refs and len(refs) > 1:                 # turned too far, or no face found: refit without it
                drop = bad
            elif NOT_MEASURED not in (text or '') and not looked:
                looked = True
                far = [(float(p[3]), p[0]) for p in _FIT_PHOTO_RE.findall(text or '')
                       if p[0] != FRONT_REF and _num_or_none(p[3]) is not None and float(p[3]) > FIT_PCT_MAX]
                if far and len(refs) > 1:
                    drop = max(far)[1]
            if drop is None:
                fitted = NOT_MEASURED not in (text or '') and bool(_FIT_PHOTO_RE.search(text or ''))
                break
            drops.append(drop)
            refs = [r for r in refs if r != drop]
        fit_mm = {}
        if fitted:
            line = next((ln for ln in (text or '').split('\n') if ln.startswith('fit_mm')), '')
            fit_mm = {k: float(v) for k, v in _FIT_MM_RE.findall(line.split(':', 1)[1] if ':' in line else '')}
            yield 'face_set', [Call(SHAPE_OP, {'weights': Ref(FIT_VAR, 'shape', 'weights')})]
        reads = _FIT_READ_RE.findall(text or '') if fitted else []     # fit.3: the tool's own read of each photo
        self.note['shape_fit'] = {'fitted': fitted, 'photos': len(refs), 'dropped': drops,
                                  'rest': sum(r[1] == 'at rest' for r in reads),
                                  'excluded': sum(r[2] == 'mouth left out' for r in reads)}
        read, var = yield from self._readout()
        seen = []
        ff_ = self._fault('face')
        if ff_:                                               # a planted fault: a call of its own (as Round B)
            self.face_fault = ff_['call'][len('face.adjust_'):]
            seen.append(Call(ff_['call'], {'delta_mm': Given(float(ff_['add_mm']), 'target')}))
        edits = []
        for c in read:
            if fitted and c not in fit_mm:
                continue
            d = Ref(var, c, 'edit_mm') if not fitted else Expr('*', Given(READ_BLEND, 'share'),
                                                                 Expr('-', Ref(var, c, 'edit_mm'), Ref(FIT_VAR, c, 'fit_mm')))
            edits.append(Call(f'face.adjust_{c}', {'delta_mm': d}))
        self.read = tuple(c for c in read if not fitted or c in fit_mm)
        return seen, edits + self._readings(1)

    def _face_steps(self):
        """Round A and B's face steps: (seen, edits) from the read-out's rows and the compare_shape table."""
        if self.readout:
            # Round B: the face controls the photo's face points give (measure.face_points), each set once from its
            # printed row; the main photo, else the first later photo that gives rows; with no row, no control is edited
            ref, var = FRONT_REF, 'fp'
            read = readout_rows((yield 'face_read', [self._try(Call('measure.face_points', {'image': ref},
                                                                    assign=var))]))
            for k, later in enumerate(() if read else self.oracle.get('face_refs') or (), 2):
                ref, var = later, f'fp{k}'
                read = readout_rows((yield 'face_read2', [self._try(Call('measure.face_points', {'image': ref},
                                                                         assign=var))]))
                if read:
                    break
            self.note['readout'] = ref if read else 'none'
            self.note['readout_rows'] = len(read)
            if read:
                self.read = tuple(read)
                for c, d in read.items():
                    self.sums[c] = self.sums.get(c, 0.0) + d
                yield 'face_set', [Call(f'face.adjust_{c}', {'delta_mm': Ref(var, c, 'edit_mm')}) for c in read]
        text = yield 'face_measure', self._face_measure()
        rows, var = table_rows(text)[0], 's'
        if self.ra:
            # Round A: a main photo turned past the measure's limit, or with its mouth not at rest, gives no face row.
            # The same measure once on a second photo that can give them; with none, the rows are not edited
            self.note['shape'] = 'ref1'
            if not any(f in rows for f in FACE_MEASURED):
                ref = self.oracle.get('shape_ref')
                self.note['shape'] = 'none'
                if ref:
                    text = yield 'face_measure2', self._face_measure(ref, 'rg', 's2')
                    rows, var = table_rows(text)[0], 's2'
                    self.note['shape'] = ref if any(f in rows for f in FACE_MEASURED) else 'none'
        # the face first: on the start face the cheeks of a TRUE skin read up to 4-5 off (laptop builds, 22 Nov: 4.09
        # before the face edits, 0.28 after), so the skin's colour is read once the face is shaped
        return self._face_edit(rows, var)

    def _after_face(self, text, first, mid, look):
        """The steps after the face edits: a planted face fault's fix, the skin fixes, the expression, the last look."""
        k = 1
        if self.face_fault is not None and self.face_fault not in self.dropped:
            ff, k = self._fault('face'), 2                    # the picture showed it: say it, take the offset back
            self.say = ff['say']
            text = yield 'fault_fix', [Call(ff['call'], {'delta_mm': Given(-float(ff['add_mm']), 'target')})] + \
                self._readings(2)
            self.planted.append({'stage': 'face', 'kind': ff.get('kind'), 'call': ff['call'],
                                 'cells': list(range(first, mid)), 'fix_cell': len(self.cells) - 1})
        tone_slip = self.slip is not None and self.slip['arg'] == 'tone'
        tried = {self.tone}                                   # the tone classes this build has rendered
        for n in range(1, FIX_ROUNDS + 2):
            gap = colour_gap(text)
            self.note['skin_gaps'].append(None if gap is None else gap['de2000'])
            self.note['colour_final'] = None if gap is None else gap['de2000']
            if n > FIX_ROUNDS or gap is None or gap['de2000'] <= SKIN_GATE:
                break
            if tone_slip and not self.fixed:                  # a planted wrong class: its fix cell sets the class back
                fix, self.fixed = self._slip_restore(), True
            else:
                fix = self._skin_fix(gap, k, tried)
                if fix is None:                               # nothing would change: no cell is written for it
                    self.note['skin_stop'] = 'no effect'
                    break
                self.fixed = self.fixed or (self.slip is not None and not tone_slip)
            tried.add(self.tone)
            text = self._colour_seen((yield 'fix', fix + self._readings(k + 1)))
            k += 1
        if self.truth.get('expr'):
            # expressions: the last stage, after every measure (the shape and colour measures read a neutral
            # face). The expression the other photos show, in one call, and a picture that shows it (_expr_view)
            yield from self._stage('expr', 'expr', truth_expr_step(self.truth) + self._expr_view('rx'),
                                   self._expr_view('rx2'))
        if self.ra:
            # Round A (coordinator): the last look before the hand-in is the build's own view of the finished
            # head: its own camera, place and light (every look since the camera cell was a match view, which copies
            # the photo's). With a place that was not noted, its light is read once more against the photo's.
            cells = self._shot_view('rz')
            if self.oracle.get('expr_reset') and self.truth.get('expr'):
                # rb.2 (coordinator): the head handed in looks as the MAIN photo does. Where that one is at
                # rest and the expression set above is a later photo's, the face is set back before the last look
                self.say, self.note['expr_reset'] = EXPR_REST_SAY, True
                cells = [Call('expr.reset', {})] + cells
            text = yield 'last_look', cells
            if self._fit():
                yield from self._place_fit(look, text, 'rz')

    def _expr_view(self, r):
        """The expression's picture, like with like: under the camera of the photo that shows it (a close-up, else a
        three-quarter view); with neither, the build's own camera framed closely, and the framing set back."""
        ref = (self.truth.get('expr_view') or (None, 'face'))[0]
        if ref is not None:
            return [Call('render', {'views': ['match:' + ref], 'tier': 'P1'}, assign=r, show=True)]
        ff = _true(self._first('camera', 'camera.set_framing')['face_frac'])
        if self.ra and 'framing' in self.unknown:             # Round A: the notes gave no framing to set back
            if self.note.get('framing') != 'read':            # the camera's own framing was kept: no close-up
                return [Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign=r, show=True)]
            ff = Clip(Ref(REF_POSE, 'face_frac'), 'camera.set_framing', 'face_frac')     # as the shot step set it
        return [Call('camera.set_framing', {'face_frac': _true(EXPR_FACE_FRAC)}),
                Call('render', {'views': [AGENT_VIEW], 'tier': 'P1'}, assign=r, show=True),
                Call('camera.set_framing', {'face_frac': ff})]

    # ---- the step API
    def _emit(self, phase, step, retry=False, say=None):
        probs = scope_problems([step])
        u = units_of(step)
        if probs or self.units + u > BUDGET:
            return self._fail('; '.join(probs) or f'step {len(self.cells)} ({phase}) needs {u} units; '
                                                  f'{self.units} of {BUDGET} spent')
        self.units += u
        code = format_step(step)
        self.cells.append(code)
        self._trace(cell=len(self.cells) - 1, phase=phase, retry=retry, code=code)
        self.pending, self.last_step = 'cell', (phase, step, say)
        self.log.append({'step': len(self.cells) - 1, 'phase': phase, 'retry': retry, 'units': u})
        # R3b: one sentence before a fix cell (what does not match the photos); the system text allows the line
        return (say + '\n' if say else '') + render_calls([{'name': 'python', 'args': {'code': code}}])

    def _submit(self):
        self.pending = 'submit'
        return render_calls([{'name': 'submit', 'args': {}}])

    def _fail(self, why):
        self.status, self.why = 'oracle_failed', why
        return self._submit()

    def _settle_submit(self, last):
        self.pending = None
        self.submit_ok = bool((last or {}).get('ok'))
        if self.status == 'running':
            if self.submit_ok:
                self.status = 'done'
            else:
                self.status, self.why = 'oracle_failed', f'submit refused: {str((last or {}).get("text"))[:200]}'

    def _trace(self, **kw):
        if self.trace:
            with open(self.trace, 'a') as f:
                f.write(json.dumps(kw) + '\n')

    def next_turn(self, last=None):
        if last is not None:
            self._trace(answer=bool(last.get('ok')), text=str(last.get('text'))[:6000])
        if self.pending == 'submit':
            self._settle_submit(last)
            return None
        if self.status != 'running':
            return None
        try:
            if self.pending is None:
                phase, step = next(self.gen)
            elif not (last or {}).get('ok'):
                phase, step, say = self.last_step
                less = self._without_refused(step, (last or {}).get('text', ''))
                if less is not None:                # a face edit the guards refused: the same cell without it
                    self.units -= self.log[-1]['units']       # the refused cell rendered nothing
                    return self._emit(phase, less, retry=True, say=say)
                if self.retried:
                    return self._fail(f'step {len(self.cells) - 1} ({phase}) failed twice')
                self.retried = True
                return self._emit(phase, step, retry=True, say=say)
            else:
                self.retried = False
                phase, step = self.gen.send((last or {}).get('text', ''))
        except StopIteration:
            return self._submit()
        if len(self.cells) + 2 > TURN_CAP_FULL:
            return self._fail('over the turn cap')
        say, self.say = self.say, None
        return self._emit(phase, step, say=say)

    def _without_refused(self, step, text):
        """`step` without the face edit the guards refused (named in the cell's error text), or None."""
        m = _REFUSED_EDIT_RE.search(text or '')
        if not m or 'fails its guards' not in text or self.drops >= FACE_DROPS:
            return None
        f, name = m.group(1), 'face.adjust_' + m.group(1)
        less = [c for c in step if not (isinstance(c, Call) and c.name == name)]
        if len(less) == len(step):
            return None
        self.drops += 1
        self.dropped.add(f)
        self.sums[f] = self.sums.get(f, 0.0) - self.last_d.pop(f, 0.0)
        self.note.setdefault('refused_edits', []).append(f)
        return less

    def close(self, last=None, stop=None):
        if self.pending == 'submit':
            self._settle_submit(last)
        elif self.status == 'running':
            self.status, self.why = 'oracle_failed', f'stopped without a submit ({stop})'

    def info(self):
        return {'oracle': VERSION, 'status': self.status, 'why': self.why, 'fail_kind': fail_kind(self.why),
                'units': self.units, 'cells': len(self.cells), 'steps': list(self.log),
                'n_retries': sum(1 for s in self.log if s['retry']), 'submit_ok': self.submit_ok,
                'tables_standin': TB.STANDIN, 'frozen': self.frozen, 'truth': True, 'reactive': dict(self.note),
                'slip': None if self.slip is None else dict(
                    {k: self.slip[k] for k in ('part', 'call', 'arg', 'wrong')}, cell=self.slip_cell,
                    fixed=self.fixed),
                # R3b check-and-fix: the planted faults as they ran, and every cell that gets no loss for them
                'faults': list(self.planted),
                'wrong_cells': sorted({c for p in self.planted for c in p['cells']} |
                                      ({self.slip_cell} if self.slip is not None and self.slip_cell is not None
                                       else set()))}


def full_policy(task, oracle, frozen=None):
    """The policy of one full build from the task list's oracle entry: reactive (R3b), else the earlier
    truth build."""
    oracle = oracle or {}
    if oracle.get('plan') == 'reactive':
        return ReactivePolicy(oracle, frozen=frozen)
    looks, truth = oracle.get('looks'), oracle.get('truth')
    return OraclePolicy(task, frozen=frozen, looks=[(n, dict(kw)) for n, kw in looks] if looks else None,
                        truth={k: [(n, dict(kw)) for n, kw in v] for k, v in truth.items()} if truth else None,
                        slip=oracle.get('slip'))


# ------------------------------------------------------------------------------------------------ small tasks
# A number token (N4: not the digit in 'ref1'; N-b of the fix1c check: a unit may follow it, '2mm'; '2.5.1' is none)
_NUM_RE = re.compile(r'(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\d|\.\d)')


def stated(v, text):
    """True if the number v is written in the instruction text (as a number token)."""
    return any(abs(float(x) - float(v)) < 1e-12 for x in _NUM_RE.findall(text or ''))


# R2g-a Q3: where a planted history cell can state a number. Not keep (review N3): a keep task's instruction always
# holds its own edit's numbers (KEEP_TEMPLATES embed that edit's clause), so nothing is read from its history.
HISTORY_FAMILIES = ('instructed_edit',)


def history_cells(task):
    """The code of a small task's planted history cells (R2g-a Q3: fix_traceback states its value only there), the
    text the model reads before the instruction. task['history'] is absent or None (no history), one cell's code (a
    str: oracle_dev's form) or a list of {'cell': code, ...} (R2g-a's and E7's form; a cell's 'result' is never read:
    on the real server the result shown is the live one). Anything else is malformed: ValueError (fail closed)."""
    h = task.get('history')
    if h is None:
        return []
    if isinstance(h, str):
        return [h]
    if isinstance(h, list) and all(isinstance(c, dict) and isinstance(c.get('cell'), str) for c in h):
        return [c['cell'] for c in h]
    raise ValueError(f'small task {task.get("id")}: a malformed history (a cell\'s code, or a list of {{cell, ...}})')


SMALL_TIER = 'P1'                     # the tier of a small task's before and after pictures


def small_plan_r3a(task):
    """The solver of one R3a small task (R2g-a's families): instructed edits and instructed undo (cut C).
    task: {'family': 'instructed_edit' | 'undo_replace' | 'keep', 'call': name, 'args': {arg: value},
    'instruction': the text the model reads, 'history': optional, see history_cells}. Numbers are the task's stated
    values (Given), never chosen here, and each must be written in the instruction or, for instructed_edit
    (HISTORY_FAMILIES; a keep task's history is never read: review N3), in a planted history cell's code (R2g-a Q3:
    fix_traceback's value is the failed cell's; an undo_replace's history holds the edit being undone, so only its
    instruction states the new value). undo_replace: cg.doc.undo(cells=1) first, then the instructed edit (the undo
    comes before any other change). keep: the instructed edit with no undo (a same-frame keep twin). Returns (plan,
    info) with info['undo_kind'] = 'instructed' or None."""
    fam, name, args = task.get('family'), task.get('call'), dict(task.get('args') or {})
    why = op_problem(name, args) if isinstance(name, str) else 'no call'
    if why or name.startswith(('measure.', 'doc.')) or name in SESSION_OPS:
        raise ValueError(f'small task {task.get("id")}: {why or name + " is not an edit"}')
    text = task.get('instruction')
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f'small task {task.get("id")}: no instruction text')
    nums = {k: v for k, v in args.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    cells = history_cells(task)
    seen = [text] + (cells if fam in HISTORY_FAMILIES else [])
    plain = bool(task.get('plain'))       # R3b: the direction is in the words ("1.5 mm shorter"), the size is stated
    missing = sorted(k for k, v in nums.items() if not any(stated(v, t) or (plain and stated(abs(v), t)) for t in seen))
    if missing:
        raise ValueError(f'small task {task.get("id")}: {missing} not stated in the instruction')
    kw = {k: (Given(v, 'task') if k in nums else v) for k, v in args.items()}
    edit = Call(name, kw)
    # R3b: a small task shows its pictures (R3a's small records carried none: 151 of 185 examples had no
    # image). One P1 render of the head before the edit, one after it, each shown: 2 of the 4 render units.
    before = [Call('render', {'views': [AGENT_VIEW], 'tier': SMALL_TIER}, assign='r0', show=True)]
    after = [Call('render', {'views': [AGENT_VIEW], 'tier': SMALL_TIER}, assign='r1', show=True)]
    if fam == 'undo_replace':
        # r3b.6: no picture cell before an instructed undo. The record writer's evidence for an undo is that it sits
        # in the first assistant turn after the instruction (records.evidence_for); a look-first cell made every
        # undo_replace record "undo_unevidenced" (first seen on the box, 21 Nov 23:2x).
        return [[Call('doc.undo', {'cells': Lit(1, 'api default: doc.undo.cells')}), edit] + after], \
            {'undo_kind': 'instructed'}
    if fam in ('instructed_edit', 'keep'):
        return [before, [edit] + after], {'undo_kind': None}
    raise ValueError(f'small task {task.get("id")}: family {fam!r} has no R3a solver')


SCRIPT = 'script'                     # R3b: a small task whose cells the task list wrote (a look-up before
#                                       an edit, several edits, a colour by its word, a request outside the tools)


def small_render_cell(name):
    """The text of a small task's picture cell: the agent view at SMALL_TIER, shown, assigned to `name`."""
    return format_step([Call('render', {'views': [AGENT_VIEW], 'tier': SMALL_TIER}, assign=name, show=True)])


def script_cells(task):
    """(cells, info) of a SCRIPT task: {'cells': [code], 'note': the one-sentence answer written on the submit turn
    or None}. The cells are the list's (families_r3a checks their calls and values); here: they parse, and a task
    without cells has a note (a request outside the tools: say so, change nothing, submit)."""
    cells, note = task.get('cells'), task.get('note')
    if not (isinstance(cells, list) and all(isinstance(c, str) and c.strip() and parses(c) for c in cells)):
        raise ValueError(f'small task {task.get("id")}: a script task carries cells that parse')
    if note is not None and not (isinstance(note, str) and note.strip() and '<' not in note and '\n' not in note):
        raise ValueError(f'small task {task.get("id")}: the note is one line of plain text')
    if not cells and not note:
        raise ValueError(f'small task {task.get("id")}: no cells and no note')
    return list(cells), {'undo_kind': None, 'note': note}


def small_cells(task):
    if task.get('family') == SCRIPT:
        return script_cells(task)
    plan, info = small_plan_r3a(task)
    probs = scope_problems(plan)
    if probs:
        raise ValueError('; '.join(probs))
    return [format_step(s) for s in plan], info


# ------------------------------------------------------------------------------------------------ C13
def record_tokens(messages):
    """LFM3 tokens of a finished record (the chat template over every message, images at their counts)."""
    return local_tokens(messages, add_generation_prompt=False)


def c13(messages):
    n = record_tokens(messages)
    return {'n_tokens': n, 'bound': TOKEN_BOUND, 'c13_ok': n <= TOKEN_BOUND}


class C13Counter:
    """C13's builder rule: recount the exported record, refuse it over the bound, count refusals per stratum, and stop
    (latched: once stopped, a stratum stays stopped): from REFUSAL_MIN_N episodes of a stratum when its refusals pass
    REFUSAL_STOP of them; below that, at its REFUSAL_SMALL_N_STOP-th refusal (fix1b item 6)."""

    def __init__(self):
        self.seen, self.refused, self.latched = {}, {}, set()

    def add(self, stratum, n_tokens):
        if stratum in self.latched:
            raise RuntimeError(f'C13: stratum {stratum!r} is stopped (refusals over {REFUSAL_STOP:.0%})')
        self.seen[stratum] = self.seen.get(stratum, 0) + 1
        keep = n_tokens <= TOKEN_BOUND
        if not keep:
            self.refused[stratum] = self.refused.get(stratum, 0) + 1
        r, n = self.refused.get(stratum, 0), self.seen[stratum]
        if (r >= REFUSAL_SMALL_N_STOP) if n < REFUSAL_MIN_N else (r > REFUSAL_STOP * n):
            self.latched.add(stratum)
        return keep

    def add_record(self, stratum, messages):
        """C13 on the record as exported (its own messages, recounted: the export's system prompt may differ)."""
        n = record_tokens(messages)
        return self.add(stratum, n), n

    def stop(self):
        """The stopped strata (latched)."""
        return sorted(self.latched)


# ------------------------------------------------------------------------------------------------ failure kinds
_START_ROW_RE = re.compile(r'doc\.get: ([\w.]+) \{[^}]*\} is not set')
FAIL_KINDS = (   # (kind, the pattern of the why the policy writes); the builder counts oracle_failed records by kind
    ('start_row_missing', r'start row missing: '), ('cell_failed_twice', r'step \d+ \(\w+\) failed twice'),
    ('over_budget', r'step \d+ \(\w+\) needs '), ('find_empty', r'find listed '),
    ('no_feature_row', r'compare_shape printed no feature row'), ('submit_refused', r'submit refused: '),
    ('stopped_without_submit', r'stopped without a submit'), ('over_turn_cap', r'over the turn cap'))


def missing_start_row(text):
    """The BASE_ROWS call a failed cell's text names as unset (the server's doc.get refusal: 'doc.get: <call> {...}
    is not set'), else None. R3a start documents always set both rows (P5, P6b); until they do, the episode is
    oracle_failed with kind 'start_row_missing' (fail closed: the oracle never guesses a base)."""
    for m in _START_ROW_RE.finditer(text or ''):
        if m.group(1) in BASE_ROWS:
            return m.group(1)
    return None


def fail_kind(why):
    """The counted kind of an oracle_failed reason (None when the episode did not fail)."""
    if why is None:
        return None
    for kind, pattern in FAIL_KINDS:
        if re.match(pattern, why):
            return kind
    return 'plan_refused'                       # plan_problems' text (the only other _fail)


# ------------------------------------------------------------------------------------------------ clip report
CLIPPED_ARGS = {'eyes.set_sclera_brightness': ('gain',), 'skin.set_tone_offset': OFFSET_ARGS,
                'camera.set_view': ('yaw_deg', 'roll_deg', 'pitch_deg'),
                **{f'face.adjust_{f}': ('delta_mm',) for f in FACE_FEATURES}}


def clip_hits(calls, tol=1e-9):
    """The builder's clip report (fix1b, 12:58 ruling): the executed calls [(name, kwargs)] (a fake's or a document's
    program, in order) whose clipped argument ended on its api range bound. Returns [{'call', 'arg', 'value',
    'bound': 'lo' | 'hi'}]. Report-only: the oracle never reads it."""
    out = []
    for name, kw in calls:
        for arg in CLIPPED_ARGS.get(name, ()):
            v = (kw or {}).get(arg)
            if not finite(v):
                continue
            lo, hi = api_range(name, arg)
            for side, b in (('lo', lo), ('hi', hi)):
                if abs(float(v) - b) <= tol:
                    out.append({'call': name, 'arg': arg, 'value': float(v), 'bound': side})
    return out


finite = TB.finite

INP.e7_guard('r2.oracle_r2')
