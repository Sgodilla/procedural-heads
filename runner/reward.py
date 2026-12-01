"""P25: reward_v2's inputs for R3a, and the record-safe reward block. Package P25; rulings of 16 Nov
22:0x on the P25 design note.

Determinism (the GPU-render ruling of 17 Nov, from P26a's mh01 smoke): reward numbers are byte-equal within one
host regime (the CPU's BLAS kernel and numpy build for e, the GPU, driver and MediaPipe's CPU kernels for S_look) GIVEN
THE SAME FINAL-FRONT FILE. Re-rendering the front is not a determinism claim: GPU Cycles renders on the laptop are not
byte-reproducible (two fresh sessions on one document differ by at most 1 LSB on a few per cent of pixels). The final
front is rendered once, on the rebuilt pair; its sha256 is a record of that file, and S_look reads that one render.
Every arm of a comparison is scored on one host class; no value is rounded; the goldens in runner/tests refuse to run
on another regime.

Rebuild vs recheck (ruled 17 Nov 00:2x; kept apart): the model's submitted document failing to rebuild to the same
state (verify_replay's same False, or a replay that refuses one of its calls) is the MODEL's fault: validity, R_FAIL.
The same rebuilt pair's STATE disagreeing with itself (the final step's recheck after a same submit and its
post-check: the program, the scene key and backend.digests(), never an image's bytes; rebuild equality is state
equality, 17 Nov) or a render's infrastructure fault is OUR nondeterminism: infra, the episode is void and scores
nothing.

Pure: the standard library and numpy. Loaded by path in the episode process (runner/scene_proc.py, which runs
runner/submit.py's final step: e and S_look are computed there, next to the rebuilt pair) and imported as
runner.reward in the runner process (the inputs and the score function). It never imports the scene server.

  METRIC        'reward_v2_face_p95_vertex_mm/face_mask_sha256=' + E_MASK_SHA256 (r2/oracle_score.METRIC, which
                oracle runs carry): e(face, target) = the p95 (numpy.percentile, linear) over ONE fixed face mask of
                10 x |rest64(face) - rest64(target)| per head vertex (cm -> mm; rest64 = model.rest(W) + Dtr @ t_place,
                placement included). The mask (ruled 17 Nov 02:2x, review MUST 2): e2lib.head_regions' 'face' set
                computed once on the model mean, the start slot's face at T_START_POOL_SHA (runner/r3a_e_mask.py;
                since the S2 pin, 18 Nov, start_of START_PERSON: a new set, sha and METRIC name), the
                same for every target and candidate; pinned by the sha256 of its sorted vertex index list
                (E_MASK_SHA256; face_mask() refuses a file that is not it). head_regions thresholds each face's own
                geometry, so it is never run on a target's or a candidate's rest. The sha in the METRIC name makes
                oracle gains measured with any other mask foreign (oracle_score refuses them in frozen mode).
                The file is MetaHuman-derived (fix round M1): it lives on D: only, never on ext4 or in git
                (E_MASK_DEFAULT, its own folder beside the libraries; E_MASK_ENV overrides it, as facelib's roots).
                A box gets it with the MetaHuman stage (m1_box_v2's 'authority' part), never in the code bundle,
                and its runner sets E_MASK_ENV to the staged copy. Only its sha256 is in git.
  S_look        (ruled 17 Nov 02:0x) clip(1 - mean(de2000) / DE_SCALE, 0, 1) over the regions the target's front
                passes, from P13's measure.compare_colour (ref = the target's eval-shot front, render = the
                candidate's; de2000 by the pinned lab.de2000, absolute, never the ratio form). LOOK_REGIONS: cheeks,
                jaw, lips, under_eye, sclera, in that order (skin plus the two R3a tasks edit; no hair, brows, eyelid
                or clothes). Refusals cannot raise it (runner/submit.look_compare): compare_colour(target, target)
                per region first; a region refused there is the target's own limit and is dropped for the episode
                (recorded); a region the target passes but the candidate pair refuses scores de2000 = DE_SCALE (it
                adds 0); a target that passes no region voids the episode (infra, counted). Mode S_LOOK_MODE:
                'measured' (compare_colour is built: P13 batch 1) or 'neutral' (s_look = 0.0, as s_hair;
                ruling 4's fallback).
  inputs        reward_v2's REQUIRED inputs (r2/oracle_score.REQUIRED) of one episode: validity from the runner
                (submitted, rebuild_ok, same and the final step's verdicts, tokens, turns, caps, own wall time) and
                the terms from the final step's privileged part (full episodes only: ruling 6).
  public_block  what a record may carry: version, R, valid, why, terms, weights, p_tokens, r_no_hair, shape_in,
                look_mode and S_look's region lists (look_regions, look_target_dropped, look_cand_refused: names
                only). Never e, e_start, e_final, a de2000 or the oracle gain (no measured value in a record; they
                stay in the result's local-only 'reward_priv').
"""
import copy
import hashlib
import json
import math
import os

import numpy as np

VERSION = 'p25_reward_v1'
# the S2 pin: the set on start_of START_PERSON (bb90cafa...); before it a2a081f8... (T-START's v1 mean's)
E_MASK_SHA256 = '70714a3103a57701da216ab06c5a14acdc080eb6cf73801ec168594c46d73748'   # r3a_e_mask: the start's face set
METRIC = 'reward_v2_face_p95_vertex_mm/face_mask_sha256=' + E_MASK_SHA256
E_MASK_ENV = 'CHARGEN_R3A_E_MASK'        # M1: the mask file's path on a box (the staged copy)
E_MASK_DEFAULT = '/data/chargen_data/metahuman/r3a_e_mask/r3a_e_face_mask.json'    # D: only (MetaHuman-derived)
CM_TO_MM = 10.0
P95 = 95
LOOK_REGIONS = ('cheeks', 'jaw', 'lips', 'under_eye', 'sclera')     # compare_colour's names (ruled 17 Nov 02:0x)
DE_SCALE = 10.0
S_LOOK_MODE = 'measured'                 # ruling 4: measure.compare_colour is built; the flip ruled 17 Nov
S_LOOK_MODES = ('neutral', 'measured')
KIND = 'full'                            # ruling 6: reward_v2 applies to kind 'full' only
LOOK_LISTS = ('look_regions', 'look_target_dropped', 'look_cand_refused')
PUBLIC_KEYS = ('version', 'R', 'valid', 'why', 'terms', 'weights', 'p_tokens', 'r_no_hair', 'shape_in',
               'look_mode') + LOOK_LISTS
PRIVATE_INPUTS = ('e_start', 'e_final', 'oracle_gain_mm')
SCORE_KEYS = ('scalar', 'success', 'parts', 'gate')       # S1: what score_fn returns, the public part only
SCORE_PARTS = ('why', 'terms', 'weights', 'p_tokens', 'r_no_hair')      # public_block's part fields
SCORE_GATE = ('passed', 'basis')


def clip(x, lo=-1.0, hi=1.0):
    """reward_v2.clip."""
    return max(lo, min(hi, x))


# ------------------------------------------------------------------------------------------------ e
def e_mask_path():
    """The mask file's path, read at call time: E_MASK_ENV when set (a box's staged copy), else E_MASK_DEFAULT on
    D:. There is no copy in the tree (M1)."""
    return os.environ.get(E_MASK_ENV) or E_MASK_DEFAULT


def face_mask(n_head, path=None, pinned=None):
    """e's fixed face mask (METRIC): a boolean (n_head,) array from the pinned file (runner/r3a_e_mask.py's form:
    {version, source, n_head, ranges}) at path, else e_mask_path(). OSError when the file is missing; ValueError when
    its sorted index list does not hash to E_MASK_SHA256 (pinned, read at call time), its head size is not n_head,
    or it is malformed. Its one caller, the final step's pair (runner/submit.BlenderPair.face_mask), turns either
    into HarnessFault('face_mask'): our input, the run stops (this module stays pure: it never imports submit).
    Read on each call (no cache: one final step per episode process)."""
    pinned = E_MASK_SHA256 if pinned is None else pinned
    with open(path or e_mask_path(), 'rb') as f:
        doc = json.loads(f.read())
    if not isinstance(doc, dict) or set(doc) != {'version', 'source', 'n_head', 'ranges'} or \
            not isinstance(doc['ranges'], list):
        raise ValueError('face_mask: not an e face mask file')
    idx, last = [], -2
    for r in doc['ranges']:
        if not (isinstance(r, list) and len(r) == 2 and all(isinstance(x, int) and not isinstance(x, bool)
                                                            for x in r) and last + 1 < r[0] <= r[1]):
            raise ValueError('face_mask: the runs are [first, last] ints, ascending and apart')
        idx.extend(range(r[0], r[1] + 1))
        last = r[1]
    if hashlib.sha256(json.dumps(idx, separators=(',', ':')).encode('ascii')).hexdigest() != pinned:
        raise ValueError('face_mask: the index list is not the pinned face set (E_MASK_SHA256)')
    if doc['n_head'] != n_head or not isinstance(n_head, int) or not idx or idx[-1] >= n_head:
        raise ValueError(f'face_mask: the pinned set is for a head of {doc["n_head"]} vertices, not {n_head}')
    m = np.zeros(n_head, np.bool_)
    m[np.asarray(idx, np.int64)] = True
    return m


def face_p95_mm(a, b, mask):
    """METRIC between two head rests (N, 3) in cm, over the boolean mask (N,): a float in mm. Refuses shapes that
    differ, an empty mask and a non-finite rest (ValueError)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    m = np.asarray(mask)
    if a.ndim != 2 or a.shape[1] != 3 or a.shape != b.shape or m.shape != (a.shape[0],) or m.dtype != np.bool_:
        raise ValueError('face_p95_mm: two (N, 3) rests and an (N,) boolean mask')
    if not m.any():
        raise ValueError('face_p95_mm: the face mask is empty')
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('face_p95_mm: a rest is not finite')
    d = CM_TO_MM * np.linalg.norm(a[m] - b[m], axis=1)
    return float(np.percentile(d, P95))


# ------------------------------------------------------------------------------------------------ S_look
def look_value(des):
    """S_look of the per-region de2000 values (a candidate-refused region already DE_SCALE), in LOOK_REGIONS order:
    clip(1 - mean / DE_SCALE, 0, 1), the mean a left-to-right sum (no compensated sum). ValueError on an empty list
    or a value that is not a finite number >= 0 (the caller voids the episode before that: no region is infra)."""
    if not isinstance(des, (list, tuple)) or not des:
        raise ValueError('look_value: no region')
    tot = 0.0
    for d in des:
        if not (isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d) and d >= 0):
            raise ValueError('look_value: a de2000 that is not a finite number >= 0')
        tot = tot + float(d)
    return clip(1.0 - (tot / len(des)) / DE_SCALE, 0.0, 1.0)


# ------------------------------------------------------------------------------------------------ inputs
def final_verdicts(final):
    """(rebuild_equals_live, guard_refused_at_submit) from the final step's summary. A final step that did not run
    to a verdict (no submit) leaves both to the submit's own outcome (validity fails earlier, on 'no submit')."""
    if not isinstance(final, dict):
        return None, None
    st = final.get('status')
    if st == 'differs':
        return False, False
    if st == 'guard':
        return True, True
    if st == 'ok':
        return True, False
    return None, None


def inputs_of(submitted, same, rebuild_ok, final, priv, tokens, turns, turn_cap, wall_s, wall_cap_s):
    """reward_v2's REQUIRED inputs (oracle_score.REQUIRED) of one full episode. final: the final step's summary
    (status 'ok', 'differs', 'guard'; None when it did not run: no submit); priv: its privileged part (e_start,
    e_final, s_look, face_fail) or None. Nothing is filled in for a missing term: None stays None (ScoreFn: an invalid
    episode scores R_FAIL whatever its terms; a valid one with a None term is N1, never scored). face_fail (NIT 4,
    ruled 17 Nov 02:2x: the rebuilt document gives no candidate face, or one that is not finite) is the model's: the
    rebuild did not give a measurable face, so rebuild_ok is False and validity scores R_FAIL ('rebuild failed')."""
    eq, guard = final_verdicts(final)
    if submitted and eq is None:
        raise ValueError('inputs_of: a submitted episode needs the final step\'s verdict (status ok, differs or guard)')
    p = priv if isinstance(priv, dict) else {}
    return {'submitted': bool(submitted), 'rebuild_ok': False if p.get('face_fail') else rebuild_ok,
            'rebuild_equals_live': bool(same) and eq is True, 'guard_refused_at_submit': guard is True,
            'tokens': tokens, 'turns': turns, 'turn_cap': turn_cap, 'wall_s': wall_s, 'wall_cap_s': wall_cap_s,
            'e_start': p.get('e_start'), 'e_final': p.get('e_final'), 's_look': p.get('s_look')}


def episode_inputs(session, ep):
    """inputs_of() from a RealSession (runner/episode.py; its final() memoized) and its CodeActEpisode: the pump's
    source scores before close (rollout_pump), so final() runs here when it has not yet."""
    fin = session.final() if session.submitted else None
    return inputs_of(session.submitted, session.same, session.rebuild_ok,
                     None if fin is None else fin['summary'], None if fin is None else fin['priv'],
                     ep.usage_tokens, len(ep.turns), ep.max_turns, ep.wall_s, ep.wall_cap_s)


def result_inputs(result):
    """inputs_of() from a StepEpisode result (its local-only 'reward_priv' carries them)."""
    rp = result.get('reward_priv')
    if not isinstance(rp, dict) or not isinstance(rp.get('inputs'), dict):
        raise ValueError('result_inputs: the result has no reward_priv inputs (an error, or a kind other than full)')
    return dict(rp['inputs'])


# ------------------------------------------------------------------------------------------------ the score function
def load_oracle_score():
    """r2/oracle_score (R2h-a), through runner.episode's loader of r2 (the runner process only)."""
    import importlib
    from . import episode as RE
    RE.load_r2()
    return importlib.import_module('r2.oracle_score')


def public_score(out):
    """S1: the public part of a ScoreFn output, what a pump attempt's 'score' (trl_codeact's attempt lines,
    the recorder's table) may hold: scalar, success, gate {passed, basis} and parts with public_block's part fields
    only (why, terms, weights, p_tokens, r_no_hair). Never the oracle gain, report_only or any other raw part."""
    parts = out.get('parts') if isinstance(out.get('parts'), dict) else {}
    gate = out.get('gate') if isinstance(out.get('gate'), dict) else {}
    return {'scalar': out.get('scalar'), 'success': bool(out.get('success')),
            'parts': {k: copy.deepcopy(parts[k]) for k in SCORE_PARTS if k in parts},
            'gate': {k: copy.deepcopy(gate[k]) for k in SCORE_GATE if k in gate}}


def make_score_fn(gains, tasks, target_of, mode='r3a', frozen=None, OS=None):
    """oracle_score.make_score_fn over P25's inputs: score_fn(att, session, ep) for the pump's source, where session
    is a RealSession and ep its CodeActEpisode, or session is a StepEpisode result and ep is None. It returns
    public_score() of the ScoreFn output (S1: the raw output, with the oracle gain, stays inside this function;
    score_fn.report is the ScoreFn's report). Kind 'full' only (ruling 6): a task list holding any other kind is
    refused here, before a pump starts (NIT 3: a small attempt would be voided as a close error), and a small
    attempt is still refused (ValueError)."""
    tasks = list(tasks)
    other = [t for t in tasks if not isinstance(t, dict) or t.get('kind', KIND) != KIND]
    if other:
        raise ValueError(f"P25: reward_v2 applies to kind 'full' only (ruling 6): {len(other)} task(s) of another "
                         f"kind in a pump's task list")
    OS = OS or load_oracle_score()

    def reward_inputs(att, session, ep):
        if att['task'].get('kind', KIND) != KIND:
            raise ValueError("P25: reward_v2 applies to kind 'full' only (ruling 6)")
        if ep is None and isinstance(session, dict):
            return result_inputs(session)
        return episode_inputs(session, ep)
    raw = OS.make_score_fn(reward_inputs, gains, tasks, target_of, mode, frozen=frozen)

    def score_fn(att, session, ep):
        return public_score(raw(att, session, ep))
    score_fn.report = raw.report
    return score_fn


def look_lists(priv):
    """S_look's region lists of the final step's privileged part (names only, never a value): {look_regions,
    look_target_dropped, look_cand_refused}, each a list of LOOK_REGIONS names, or None when S_look was not measured."""
    p = priv if isinstance(priv, dict) else {}
    out = {}
    for k in LOOK_LISTS:
        v = p.get(k)
        out[k] = [r for r in v if r in LOOK_REGIONS] if isinstance(v, list) else None
    return out


def public_block(score, look_mode, priv=None):
    """The record-safe reward block of a ScoreFn output (scalar, success, parts) and the final step's privileged
    part (its region lists only): no mm value, no de2000, nothing private. 'terms' is public because the reward's
    parts must be (NIT 5, ruled 17 Nov 02:2x): terms.shape is a SCALED gain, clip((e_start - e_final) / 0.90) in
    [-1, 1] (S_FIXED_MM, dimensionless), never an mm value; e_start, e_final and the oracle gain stay local-only (the
    result's 'reward_priv')."""
    parts = score.get('parts') if isinstance(score.get('parts'), dict) else {}
    terms = parts.get('terms')
    scalar = score.get('scalar')
    return {'version': VERSION, 'R': scalar, 'valid': None if scalar is None else bool(score.get('success')),
            'why': parts.get('why'),
            'terms': dict(terms) if isinstance(terms, dict) else None,
            'weights': dict(parts['weights']) if isinstance(parts.get('weights'), dict) else None,
            'p_tokens': parts.get('p_tokens'), 'r_no_hair': parts.get('r_no_hair'),
            'shape_in': isinstance(terms, dict) and 'shape' in terms, 'look_mode': look_mode, **look_lists(priv)}


def score_result(result, score_fn, att):
    """Score a StepEpisode result with make_score_fn's function and set result['reward'] to the record-safe block.
    Returns the score function's (public) output; a void result or one without reward inputs (not kind 'full')
    scores nothing (reward None)."""
    if result.get('error') or not isinstance(result.get('reward_priv'), dict):
        result['reward'] = None
        return None
    out = score_fn(att, result, None)
    rp = result['reward_priv']
    result['reward'] = public_block(out, rp.get('look_mode'), rp.get('final_priv'))
    return out
