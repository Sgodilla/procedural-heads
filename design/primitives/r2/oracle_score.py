"""oracle_r2's score_fn: the R2Source / evaluation plug-in (r1_codeact/r2_source.py score_fn; ruling C3 and TS13 (d))
with N1, under the 16 Nov 09:17 rulings. Package R2h-a.

reward_v2 is pinned byte-identical: this module only feeds it. score_fn(att, session, ep) returns
{'scalar', 'success', 'parts', 'gate'}, as R2Source.score does:
  scalar  reward_v2.reward(inputs, S_FIXED_MM)['R'], or None (N1: a non-finite input term or R; or a target with no
          successful oracle run, which is excluded and counted, never scored without a gain).
          Validity before N1 (ruled 16 Nov 22:0x): N1 first checks only reward_v2.validity's own numbers
          (VALIDITY_NUMERIC); an episode reward_v2.validity calls invalid then scores R_FAIL whatever its reward terms
          hold (an invalid episode has no e_final or s_look to give: None there would drop a failure from the
          averages and flatter a model); the terms' N1 (TERM_NUMERIC) applies to valid episodes only. An episode
          invalid on a flag (flags_invalid: validity's checks before any number) scores R_FAIL even when its tokens,
          turns or wall time are not finite (P25 review NIT 3): an invalid episode never scores None.
  parts   report-only: reward_v2's terms and weights; 'r_no_hair', the renormalised sum over the active non-hair
          weights; the env and camera outcomes the inputs carry (Q8 note: S_look is computed under one
          evaluation light, so the env and camera choices are not scored in R3a).
Mode 'r3a':
  - s_hair = 0.0 (hair is not in the build set, so the term is neutral). An input s_hair other than 0 is refused.
  - makeup_extra = 0, asserted.
  - S_FIXED_MM = 0.90 (reward_v2's pinned pair-form value), DELTA_MM = 0.5 (as pinned).
  - oracle_gain_mm per target = the median, over oracle_r2's successful solver runs on that target, of
    (e_start - e_final) from the rebuild (oracle_gains()). Only runs of this oracle VERSION, made with pinned tables
    (tables_standin False) and scored in reward_v2's metric (METRIC) count; frozen mode refuses any other run.
  - a target with no gain is excluded: filter_tasks() drops its tasks from the task list (counted, reported), and
    make_score_fn refuses a task list that still holds one (an unscored task would drop its groups and could stop
    the run at DROP_STOP_FRACTION). target_of(att) -> target id is required (gains are keyed by target, not task).
Any other mode: the reward inputs must provide s_hair, or make_score_fn refuses at construction.
The reward inputs (validity, e_start, e_final, s_look, tokens, ...) come from P25's rebuild and reward code through
the reward_inputs callable; until P25 lands, tests pass a stand-in. reward_v2.py's sha256 is checked against
REWARD_V2_SHA256 (pinned to d3e9a27's blob, fix round 1): a mismatch refuses; None would refuse in frozen mode.
refuse_constant() is the launcher's pre-run check (R3 launcher risk 2): a constant score_fn, or one where do-nothing
does not score below the solver on at least 2 dev targets, is refused.
"""
import hashlib
import math
import statistics

from . import r2_inputs as INP
from . import oracle_tables as TB
from .oracle_r2 import VERSION

INP.activate()
RW = INP.load('r2_reward_v2', 'serverlib/reward_v2.py')

REWARD_V2_SHA256 = '9535ff81f54292a0f731d808c3952b4f8413fb8ec16946dcfe24311176eeae66'   # d3e9a27's blob
MODES = ('r3a', 'r3')
S_FIXED_MM_R3A = 0.90              # Q8 (ii): reward_v2's pinned pair-form value
DELTA_MM_R3A = 0.5                 # Q8 (ii): as pinned
REQUIRED = ('submitted', 'rebuild_ok', 'rebuild_equals_live', 'guard_refused_at_submit', 'tokens', 'turns',
            'turn_cap', 'wall_s', 'wall_cap_s', 'e_start', 'e_final', 's_look')
NUMERIC = ('tokens', 'turns', 'turn_cap', 'wall_s', 'wall_cap_s', 'e_start', 'e_final', 's_look', 's_hair',
           'makeup_extra', 'oracle_gain_mm')
VALIDITY_NUMERIC = ('tokens', 'turns', 'turn_cap', 'wall_s', 'wall_cap_s')     # what reward_v2.validity compares
TERM_NUMERIC = tuple(k for k in NUMERIC if k not in VALIDITY_NUMERIC)          # read only for a valid episode
REPORT_ONLY = ('light_diff_az_deg', 'light_diff_el_deg', 'pose_diff_yaw_deg', 'pose_diff_pitch_deg')
METRIC = ('reward_v2_face_p95_vertex_mm/face_mask_sha256='       # the e_start / e_final metric oracle gains must be
          '70714a3103a57701da216ab06c5a14acdc080eb6cf73801ec168594c46d73748')   # in: the fixed face mask (S2 pin)
NO_CAP = ('wall_cap_s',)                    # +inf here means no cap (reward_v2.validity compares wall_s <= it)

finite = TB.finite
VALIDITY_FLAGS = ('submitted', 'rebuild_ok', 'rebuild_equals_live', 'guard_refused_at_submit')   # validity's first 4


def flags_invalid(inp):
    """True when reward_v2.validity fails on one of its flags (its first four checks, before any number): no submit,
    a failed rebuild, a rebuild that differs, a guard refusal. Such an episode is invalid whatever its numbers hold."""
    return not inp.get('submitted') or not inp.get('rebuild_ok') or not inp.get('rebuild_equals_live') or \
        bool(inp.get('guard_refused_at_submit'))


def frozen_mode():
    return INP.summary().get('mode') == 'frozen'


def reward_v2_sha256():
    with open(RW.__file__, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def pin_problems(frozen):
    out = []
    sha = reward_v2_sha256()
    if REWARD_V2_SHA256 is None:
        if frozen:
            out.append('REWARD_V2_SHA256 is None: PREREG_R3a has not pinned reward_v2 (dev runs only)')
    elif sha != REWARD_V2_SHA256:
        out.append(f'reward_v2.py sha256 {sha[:12]}... is not the pinned {REWARD_V2_SHA256[:12]}...')
    if RW.S_FIXED_MM.get('pair') != S_FIXED_MM_R3A or RW.DELTA_MM != DELTA_MM_R3A:
        out.append(f'reward_v2 constants moved: S_FIXED_MM pair {RW.S_FIXED_MM.get("pair")}, DELTA_MM {RW.DELTA_MM}')
    return out


def foreign(r):
    """Why a run may not give an oracle gain, or None (SHOULD 10)."""
    if r.get('oracle') != VERSION:
        return f'oracle {r.get("oracle")!r} is not {VERSION!r}'
    if r.get('tables_standin') is not False:
        return 'made with stand-in tables'
    if r.get('metric') != METRIC:
        return f'metric {r.get("metric")!r} is not {METRIC!r}'
    return None


def oracle_gains(runs, frozen=None):
    """Q8 (ii): runs = [{'target', 'ok', 'e_start', 'e_final', 'oracle', 'tables_standin', 'metric'}] of
    oracle_r2's solver runs (rebuild errors). A run of another oracle version, with stand-in tables or in another
    metric is dropped and counted (frozen mode: refused, ValueError). Returns (gains {target: median of e_start -
    e_final over its successful runs}, excluded [targets with no successful run], report {'n_targets',
    'n_excluded_targets', 'n_foreign_runs', 'median_gain_mm' (report-only)})."""
    frozen = frozen_mode() if frozen is None else frozen
    bad = [(r.get('target'), foreign(r)) for r in runs if foreign(r)]
    if bad and frozen:
        raise ValueError(f'frozen mode: {len(bad)} runs may not give oracle gains, e.g. {bad[0]}')
    by, seen = {}, []
    for r in runs:
        t = r['target']
        if t not in seen:
            seen.append(t)
        if foreign(r):
            continue
        if r.get('ok') and finite(r.get('e_start')) and finite(r.get('e_final')):
            by.setdefault(t, []).append(float(r['e_start']) - float(r['e_final']))
    gains = {t: statistics.median(v) for t, v in by.items()}
    excluded = [t for t in seen if t not in gains]
    rep = {'n_targets': len(seen), 'n_excluded_targets': len(excluded), 'n_foreign_runs': len(bad),
           'median_gain_mm': statistics.median(gains.values()) if gains else None}
    return gains, excluded, rep


def filter_tasks(tasks, gains, target_of):
    """SHOULD 11: the task list without the tasks whose target has no oracle gain. Returns (kept tasks, dropped
    tasks, report {'n_tasks', 'n_dropped_tasks', 'dropped_targets'})."""
    kept, dropped = [], []
    for t in tasks:
        (kept if target_of(t) in gains else dropped).append(t)
    return kept, dropped, {'n_tasks': len(tasks), 'n_dropped_tasks': len(dropped),
                           'dropped_targets': sorted({str(target_of(t)) for t in dropped})}


def no_hair_value(r):
    """Q8 (i), report-only: reward_v2's raw sum renormalised over the active non-hair weights, then its penalties."""
    if not r.get('valid'):
        return r['R']
    terms = {k: v for k, v in r['terms'].items() if k != 'hair'}
    w = {k: RW.W[k] for k in terms}
    tot = sum(w.values())
    raw = sum(w[k] / tot * terms[k] for k in terms) if tot else 0.0
    return RW.clip(raw - r['p_makeup'] - r['p_tokens'])


class ScoreFn:
    """score_fn(att, session, ep) for R2Source and the evaluation driver. reward_inputs(att, session, ep) -> dict of
    REQUIRED (and, outside r3a, s_hair); gains: {target: oracle_gain_mm}; tasks: the task list the run draws from
    (already filtered: every task's target has a gain); target_of(task or att) -> the target's id (required)."""

    def __init__(self, reward_inputs, gains, tasks, target_of, mode, provides=(), frozen=None):
        if mode not in MODES:
            raise ValueError(f'mode {mode!r}: one of {MODES}')
        if mode != 'r3a' and 's_hair' not in provides:
            raise ValueError(f'mode {mode!r}: the reward inputs must provide s_hair (Q8 (i)); refused at construction')
        frozen = (INP.summary().get('mode') == 'frozen') if frozen is None else frozen
        probs = pin_problems(frozen)
        if probs:
            raise RuntimeError('score_fn refuses: ' + '; '.join(probs))
        if not callable(reward_inputs):
            raise ValueError('reward_inputs must be callable')
        bad = {t: g for t, g in dict(gains).items() if not finite(g)}
        if bad:
            raise ValueError(f'non-finite oracle gains: {sorted(bad)[:5]}')
        if not callable(target_of):
            raise ValueError('target_of is required: gains are keyed by target id, not task id')
        tasks = list(tasks or [])
        if not tasks:
            raise ValueError('tasks is empty: the unscored check would pass vacuously (N5)')
        unscored = [t for t in tasks if target_of(t) not in gains]
        if unscored:
            raise ValueError(f'{len(unscored)} tasks have no oracle gain for their target: filter_tasks() first')
        self.reward_inputs, self.gains, self.mode, self.target_of = reward_inputs, dict(gains), mode, target_of
        self.s_fixed = S_FIXED_MM_R3A
        self.nonfinite = []

    @staticmethod
    def _nonfinite(inp, keys):
        return [k for k in keys if k in inp and not finite(inp[k])
                and not (k in NO_CAP and isinstance(inp[k], float) and inp[k] == math.inf)]

    def _none(self, why, parts=None):
        return {'scalar': None, 'success': False, 'parts': dict(parts or {}, why=why),
                'gate': {'passed': False, 'basis': why}}

    def __call__(self, att, session, ep):
        tgt = self.target_of(att)
        if tgt not in self.gains:
            raise KeyError(f'target {tgt!r} has no oracle gain: the task list was not filtered (fail closed)')
        inp = dict(self.reward_inputs(att, session, ep))
        miss = [k for k in REQUIRED if k not in inp]
        if miss:
            raise KeyError(f'the reward inputs lack {miss} (fail closed)')
        if self.mode == 'r3a':
            if inp.get('s_hair', 0.0) != 0.0:
                raise ValueError(f'r3a: s_hair {inp["s_hair"]!r} given; hair is not in the build set (Q8 (i))')
            if inp.get('makeup_extra', 0) != 0:
                raise AssertionError(f'r3a: makeup_extra {inp["makeup_extra"]!r} is not 0 (Q8)')
            inp['s_hair'], inp['makeup_extra'] = 0.0, 0
        elif 's_hair' not in inp:
            raise KeyError('the reward inputs lack s_hair (fail closed)')
        inp['oracle_gain_mm'] = self.gains[tgt]
        nf = self._nonfinite(inp, VALIDITY_NUMERIC)
        if nf and flags_invalid(inp):   # P25 review NIT 3: an invalid episode never scores None
            inp = dict(inp, **{k: 0 for k in nf})   # validity fails on a flag first; these numbers are never compared
            nf = []
        if nf:
            self.nonfinite.append((tgt, nf))
            return self._none(f'non-finite reward input {nf} (N1)')
        valid, _ = RW.validity(inp)
        if valid:                       # P25 item 5: the terms' N1 only for a valid episode
            nf = self._nonfinite(inp, TERM_NUMERIC)
            if nf:
                self.nonfinite.append((tgt, nf))
                return self._none(f'non-finite reward input {nf} (N1)')
        r = RW.reward(inp, self.s_fixed)
        if not finite(r['R']):
            self.nonfinite.append((tgt, ['R']))
            return self._none('non-finite R (N1)')
        parts = {k: r.get(k) for k in ('terms', 'weights', 'p_makeup', 'p_tokens', 'why') if k in r}
        parts['r_no_hair'] = no_hair_value(r)
        parts['report_only'] = {k: inp[k] for k in REPORT_ONLY if k in inp}
        parts['oracle_gain_mm'] = self.gains[tgt]
        return {'scalar': float(r['R']), 'success': bool(r['valid']), 'parts': parts,
                'gate': {'passed': bool(r['valid']), 'basis': f'reward_v2 ({self.mode}), S_FIXED_MM {self.s_fixed}'}}

    def report(self):
        return {'mode': self.mode, 'nonfinite': list(self.nonfinite)}


def make_score_fn(reward_inputs, gains, tasks, target_of, mode='r3a', provides=(), frozen=None):
    return ScoreFn(reward_inputs, gains, tasks, target_of, mode, provides, frozen)


def refuse_constant(scores, baseline='do_nothing', solver='oracle_r2', min_targets=2):
    """The launcher's pre-run check on a score_fn: scores = {policy: {target: scalar}}. Problems ([] = fine): every
    finite score equal (a constant score_fn); fewer than min_targets targets where the baseline scores strictly below
    the solver."""
    out = []
    vals = [v for per in scores.values() for v in per.values() if finite(v)]
    if not vals:
        return ['no finite score at all']
    if max(vals) == min(vals):
        out.append(f'the score function is constant ({vals[0]!r} on {len(vals)} scores)')
    base, sol = scores.get(baseline, {}), scores.get(solver, {})
    wins = [t for t in base if t in sol and finite(base[t]) and finite(sol[t]) and base[t] < sol[t]]
    if len(wins) < min_targets:
        out.append(f'{baseline} scores below {solver} on {len(wins)} targets, fewer than {min_targets}')
    return out


INP.e7_guard('r2.oracle_score')
