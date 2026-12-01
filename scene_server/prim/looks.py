"""The skin chain's order and its tint records (P6; BUILD_PLAN M1, C4 row 8, C5; R2 rulings O18 (16:54) and P6
Q1-Q44 (17:28), 15 Nov 2026). chargen scene_server/prim. Pure: numpy, json, hashlib and struct at import; no bpy.

THE CHAIN (one fixed order, STEPS; every change to the skin spec rebuilds it whole from 'clear', so skin_dark is
applied once per fresh chain (C5.1) and the steps that wrap "whatever feeds" an input always wrap the same thing
(C5.3, C5.8)):
  clear          remove every attribute of TINT_ATTRS from the head mesh (a removed part leaves none, C5.9)
  base           mh_skin.build_skin_material on the (index, tone) set's maps, rebuilt in place
  tone_offset    one global multiply of the base colour, face and bust alike; no node at the default
  redness        the per-region red gain; no node at share 0
  bust_match     mh_body_match.apply, default params
  skin_dark      mh_skin_dark.apply, albedo = the face sample x tone_offset's gain
  scalp_tint, scalp_mottle, brow_tint, beard_tint   from the stored TintRecords, tint then mottle (O18, C5.7)
  makeup, garment   M3's steps: register() fills them
  wire_animated  off in tier 1 (ruling 4; mask_source 'none')
  purge          orphan purge (C5.17), then the digests
The Blender side of the steps lives with the chain (P6 phase 2, step 3). This file holds what the parts that WRITE
tints import: the slot table, TintRecord and its rules (Q7: P17's server path and P19 import this module; hairlib
never imports prim).

TINT RECORDS (O18). The hair part computes the scalp tint's weights and mottle parameters and stores them as
hair-part state; the brows and beard parts do the same for theirs. Only the skin chain writes the material
nodes and the mesh attributes, from those records, at every rebuild. A record holds exactly the arguments the
generator passes to its own calls (mh_character/mhc_tools.py):
  scalp  mh_scalp.apply(head, w, rgb, params[, part_share=, part_rgb=, spec_w=])  :421-426, then
         mh_run.scalp_mottle(head, mottle)                                         :427
  brow   mh_scalp.apply(head, w, rgb, params, attr='mh_brow_w', tag='mh_brow_')   :456
  beard  mh_scalp.apply(head, w, rgb, params, attr=mb.ATTR, tag=mb.TAG) when max(w) > 0   :480-481
so the chain gives the generator's nodes by construction. Fields:
  slot        'scalp' | 'brow' | 'beard'; part = the owning part ('hair' | 'brows' | 'beard')
  part_key    the owning part's spec key (64 hex) when the record was written (stale guard)
  w           numpy (nv,) float32 ('<f4'), C-contiguous, finite: one weight per head vertex
  rgb         3 floats: the colour the skin is multiplied toward
  params      the dict passed to mh_scalp.apply, unchanged (Q29: the full dict); it must survive a JSON round trip
  part_share, part_rgb, spec_w   the scalp's prep3 part tone (all three or none; (nv,) float32, 3 floats, (nv,) float32)
  mottle      the scalp's mottle parameters, merged with scalp_mottle's defaults (exactly MOTTLE_KEYS); None otherwise
The record is read-only: its arrays are private read-only buffers (np.frombuffer over a bytes copy, so numpy refuses
to make them writeable), copy.copy and copy.deepcopy return the record itself, pickling is refused (the wire is JSON),
and two records are equal exactly when their digests are. digest() is a sha256 of all of it; skin's digest carries
every applied record's digest, so a stale cache shows. Range is reported, never enforced: the generator does not
clamp the weights.

Who writes, who reads: put_tint(state, record) stores a record in its owning part's state under 'tint' (the hair
step for 'scalp', the brows and beard steps for theirs); clear_tint(state) drops it, and removing a part drops its
state, record included (C5.9). Only the chain reads them: tints_of(parts) in slot order, check_current(records, keys)
before applying (a record whose part_key is not the part's current key fails closed), applies(record) for the
generator's "no tint" rules (in the chain; the writers store the record either way): the brow tint only when its
params have a strength above 0 (mhc_tools.py:453), the beard shadow only when max(w) > 0 (mhc_tools.py:480), the
scalp tint always; apply_call(record) for the generator call's arguments.
"""
import hashlib
import json
import math
import re
import struct

import numpy as np

VERSION = 'looks_v1'
STEPS = ('clear', 'base', 'tone_offset', 'redness', 'bust_match', 'skin_dark', 'scalp_tint', 'scalp_mottle',
         'brow_tint', 'beard_tint', 'makeup', 'garment', 'wire_animated', 'purge')
M3_SLOTS = ('makeup', 'garment')               # filled by register(); empty in M1
TIER1_OFF = ('wire_animated',)                 # ruling 4: tier 1 skips it and records mask_source 'none'


class TintSlot:
    """One tint slot of the chain: its owning part, the mesh attribute(s) and node tag the generator uses for it, and
    the generator's rule for applying it ('always'; 'strength': only when params is not empty and its 'strength' is
    above 0; 'nonzero': only when max(w) > 0)."""
    __slots__ = ('slot', 'part', 'attr', 'tag', 'extra_attrs', 'rule', 'mottle', 'part_tone')

    def __init__(self, slot, part, attr, tag, extra_attrs, rule, mottle, part_tone):
        for k, v in zip(self.__slots__, (slot, part, attr, tag, tuple(extra_attrs), rule, mottle, part_tone)):
            object.__setattr__(self, k, v)

    def __setattr__(self, k, v):
        raise AttributeError('TintSlot is read-only')

    def __repr__(self):
        return f'TintSlot({self.slot!r}, part={self.part!r}, attr={self.attr!r}, tag={self.tag!r}, rule={self.rule!r})'


# attr / tag: mh_hair/mh_scalp.py:24-25 (ATTR, TAG), mhc_tools.py:456 (the brow's), mh_beard/mh_beard.py:82 (ATTR, TAG);
# the part tone's extra attributes are mh_scalp.apply's attr + '_part' and attr + '_spec' (mh_scalp.py:131, :148)
TINT_SLOTS = (
    TintSlot('scalp', 'hair', 'mh_scalp_w', 'mh_scalp_', ('mh_scalp_w_part', 'mh_scalp_w_spec'), 'always', True, True),
    TintSlot('brow', 'brows', 'mh_brow_w', 'mh_brow_', (), 'strength', False, False),
    TintSlot('beard', 'beard', 'mh_beard_w', 'mh_beard_', (), 'nonzero', False, False),
)
SLOT = {s.slot: s for s in TINT_SLOTS}
TINT_ORDER = tuple(s.slot for s in TINT_SLOTS)          # the generator's order: hair, then brows, then beard
TINT_ATTRS = tuple(a for s in TINT_SLOTS for a in (s.attr,) + s.extra_attrs)
MOTTLE_KEYS = ('between', 'blotch', 'blotch_mm', 'cell_mm')   # mh_hair2/mh_run.py:517, scalp_mottle's q (sorted)
_HEX64 = re.compile(r'[0-9a-f]{64}')


class TintError(ValueError):
    """A record that breaks a rule. `reason` names the rule (tests check it): slot, part_key, type, shape, dtype,
    contiguous, finite, nv, rgb, params, part_tone_slot, part_tone_partial, mottle_missing, mottle_unexpected,
    mottle_keys, mottle_value, part, stale."""

    def __init__(self, reason, msg):
        super().__init__(f'tint {reason}: {msg}')
        self.reason = reason


class StaleTint(TintError):
    """A record whose part_key is not its part's current key (Q31: fail closed)."""


def _vec(name, x, nv):
    if not isinstance(x, np.ndarray):
        raise TintError('type', f'{name} must be a numpy array, got {type(x).__name__}')
    if x.ndim != 1 or x.shape[0] == 0:
        raise TintError('shape', f'{name} must be one-dimensional and not empty, got shape {tuple(x.shape)}')
    if x.dtype != np.dtype('<f4'):
        raise TintError('dtype', f"{name} must be float32 ('<f4'), got {x.dtype.str}")
    if not x.flags.c_contiguous:
        raise TintError('contiguous', f'{name} must be C-contiguous')
    if not bool(np.isfinite(x).all()):
        raise TintError('finite', f'{name} holds {int((~np.isfinite(x)).sum())} values that are NaN or infinite')
    if nv is not None and x.shape[0] != int(nv):
        raise TintError('nv', f'{name} has {x.shape[0]} values, the head has {int(nv)} vertices')
    return np.frombuffer(x.tobytes(), dtype='<f4')       # read-only for good: numpy refuses writeable=True on it


def _real(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _rgb(name, x):
    try:
        vals = list(x)
    except TypeError:
        raise TintError('rgb', f'{name} must be 3 numbers') from None
    if len(vals) != 3 or not all(_real(v) and math.isfinite(float(v)) for v in vals):
        raise TintError('rgb', f'{name} must be 3 finite numbers')
    return tuple(float(v) for v in vals)


def _canon_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _params(params):
    if not isinstance(params, dict) or not all(isinstance(k, str) for k in params):
        raise TintError('params', 'params must be a dict with string keys')
    try:
        s = _canon_json(params)
    except (TypeError, ValueError) as e:
        raise TintError('params', f'params must be JSON (finite numbers, strings, lists, dicts): {type(e).__name__}') \
            from None
    if json.loads(s) != params:            # a tuple or a non-JSON number would not come back as it went in
        raise TintError('params', 'params must survive a JSON round trip unchanged (use lists, not tuples)')
    return s


def _mottle(mottle):
    if not isinstance(mottle, dict):
        raise TintError('mottle_missing', 'the scalp record needs its mottle parameters (scalp_mottle runs after the '
                                          'tint in the generator, mhc_tools.py:427)')
    if tuple(sorted(mottle)) != MOTTLE_KEYS:
        raise TintError('mottle_keys', f'mottle must hold exactly {", ".join(MOTTLE_KEYS)} (merged with '
                                       f'scalp_mottle\'s defaults), got {", ".join(sorted(map(str, mottle)))}')
    out = {}
    for k in MOTTLE_KEYS:
        v = mottle[k]
        if not (_real(v) and math.isfinite(float(v))):
            raise TintError('mottle_value', f'mottle {k} must be a finite number')
        out[k] = float(v)
    return _canon_json(out)


class TintRecord:
    """One stored tint (O18). Build it with TintRecord(slot, part_key, w, rgb, params, part_share=, part_rgb=,
    spec_w=, mottle=, nv=): every rule is checked here (TintError), and the result is read-only."""
    __slots__ = ('slot', 'part', 'part_key', 'w', 'rgb', 'params_json', 'part_share', 'part_rgb', 'spec_w',
                 'mottle_json', '_digest')

    def __init__(self, slot, part_key, w, rgb, params, *, part_share=None, part_rgb=None, spec_w=None, mottle=None,
                 nv=None):
        if slot not in SLOT:
            raise TintError('slot', f'slot must be one of {", ".join(TINT_ORDER)}, got {str(slot)[:40]!r}')
        sl = SLOT[slot]
        if not (isinstance(part_key, str) and _HEX64.fullmatch(part_key)):
            raise TintError('part_key', 'part_key must be the owning part\'s spec key (64 lowercase hex)')
        w = _vec('w', w, nv)
        nv = w.shape[0]
        rgb = _rgb('rgb', rgb)
        params_json = _params(params)
        tone = (part_share, part_rgb, spec_w)
        if any(t is not None for t in tone):
            if not sl.part_tone:
                raise TintError('part_tone_slot', f'the part tone (part_share, part_rgb, spec_w) is the scalp\'s only, '
                                                  f'not the {slot}\'s')
            if any(t is None for t in tone):
                raise TintError('part_tone_partial', 'part_share, part_rgb and spec_w come together '
                                                     '(all three or none)')
            part_share = _vec('part_share', part_share, nv)
            part_rgb = _rgb('part_rgb', part_rgb)
            spec_w = _vec('spec_w', spec_w, nv)
        if sl.mottle:
            mottle_json = _mottle(mottle)
        elif mottle is not None:
            raise TintError('mottle_unexpected', f'only the scalp carries a mottle, not the {slot}')
        else:
            mottle_json = None
        for k, v in (('slot', slot), ('part', sl.part), ('part_key', part_key), ('w', w), ('rgb', rgb),
                     ('params_json', params_json), ('part_share', part_share), ('part_rgb', part_rgb),
                     ('spec_w', spec_w), ('mottle_json', mottle_json), ('_digest', None)):
            object.__setattr__(self, k, v)
        object.__setattr__(self, '_digest', self._compute_digest())

    def __setattr__(self, k, v):
        raise AttributeError('TintRecord is read-only')

    def __delattr__(self, k):
        raise AttributeError('TintRecord is read-only')

    def __copy__(self):
        return self                          # read-only: a copy is the record itself

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError('TintRecord is not picklable: it travels as JSON plus float32 blobs (prim/skinspec.tint_wire)')

    def __eq__(self, other):
        if not isinstance(other, TintRecord):
            return NotImplemented
        return self._digest == other._digest

    def __hash__(self):
        return hash(self._digest)

    def __repr__(self):
        return f'TintRecord({self.slot!r}, n={self.w.shape[0]}, digest={self._digest[:12]}...)'

    @property
    def params(self):
        """A fresh copy of the params dict (the record itself never changes)."""
        return json.loads(self.params_json)

    @property
    def mottle(self):
        return None if self.mottle_json is None else json.loads(self.mottle_json)

    @property
    def nv(self):
        return int(self.w.shape[0])

    def _compute_digest(self):
        h = hashlib.sha256()
        h.update(b'tint_v1\0')
        for s in (self.slot, self.part, self.part_key):
            b = s.encode('utf-8')
            h.update(struct.pack('<I', len(b)) + b)
        for a in (self.w, self.part_share, self.spec_w):
            if a is None:
                h.update(b'none')
            else:
                h.update(b'arr' + struct.pack('<Q', a.shape[0]) + a.tobytes())
        meta = {'rgb': list(self.rgb), 'params': self.params, 'part_rgb': None if self.part_rgb is None else
                list(self.part_rgb), 'mottle': self.mottle}
        h.update(_canon_json(meta).encode('utf-8'))
        return h.hexdigest()

    def digest(self):
        """sha256 hex of everything in the record (P6 PREREG §6.1)."""
        return self._digest

    def summary(self):
        """Numbers only: the size, the weight range and the generator's 'verts_tinted' count (w > 0.01)."""
        return {'slot': self.slot, 'nv': self.nv, 'w_min': float(self.w.min()), 'w_max': float(self.w.max()),
                'verts_tinted': int((self.w > 0.01).sum()), 'part_tone': self.part_share is not None,
                'digest': self._digest}


# ---- the owning part's state (writers) ----------------------------------------------------------------------------
def put_tint(state, record):
    """Store `record` as the owning part's tint (the hair step for 'scalp'; the brows and beard steps for theirs)."""
    if not isinstance(record, TintRecord):
        raise TintError('type', f'put_tint stores a TintRecord, got {type(record).__name__}')
    state['tint'] = record
    return record


def clear_tint(state):
    """Drop the part's tint (C5.9: removing a part clears its stored weights). True if there was one."""
    return state.pop('tint', None) is not None


# ---- the chain (the reader) ---------------------------------------------------------------------------------------
def tints_of(parts):
    """The stored records of the parts present, in slot order. parts: {part name: its state mapping (or None)}."""
    out = []
    for sl in TINT_SLOTS:
        st = parts.get(sl.part)
        rec = st.get('tint') if st is not None else None
        if rec is None:
            continue
        if not isinstance(rec, TintRecord):
            raise TintError('type', f'the {sl.part} part\'s tint is not a TintRecord')
        if rec.slot != sl.slot:
            raise TintError('part', f'the {sl.part} part holds a {rec.slot} record; its slot is {sl.slot}')
        out.append(rec)
    return out


def check_current(records, keys):
    """Q31: every record's part_key must be its part's current key (keys: {part: current spec key}); otherwise the
    chain fails closed (StaleTint) and skin stays UNKNOWN."""
    for rec in records:
        cur = keys.get(rec.part)
        if cur != rec.part_key:
            raise StaleTint('stale', f'the {rec.slot} record was written for another {rec.part} than the one this '
                                     f'worker holds (record {rec.part_key[:12]}..., current '
                                     f'{(str(cur)[:12] + "...") if cur else cur})')


def applies(record):
    """The generator's rule for the record's slot (in the chain): the brow tint only when its params are not
    empty and their 'strength' is above 0 (mhc_tools.py:453: `if bpm.get('skin_tint') and
    float(bpm['skin_tint'].get('strength', 0)) > 0`, the record's params being bpm['skin_tint']); the beard shadow only
    when max(w) > 0 (mhc_tools.py:480); the scalp tint whenever a record exists."""
    rule = SLOT[record.slot].rule
    if rule == 'nonzero':
        return float(np.max(record.w)) > 0
    if rule == 'strength':
        p = record.params
        return bool(p) and float(p.get('strength', 0)) > 0
    return True


def apply_call(record):
    """(args, kwargs) of the generator's mh_scalp.apply call after `head`: (w, rgb, params) plus attr and tag, and the
    part tone's three arrays when the record has them. attr and tag are passed for every slot (for the scalp they
    equal mh_scalp.apply's defaults, so the call is the generator's)."""
    sl = SLOT[record.slot]
    kw = {'attr': sl.attr, 'tag': sl.tag}
    if record.part_share is not None:
        kw.update(part_share=record.part_share, part_rgb=list(record.part_rgb), spec_w=record.spec_w)
    return (record.w, list(record.rgb), record.params), kw


def tint_digests(records):
    """[[slot, digest]] of the records, for skin's digest record."""
    return [[r.slot, r.digest()] for r in records]


# ---- M3's steps ---------------------------------------------------------------------------------------------------
_REGISTERED = {}


def register(slot, fn):
    """Fill one of M3's named chain slots (BUILD_PLAN §4: B owns the runner; F registers its steps in its own files).
    Refuses an unknown slot and a slot already filled by another function."""
    if slot not in M3_SLOTS:
        raise ValueError(f'looks.register: {str(slot)[:40]!r} is not a chain slot to fill ({", ".join(M3_SLOTS)})')
    old = _REGISTERED.get(slot)
    if old is not None and old is not fn:
        raise ValueError(f'looks.register: the {slot} slot is already filled')
    _REGISTERED[slot] = fn
    return fn


def registered(slot):
    if slot not in M3_SLOTS:
        raise ValueError(f'looks.registered: {str(slot)[:40]!r} is not a chain slot')
    return _REGISTERED.get(slot)
