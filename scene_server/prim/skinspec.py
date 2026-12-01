"""skin's part spec: built by the authority, checked by the worker; the tint records on the wire (P6; BUILD_PLAN M1
C1-C3; R2 rulings P6 Q9, Q10, Q16, Q30, Q31 and O18; 15 Nov 2026). chargen scene_server/prim. Pure (numpy, json).

The spec (SPEC_FIELDS['skin'] in worker.py is FIELDS here; cache.with_keys adds 'part', 'up' and 'key'):
  index, tone, tone_offset, oiliness, detail, redness   skin.spec_of(document slots, the head record's skin)
  set, roughness_base       the (index, tone) set's tier-1 content sha256s and skin.roughness (skinlib): a library
                            change re-keys skin
  regions                   None, or the sha256 of skinlib.redness_table() when the spec has redness
  tints                     [{'slot', 'part_key', 'digest'}] of the stored TintRecords, in slot order (Q10: a stale
                            cache shows in the key). The records themselves travel beside the spec (tint_wire): their
                            arrays as blobs, the rest as JSON; the worker rebuilds each TintRecord and refuses one
                            whose digest differs (tint_unwire)
'up' carries face and hair, brows, beard and top: a key, or cache.ABSENT for a part the document does not have.
"""
import math
import re

import numpy as np

from prim import looks as LK
from prim import skin as SK

VERSION = 'skinspec_v1'
_HEX64 = re.compile(r'[0-9a-f]{64}')
ARRAYS = ('w', 'part_share', 'spec_w')


def _hex64(v):
    return isinstance(v, str) and bool(_HEX64.fullmatch(v))


def _real(v, lo, hi, open_lo=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return False
    return (lo < v if open_lo else lo <= v) and v <= hi


def _tone_offset(v):
    return isinstance(v, dict) and sorted(v) == ['lighter_share', 'warmer_share'] and \
        _real(v['lighter_share'], *SK.RANGES['lighter_share']) and _real(v['warmer_share'], *SK.RANGES['warmer_share'])


def _redness(v):
    """Regions with a non-zero share (key order is free: the wire and the canonical JSON sort keys; the chain applies
    them in REDNESS_REGIONS' order)."""
    return isinstance(v, dict) and all(r in SK.REDNESS_REGIONS and _real(s, 0.0, SK.RANGES['redness'][1], True)
                                       for r, s in v.items())


def _tints(v):
    if not isinstance(v, list) or len(v) > len(LK.TINT_ORDER):
        return False
    order = []
    for t in v:
        if not (isinstance(t, dict) and sorted(t) == ['digest', 'part_key', 'slot'] and t['slot'] in LK.SLOT and
                _hex64(t['part_key']) and _hex64(t['digest'])):
            return False
        order.append(LK.TINT_ORDER.index(t['slot']))
    return order == sorted(set(order))


FIELDS = {
    'index': lambda v: isinstance(v, int) and not isinstance(v, bool) and 0 <= v < SK.N_INDEX,
    'tone': lambda v: isinstance(v, str) and v in SK.tones_active(),
    'tone_offset': _tone_offset,
    'oiliness': lambda v: _real(v, *SK.RANGES['oiliness']),
    'detail': lambda v: _real(v, *SK.RANGES['detail']),
    'redness': _redness,
    'set': lambda v: isinstance(v, dict) and sorted(v) == ['basecolor', 'normal', 'srmf'] and
    all(_hex64(x) for x in v.values()),
    'roughness_base': lambda v: _real(v, 0.0, 10.0, True),
    'regions': lambda v: v is None or _hex64(v),
    'tints': _tints,
}


def spec_problem(spec):
    """None, or the first cross-field problem of a skin spec whose fields passed FIELDS."""
    if bool(spec['redness']) != (spec['regions'] is not None):
        return 'skin: regions must name the region table exactly when the spec has redness'
    return None


def build_spec(slots, head_skin, lib, records=(), region_table=None):
    """The authority's skin spec (without 'part', 'up', 'key'). Raises skin.SkinRefused (no skin source, a bad row,
    a redness region the table lacks) or skinlib.SkinLibError (a set that fails its checks)."""
    base = SK.spec_of(slots, head_skin)
    s = lib.get(base['index'], base['tone'])
    regions = None
    if base['redness']:
        if region_table is None:
            raise SK.SkinRefused('skin: no redness region table')
        table, regions = region_table()
        missing = [r for r in base['redness'] if r not in table]
        if missing:
            raise SK.SkinRefused(f'skin: redness region {missing[0]!r} has no UV boxes yet')
    recs = list(records)
    if [r.slot for r in recs] != [x for x in LK.TINT_ORDER if x in {r.slot for r in recs}]:
        raise ValueError('skin: tint records must come in slot order, one per slot (looks.tints_of)')
    tints = [{'slot': r.slot, 'part_key': r.part_key, 'digest': r.digest()} for r in recs]
    return dict(base, **s.spec_fields(), regions=regions, tints=tints)


# ------------------------------------------------------------------------------------------------- tints on the wire
def tint_wire(records, first_blob=0):
    """(metas, blobs, blob_of) for materialize: each record's JSON part, its arrays as '<f4' bytes, and
    {'tint:<slot>:<array>': blob index} counted from first_blob."""
    metas, blobs, blob_of = [], [], {}
    for r in records:
        metas.append({'slot': r.slot, 'part_key': r.part_key, 'digest': r.digest(), 'rgb': list(r.rgb),
                      'params': r.params, 'part_rgb': None if r.part_rgb is None else list(r.part_rgb),
                      'mottle': r.mottle})
        for a in ARRAYS:
            x = getattr(r, a)
            if x is not None:
                blob_of[f'tint:{r.slot}:{a}'] = first_blob + len(blobs)
                blobs.append(x.astype('<f4').tobytes())
    return metas, blobs, blob_of


META_KEYS = ('slot', 'part_key', 'digest', 'rgb', 'params', 'part_rgb', 'mottle')     # tint_wire's, exactly


def tint_blob_names(spec_tints):
    """The blob_of names the spec's tints may use ('tint:<slot>:<array>')."""
    return {f'tint:{t["slot"]}:{a}' for t in spec_tints for a in ARRAYS}


def tint_unwire(spec_tints, metas, blobs, blob_of, nv):
    """The worker side: TintRecords rebuilt from the wire, checked against the spec's tints (same slots, part keys
    and digests, in order). Raises looks.TintError on any difference, and on unknown input (review NIT 11): a record
    field tint_wire does not write, or a 'tint:' blob name no spec entry has."""
    if not isinstance(metas, list) or len(metas) != len(spec_tints):
        raise LK.TintError('type', 'the tint records do not match the spec\'s tints')
    extra = sorted(k for k in (blob_of if isinstance(blob_of, dict) else {})
                   if isinstance(k, str) and k.startswith('tint:') and k not in tint_blob_names(spec_tints))
    if extra:
        raise LK.TintError('type', f'blob_of names {len(extra)} tint array(s) no spec entry has')
    out = []
    for t, m in zip(spec_tints, metas):
        if not isinstance(m, dict) or m.get('slot') != t['slot'] or m.get('part_key') != t['part_key']:
            raise LK.TintError('slot', 'a tint record does not match its spec entry')
        if sorted(m) != sorted(META_KEYS):
            raise LK.TintError('type', f'the {t["slot"]} record\'s fields are not tint_wire\'s')
        arr = {}
        for a in ARRAYS:
            i = blob_of.get(f'tint:{t["slot"]}:{a}') if isinstance(blob_of, dict) else None
            if i is None:
                arr[a] = None
                continue
            if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(blobs) or len(blobs[i]) % 4:
                raise LK.TintError('type', f'the {t["slot"]} record\'s {a} blob is missing or not float32')
            arr[a] = np.frombuffer(blobs[i], '<f4').copy()
        if arr['w'] is None:
            raise LK.TintError('type', f'the {t["slot"]} record has no weights')
        r = LK.TintRecord(t['slot'], t['part_key'], arr['w'], m.get('rgb'), m.get('params'),
                          part_share=arr['part_share'], part_rgb=m.get('part_rgb'), spec_w=arr['spec_w'],
                          mottle=m.get('mottle'), nv=nv)
        if r.digest() != t['digest'] or m.get('digest') != t['digest']:
            raise LK.TintError('stale', f'the {t["slot"]} record\'s digest is not the spec\'s')
        out.append(r)
    return out
