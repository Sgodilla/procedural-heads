"""Licence lanes and the hair-style catalogue (PREREG P16 section 5: L-a', L-b, L-c, L-f, L-g). chargen P16, hairlib
core: numpy and the standard library; no bpy.

  BOX    the literal set of styles that may go to a box (S10). At import, BOX must equal the licence guard's own
         (non-DiffLocks) styles and be disjoint from its DiffLocks styles (licence_guard.hair_style_kinds), or the
         import raises: a new 'coil' or 'p1' style in styles2.json, or a missing styles2.json (a box without it), makes
         this module refuse to load until a ruling changes the literal (fail closed).
  LOCAL  the generator's lane (the laptop): LOCAL.load(key) loads any style styles2.json lists. Lanes are constants,
         never arguments: server code imports BOX and box_load; only this file assigns LOCAL (L-b, L5).

box_load(key) evaluates every check on every call and refuses (LicenceRefusal, carrying the whole reason set) on any:
  'not a BOX key', 'manifest kind difflocks', 'store meta kind difflocks', 'sidecar missing',
  'sidecar kind disagrees', 'guard refuses by sha' (the guard's check of the file and its members against the pinned
  licence list; the guard fails closed without licence_list.json and its pin, so then every key is refused).
An unknown kind raises (the guard's BuildError for styles2.json, ValueError for a store file's meta).

style_entry(sidecar, styles2_row, files) is a style's resolved entry (P17 RP1): the dicts t_hair_place's merges give
from the stored style and its styles2.json row, with grey_frac 0.0 and cool 0.0 written out when absent (every reader
defaults them to 0.0). build_box writes one per BOX style; the generator's stable_v1 glue resolves through it too.

build_box(...) writes the box catalogue folder (L-c, L-f, L-g): catalogue.json and the ref_head copy with its
provenance sidecar; catalogue.json also lists the guard's files (RP7) and records the lash rule (L-g: rule (c') stores
no per-vertex data, so there is no lash table). MetaHuman-derived: D: and boxes only, never git (L-h). It writes
nothing into the store folder and never edits styles2.json. load_catalogue(cat_dir) reads catalogue.json back and
refuses a catalogue whose version, builder or lash rule record differs from this code's (L-g).
"""
import hashlib
import importlib.util
import json
import os
import sys
import types

import numpy as np

from . import lashroots as _lr
from . import place as _pl
from . import tint as _tint

BOX = frozenset({'afro_4b', 'braids', 'curly_3b_long', 'curly_3c_medium', 'curly_3c_short', 'fade_4c', 'puff_4a',
                 'short_4a', 'twa_4c', 'twists'})
HERE = os.path.dirname(os.path.realpath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GUARD_PATH = os.path.join(ROOT, 'design', 'primitives', 'serverlib', 'licence_guard.py')
GUARD_NAME = 'scene_server_hairlib_licence_guard'
STORE = '/data/chargen_data/metahuman/hair2_work/store'
CATALOGUE_DIR = '/data/chargen_data/metahuman/hair2_work/box_catalogue'   # build_box's folder (beside, not in, STORE)
VERSION = 3                    # catalogue.json's format (2: P17 RP1 / RP7 fields; 3: rule (c')'s lash record, no lash table)
BUILDER = 'stable_v1'
REASONS = ('not a BOX key', 'manifest kind difflocks', 'store meta kind difflocks', 'sidecar missing',
           'sidecar kind disagrees', 'guard refuses by sha')
# L-f / L7: what built each key of ref_head.npz (mh_run.job_build, mh_run.py:355-364, traced in P16 step 7)
REF_HEAD_PROVENANCE = {
    'V': 'metahuman: ctx.V0, the reference head mh01 imported from its MetaHuman DNA (mh_run.load_head)',
    'meta.id': 'metahuman: the head manifest id of mh01',
    'meta.vertex_hash': 'metahuman: mh_run.vhash(ctx.V0)',
    'meta.build_scalp': 'constant: mh_store.BUILD_SCALP',
    'meta.scalp': "metahuman: mh_groom.scalp_region(ctx, BUILD_SCALP)['record'] (the head topology's UV hairline on V0)",
    'meta.frame': 'metahuman: ctx.fr, the head frame of V0 (landmark vertices and a sphere fit on the outer skin)',
    'meta.crown': 'metahuman: hairfit.from_chart on ctx.fr (centre, radius) at fixed angles',
}


class LicenceRefusal(Exception):
    """box_load(): the key is refused; .reasons is the full reason set, .guard the guard's refused rows (if any)."""

    def __init__(self, key, reasons, guard=None):
        self.key, self.reasons, self.guard = key, frozenset(reasons), guard
        super().__init__(f'hair style {key!r} refused for the box lane: {sorted(self.reasons)}')


def _guard():
    """licence_guard.py, loaded once by its path, under a private name."""
    g = sys.modules.get(GUARD_NAME)
    if g is None:
        spec = importlib.util.spec_from_file_location(GUARD_NAME, GUARD_PATH)
        g = importlib.util.module_from_spec(spec)
        sys.modules[GUARD_NAME] = g
        try:
            spec.loader.exec_module(g)
        except BaseException:
            sys.modules.pop(GUARD_NAME, None)
            raise
    return g


def check_box(manifest=None):
    """L-a': raises RuntimeError unless BOX equals the guard's own styles and is disjoint from its DiffLocks styles.
    Returns (DiffLocks styles {key: source id}, own styles, the manifest's sha256)."""
    g = _guard()
    dl, own, msha = g.hair_style_kinds(manifest or g.MANIFEST)
    if set(own) != BOX or BOX & set(dl):
        raise RuntimeError(f'BOX {sorted(BOX)} is not the guard\'s own-style set {sorted(own)} (or meets its DiffLocks '
                           f'set): a ruling must change the literal (Q12)')
    return dl, own, msha


check_box()                                    # at import: fail closed

_LANE = {}


def list_lane():
    """'a' when the adopted, pinned licence list is a lane-a list, else 'b' (any doubt about the list: 'b', the strict
    lane). Lane a is U3 (a), chosen by the user (again 21 Nov 2026): DiffLocks-derived groom files may go on
    rented boxes, purged and the box destroyed after each run; the set made with them is non-commercial research
    only. Read once per list file state."""
    g = _guard()
    try:
        st = os.stat(g.LIST_PATH)
        key = (g.LIST_PATH, st.st_mtime_ns, st.st_size)
        if key not in _LANE:
            _LANE.clear()
            _LANE[key] = 'a' if g.load_list(current=False).lane == 'a' else 'b'
        return _LANE[key]
    except Exception:                                  # noqa: BLE001  no list, no pin, a refused list: the strict lane
        return 'b'


def box_keys(manifest=None):
    """The styles the box lane serves: BOX (our own styles), plus the manifest's DiffLocks styles under a lane-a list."""
    if list_lane() != 'a':
        return BOX
    g = _guard()
    dl, _own, _msha = g.hair_style_kinds(manifest or g.MANIFEST)
    return BOX | frozenset(dl)


def _paths(key, store):
    return os.path.join(store, f'{key}.npz'), os.path.join(store, f'{key}.json')


def _meta_kind(npz):
    with np.load(npz, allow_pickle=False) as z:
        kind = json.loads(str(z['meta'])).get('kind')
    if kind not in _guard().KINDS:
        raise ValueError(f'{npz}: store meta kind {str(kind)[:30]!r} is not one the guard knows')
    return kind


def box_reasons(key, store=None, manifest=None, list_path=None, expect_sha256=None):
    """(the set of refusal reasons for loading `key` into the box lane, the guard's refused rows). Every check runs on
    every call (S8)."""
    g = _guard()
    store = store or STORE
    dl, _own, _msha = g.hair_style_kinds(manifest or g.MANIFEST)       # raises on an unknown kind (L4)
    reasons = set()
    lane_a = list_lane() == 'a'                        # U3 (a): the DiffLocks styles are box styles too
    if key not in (BOX | frozenset(dl) if lane_a else BOX):
        reasons.add('not a BOX key')
    if key in dl and not lane_a:
        reasons.add('manifest kind difflocks')
    npz, js = _paths(key, store)
    mk = None
    if os.path.isfile(npz):
        mk = _meta_kind(npz)
        if mk == 'difflocks' and not lane_a:
            reasons.add('store meta kind difflocks')
    if not os.path.isfile(js):
        reasons.add('sidecar missing')
    else:
        with open(js) as f:
            sk = json.load(f).get('kind')
        if sk != mk:
            reasons.add('sidecar kind disagrees')
    rows = None
    if os.path.isfile(npz):
        v = g.check_bundle(g.manifest_from_paths([(npz, f'hair_store/{key}.npz')]), list_path, expect_sha256)
    else:
        v = {'ok': False, 'refused': [{'path': npz, 'why': ['the store file is missing']}]}
    if not v['ok']:
        reasons.add('guard refuses by sha')
        rows = v.get('refused')
    return reasons, rows


def box_load(key, store=None):
    """The box lane's only loader: (groups, meta) of a BOX style after every check passes (module text)."""
    reasons, rows = box_reasons(key, store)
    if reasons:
        raise LicenceRefusal(key, reasons, rows)
    return _pl.load(_paths(key, store or STORE)[0])


def _local_load(key, store=None):
    """The local lane (the generator on the laptop): (groups, meta) of any style styles2.json lists."""
    g = _guard()
    dl, own, _msha = g.hair_style_kinds(g.MANIFEST)
    if key not in dl and key not in own:
        raise KeyError(f'no style {key!r} in styles2.json')
    return _pl.load(_paths(key, store or STORE)[0])


LOCAL = types.SimpleNamespace(name='local', load=_local_load)


# ------------------------------------------------------------------------------------------------ the box catalogue
def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def _file_rec(path):
    return {'sha256': _sha(path), 'bytes': int(os.path.getsize(path))}


def style_entry(sidecar, styles2_row, files=None):
    """A style's resolved entry (P17 RP1). sidecar: the store's <style>.json; styles2_row: its styles2.json entry;
    files: {'npz': path, 'json': path} for the sha256 and byte fields (left out when None). 'lane' is 'BOX' for a BOX
    key of an own kind, else 'LOCAL' (a constant of the key, never an argument: L-b). Every dict is what
    t_hair_place's per-key merges give without call arguments: scalp, edge and thin on place.HEAD_DEFAULTS; colour on
    the sidecar's colour_look (grey_frac 0.0 when absent); scalp_tint on SCALP_TINT_DEFAULTS (cool 0.0 when absent,
    part_tone moved out to its own field); mottle on MOTTLE_DEFAULTS; baby {count, length_mm} as baby_look gives them
    (baby.params_of's defaults: n 300 coil / 600 plain, length_mm [2, 7] coil / [4, 15] plain), or None."""
    sc = sidecar
    row = styles2_row or {}
    kind = sc.get('kind')
    if kind not in _guard().KINDS:
        raise ValueError(f'style {sc.get("style")!r}: kind {str(kind)[:30]!r} is not one the guard knows')
    lane = 'BOX' if ((sc.get('style') in BOX and kind != 'difflocks') or
                     (kind == 'difflocks' and list_lane() == 'a')) else 'LOCAL'
    params = sc.get('params') or {}
    rp = row.get('params') or {}
    colour = {**sc['colour_look'], **(rp.get('colour') or {})}
    colour.setdefault('grey_frac', 0.0)
    st = {**_tint.SCALP_TINT_DEFAULTS, **(params.get('scalp_tint') or {})}
    part_tone = st.pop('part_tone', None)
    st.setdefault('cool', 0.0)
    bl = sc.get('baby_look')
    baby = None
    if bl:
        coil = bl.get('kind') == 'coil'
        baby = {'count': int(bl.get('n', 300 if coil else 600)),
                'length_mm': list(bl.get('length_mm', [2.0, 7.0] if coil else [4, 15]))}
    e = {'name': sc['style'], 'kind': kind, 'group': row.get('group'), 'lane': lane,
         'scalp': {**_pl.HEAD_DEFAULTS['scalp'], **(row.get('scalp') or {})},
         'edge': {**_pl.HEAD_DEFAULTS['edge'], **(row.get('edge') or {})},
         'thin': {**_pl.HEAD_DEFAULTS['thin'], **(row.get('thin') or {})},
         'colour': colour, 'scalp_tint': st, 'part_tone': part_tone,
         'mottle': {**_tint.MOTTLE_DEFAULTS, **(row.get('mottle') or {})},
         'baby': baby, 'fibre_root_um': (sc.get('thickness') or {}).get('root_radius_um'),
         'lowest_point_rel_chin_mm': sc.get('lowest_point_rel_chin_mm'), 'seed': sc.get('seed')}
    if files:
        for k in ('npz', 'json'):
            fr = _file_rec(files[k])
            e[f'{k}_sha256'], e[f'{k}_bytes'] = fr['sha256'], fr['bytes']
    return e


def local_entry(key, store=None, styles=None):
    """style_entry of a store style for the generator's stable_v1 glue (the LOCAL lane; any kind)."""
    store = store or STORE
    npz, js = _paths(key, store)
    with open(js) as f:
        side = json.load(f)
    if styles is None:
        with open(_guard().MANIFEST) as f:
            styles = json.load(f)['styles']
    return style_entry(side, styles.get(key) or {}, {'npz': npz, 'json': js})


def build_box(out_dir, store=None, manifest=None):
    """Write the box catalogue folder: catalogue.json (with the lash rule record, lashroots.rule_record()), ref_head.npz
    (a copy of the store's, every key MetaHuman-only by REF_HEAD_PROVENANCE) and ref_head.json (kind 'metahuman'). Every
    BOX style must pass box_reasons. Returns the catalogue record. out_dir must not lie under the store folder or a
    licensed root."""
    store = store or STORE
    g = _guard()
    od = os.path.realpath(out_dir)
    for bad in (os.path.realpath(store),) + tuple(os.path.realpath(r) for r in g.LICENSED_ROOTS):
        if od == bad or od.startswith(bad + os.sep):
            raise ValueError(f'the box catalogue may not be written under {bad} (L-c)')
    if any(w in od.lower() for w in g.DATA_WORDS):
        raise ValueError(f'{od}: a data word in the path (the guard would refuse the folder)')
    manifest = manifest or g.MANIFEST
    check_box(manifest)                                  # an unknown kind raises the guard's BuildError (L4)
    with open(manifest) as f:
        rows = json.load(f)['styles']
    styles = {}
    for key in sorted(box_keys(manifest)):                # lane a: the DiffLocks styles too
        reasons, refused = box_reasons(key, store, manifest)
        if reasons:
            raise LicenceRefusal(key, reasons, refused)
        npz, js = _paths(key, store)
        with open(js) as f:
            side = json.load(f)
        if side.get('kind') != _meta_kind(npz):
            raise LicenceRefusal(key, {'sidecar kind disagrees'})
        styles[key] = style_entry(side, rows.get(key) or {}, {'npz': npz, 'json': js})
        if styles[key]['lane'] != 'BOX':
            raise LicenceRefusal(key, {'not a BOX key'})
    with np.load(os.path.join(store, 'ref_head.npz'), allow_pickle=False) as z:
        V_ref = np.asarray(z['V'])
        meta = json.loads(str(z['meta']))
        keys = sorted(z.files)
    traced = {'V'} | {f'meta.{k}' for k in meta}
    if keys != ['V', 'meta'] or not traced <= set(REF_HEAD_PROVENANCE) \
            or not all(REF_HEAD_PROVENANCE[k].split(':')[0] in ('metahuman', 'constant') for k in traced):
        raise RuntimeError(f'ref_head.npz holds keys without a MetaHuman provenance: {sorted(traced - set(REF_HEAD_PROVENANCE))}')
    os.makedirs(od, exist_ok=True)
    stale = os.path.join(od, 'lash_roots.npz')            # rule (c)'s table (withdrawn): never left beside a new record
    if os.path.exists(stale):
        os.remove(stale)
    np.savez(os.path.join(od, 'ref_head.npz'), V=V_ref, meta=np.array(json.dumps(meta)))
    side = {'kind': 'metahuman', 'source': 'the store ref_head.npz', 'provenance': {k: REF_HEAD_PROVENANCE[k] for k in sorted(traced)}}
    with open(os.path.join(od, 'ref_head.json'), 'w') as f:
        json.dump(side, f, indent=1, sort_keys=True)
    rec = {'format': 'chargen_hair_box_catalogue', 'version': VERSION, 'builder': BUILDER, 'box': sorted(BOX),
           'styles': styles,
           'lash': _lr.rule_record(),
           'ref_head': dict(_file_rec(os.path.join(od, 'ref_head.npz')), file='ref_head.npz', vertex_hash=meta['vertex_hash'],
                            sidecar=dict(_file_rec(os.path.join(od, 'ref_head.json')), file='ref_head.json'),
                            store_sha256=_sha(os.path.join(store, 'ref_head.npz'))),
           'guard': {'licence_list': dict(_file_rec(g.LIST_PATH), file=os.path.relpath(g.LIST_PATH, ROOT)),
                     'licence_list_pin': dict(_file_rec(g.PIN_PATH), file=os.path.relpath(g.PIN_PATH, ROOT)),
                     'styles2': dict(_file_rec(manifest), file=os.path.relpath(manifest, ROOT)),
                     'guard': dict(_file_rec(GUARD_PATH), file=os.path.relpath(GUARD_PATH, ROOT))}}
    with open(os.path.join(od, 'catalogue.json'), 'w') as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    return rec


def load_catalogue(cat_dir):
    """catalogue.json of a box catalogue folder, refused (RuntimeError) when its format, version or builder is not this
    code's, when it records a lash rule other than lashroots.rule_record() (L-g), or when the folder still holds rule
    (c)'s lash_roots.npz."""
    with open(os.path.join(cat_dir, 'catalogue.json')) as f:
        rec = json.load(f)
    if rec.get('format') != 'chargen_hair_box_catalogue' or rec.get('version') != VERSION or rec.get('builder') != BUILDER:
        raise RuntimeError(f'{cat_dir}: catalogue format {rec.get("format")!r} version {rec.get("version")!r} builder '
                           f'{rec.get("builder")!r} is not this code\'s ({VERSION}, {BUILDER})')
    if rec.get('lash') != _lr.rule_record():
        raise RuntimeError(f'{cat_dir}: the lash rule record {rec.get("lash")!r} differs from the code\'s {_lr.rule_record()!r}')
    if 'lash_roots' in rec or os.path.exists(os.path.join(cat_dir, 'lash_roots.npz')):
        raise RuntimeError(f'{cat_dir}: holds rule (c)\'s lash table (withdrawn; L-g)')
    return rec
