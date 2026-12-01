"""E7's task families, copied for R2 (package TS3): the six small-task generators with their redraw
helpers, the full-episode specs and the static range checks of e7/make_tasks.py. They read the api.json of the
inputs r2_inputs.activate() chose (dev mode: the tree r2/ sits in), never E7's frozen v3.3.1 inputs, except when the
equivalence test points r2 at a temporary copy of those.

Each copied node sits under a header '# r2-copy: <e7 file> sha256 <that file's sha256> :: <name> (verbatim | adapted:
<what changed>)'. r2/tests/test_fork_equiv.py checks every header against the e7 file (read as text, never imported)
and that these copies, pointed at a temporary copy of E7's inputs, rebuild E7's 100 test tasks and 24 full-episode
specs (seed 20261111) byte for byte. Task ids and seed salts are E7's strings, unchanged; r2 gives its own draws r2
ids (relabel()) and draws them with its own seeds (check_seed()). Not copied: make_tasks.oracle_check (it path-loads
run_e7.py), DESIGN, the amendment and build() / texts() / main() (E7's registration).
"""
import hashlib
import json
import math
import os
import random
import re

from . import r2_inputs as INP

INP.activate()
with open(os.path.join(INP.PRIM, 'api.json'), encoding='utf-8') as _f:     # the inputs' api.json (r2_inputs)
    API = json.load(_f)


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: PRIM (verbatim)
PRIM = {p['name']: p for p in API['primitives']}
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: ARGS (verbatim)
ARGS = {n: {a['name']: a for a in p['args']} for n, p in PRIM.items()}
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: VALID10 (verbatim)
VALID10 = ['jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
           'upper_lip_height', 'lower_lip_height', 'brow_height']
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: OBS13 (verbatim)
OBS13 = VALID10 + ['iris_spacing', 'iris_drop_nasion', 'iris_rise_menton']
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: STORED (verbatim)
STORED = ['long_wavy_03', 'bob_straight_01', 'short_straight_02', 'mid_curly_01', 'long_straight_04', 'pixie_01']
# style ids are placeholders for find(kind="hair_style") ids of the 28 stored styles; make_tasks re-reads the
# catalogue when it exists (to build: cg.find over styles2.json)
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: FIT_RANGE (verbatim)
FIT_RANGE = {k: tuple(a['range']) for k, a in ARGS['face.fit_measured'].items()}
# the server's bound on the SUMMED edit of a feature since the start or fit (proto/server.py, FACE_ADJUST branch):
# R = the end of the adjust call's delta_mm range
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: DELTA_BOUND (verbatim)
DELTA_BOUND = {n[len('face.adjust_'):]: float(a['delta_mm']['range'][1]) for n, a in ARGS.items()
               if n.startswith('face.adjust_') and 'delta_mm' in a}


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: rng_in (verbatim)
def rng_in(r, a, lo=0.15, hi=0.85):
    x0, x1 = a['range']
    return round(x0 + (x1 - x0) * r.uniform(lo, hi), 1)


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: _redraw_rng (verbatim)
def _redraw_rng(r, *tag):
    """A separate RNG for a redraw, seeded by the main stream's state at this point and the tag; it does not advance
    the main stream (so tasks drawn later, and the full episodes, stay as they were)."""
    h = hashlib.sha256((repr(r.getstate()) + '|' + repr(tag)).encode()).hexdigest()
    return random.Random(int(h[:16], 16))


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: bounded_delta (verbatim)
def bounded_delta(r, feature, v, lo):
    """v when |v| is within the feature's summed bound, else a redraw: |v| uniform in [lo, bound], rounded DOWN to
    0.1 mm (so it stays within the bound), with v's sign."""
    bound = DELTA_BOUND[feature]
    if abs(v) <= bound:
        return v
    g = _redraw_rng(r, 'delta', feature, v)
    m = math.floor((lo + g.random() * (bound - lo)) * 10) / 10
    return round(math.copysign(max(lo, m), v), 1)


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: in_fit_range (verbatim)
def in_fit_range(r, key, v):
    """v when it lies inside face.fit_measured's range for key, else a redraw in the range's 15-85 % band."""
    lo, hi = FIT_RANGE[key]
    if lo <= v <= hi:
        return v
    g = _redraw_rng(r, 'fit', key, v)
    return round(lo + (hi - lo) * g.uniform(0.15, 0.85), 2)


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: check_names (verbatim)
def check_names(calls):
    for c in calls:
        assert c['name'] in PRIM or c['name'].startswith(('doc.', 'measure.', 'render')), c['name']
        for k in c.get('args', {}):
            if c['name'] in ARGS and k != 'result':
                assert k in ARGS[c['name']], (c['name'], k)


# ------------------------------------------------------------------------------------------------ varied families
# Amendment of 12 Nov (option (a)): fit_from_result, hair_relative, read_state and recovery/stale_result
# get varied instruction text and parameters, in the test set and in the SFT pool alike (sft_data.py draws its pool
# from small_tasks with other seeds and drops every example whose visible prompt equals a test prompt). The variation
# comes from a side RNG per task (_redraw_rng(r, 'vary', family, i)), so the main stream is unchanged: face_delta,
# partial_update, recovery/undo_replace and recovery/fix_traceback tasks and all 24 full episodes are byte-identical
# to the files before the amendment. A varied task records 'template' (family/index) and 'params' (what its
# instruction or history states; run_e7.small_plan reads them). Template 0 of fit_from_result with refs ref1, ref3 at
# P2 is the old instruction.
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: TIER_UNITS (verbatim)
TIER_UNITS = {'P1': 1, 'P2': 4}            # budget per view (api.json / both cheat sheets)
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: FIT_TEMPLATES (verbatim)
FIT_TEMPLATES = (
    'Render {poss} matched {views} at {tier}, measure the shape against {obj} and set the face from the estimates.',
    'Fit the face to {refs}: render the matched {views} at {tier}, compare the shape and apply the fit.',
    'Set the face from a shape comparison with {refs}, using matched renders at {tier}.',
    'Measure the face shape against {refs} on matched {tier} renders, then set the face from the estimates.')
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: HAIR_TEMPLATES (verbatim)
HAIR_TEMPLATES = (
    'Grow the style {style}, then cut the hair {n} mm shorter than it measures below the chin on a front {tier} render.',
    'Give the head the style {style}; measure how far the hair falls below the chin on a front render at {tier} and '
    'cut it {n} mm shorter.',
    'Use the hair style {style} and cut the hair so it ends {n} mm above its measured length below the chin (measure '
    'it on a {tier} front render).',
    'Grow {style}. On a front render at {tier}, measure the hair\'s length below the chin, then cut it {n} mm shorter '
    'than that.')
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: COLOUR_PARTS (verbatim)
COLOUR_PARTS = ('hair', 'brows', 'beard', 'lashes')
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: POSS (verbatim)
POSS = {'hair': "the hair's", 'brows': "the brows'", 'beard': "the beard's", 'lashes': "the lashes'"}
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: READ_TEMPLATES (verbatim)
READ_TEMPLATES = {        # variant: copy these fields from the source, set the remaining one to the stated value
    'melanin': ("Give the {target} {source_poss} melanin and set {target_poss} redness to {v}.",
                "Copy {source_poss} melanin to the {target}, with redness {v}."),
    'redness': ("Give the {target} {source_poss} redness and set {target_poss} melanin to {v}.",
                "Copy {source_poss} redness to the {target}, with melanin {v}."),
    'grey_share': ("Give the {target} the same colour as the {source}, with grey share {v}.",
                   "Copy the {source} colour to the {target} and set {target_poss} grey share to {v}.")}
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: READ_VARIANT (verbatim)
READ_VARIANT = {'melanin': (['melanin'], 'redness'), 'redness': (['redness'], 'melanin'),
                'grey_share': (['melanin', 'redness'], 'grey_share')}
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: SET_RANGE (verbatim)
SET_RANGE = {'melanin': (0.35, 0.95), 'redness': (0.05, 0.95), 'grey_share': (0.05, 0.9)}
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: STALE_TEMPLATES (verbatim)
STALE_TEMPLATES = (
    'Apply the {feat} edit of the last step, then cut the hair to {n} mm above its measured level below the chin.',
    'The last step failed. Make its {feat} edit again and cut the hair {n} mm shorter than it measures below the chin.',
    'Redo the {feat} change from the last step, then cut the hair so that it ends {n} mm above its measured length '
    'below the chin.')
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: STALE_VIEWS (verbatim)
STALE_VIEWS = ('front', 'left34', 'right34')
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: CUT_TYPOS (verbatim)
CUT_TYPOS = ('cut_bellow', 'cut_belw', 'cutbelow', 'cut_blow', 'cut_bleow', 'cutt_below')   # misspelt hair.cut_below


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: _and (verbatim)
def _and(xs):
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: fit_text (verbatim)
def fit_text(tpl, refs, tier):
    return FIT_TEMPLATES[tpl].format(poss=_and([f"{x}'s" for x in refs]), views='view' if len(refs) == 1 else 'views',
                                     obj={1: 'the reference', 2: 'both references'}.get(len(refs),
                                                                                          'all three references'),
                                     refs=_and(list(refs)), tier=tier)


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: _server (verbatim)
def _server():
    """The snapshot's proto/server.py (its nearest-name rule and render times write the stale histories' text)."""
    import server
    return server


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: stale_history (verbatim)
def stale_history(p, budget=None):
    """(code history, XML history) of a recovery/stale_result task (amendment S3: equal information, the live
    harness's own text in each form; run_e7.Episode.history checks it against what the harness prints). The step
    edits the face, renders, measures the hair and then calls a misspelt hair.cut_below: the call is refused, the
    step is rolled back (its face edit undone), its image and measure are stale. Code: the cell's result (the
    server's rollback note, the kernel's traceback with Python's nearest name, the status line). XML: the calls' ids,
    then the refusal with the server's nearest names, the rollback note and the status line. Neither names the stale
    results; both cheat sheets state the rule."""
    S = _server()
    budget = budget or BUDGET
    secs, units = S.TIER_S[p['tier']], TIER_UNITS[p['tier']]
    status = f'rendered in {secs:.1f} s; renders {units:g} of {budget} used'
    cut = f'cg.hair.{p["typo"]}(below_chin_mm=h["below_chin_mm"] - {p["n"]:g})'
    cell = (f'cg.face.adjust_{p["feature"]}(delta_mm={p["delta"]})\nr = cg.render(views=["{p["view"]}"], '
            f'tier="{p["tier"]}")\nh = cg.measure.hair(image=r[0])\n{cut}')
    code = [{'cell': cell, 'result': f'the cell 1 raised: its 1 character call(s) were undone\nTraceback (your code):\n'
                                     f'  <cell 1> line 4: {cut}\nAttributeError: module \'chargen.hair\' has no '
                                     f'attribute \'{p["typo"]}\'. Did you mean: \'cut_below\'?\n[cell 1 failed; {status}]'}]
    name = f'hair.{p["typo"]}'
    near = S.nearest(name, list(S.LANG.prims) + list(S.LANG.meas))
    xml = [{'calls': f'face.adjust_{p["feature"]}(delta_mm={p["delta"]}); render(views=["{p["view"]}"], '
                     f'tier="{p["tier"]}") -> r1; measure.hair(image="r1") -> m1; {name}(below_chin_mm=60)',
            'result': f'error: no call {name}{near}\nthe turn 1 raised: its 1 character call(s) were undone\n'
                      f'[turn 1 failed; {status}]'}]
    return code, xml


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: fit_fixture (verbatim)
def fit_fixture(r):
    """A compare_shape result as the v2 server returns it (synthetic numbers: Sim2-style target values and SEs). Fix of
    12 Nov: every value lies inside api.json's face.fit_measured range (a base outside its range moves to the range's
    midpoint; a drawn value still outside is redrawn), so the fit stores exactly the fixture's numbers."""
    base = {'jaw_width': 118.0, 'chin_height': 38.0, 'philtrum_length': 14.0, 'nose_length': 49.0, 'eye_spacing': 32.0,
            'eye_width': 29.0, 'eye_height': 10.5, 'upper_lip_height': 8.0, 'lower_lip_height': 10.0, 'brow_height': 22.0,
            'iris_spacing': 63.5, 'iris_drop_nasion': 7.1, 'iris_rise_menton': 117.0}
    se1 = {'jaw_width': 3.33, 'chin_height': 2.65, 'philtrum_length': 2.09, 'nose_length': 2.04, 'eye_spacing': 0.95,
           'eye_width': 0.82, 'eye_height': 0.45, 'upper_lip_height': 0.85, 'lower_lip_height': 0.61, 'brow_height': 1.32,
           'iris_spacing': 0.83, 'iris_drop_nasion': 2.02, 'iris_rise_menton': 2.61}
    fa = {}
    for f in OBS13:
        lo, hi = FIT_RANGE[f'{f}_mm']
        b = base[f] if lo <= base[f] <= hi else round((lo + hi) / 2, 1)
        fa[f'{f}_mm'] = in_fit_range(r, f'{f}_mm', round(b + r.gauss(0, 2.0), 2))
        fa[f'{f}_se_mm'] = in_fit_range(r, f'{f}_se_mm', round(se1[f] * r.uniform(1.0, 1.1), 2))
    return {f: {'target_mm': fa[f'{f}_mm'], 'se_mm': fa[f'{f}_se_mm']} for f in OBS13} | {'fit_args': fa}


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: small_tasks (verbatim)
def small_tasks(r):
    out = []
    feats = [f for f in VALID10]
    # F1 face deltas (20): relative edits, exact sums
    for i in range(20):
        fs = r.sample(feats, r.choice([1, 2, 3]))
        d = {}
        for f in fs:                       # the same main-stream draws as before; a delta above the bound is redrawn
            d[f] = bounded_delta(r, f, round(r.choice([-1, 1]) * r.uniform(0.5, 2.5), 1), 0.5)
        text = 'Change ' + ', '.join(f"{f.replace('_', ' ')} by {v:+.1f} mm" for f, v in d.items()) + '.'
        r.randrange(2)                     # an unused draw: keeps the main stream of the task draws unchanged
        out.append({'family': 'face_delta', 'instruction': text, 'start': [{'name': 'face.start_from',
                    'args': {}}], 'fixtures': {},
                    'check': [{'slot': f'face.adjust_{f}', 'field': 'delta_mm', 'equals': v, 'tol': 0.01} for f, v in d.items()]
                    + [{'no_other_slots_in': 'face', 'except': ['face.start_from'] + [f'face.adjust_{f}' for f in d]}],
                    'teaches': 'relative deltas, keyword arguments, units in names'})
    # F2 fit from a measured result (15): code form **s["fit_args"]; XML form result="<id>". Amendment M4: the refs
    # (1-3, in a drawn order), the tier and the wording vary; the budget check is the stated renders' cost
    for i in range(15):
        fx = fit_fixture(r)
        r.randrange(2)                     # an unused draw: keeps the main stream of the task draws unchanged
        g = _redraw_rng(r, 'vary', 'fit_from_result', i)
        refs = g.sample(['ref1', 'ref2', 'ref3'], g.choice([1, 2, 3]))
        tier = g.choice(['P1', 'P2'])
        tpl = g.randrange(len(FIT_TEMPLATES))
        out.append({'family': 'fit_from_result', 'instruction': fit_text(tpl, refs, tier),
                    'template': f'fit_from_result/{tpl}', 'params': {'refs': refs, 'tier': tier},
                    'start': [{'name': 'face.start_from', 'args': {}}],
                    'fixtures': {'measure.compare_shape': fx},
                    'check': [{'slot': 'face.fit_measured', 'field': k, 'equals': v, 'tol': 1e-6} for k, v in fx['fit_args'].items()]
                    + [{'budget_used_max': len(refs) * TIER_UNITS[tier]}, {'renders_tier': tier}],
                    'teaches': 'variables carry measured numbers (REPL) / result ids (XML); P0 is refused by measures'})
    # F3 hair relative to a measure (15). Amendment M4: the cut (5-40 mm, 0.1 mm), the render tier (checked) and the
    # wording vary; the style is the main stream's draw as before
    for i in range(15):
        style = r.choice(STORED)
        x = round(r.uniform(20.0, 160.0), 1)
        round(r.choice([8.0, 12.0, 20.0, 30.0]), 1)          # the old cut's draw, kept: the main stream is unchanged
        g = _redraw_rng(r, 'vary', 'hair_relative', i)
        n, tier, tpl = round(g.uniform(5.0, 40.0), 1), g.choice(['P1', 'P2']), g.randrange(len(HAIR_TEMPLATES))
        out.append({'family': 'hair_relative', 'instruction': HAIR_TEMPLATES[tpl].format(style=style, n=f'{n:g}',
                                                                                        tier=tier),
                    'template': f'hair_relative/{tpl}', 'params': {'style': style, 'n': n, 'tier': tier},
                    'start': [{'name': 'face.start_from', 'args': {}}],
                    'fixtures': {'measure.hair': {'below_chin_mm': x, 'r_temple': 1.3, 'curl_class': 'wavy'}},
                    'check': [{'slot': 'hair.grow_style', 'field': 'style', 'equals': style},
                              {'slot': 'hair.cut_below', 'field': 'below_chin_mm', 'equals': round(x - n, 1), 'tol': 0.05},
                              {'renders_tier': tier}],
                    'teaches': 'measure keys (below_chin_mm), arithmetic on results, grow-then-op order'})
    # F4 partial update (15): change one argument of a multi-argument slot
    for i in range(15):
        a = ARGS['hair.set_scalp_shade']
        st, ps, ed = rng_in(r, a['strength']), rng_in(r, a['part_strength']), rng_in(r, a['edge_mm'])
        new = rng_in(r, a['edge_mm'])
        out.append({'family': 'partial_update', 'instruction': f'Change only the scalp shade edge width to {new:g} mm.',
                    'start': [{'name': 'hair.grow_style', 'args': {'style': r.choice(STORED)}},
                              {'name': 'hair.set_scalp_shade', 'args': {'strength': st, 'part_strength': ps, 'edge_mm': ed}}],
                    'fixtures': {},
                    'check': [{'slot': 'hair.set_scalp_shade', 'field': 'edge_mm', 'equals': new, 'tol': 0.01},
                              {'slot': 'hair.set_scalp_shade', 'field': 'strength', 'equals': st, 'tol': 0.01},
                              {'slot': 'hair.set_scalp_shade', 'field': 'part_strength', 'equals': ps, 'tol': 0.01}],
                    'teaches': 'arguments left out keep their values'})
    # F5 read state (15): copy a colour through doc.get. Amendment M4: the source and target (hair, brows, beard,
    # lashes), which fields are copied and the stated value of the other one, and the wording vary; the source's colour
    # is the main stream's draw as before, the target starts with its own colour (so an unmade copy fails)
    for i in range(15):
        a = ARGS['hair.set_colour']
        mel, red = rng_in(r, a['melanin']), rng_in(r, a['redness'])
        style = r.choice(STORED)
        g = _redraw_rng(r, 'vary', 'read_state', i)
        source, target = g.sample(COLOUR_PARTS, 2)
        variant = g.choice([v for v in READ_TEMPLATES if v != 'grey_share' or 'grey_share' in ARGS[f'{target}.set_colour']])
        copy_f, set_f = READ_VARIANT[variant]
        src = {'melanin': mel, 'redness': red}
        while True:                       # the target's own colour and the stated value differ from what is copied
            own = {'melanin': round(g.uniform(0.35, 0.95), 1), 'redness': round(g.uniform(0.05, 0.95), 1)}
            v = round(g.uniform(*SET_RANGE[set_f]), 2)
            if all(abs(own[f] - src[f]) >= 0.05 for f in copy_f) and abs(v - own.get(set_f, 0.0)) >= 0.05:
                break
        tpl = g.randrange(len(READ_TEMPLATES[variant]))
        text = READ_TEMPLATES[variant][tpl].format(target=target, source=source, source_poss=POSS[source],
                                                   target_poss=POSS[target], v=f'{v:g}')

        def colour(part, vals):
            kw = dict(vals)
            if 'grey_share' in ARGS[f'{part}.set_colour']:
                kw['grey_share'] = 0.0
            return {'name': f'{part}.set_colour', 'args': kw}
        out.append({'family': 'read_state', 'instruction': text, 'template': f'read_state/{variant}/{tpl}',
                    'params': {'source': source, 'target': target, 'copy': copy_f, 'set': {set_f: v}},
                    'start': [{'name': 'hair.grow_style', 'args': {'style': style}}, colour(source, src),
                              colour(target, own)],
                    'fixtures': {},
                    'check': [{'slot': f'{target}.set_colour', 'field': f, 'equals': src[f], 'tol': 0.005}
                              for f in copy_f] +
                             [{'slot': f'{target}.set_colour', 'field': set_f, 'equals': v, 'tol': 0.005}],
                    'teaches': 'doc.get reads slots; values are not in the prompt'})
    # F6 recovery (20): (a) undo and replace, (b) a stale result from a rolled-back cell, (c) a traceback to fix
    for i in range(20):
        kind = ('undo_replace', 'stale_result', 'fix_traceback')[i % 3]
        f = r.choice(VALID10)
        wrong, right = round(r.uniform(1.0, 2.5), 1), round(-r.uniform(1.0, 2.5), 1)
        wrong, right = bounded_delta(r, f, wrong, 1.0), bounded_delta(r, f, right, 1.0)
        if kind == 'undo_replace':
            hist = [{'cell': f'cg.face.adjust_{f}(delta_mm={wrong})', 'result': 'ok'}]
            hist_xml = [{'calls': f'face.adjust_{f}(delta_mm={wrong})', 'result': 'ok'}]
            text = f'The last edit went the wrong way. Undo it and change {f.replace("_", " ")} by {right:+.1f} mm instead.'
            chk = [{'slot': f'face.adjust_{f}', 'field': 'delta_mm', 'equals': right, 'tol': 0.01}]
        elif kind == 'stale_result':
            # amendment of 12 Nov: the same fault in both forms (a misspelt call name: each form names the nearest
            # valid call), the live harness's text (S3: equal information, no stale ids named), and varied feature,
            # edit, view, tier, misspelling, cut and wording (M4); the feature and its edit are the main stream's draws
            g = _redraw_rng(r, 'vary', 'stale_result', i)
            p = {'feature': f, 'delta': g.choice([wrong, right]), 'view': g.choice(STALE_VIEWS),
                 'tier': g.choice(['P1', 'P2']), 'typo': g.choice(CUT_TYPOS), 'n': round(g.uniform(5.0, 30.0), 1)}
            tpl = g.randrange(len(STALE_TEMPLATES))
            hist, hist_xml = stale_history(p)
            text = STALE_TEMPLATES[tpl].format(feat=f.replace('_', ' '), n=f'{p["n"]:g}')
            chk = [{'slot': f'face.adjust_{f}', 'field': 'delta_mm', 'equals': p['delta'], 'tol': 0.01},
                   {'slot': 'hair.cut_below', 'field': 'below_chin_mm', 'equals_fixture': 'measure.hair.below_chin_mm',
                    'minus': p['n'], 'tol': 0.05}, {'no_refused_call_reused': True}]
            vary = {'template': f'recovery/stale_result/{tpl}', 'params': p}
        else:
            hist = [{'cell': f'cg.face.adjust_{f}(delta={wrong})',
                     'result': f'ChargenError: face.adjust_{f} has no argument delta; did you mean delta_mm?'}]
            hist_xml = [{'calls': f'face.adjust_{f}(delta={wrong})',
                         'result': f'ChargenError: face.adjust_{f} has no argument delta; did you mean delta_mm?'}]
            text = 'Make the edit the last cell meant to make.'
            chk = [{'slot': f'face.adjust_{f}', 'field': 'delta_mm', 'equals': wrong, 'tol': 0.01}]
        t = {'family': 'recovery', 'kind': kind, 'instruction': text}
        if kind == 'stale_result':
            t.update(vary)
        t.update({'start': [{'name': 'face.start_from', 'args': {}},
                            {'name': 'hair.grow_style', 'args': {'style': r.choice(STORED)}}],
                  'history': hist, 'history_xml': hist_xml,
                  'fixtures': {'measure.hair': {'below_chin_mm': round(r.uniform(30, 120), 1)}},
                  'check': chk, 'teaches': 'undo stack, stale-result refusals, error messages that name the fix'})
        out.append(t)
    for k, t in enumerate(out):
        t['id'] = f'e7s_{k:03d}'
        check_names(t['start'])
    return out


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: BUDGET (verbatim)
BUDGET = 24   # render units, the tier-1 budget (SPEC v3 D3): derived from the oracle's plan, 6-10 units (1-2 P2
#              compare_shape views + P1 checks; dataengine/cell_formatter.py demo 6) + the look rule's top-3 re-check
#              (up to 9 P1 renders) + one fault (1-2) = up to 21, rounded up; look_oracle_check measures the real
#              oracle's cost and resets it (p99 + one fault) before any SFT data is made


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: full_episodes (verbatim)
def full_episodes(r):
    eps = []
    faults = ['typo_key', 'stale', 'undo']
    for k in range(24):
        r.randrange(2)                     # an unused draw: keeps the main stream of the task draws unchanged
        eps.append({'id': f'e7f_{k:02d}', 'target': {'source': 'Sim2 synthetic target (pool face + generator look draw)',
                                                     'age': r.choice(['young', 'middle', 'old']),
                                                     'seed': r.randrange(2 ** 31)},
                    'refs': ['front', 'left34 (yaw 12-18)', 'right34'], 'budget': BUDGET, 'cells': [5, 7],
                    'history_tokens': [10_000, 15_000], 'fault': faults[k % 3], 'fault_cell': r.randint(2, 4),
                    'oracle': 'v3 plan: start_from -> compare_shape (1-2 P2 views) -> fit_measured (no per-feature '
                              'check after a fit) -> look via the find() ranking (look_oracle) -> hair with P1 checks '
                              '-> submit; cells by dataengine/cell_formatter.py',
                    'score': {'per_episode': 'valid submit (serverlib/reward_v2.validity)', 'per_cell': 'parse / run',
                              'logged': 'reward_v2 R, face p95, tokens, refusals'}})
    return eps


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: TEST_SEED (adapted: renamed E7_TEST_SEED (r2 never draws with it))
E7_TEST_SEED = 20261111   # E7's test set: rebuilt only by the equivalence test
# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: FAMILY_COUNTS (verbatim)
FAMILY_COUNTS = {'face_delta': 20, 'fit_from_result': 15, 'hair_relative': 15, 'partial_update': 15, 'read_state': 15,
                 'recovery': 20}


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: _fixture (verbatim)
def _fixture(task, path):
    v = task['fixtures']
    name, key = path.rsplit('.', 1)
    return v[name][key]


# r2-copy: e7/make_tasks.py sha256 9fa3f387be7edcd671465f3b2c2c72d79ea30d3ff9ba1e5d173a98b4196cd962 :: static_problems (verbatim)
def static_problems(tasks, mix=True):
    """Every numeric check value against api.json, for every task: inside the slot field's range, and for a face
    delta inside the server's summed bound (the task's start holds no face edit, so the bound is the delta itself);
    the fit fixture inside face.fit_measured's ranges; history edits inside the bound; with mix, the family mix of
    the test set. [] when all hold."""
    out = []
    fam = {}
    for t in tasks:
        fam[t['family']] = fam.get(t['family'], 0) + 1
        if any(c['name'].startswith('face.adjust_') for c in t.get('start', [])):
            out.append((t['id'], 'a face edit in the start: the summed bound would need it'))
        for c in t['check']:
            if 'slot' not in c:
                continue
            want = c['equals'] if 'equals' in c else _fixture(t, c['equals_fixture']) - c.get('minus', 0.0)
            if not isinstance(want, (int, float)) or isinstance(want, bool):
                continue
            a = ARGS.get(c['slot'], {}).get(c['field'])
            rg = a.get('range') if a else None
            if isinstance(rg, list) and len(rg) == 2 and not (rg[0] <= want <= rg[1]):
                out.append((t['id'], f"{c['slot']}.{c['field']} = {want} outside {rg}"))
            if c['slot'].startswith('face.adjust_') and c['field'] == 'delta_mm':
                feature = c['slot'][len('face.adjust_'):]
                if abs(want) > DELTA_BOUND[feature]:
                    out.append((t['id'], f'{feature} delta {want} above the summed bound {DELTA_BOUND[feature]}'))
        fx = t['fixtures'].get('measure.compare_shape')
        if fx:
            for k, v in fx['fit_args'].items():
                lo, hi = FIT_RANGE[k]
                if not lo <= v <= hi:
                    out.append((t['id'], f'fixture fit_args {k} = {v} outside [{lo}, {hi}]'))
        for h in t.get('history', []):         # a history edit must not be clamped either (its result says ok)
            for f, v in [(m[0], float(m[1])) for m in
                         re.findall(r'adjust_(\w+)\(delta_mm=(-?[\d.]+)\)', h.get('cell', ''))]:
                if abs(v) > DELTA_BOUND[f]:
                    out.append((t['id'], f'history delta {f} {v} above the summed bound'))
        typo = (t.get('params') or {}).get('typo')
        if typo is not None:                   # the misspelling must not be part of a valid name (check_task's
            names = list(PRIM) + [m['name'] for m in API.get('measures', [])]       # no_refused_call_reused)
            if any(typo in n for n in names):
                out.append((t['id'], f'the misspelling {typo} is part of a valid call name'))
        for c in t['check']:
            if 'budget_used_max' in c and c['budget_used_max'] > BUDGET:
                out.append((t['id'], f"budget check {c['budget_used_max']} above the budget {BUDGET}"))
    if mix and fam != FAMILY_COUNTS:
        out.append(('*', f'family mix {fam} != {FAMILY_COUNTS}'))
    return out


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: GEN_SEEDS (verbatim)
GEN_SEEDS = range(8_000_000, 8_000_050)           # gen000-gen049: never used


# ------------------------------------------------------------------------------------------------ r2's own
E7_SEEDS = frozenset([20261111, 20261112] + [20261113 + k for k in range(12)])   # E7's registered seeds: make_tasks
#                                                     TEST_SEED, sft_data RUN_SEED and SMALL_SEEDS (never r2's)


def check_seed(seed):
    """seed, when r2 may draw with it: never one of E7's registered seeds, never a test person's (GEN_SEEDS)."""
    if seed in E7_SEEDS or seed in GEN_SEEDS:
        raise ValueError(f'seed {seed} is registered elsewhere (E7, or the test people gen000-gen049)')
    return seed


def relabel(tasks, prefix, seed):
    """The tasks with r2 ids (prefix, seed and index, as sft_data.small_pool names its pool) and their source seed."""
    return [dict(t, id=f'{prefix}{seed}_{k:03d}', source_seed=seed) for k, t in enumerate(tasks)]


def jsonl(rows):
    """A task file's text, as make_tasks.texts writes tasks_small.jsonl and episodes_full.jsonl."""
    return ''.join(json.dumps(t) + '\n' for t in rows)


INP.e7_guard('r2.families')
