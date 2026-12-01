"""Builds api.json, cheatsheet.txt (CodeAct harness) and cheatsheet_xml.txt (tool-call fallback) of the chargen primitive API draft (design/primitives/, 2026-11-11).

    ~/venvs/chargen-tools/bin/python -I api_build.py

Pure Python, json only. Reads (never writes) inventory.json next to this file and E2's features.json / anchor.json
under /data/chargen_data/primitives_2026-11-11/e2_face/. Fails if any inventory id cited below is not in
inventory.json, so every "existing / buried" claim points at a real record. Writes api.json, cheatsheet.txt and cheatsheet_xml.txt here.

v3.3 (2026-11-12): the coordinator's rulings on server_build/REVIEW1.md, first applied to api.json by hand,
are built here (search "v3.3"; api.json amendments_v3_3 lists them).

v3.4 (2026-11-12): the coordinator's rulings on experiments batch 1 and WP1's M0 hand-back (SPEC v3.4, Y table) are
built here (search "v3.4"; api.json amendments_v3_4 and conventions.v34 list them).

R2 (2026-11-14/15): the coordinator's R2 rulings (agent_tmp/coordinator/R2_RULINGS_2026-11-14.md, whose first
63,242 bytes, the file as of 03:39 EST on 15 Nov, hash to sha256 ad5ec7ce...; SPEC's "R2" marks) are built here
(search "R2 ("; api.json amendments_r2 lists them).

Number labels used in every cost / range field:
  measured  a number read from a file named in `source` (pilot traces, E2 JSON, mh_env design note)
  derived   computed from measured numbers by the method named in `source`
  estimated a judgement; the experiment that replaces it is named
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E2 = '/data/chargen_data/primitives_2026-11-11/e2_face'
INV = os.path.join(HERE, 'inventory.json')

# ------------------------------------------------------------------------------------------------ sources
S = {
    'pilot': '/data/chargen_data/metahuman/pilot_2026-11-11/renders/p*/trace.json calls[].result timing fields, my medians '
             '(n in each entry); RTX 4090 box, 8 Blender workers sharing the GPU (commit db3dc71)',
    'e2t': '/data/chargen_data/primitives_2026-11-11/e2_face/timing.json (laptop CPU, nice 19, one process)',
    'e2f': '/data/chargen_data/primitives_2026-11-11/e2_face/features.json',
    'e2a': '/data/chargen_data/primitives_2026-11-11/e2_face/anchor.json (anchored controls: eyeball placement held)',
    'e2j': '/data/chargen_data/primitives_2026-11-11/e2_face/joint.json',
    'e2q': '/data/chargen_data/primitives_2026-11-11/e2_face/rest_quality.json',
    'e2s': '/data/chargen_data/primitives_2026-11-11/e2_face/eyeshell.json',
    'env': 'chargen/mh_env/env_prims.py + /data/chargen_data/env_2026-11-11/design_note.json',
    'rev': '/data/chargen_data/env_2026-11-11/review1/REVIEW1.md (mh_env review 1, 11 Nov 2026)',
    'inv': 'design/primitives/inventory.json record cost field',
    'spec': 'chargen/mh_character/mhc_spec.py v1 tables (lines 84-367)',
    'tm': 'out/mh_hair2/timing.md via inventory.json hair.mh_run.build_groups / hair.coilgen.generate / hair.mh_p1.groom_p1',
}

TIERS = {   # preview tiers of the render meta-tool (SPEC v3 D3, D6, D8)
    'P0': {'what': 'grey clay, no hair, 384x512, 16 spp', 'seconds': 'estimated 0.2-0.4 s on a 4090 (E8)',
           'budget': 0.25, 'measures': 'compare_shape and compare_edit refuse P0 images (training review 1 #2: a free '
           'clay loop with a clay-vs-textured bias)'},
    'P1': {'what': 'full look, 384x512, 32 spp, denoised; hair at preview density (1/8 of the strands, to build in tier '
                   '1; graphics review 1 #5)', 'seconds': 'estimated 0.6-1.2 s on a 4090 (E8)', 'budget': 1,
           'measures': 'compare_edit allows P1 for single-feature checks (E9R: P1 thresholds measured on real edits; '
                       '1 mm edits seen 63 % at P1 vs 78 % at P2, v3_checks/edit_thresholds.json); P1 shows no stars '
                       'on unedited features; measure.hair on P1 is biased by the preview density until X6 measures the '
                       'bias'},
    'P2': {'what': 'final, 768x1024, 128 spp adaptive 0.01, denoised, full hair density',
           'seconds': 'measured 4.05 s median, 0.96-17.0 (pilot render.frame, n=1,000, 8 workers per GPU)', 'budget': 4},
}

COST_CLASSES = {
    'instant': 'document edit or one shader-node value; < 0.05 s',
    'mesh_update': 'new rest positions written into the live head; 0.05-0.5 s',
    'rebuild': 'a part re-derived from its parameters (strands placed, a material graph rebuilt); 0.5-5 s',
    'regrow': 'grown from scratch or a rig built; > 5 s',
    'render': 'image out; see the render tiers',
}


def A(name, typ, unit='', rng=None, default=None, note='', length=None):
    d = {'name': name, 'type': typ, 'unit': unit, 'range': rng, 'default': default}
    if length is not None:
        d['length'] = length            # v3.1 (rules review 3 item 6): a list takes exactly this many values
    if note:
        d['note'] = note
    return d


def C(cls, seconds, source, label):
    assert cls in COST_CLASSES, cls
    assert label in ('measured', 'derived', 'estimated'), label
    return {'class': cls, 'seconds': seconds, 'label': label, 'source': source}


def I(fn, status, ids=(), note=''):
    assert status in ('existing', 'buried', 'to_build'), status
    d = {'module_function': fn, 'status': status, 'inventory_ids': list(ids)}
    if note:
        d['note'] = note
    return d


def L(status, note=''):
    d = {'status': status}
    if note:
        d['note'] = note
    return d


OWN = L('own')
MH = L('MetaHuman/Epic-derived', 'output stays on the box and D:; never in git or sent to outside services')

PRIMS = []


def P(ns, name, doc, args, returns, cost, state, observed, impl, lic=OWN, layer='primitive', notes=''):
    d = {'name': f'{ns}.{name}', 'namespace': ns, 'doc': doc, 'args': args, 'returns': returns, 'cost': cost,
         'state_changed': state, 'observed_by': observed, 'implementation': impl, 'licence': lic, 'layer': layer}
    if notes:
        d['notes'] = notes
    PRIMS.append(d)
    return d


# ================================================================================================ costs (shared)
c_instant_node = C('instant', '<= 0.01 s', 'estimated from look.skin_dark 0.001 s and look.eye_occlusion 0.026 s whole '
                   'tools (pilot, n=200): one node value is cheaper than either', 'estimated')
c_face = C('mesh_update', '0.06 s live + dependents (SPEC D3 table)',
           'derived: control step 0.65 ms + rest mesh 12.0 ms (E2 timing.json) + rest-quality check ~25 ms (E2 report '
           's.4) + live write of 33,845 vertices estimated 0.02 s (E8)', 'derived')
c_hair_place = C('rebuild', '2.14 s', 'derived: hair.place timing.hair_total_s 2.272 - load_s 0.131 (pilot medians, '
                 'n=200): placement of a cached groom on the current head', 'derived')
c_hair_op = C('regrow', 'derived about 10-55 s per op at full density (op 1.3-16.1 s + head push 5.2-22.7 s, before any '
              'pack 9-12 s); preview density at most ~8x faster (estimated)',
              'derived: E3 measured ops at ~81,000 strands (e3_hair/e3_costs.py output, graphics review 1 #5 table: clump '
              '1.3-7.3, frizz 1.7-5.3, cut 1.9-7.6, curl 7.6-10.4, dekink 4.9-16.1, head push 5.2-22.7, lower push '
              '1.9-14.9, bust drape 1.4-5.3, pack 9.0-12.0 s); WORLD collision pushes after every op; stored styles hold '
              '~100K strands, so X6 times them on stored styles', 'derived')
c_hair_cut = C('regrow', 'derived about 7-30 s (cut 1.9-7.6 s + head push 5.2-22.7 s)',
               'derived from the same E3 table (cut + head push); X6 times it on stored styles', 'derived')
c_brows = C('rebuild', '1.96 s (1.24-3.02)', S['pilot'] + '; brows.build build_s, n=200', 'measured')
c_beard = C('rebuild', '2.78 s (1.71-5.94); coily long 15.8-17.7 s', S['pilot'] + '; beard.build seconds, n=48; coily '
            'long from inventory beard records', 'measured')
c_lashes = C('rebuild', '0.77 s whole tool (0.53-1.03)', S['pilot'] + '; lashes.apply seconds, n=200', 'measured')
c_makeup = C('rebuild', '1.80 s whole look (0.47-3.39); layers 1.26 s', S['pilot'] + '; makeup.apply, n=65', 'measured')
c_top = C('rebuild', '1.12 s (0.96-1.53)', S['pilot'] + '; garment.top seconds, n=200', 'measured')
c_expr = C('mesh_update', '0.165 s once the rig exists (rig 0.081 + strands follow 0.080); first expression on an edited '
           'face: rig 15.2-17.6 s + import 6.5-13.0 s', S['pilot'] + '; expression.set n=705; rig from E2 timing.json; '
           'import from inventory head.mhc_fastimport.install / tool.head_import', 'measured')
c_light = C('instant', '0.003 s (0.002-0.010)', S['pilot'] + '; light.set n=1,000', 'measured')
c_camera = C('instant', '0.053 s (0.022-0.80)', S['pilot'] + '; camera.set n=1,000', 'measured')
c_iris = C('instant', '<= 0.23 s (whole iris apply 0.215-0.280); one value estimated <= 0.01 s',
           S['pilot'] + '; look.iris n=200', 'measured')
c_skin_swap = C('rebuild', 'estimated 0.5-2 s swap + about 3-5 s re-derive of the material layers above it (makeup 1.26 s '
                '+ top 1.12 s + tints, bust match, skin_dark)', 'estimated; today a skin change is a full head.import '
                '12.96 s (pilot, n=200); build_skin_material clears the node tree (mh_skin.py:187), so every later layer '
                're-derives (graphics review 1 #6); E8 / X9 measure it', 'estimated')

# material dependency edges (SPEC v2 D2; graphics review 1 #6)
SKIN_DIRTY = ('marks dirty (material edges): bust match, look_skin_dark (restore, then apply), scalp / brow / beard-shadow '
              'tints, makeup (skin re-measured), garment overlay')

# observing measures
M_SHAPE = 'measure.compare_shape'
M_COL = 'measure.compare_colour'

# ================================================================================================ FACE
inv_ids = {}


def load_e2():
    f = json.load(open(os.path.join(E2, 'features.json')))
    a = json.load(open(os.path.join(E2, 'anchor.json')))
    fc = {c['feature']: c for c in f['controls']}
    out = {}
    for c in a['controls']:
        n = c['feature']
        x = fc[n]
        anc = c.get('anchored') or {}
        out[n] = {'definition': x['definition'], 'pool': x['pool_p1_p99_mm'], 'start': x['start_value_mm'],
                  'groups': c['groups'], 'maha': anc.get('range_maha_mm') or x['l2']['range_maha_mm'],
                  'w_per_mm': anc.get('weight_change_norm_per_mm'), 'derived': bool(x.get('derived_macro')),
                  'hm95': (anc.get('head_motion_per_mm') or {}).get('p95')}
    return out


E2F = load_e2()
VIEWS = {   # which reference views observe a feature best (front = 0 deg, 34 = three-quarter, 90 = profile)
    'front': ['face_width_cheekbones', 'forehead_width', 'midcheek_width', 'jaw_width', 'chin_width', 'nose_width',
              'eye_spacing', 'eye_width', 'eye_height', 'mouth_width', 'face_length', 'forehead_height', 'chin_height',
              'philtrum_length', 'nose_length', 'upper_lip_height', 'lower_lip_height', 'brow_height'],
    'profile': ['nose_bridge_height', 'nose_tip_projection', 'upper_lip_projection', 'chin_projection',
                'brow_ridge_projection', 'cheek_projection'],
}
FACE_ORDER = ['face_width_cheekbones', 'forehead_width', 'midcheek_width', 'jaw_width', 'chin_width', 'face_length',
              'forehead_height', 'chin_height', 'philtrum_length', 'nose_length', 'nose_width', 'nose_bridge_height',
              'nose_tip_projection', 'eye_spacing', 'eye_width', 'eye_height', 'mouth_width', 'upper_lip_height',
              'lower_lip_height', 'upper_lip_projection', 'chin_projection', 'brow_ridge_projection', 'brow_height',
              'cheek_projection']
assert sorted(FACE_ORDER) == sorted(E2F), sorted(set(FACE_ORDER) ^ set(E2F))

FACE_IMPL_IDS = ['face.identity_spec.rebuild', 'face.identity_spec.exactify', 'face.face_model.rest_from_presets',
                 'face.identity_spec.make_pool']
face_state = ('doc.face (start_from, fit_measured, region mixes, summed deltas); live: the face is EVALUATED from the '
              'document after every edit (12 ms rest mesh), never accumulated, so live = rebuild by construction '
              '(graphics review 1 #1); rest positions of the 9 head meshes; marks a dependent dirty when a vertex it reads '
              'changed (v3.3, ruling W-7: exact reuse): hair (outer head + bust), brows (brow region), beard, lashes, '
              'garment (neck); any built expression rig becomes stale')
VALID10 = ['jaw_width', 'chin_height', 'philtrum_length', 'nose_length', 'eye_spacing', 'eye_width', 'eye_height',
           'upper_lip_height', 'lower_lip_height', 'brow_height']          # E9 q3c r2 >= 0.5 (e9_summary.json)
IRIS3 = {'iris_spacing': (60.8, 66.35), 'iris_drop_nasion': (-7.85, 21.22), 'iris_rise_menton': (106.64, 128.54)}
# iris features: p1-p99 of the true values of E9's 200 pilot faces (v2_checks/front_measures.npz t_iris); q3c-style
# r2 0.72 / 0.85 / 0.74 (v2_checks/front_measures.json); iris_diameter r2 0.41 is not observed across faces
OBSERVED13 = VALID10 + list(IRIS3)

# post-E7 proto queue item (b) (WP1 PROGRESS): the start table's pool (scene_server/facelib.py identity_v21
# 'start': n_faces 1199, held_back_absent ('L2_0865',)); proto/tests/test_api_docs.py pins these words to facelib's
# numbers and to start_from's doc, and pins the doc's first sentence, which both cheat sheets print whole
START_POOL_WORDS = 'the 1,199 v2.1 faces (L2_0865 held back)'
P('face', 'start_from', f'Reset the face to the mean face of the start pool of {START_POOL_WORDS}; fit_measured is '
  'then centred on this face. No arguments: there is one start pool. The start the face already has changes nothing, '
  'so a re-run first cell keeps the edits.',
  [],
  '{ok}', c_face, 'doc.face (all of it); everything that depends on the face',
  [M_SHAPE], I('to build: prim/face.py:start_from over e2lib.WeightSpace + the start table\'s mean weights', 'to_build',
               ['face.identity_spec.rebuild']), MH,
  notes='The no-op for an unchanged start follows the harness agent\'s proto/scene_doc.py. Post-E7 (WP1\'s post-E7 '
        'proto queue item (b), WP1 PROGRESS): the pool is the real server\'s pinned v2.1 start table (facelib identity_v21 start: one pool of 1,199 faces, L2_0865 held back); '
        'the reply is {ok} on both servers (the value is None): pool_size and prior_d2 were listed here but neither '
        'server returns them; a pool size, if one is added, is the table row\'s n (facelib.StartPool.n).')


def _wide(lo, hi):
    s = hi - lo
    return [round(lo - 0.25 * s, 2), round(hi + 0.25 * s, 2)]


FIT_ARGS = []
for _f in OBSERVED13:
    _lo, _hi = (E2F[_f]['pool'] if _f in E2F else IRIS3[_f])
    FIT_ARGS.append(A(f'{_f}_mm', 'float', 'mm', _wide(_lo, _hi), None,
                      note=f'target value; pool p1-p99 [{_lo:.1f}, {_hi:.1f}] widened by a quarter of the span each side'))
for _f in OBSERVED13:
    FIT_ARGS.append(A(f'{_f}_se_mm', 'float', 'mm', [0.05, 10.0], None, note='standard error of the target value'))
# post-E7 queue items e and f (WP1 rulings notes 3 and 5): the reply, key by key, as the real server computes it
# (scene_server/backend.py FaceAuthority.fit_report; proto/fit_reply.py builds the same bytes on the same inputs for
# Sim2: proto/tests/test_sim2_parity.py CrossBackend). The returns field holds the real server's definition only; how
# Sim2's numbers differ is in the notes (FIT_SIM2_NOTE; no docs tool prints notes; R1-N6). proto/tests/test_api_docs.py
# pins api.json's returns to this string and checks its facts against the code.
FIT_RETURNS = (
    '{ok, moved_mm_p95, quality, cleared_deltas, text}: what this call did to the face. ok: True. moved_mm_p95: the '
    '95th percentile of how far the face moved (mm), from the face before this call to the fitted face, over the '
    '24,049 head vertices of the two rest meshes. quality: {feature: {before, after}} for each feature this call '
    'targets (all 13, in the arguments\' fixed order, jaw_width ... iris_rise_menton): (face - target) / se with this '
    'call\'s target and se, on the face before this call (with its fit, mixes and deltas) and on the face after it, '
    'both as the fit observes the face (from its weights and placement), never a render\'s measurement. '
    'cleared_deltas: the number of face deltas this call cleared (an int). text: the same numbers on one line (an XML '
    'tool call prints the text, not the dict). moved_mm_p95 and the quality values are rounded to 2 decimals and are '
    'never -0.0 (the text prints the quality values with a sign). prior_d2 and guard_scale are not returned.')
# R1-1, R1-2 and R1-11 (proto-gates fix round 1, the coordinator's rulings): Sim2's reply has the real shape
# and definitions but its own world's numbers (make_example.py's block comment; test_sim2_parity.Sim2Gaps pins them)
FIT_SIM2_NOTE = (
    'Sim2 (the prototype\'s synthetic world; dry runs and R1 pre-checks only, never training data: R2_RULINGS C7 and '
    'C8) answers with the same keys, order, types, rounding, text and definitions, but its numbers are its own '
    'world\'s and do not mean what the real server\'s mean: its moved_mm_p95 is taken over its 39 modelled feature '
    'values (it has no mesh), in practice the 3rd-largest feature change plus a tenth of its gap to the 2nd largest '
    '(0.00 when one feature changes, a tenth of the smaller change when two do), from its one start, '
    'and is not calibrated to the real scale; its quality is read on its modelled values; on Sim2 the fit helps on '
    'about 95-99 % of worlds and moved_mm_p95 and the quality drop track the true gain (r about 0.5-0.6), which on '
    'the real server they do not; and Sim2 never refuses a fitted face, range-end targets included, while the real '
    'server refuses one that fails its placed guard (G1-G3; conventions.face_guards). A pre-check may use Sim2 fit '
    'replies for shape, flow and tool-use mechanics only (for example, whether the agent re-measures after a fit); no '
    'pre-check metric or decision may depend on Sim2\'s fit numbers.')
P('face', 'fit_measured', 'Set the face to the most likely face given target values of the 13 observed features and '
  'their standard errors: the server-side posterior mean in the 405-d face-weight space under the start pool\'s prior, '
  'centred on the start_from face. Absolute and idempotent: it replaces any earlier fit and clears the face deltas '
  '(with a note); mixes and deltas apply on top of it. Takes compare_shape\'s estimates: '
  'fit_measured(**s["fit_args"]).',
  FIT_ARGS, FIT_RETURNS,
  C('mesh_update', 'derived about 0.07 s: the fit 6.2 ms median (3 Gauss-Newton steps, laptop CPU, 2 threads, nice 19; '
    'v2_checks/e16r.json fit_seconds_median) + the face edit path 0.06 s', 'derived: E16r fit timing + c_face', 'derived'),
  face_state, ['measure.compare_edit (the fitted change, all features jointly)'],
  I('to build: prim/face.py:fit_measured = design/primitives/serverlib/fit_measured.py FaceFit.fit (reference); one '
    'BLAS thread, float64, fixed Jacobian, 3 steps, the FROZEN weight-space basis (frozen/e2_zero_sum_basis_28.npy, '
    'sha256-checked by e2lib.zero_sum_basis; conventions.weight_basis). Same process and build: identical bytes. '
    'Across machines or BLAS kernels: equal within 1e-9 on W and 1e-6 mm on its float64 rest mesh (float32 rests: '
    'SPEC W-1\'s 2-ulp tier, v3.3), never a hash (v3 G1; '
    'v3_checks/basis_xkernel: 9.3e-11 / 6.7e-10 mm on 4 OpenBLAS kernels)', 'to_build',
    ['face.identity_spec.rebuild', 'face.identity_spec.exactify']), MH,
  notes='training review 1 #1 and experiment 1 (E16r, v2_checks/e16r.json; measured with an earlier start and prior, '
        'not re-measured): one fit from the start brings the '
        'median face p95 13-18 % below the start (real E9 residuals: 5.20 mm abs / 5.44 mm pair vs 6.23 start; '
        'Gaussian bias k = 1: 5.35 vs 6.56); the v1 compare-and-adjust loop made the median face worse (6.79-7.21 mm). '
        'On the real server (WP1 change 1b rehearsal: 240 fits through the server, rehearsal_reply.json a3b78ba1) one '
        'fit helped on 83 of 120 exact and 57 of 120 noisy targets, and no reply number predicted whether it helped '
        '(|r| <= 0.15). '
        'XML fallback: fit_measured(result="<measure id>") expands server-side to these literals (server change). '
        'Document order: start_from, fit_measured, region mixes (absolute against the base), deltas. Post-E7 (queue '
        'items e and f; WP1 rulings notes 3 and 5): the reply is the returns field on both servers; v3\'s promise of '
        'a guard-scaling note (prior_d2 before and after, a scale-back factor) is withdrawn: neither server scales a '
        'fit back or returns prior_d2 (on the 240 fits of the change 1b review prior_d2 did not predict whether a fit '
        'helped, |r| <= 0.13); '
        'a later compare_edit of a fit prints readings without stars, never a per-feature check (D6; v3.1: its '
        'whole-edit test is logged on the server, not printed; v3.4: with a fit-sized threshold, and printed only '
        'after jobs_v5 whole_edit_print passes). v3.4 (SPEC Y-10, R55): the prior covariance and the target ranges '
        'come from the L2 pool and are provisional until re-derived from WP4\'s v2 library. ' + FIT_SIM2_NOTE)

# The fitter round (the coordinator's plan A, "Full-shape tool"): the face's full identity shape in the
# frozen weight space, from measure.face_fit's shape row. Rig-safe by construction: the weights blend the same 29
# preset heads (and their expression and blink rigs) as every other face; the placed guards check each shape.
SHAPE_R = 32.0
P('face', 'set_shape', 'Set the face\'s whole identity shape: the 405 weights of measure.face_fit\'s shape row '
  '(cg.face.set_shape(weights=f["shape"]["weights"])). Absolute: it replaces an earlier shape or fit and clears the '
  'face deltas (with a note); the deltas then apply on top of it for fine edits. The face stays a blend of the '
  'library\'s heads (the same mesh), so expressions and blinks work on it; a shape that breaks the mesh is refused by the placed '
  'guards (G1-G3) and changes nothing.',
  [A('weights', 'list[float]', '', [-SHAPE_R, SHAPE_R], None, length=405,
     note='the frozen weight space\'s free numbers (e2lib.WeightSpace: 15 groups x 27 zero-sum directions) from the '
          'start head; rounded to 4 decimals when applied (the file\'s form)')],
  '{ok}',
  C('mesh_update', c_face['seconds'], c_face['source'], 'derived'),
  face_state, ['measure.face_fit (its photo rows: how far the fitted points sit from each photo\'s)'],
  I('scene_server/backend.py FaceAuthority.weight_parts: W += WeightSpace.B @ weights after the mixes, before the '
    'summed deltas; scene_doc Document.face_shape; tools/fitter/build_shape_map.py makes face_fit\'s map',
    'to_build'), MH,
  notes='the fitter round (29 Nov 2026): measure.face_fit fits one shape to 1-3 photos and maps it here without loss '
        '(median 0.20 mm on 20 TRAIN people against 0.20 for the fitted PCA head itself)')

# v3.4 (SPEC Y-11; ruling 7): a face delta is bounded per call AND in sum. Both servers clamp the summed delta of a
# feature since start_from or fit_measured to the per-call range (Server._prim; the summed rule on the real server is
# the planner's reading of the ruling, confirmed by the coordinator: SPEC Y-16). R2 ruling (b) of 15 Nov 2026: D4's
# absolute pool p1-p99 box is not built, so no note promises it. proto_build.py prints the first 110 characters of a
# note in help(), and SUM_RULE is exactly 110 characters.
SUM_RULE = ('per call and in sum (v3.4): the summed deltas of a feature since start_from or fit_measured stay in this '
            'range')
assert len(SUM_RULE) == 110, len(SUM_RULE)
SUM_SHORT = 'per call and in sum (v3.4, SPEC Y-11)'
# R1-7 (proto-gates fix round 1): the 36 face.adjust_* calls return what both servers return, {ok} with the
# value None (proto/server.py Server._prim answers None unless the sim has a prim_reply, Sim2's answers the fit only,
# and the real backend has none); applied_mm, clamped, prior_d2 and quality were listed but no server returns them
# (Server._prim reports a summed-delta clamp in the cell's notes). mix_region's returns wait for R2a, after WP1's 1c.
ADJUST_RETURNS = '{ok}'

for fname in FACE_ORDER:
    e = E2F[fname]
    view = 'profile' if fname in VIEWS['profile'] else 'front'
    lo, hi = e['maha']
    doc = (f"Change {fname.replace('_', ' ')} by delta_mm ({e['definition']}); the other 22 features and the "
           f"5 eyeball placement numbers are held.")
    if e['derived']:
        doc = ('Macro: change face length (nasion above menton) by delta_mm; the vertical chain moves, the other '
               'features and the eyeball placement are held.')
    obs = ([f'{M_SHAPE} (front views; estimated across faces, q3c r2 >= 0.5)', 'measure.compare_edit']
           if fname in VALID10 else
           ['measure.compare_edit (the change within one shot only; not estimated across faces: '
            + ('profile feature' if view == 'profile' else 'q3c r2 < 0.5') + ')'])
    P('face', f'adjust_{fname}', doc,
      [A('delta_mm', 'float', 'mm', [round(lo, 2), round(hi, 2)], None,
         note=f'{SUM_RULE} (clamped when applied, and reported; both servers, SPEC Y-11); exported as '
              f'face.set_delta on the real server; the range is provisional (SPEC Y-10)')],
      ADJUST_RETURNS,
      C('mesh_update', c_face['seconds'], c_face['source'], 'derived'),
      face_state, obs,
      I('to build: prim/face.py:adjust(feature, delta_mm) = weights += delta x controls_anchored.npz row; '
        'exactify; rest_from_presets', 'buried', FACE_IMPL_IDS,
        note=f"E2 control rows exist (e2_anchor.py, controls_anchored.npz); groups {'+'.join(e['groups']) if False else ', '.join(e['groups'])}; "
             f"{e['w_per_mm']} weight per mm; head motion p95 {e['hm95']} mm per mm"),
      MH, notes=f"range = anchored Mahalanobis range (measured, {S['e2a']}); pool p1-p99 from {S['e2f']}; v3.4: "
                f"both provisional until re-derived from WP4's v2 library (SPEC Y-10, R55)")

JOINT = [
    ('lip_fullness', 'Both lip heights together along the pool direction of the pair (r 0.961); +1 mm = +1 mm summed '
     'vermilion height.', [-4.0, 4.0], 'upper/lower lip height each reach only +-3 mm with the other held (E2 s.2)'),
    ('eye_size', 'Eye width and eye height together along the pool direction of the pair (r 0.875); +1 mm = +1 mm eye '
     'width with height following.', [-2.0, 2.0], 'eye width +-2.5 mm and eye height +-1.8 mm alone (anchored)'),
]
for fname, doc, rng, why in JOINT:
    P('face', f'adjust_{fname}', doc,
      [A('delta_mm', 'float', 'mm', rng, None, note=SUM_SHORT + '; estimated range; set by E15 from the pool p1-p99 '
                                                   'of the pair sum')],
      ADJUST_RETURNS, c_face, face_state, [f'{M_SHAPE} (front views)'],
      I('to build: one row in controls_anchored.npz with two feature targets (E2 method)', 'to_build',
        FACE_IMPL_IDS), MH, notes=f'joint control asked for by E2 conclusion 4: {why}')

PLACE = [
    ('eye_height_in_head', 'Raise both eyeballs (and lids with them) by delta_mm relative to the nasion.',
     [-6.671, 19.392], 'eye height below nasion, pool p1-p99 (anchor.json relative_pool_p1_p99)',
     [f'{M_SHAPE} (iris_drop_nasion, iris_rise_menton; front)', 'measure.compare_edit']),
    ('eye_depth', 'Move both eyeballs back (+) or forward (-) by delta_mm relative to the nasion.',
     [11.733, 29.88], 'eye depth behind nasion, pool p1-p99 (anchor.json relative_pool_p1_p99)',
     ['none (visual only): no measure sees eye depth (graphics review 1 #7)']),
    ('eye_spread', 'Move the eyeball centres apart (+) or together (-) by delta_mm, inner eye corners held.',
     [60.338, 66.376], 'eye centre spread, pool p1-p99 (anchor.json placement_pool_p1_p99)',
     [f'{M_SHAPE} (iris_spacing; front)', 'measure.compare_edit']),
    ('eyeball_size', 'Change the eyeball size (RMS radius of the eyeball mesh) by delta_mm.',
     [12.12, 14.571], 'eyeball size RMS, pool p1-p99 (anchor.json placement_pool_p1_p99)',
     ['measure.compare_edit (iris_diameter: the change within one shot only; r2 0.41 across faces)']),
]
for fname, doc, pool, src, obs in PLACE:
    half = round((pool[1] - pool[0]) / 2, 2)
    P('face', f'adjust_{fname}', doc,
      [A('delta_mm', 'float', 'mm', [-half, half], None,
         note=f'{SUM_RULE} (clamped when applied, and reported; both servers, SPEC Y-11); the range is half the '
              f'span of the pool p1-p99 {pool} mm ({src}), provisional (SPEC Y-10)')],
      ADJUST_RETURNS, c_face, face_state, obs,
      I('to build: control with one placement number as target, the 23 features held (e2_anchor.py machinery)',
        'to_build', FACE_IMPL_IDS), MH,
      notes='E2 conclusion 1: explicit eye placement controls; anchored controls alone keep the start face eye '
            'placement (V1 anchored, eyes not observed: eye region p95 4.96 mm). v2: the iris features observe spread '
            'and height (v2_checks/front_measures.json); X8 built rigs at the range ends (v3.4: FAIL, 5 of 8 rigs; '
            'SPEC Y-7, Y-9); the rest-quality guard adds lid-eyeball clearance (graphics review 1 #7).')

# v3.4 (coordinator rulings 2, 4 and 5; SPEC Y-7, Y-9, Y-10): the eye controls. X8 failed 5 of 8 rigs; its per-call
# narrowings are dropped (two calls reach the failing face anyway), and the pool-derived ranges are provisional.
V34_EYE = {
    'eye_height_in_head': 'v3.4 (SPEC Y-10, R55): the range is provisional: half the L2 pool\'s 26.06 mm span, and the '
                          'pool holds faces with the eyes at or above the nasion (the 29 presets span 5.98 mm); it is '
                          're-derived from WP4\'s v2 library.',
    'eye_depth': 'v3.4 (SPEC Y-9; X8, review A M2): at -3.23 mm the E2-method control moved the nasion 3.48 mm back and '
                 'the eyes 0.25 mm, and left 53 blink triangles under 0.1 area (limit 28.75). It is redesigned to move '
                 'the eyes and hold the nasion (BUILD_PLAN M1b; jobs_v5 eye_depth_nasion). The range is provisional.',
    'eye_spread': 'v3.4 (SPEC Y-10): the range is provisional until re-derived from WP4\'s v2 library.',
    'eyeball_size': 'v3.4 (SPEC Y-7, Y-9; X8): I1 was UNINFORMATIVE (the limbus reading\'s median 10.29 mm against an '
                    'HVID of about 11.7 mm), so the range and any guard wait for the limbus measure\'s calibration '
                    '(jobs_v5 limbus_calibration); "hold eyeball_size" is dropped. The range is provisional.',
    'eye_size': 'v3.4 (SPEC Y-9; X8, review A M4): +2 mm put 137 lid vertices inside the eyeball (limit 125). eye_size '
                'gets an absolute bound or a lid-clearance guard (jobs_v5 eye_size_bound), never a per-call range: two '
                'calls pass a per-call narrowing. The range is provisional.',
}
for _p in PRIMS:
    if _p['name'].startswith('face.adjust_') and _p['name'][len('face.adjust_'):] in V34_EYE:
        _p['notes'] += ('' if _p['notes'].endswith('.') else '.') + ' ' + V34_EYE[_p['name'][len('face.adjust_'):]]

EARS = [
    ('ear_length', 'Ear length (top of helix to lobe bottom) by delta_mm.', 'groups 11+12'),
    ('ear_protrusion', 'Ear stand-off from the head side (helix rim to the skull side) by delta_mm.', 'groups 11+12'),
    ('ear_height', 'Ear height relative to the eye line by delta_mm (+ = higher).', 'groups 11+12, 1+2'),
    ('ear_depth', 'Ear position front-back relative to the nasion (tragion depth) by delta_mm: where the face sits on '
     'the head.', 'groups 11+12, 1+2, 19'),
    ('occiput_projection', 'Back of the head: occiput behind the tragion by delta_mm.', 'group 3, 0'),
    ('crown_height', 'Top of the head above the brow line by delta_mm (changes the scalp; hair is re-placed).',
     'group 0, 4'),
]
for fname, doc, groups in EARS:
    P('face', f'adjust_{fname}', doc,
      [A('delta_mm', 'float', 'mm', [-6.0, 6.0], None, note=SUM_SHORT + '; estimated range; set by E15 (pool p1-p99 '
                                                          'and Mahalanobis)')],
      ADJUST_RETURNS, c_face, face_state,
      ['none (visual only): MediaPipe has no ear points; profiles are found in 14 of 39 renders'],
      I(f'to build: new landmark definition + E2 control method on {groups} (E15)', 'to_build', FACE_IMPL_IDS), MH,
      notes='E2 conclusion 5: no feature reaches the ears or the back of the head (V3 residual: ears 6.2 mm, back of '
            'head 5.3 mm face p95 region medians). Tier 1: generator only (no measure; outside the S_shape face '
            'region), graphics review 1 #7.')
    PRIMS[-1]['tier1'] = 'generator only: no measure observes it and the S_shape face region excludes it'

REGIONS = ['scalp', 'temples', 'back_of_head', 'forehead', 'brows', 'eyes', 'upper_cheeks', 'ears', 'nose',
           'lower_cheeks', 'mouth', 'chin', 'jaw_under', 'neck', 'jaw_sides']
GROUP_OF = dict(zip(REGIONS, ['0', '1+2', '3', '4', '5+6', '7+8', '9+10', '11+12', '13', '14+15', '16', '17', '18', '19',
                              '20+21']))
P('face', 'mix_region', 'Set one region of the face to a blend of its base (start_from, or the fit) and one of the 28 '
  'presets: w_r = (1-share) w_r(base) + share preset. One slot per region: a later mix of the region replaces it; '
  'share 0 removes it. Deltas apply on top of the mixes. Moves every vertex of the region, measured or not: use it only '
  'on regions your views observe.',
  [A('region', 'enum', '', REGIONS, None, note='15 E2 groups: ' + ', '.join(f'{r}={g}' for r, g in GROUP_OF.items())),
   A('preset', 'enum', '', 'the 28 presets of find(kind="preset"); Bo excluded', None),
   A('share', 'float', 'share', [0.0, 1.0], None, note='clamped where the group Mahalanobis distance reaches its pool p99')],
  '{ok, applied_share, clamped, prior_d2, quality, moved_mm_p95}',
  C('mesh_update', '0.06 s live', 'derived: patch-mix set + feature read 0.56 ms (E2 timing.json) + rest mesh 12.0 ms + '
    'quality ~25 ms + live write estimated 0.02 s', 'derived'),
  face_state, [M_SHAPE], I('face_set_mix exists inside the sampler (identity_spec.sampler_patch_mixes / mix_block); '
                           'to expose: prim/face.py:mix_region', 'buried',
                           ['face.identity_spec.sampler_patch_mixes', 'face.identity_spec.mix_block',
                            'face.identity_spec.rebuild']), MH,
  notes='E2 V2: mixes on every group then controls left ears at 9.8 mm and the back of the head at 9.9 mm; the oracle '
        'uses mixes only on regions its views observe. v2: absolute against the base (graphics review 1 #1, replay '
        'cases E-G); guarded by a 405-d weight-space d2 as well as the feature d2 (#8).')
P('face', 'reset_region', 'Remove the mix of one region (the same as mix_region with share 0); deltas stay.',
  [A('region', 'enum', '', REGIONS, None)], '{ok, moved_mm_p95}', c_face, face_state, [M_SHAPE],
  I('to build: prim/face.py:reset_region', 'to_build', ['face.identity_spec.patch_weights_of']), MH)

# v3.4 (coordinator ruling 3; SPEC Y-8): face.mix_region is pending its region-relative redesign. Absolute
# placement moved the eyes of X8's mix_eyes rig 26.27 mm against a fixed nasion, and the rig rules passed it. The real
# backend and Sim2 (in any run after E7; E7 stays on v3.3) refuse it with MIX_REFUSAL, the canonical text, read from
# the tier1 field as expr's text is; the prototype's document model keeps the op (BUILD_PLAN 1.2). reset_region stays
# legal: where mix_region is refused no mix exists, so it changes nothing there; the prototype keeps both ops (SPEC
# Y-17). The cheat sheets list neither call and say mix_region is refused.
MIX_REFUSAL = ('face.mix_region is pending its region-relative redesign: absolute placement can move the eyes 26 mm '
               'off the nasion (SPEC v3.4)')
MIX_TIER1 = f'pending its region-relative redesign: refused with "{MIX_REFUSAL}"'
for _p in PRIMS:
    if _p['name'] == 'face.mix_region':
        _p['doc'] = 'Pending its region-relative redesign (v3.4: refused). ' + _p['doc']
        _p['tier1'] = MIX_TIER1
        _p['notes'] += (' v3.4 (SPEC Y-8, R56; review A M3): X8\'s mix_eyes rig moved the eyes 26.27 mm against a '
                        'fixed nasion (eye vs nasion -11.28 -> +14.95 mm) and passed the rig rules; mix_mouth moved 5 % '
                        'of the head\'s vertices by 19.7 mm or more. Refused on the real server and in Sim2 after E7 '
                        'until WP4\'s region-relative placement function (built for the identity sampler) serves it '
                        '(jobs_v5 mix_region_relative); the interim pool p1-p99 guard is dropped (SPEC Y-7).')
    elif _p['name'] == 'face.reset_region':
        _p['notes'] = ('v3.4 (SPEC Y-8, Y-17): the real server and Sim2 after E7 refuse face.mix_region, so no mix '
                       'exists there and reset_region changes nothing; the prototype keeps both ops in its '
                       'document model, where reset_region still removes a recorded mix; the cheat sheets omit '
                       'it.')

# ================================================================================================ EYES
eye_state = 'doc.eyes.iris (one material for both eyes); live: iris node values'
eye_ids = ['eyes.mh_eyes.apply_iris', 'eyes.mh_eyes.iris_defaults', 'eyes.mhc_look.iris', 'tool.look_iris']
P('eyes', 'set_iris_melanin', 'Iris pigment: optical depth at 550 nm (0.02 blue .. 4.2 dark brown).',
  [A('od550', 'float', 'optical depth', [0.0, 6.0], 1.9, note='IRIS_PRESETS 0.02-4.2; blue_grey fit 0.195; the pilot drew 0.017-5.22 (coverage.json)')],
  '{ok}', c_iris, eye_state, ['measure.iris_colour'],
  I('mh_look/mh_eyes.py:apply_iris (whole dict only); setter to expose', 'buried', eye_ids))
P('eyes', 'set_iris_pheomelanin', 'Share of the iris pigment that is pheomelanin (yellow-red).',
  [A('share', 'float', 'share', [0.0, 1.0], 0.8)], '{ok}', c_iris, eye_state, ['measure.iris_colour'],
  I('mh_look/mh_eyes.py:apply_iris', 'buried', eye_ids))
P('eyes', 'set_iris_scatter', 'Stroma back-scatter strength and its wavelength power (blue/green/grey eyes).',
  [A('strength', 'float', '', [0.3, 4.0], 2.0, note='pilot drew 0.57-3.43 (coverage.json)'), A('power', 'float', '', [0.3, 4.5], 1.0)],
  '{ok}', c_iris, eye_state, ['measure.iris_colour'], I('mh_look/mh_eyes.py:apply_iris', 'buried', eye_ids))
P('eyes', 'set_iris_ring', 'Collarette ring around the pupil: extra pigment and where it ends.',
  [A('od550', 'float', 'optical depth', [0.0, 3.0], 0.6), A('radius_share', 'float', 'share of iris radius', [0.3, 0.7], 0.45)],
  '{ok}', c_iris, eye_state, ['measure.iris_colour (zoom)'], I('mh_look/mh_eyes.py:apply_iris', 'buried', eye_ids))
P('eyes', 'set_limbal_ring', 'Dark ring at the iris edge.',
  [A('width_share', 'float', 'share of iris radius', [0.05, 0.3], 0.14), A('strength', 'float', 'share', [0.0, 1.0], 0.6)],
  '{ok}', c_iris, eye_state, ['zoom only'], I('mh_look/mh_eyes.py:apply_iris', 'buried', eye_ids))
P('eyes', 'set_iris_pattern', 'Fibre pattern of the iris (one of 9 exported maps) and its rotation.',
  [A('pattern', 'enum', '', ['own'] + [f'Iris00{i}' for i in range(1, 10)], 'own', 'own = the head\'s exported map'),
   A('rotation_deg', 'float', 'deg', [0.0, 360.0], 0.0)],
  '{ok}', C('instant', '<= 0.23 s (map swap inside look.iris)', S['pilot'] + '; look.iris', 'measured'),
  eye_state, ['zoom only'], I('mh_character/mhc_look.py:iris pattern_map', 'buried', ['eyes.mhc_look.iris']), MH)
P('eyes', 'set_iris_texture', 'How much fibre detail and radial shading of the pattern stays.',
  [A('fibre_contrast', 'float', '', [0.0, 2.0], 1.0), A('radial_keep', 'float', 'share', [0.0, 1.0], 0.5)],
  '{ok}', c_iris, eye_state, ['zoom only'], I('mh_look/mh_eyes.py:apply_iris', 'buried', eye_ids))
P('eyes', 'set_sclera_brightness', 'Multiply the sclera colour.',
  [A('gain', 'float', '', [0.7, 1.1], 1.0)], '{ok}', c_iris, eye_state, ['measure.iris_colour (sclera_lab)'],
  I('mh_look/mh_eyes.py:apply_iris sclera_gain', 'buried', eye_ids))
P('eyes', 'set_pupil_diameter', 'Pupil diameter in mm (both eyes) (refused: not built yet).',
  [A('mm', 'float', 'mm', [2.0, 8.0], 4.0, note='estimated range (human 2-8 mm)')], '{ok}', c_iris, eye_state,
  ['zoom only'], I('to build: today pupil_radius_uv moves only the colour mask; the map pupil stays', 'to_build',
                   ['eyes.mh_eyes.apply_iris']),
  notes='inventory candidate set_pupil_diameter(mm): missing')

# R2 (18:29; P5 phase 2 Q2, 20:50): the 3 iris colour rows reply {ok} like every
# other eye row (iris_rgb is not returned; the real server and Sim2 reply None). set_pupil_diameter is not built until
# M1b (today pupil_radius_uv moves only the colour mask, the map's pupil stays): the real server refuses it with
# PUPIL_REFUSAL, read from this tier1 field as expr's and mix_region's texts are (scene_server/prim/eyes.py holds the
# same words). Sim2 accepts it: the difference is X1's expected row (scene_server/x1_expected/p5.json). The cheat
# sheets list tier-1 calls only, so they drop it.
PUPIL_REFUSAL = ('eyes.set_pupil_diameter is not built yet on the real server: the map pupil does not follow the '
                 'mask (M1b)')
PUPIL_TIER1 = f'not built until M1b: refused with "{PUPIL_REFUSAL}"'
for _p in PRIMS:
    if _p['name'] == 'eyes.set_pupil_diameter':
        _p['tier1'] = PUPIL_TIER1

# ================================================================================================ SKIN
skin_state = 'doc.skin; live: the skin material (the 9 image nodes or one gain node)'
skin_swap_state = skin_state + '; ' + SKIN_DIRTY
P('skin', 'set_texture', 'Skin texture set (153 indices of the 2K library; the index is the age and wrinkle dial).',
  [A('index', 'int', '', [0, 152], None, note='find(kind="skin") lists indices with wrinkle, stubble and mark levels, '
     'ranked by measured attributes (SPEC v2 D7 look oracle)')],
  '{ok, wrinkle_abs, stubble_label, suits}', c_skin_swap, skin_swap_state, ['measure.skin_detail', M_COL],
  I('to build: swap_skin_maps(index, tone) on the live material (inventory: missing); assemble_character.assemble '
    'is the offline path', 'to_build', ['skin.assemble_character.assemble', 'skin.library.skins2k_layout',
                                         'skin.skin_labels.wrinkle_measures']), MH)
P('skin', 'set_tone', 'Skin tone set of the current index (4 drawn tones).',
  [A('tone', 'enum', '', ['T1_light', 'T2_medium', 'T3_tan', 'T4_deep'], None)],
  '{ok, face_albedo_lab}', c_skin_swap, skin_swap_state, [M_COL, 'measure.skin_colour'],
  I('to build: same swap; 612 sets = 153 x 4 on disk', 'to_build', ['skin.mh_skins.tones_of', 'skin.library.skins2k_layout']),
  MH, notes='Calibration (v3; E12a, measured by the pilot v2 agent under a metered softbox, 5 people per tone): T4_deep '
            'renders darker than the in-vivo data we found. T4 cheek reflectance 0.065 (range 0.047-0.080), about '
            '0.52x Norvang 1997\'s type VI value (0.124 at 550 nm; derived: one published subject read off a '
            'figure, a broadband Y against a 550 nm value); ITA -59 deg (range -69 to -47), at or below the '
            'darkest of Wright et al.\'s 390 Black participants (-48.3 deg). T3_tan sits near Wright\'s mean. So T4 is '
            'an extreme, not a typical deep tone; a recalibrated T4 waits for the user (SPEC v3 S61). Look only (not '
            'measured): the rendered cheek is greyer than its texture. Review 1\'s "5-7x below" estimate is replaced '
            'by this measurement.')
P('skin', 'set_tone_offset', 'Fine colour match on top of the tone set: lighter/darker and warmer/cooler, face and bust '
  'together (an albedo multiply). Absolute: a second call replaces the offset, it does not add to it.',
  [A('lighter_share', 'float', 'share of albedo', [-0.15, 0.15], 0.0), A('warmer_share', 'float', 'share of R/B', [-0.1, 0.1], 0.0)],
  '{ok, face_albedo_lab}', c_instant_node, skin_state + '; marks dirty: makeup (skin re-measured)',
  [M_COL, 'measure.skin_colour'],
  # the line numbers below are those of the trained tool notes (pinned in api.json); region_gain has since moved
  I('to build on region_gain (mh_body_match.py:309-343, bust region only today)', 'buried',
    ['skin.mh_body_match.apply']), notes='renamed from skin.adjust_tone (training review 1 #3, T7: one verb, one '
                                         'meaning; adjust_* is relative everywhere else); estimated ranges (E10)')
P('skin', 'set_oiliness', 'Skin shine: one dial over roughness and specular inside the calibrated band.',
  [A('share', 'float', 'share', [0.0, 1.0], 0.5, note='0 = dry/matte, 1 = oily; maps to roughness x1.2..0.85, '
                                                       'specular x0.8..1.25 (estimated band)')],
  '{ok}', c_instant_node, skin_state, ['measure.skin_detail (highlight_stats)'],
  I('mh_skin.py:286 r x mult and :280 S x spec_mult nodes', 'buried', ['skin.mh_skin.skin_material_graph']))
P('skin', 'set_redness', 'Flush on one region (cheeks, nose, chin, forehead): strength of a red tint.',
  [A('region', 'enum', '', ['cheeks', 'nose', 'chin', 'forehead', 'ears'], None), A('share', 'float', 'share', [0.0, 0.6], 0.0)],
  '{ok}', c_instant_node, skin_state, [M_COL],
  I('to build (v3.3): no redness control exists. mh_scalp.apply only multiplies toward the hair colour (darkens) '
    'and cuts specular/coat; skin_labels.regions is a measurement-region table. Build a per-region red gain in the '
    'skin chain over the uv_region boxes (REVIEW1 Q1)', 'to_build', ['skin.mh_scalp.apply', 'skin.skin_labels.regions']))
P('skin', 'set_detail', 'Strength of the skin normal map (pores and fine relief).',
  [A('strength', 'float', '', [0.5, 1.5], 1.0)], '{ok}', c_instant_node, skin_state, ['measure.skin_detail'],
  I('mh_skin.py:305 normal_map Strength', 'buried', ['skin.mh_skin.skin_material_graph']),
  notes='the judges ignore pores (memory chargen-judge-tell); kept for photo matching')

# ================================================================================================ HAIR
hair_state = ('doc.hair.groom (grow + op slots in canonical order); cache: float32 arrays after expensive ops only, capped '
              'per worker (graphics review 1 #5: 62-124 MB per cached float64 op); live: curves object, scalp tint')
HAIR_IDS = ['hair.mhc_tools.t_hair_place', 'hair.mh_store.place_points', 'hair.mh_store.field']
NC = L('DiffLocks-NC for 18 of 28 stored styles (and the ICP scalp.ply, smplx_base.ply); own for the 8 coilgen + 2 P1 '
       'styles', 'user decision 11 Nov 2026, "research-only for good": DiffLocks stays in all training; every example '
       'and checkpoint is tagged "DiffLocks NC research"; under DiffLocks LICENSE line 28 every checkpoint and anything '
       'derived from it is non-commercial; no release of models or data derived from it (LICENSE lines 23, 29); cite the '
       'paper (LICENSE line 46); never present '
       'its renders as real; rented Vast boxes are fine (incl. the SMPL-X base mesh), deleted after each run')
STORED_OK = 'yes (stored styles and own generators)'
PROC_ONLY = ('procedural grows only (grow_style proc_* classes, grow_coily): refused on stored styles in tier 1 until E8 / '
             'X6 times it there (graphics review 1 #5). E3 round 2 (11 Nov) was uninformative (P 0.391, Wilson 0.30-0.49, '
             'under the 0.40 bar; measured, blind judge): E3\'s grower and lift ship as SUPPLEMENTS for the short classes '
             'and coily / afro hair; DiffLocks stays the primary source')
# v3 G1: the frozen weight-space basis (frozen/make_frozen_basis.py); api.json records its sha256
WEIGHT_BASIS_META = json.load(open(os.path.join(HERE, 'frozen', 'e2_zero_sum_basis_28.json')))
WEIGHT_BASIS_SHA256 = WEIGHT_BASIS_META['sha256_raw_le_f64']
sys.path.insert(0, os.path.join(HERE, 'serverlib'))
import basis_guard  # noqa: E402  (v3.1 S67: pinned file and raw hashes; refuses, not assert, so -O cannot skip it)
basis_guard.check()                                  # without numpy the file hash still binds it
import wb_rule  # noqa: E402  (v3.2 V-1: the one white-balance rule; the kelvin note's numbers come from it)
_WB22 = wb_rule.legal_kelvin(2200.0)
_WB_TH = wb_rule.thresholds()
_WB_NOTE = (f'kelvin_applied = wb_rule.clamp_kelvin(kelvin, reference_k) (serverlib/wb_rule.py, the one function for '
            f'the server, coverage_check.py and these docs): the asked kelvin clamped to [1e6 / (mired(reference_k) + '
            f'COOL_SPAN - {wb_rule.INSET_MIRED:g}), 1e6 / (mired(reference_k) - WARM_SPAN + {wb_rule.INSET_MIRED:g})] '
            f'within 1800-50000 K, with COOL_SPAN = mired(1800) - mired(6500) = {wb_rule.COOL_SPAN:.4f} and '
            f'WARM_SPAN = mired(6500) - mired(100000) = {wb_rule.WARM_SPAN:.4f} mired (exact, from mh_env\'s '
            f'constants; v3.1 printed them rounded, and a kelvin clamped to the rounded warm edge needs a Blender '
            f'temperature of about 100,038 K, which mh_env refuses: graphics review 3 verify, 79 of 100 references). '
            f'The clamp stays {wb_rule.INSET_MIRED:g} mired inside both exact edges; valid_kelvin is that interval '
            f'rounded inward to whole kelvin. The API\'s 50000 K is the top for a reference above about '
            f'{_WB_TH["api_top_binds_above_k"]["inset"]:,.0f} K, and there is no warm edge above about '
            f'{_WB_TH["no_warm_edge_above_k"]["inset"]:,.0f} K (derived). Example, a 2200 K reference: the exact warm '
            f'edge is {wb_rule.edges(2200.0)[1]:,.2f} K, the clamp top {_WB22[1]:,.2f} K, valid_kelvin '
            f'{list(wb_rule.valid_kelvin(2200.0))}')
# v3 hair warn bands (coordinator ruling): FairFace-only R0 bands for the classes with FairFace n >= 30, plus
# the coily band labelled "mostly close-cropped, not afro"; warn outside p5-p95; never gate data, reward or retries.
# Frozen with its sha256 (frozen/make_hair_bands.py from E3 r2b's aggregates).
HAIR_BANDS_FILE = os.path.join(HERE, 'frozen', 'r0_hair_bands_ff_r2b.json')
_BANDS_TXT = open(HAIR_BANDS_FILE).read()
HAIR_BANDS_SHA256 = hashlib.sha256(_BANDS_TXT.encode()).hexdigest()
assert HAIR_BANDS_SHA256 == open(HAIR_BANDS_FILE + '.sha256').read().split()[0], 'hair band file changed'
_BANDS = json.loads(_BANDS_TXT)
R0_HAIR_BANDS = {
    '_what': 'R0 hair silhouette WARN bands (FairFace only): measure.hair prints a warning outside [p5, p95] of the '
             'class and always prints the percentile bin; never a gate on data, reward, retries, expert-iteration '
             'keeps or the oracle (coordinator ruling, 11 Nov)',
    '_file': 'frozen/r0_hair_bands_ff_r2b.json', '_sha256': HAIR_BANDS_SHA256,
    '_band_rule': _BANDS['band_rule'],
    '_provenance': 'FairFace (CC BY 4.0), development half only; photos selected with SCRFD (non-commercial, research '
                   'only); E3 r2b 16:08 on box 60260539, 5,804 near-frontal photos, 604 kept. Research only: a '
                   'commercial path re-derives the bands without SCRFD. The proc_short_* lifts were calibrated on '
                   'round 2\'s mixed bands, not these. FFHQ and LFW "never pick training data" (the user\'s words).',
    '_no_band': {k: v['why'] + f" (FairFace n {v['n_fairface']})" for k, v in _BANDS['no_band'].items()},
}
CLASS_LABEL = {'coily': 'mostly close-cropped, not afro'}       # the public label of the coily band
for _c, _r in _BANDS['classes'].items():
    R0_HAIR_BANDS[_c] = {'n': _r['n_photos'],
                         **({'label': CLASS_LABEL[_c]} if _c in CLASS_LABEL else {}),
                         **{m: {'warn_below': v['warn_below'], 'warn_above': v['warn_above'],
                                'p': {k: v['q_uncensored'][k] for k in ('5', '25', '50', '75', '95')}}
                            for m, v in _r['measures'].items()}}
HAT_WARN = ('top_hat_share (the selfie multiclass segmenter\'s "others" (hat) class share of the non-background pixels '
            'in the head-top box: brow line - 1.2 u up to the brow line, midline +- 0.6 u; e3_hair/e3_segtop.py) above '
            '0.75 on the front render, and above 0.75 on the three-quarter render too when the episode has one: a '
            'WARNING only ("the top may read as a hat"). Never a refusal, filter, weight or reward (coordinator '
            'ruling, 11 Nov). Interim. Final form: a paired test (X7): the same head, groom, shot and light rendered '
            'with and without the lift, warning only when the lift itself raises the share. No refusal returns until '
            'the fairness gate passes (job hat_fairness_gate: flag rates per tone x texture on library grooms and '
            'FairFace R0 photos, coily included; every cell <= 5 % and no tone bin more than 2 points above the '
            'lightest; on a box, without SCRFD). Why not v2\'s 0.05 refusal (graphics review 2, measured on 200 pilot '
            'renders with no lift): it flags T4 19/50 and T1 0/50, coilgen 20/77, DiffLocks 0/116; at 0.75 with the '
            'three-quarter shot required it flags the 8 E3 bobs (0.876-0.924) and nothing else. v3.4 (SPEC Y-5): the '
            'gate passed on what it tested (photos 1 of 1,506 flagged, worst cell 0.4 %; renders 0 of 272) but tested '
            'no lift, so the share stays a warning; a paired refusal may be proposed only after jobs_v5 '
            'hat_paired_dark passes, never on braids, twists, locs or cornrows and never on a single image')
CHECK_LIFT = {'measures': 'measure.hair r_temple, r_ear, crown_h on a front render (P1 or P2): the percentile bin '
                          'within the class band of R0_HAIR_BANDS (api.json hair_check_targets), a warning outside '
                          '[p5, p95]; printed with the next front render (conventions.hair_guards)', 'warn': HAT_WARN,
              'label': 'bands measured (FairFace R0, n 39-197; coily n 58); the 0.75 line derived from the pilot and '
                       'E3 renders; whether in-band grooms read as real is NOT shown (E3 round 2: judge uninformative)'}
AFTER_X6 = 'after X6: refused on stored styles until X6 times it with the head push at full and preview density'
HAIR_TIER1 = {'set_length': AFTER_X6, 'comb': AFTER_X6, 'part': AFTER_X6, 'add_flyaways': AFTER_X6, 'drape': AFTER_X6,
              'set_density': AFTER_X6, 'set_lift': PROC_ONLY, 'set_lift_gain': PROC_ONLY, 'set_wave': PROC_ONLY,
              'set_curl': PROC_ONLY, 'clump': PROC_ONLY, 'frizz': PROC_ONLY}
P('hair', 'grow_style', 'Start a groom from one of 31 library styles (28 stored, with DiffLocks grooms the primary '
  'source; 3 procedural short classes as a supplement: proc_short_straight, proc_short_wavy, proc_short_curly, own '
  'code). '
  'Replaces the current groom and clears every strand op (length, cuts, fringe, waves, lift, ...). Eight calls stay '
  '(the grow-keeps): hair.set_colour, set_scalp_shade, set_part_tone, set_fibre_radius, move_hairline, '
  'set_hairline_edge, thin, add_baby_hairs.',
  [A('style', 'enum', '', 'find(kind="hair_style"): 28 stored (mhc_spec) + 3 procedural short classes '
     '(E3 round 2 programs, e3_styles_r2.json)', None),
   A('seed', 'int', '', [0, 2**31 - 1], 0)],
  '{ok, strands, length_mm_p10_p50_p90, licence}',
  C('rebuild', '2.27 s (1.31-5.20) for a stored style; a procedural short class 38.6-95.3 s (grow + groom + pack + '
    'anchors)', S['pilot'] + '; hair.place timing.hair_total_s, n=200; procedural: E3 round 2 build_r2.log total_s '
    '(short_straight 38.55, short_wavy 91.27, short_curly 95.25)', 'measured'),
  hair_state, ['measure.hair'], I('mh_character/mhc_tools.py:t_hair_place (load fused with placement); procedural '
                                  'classes: e3_hair/e3grow.py with e3_styles_r2.json (to move into the hair library)',
                                  'existing', HAIR_IDS + ['hair.mh_run.trimmed']),
  L(NC['status'] + '; own for the 3 procedural short classes (E3 code)', NC['note']),
  notes='v2 after E3 round 2 (11 Nov; uninformative, P 0.391 < 0.40): the short classes were level with DiffLocks '
        '(P 0.469 / 0.688 / 0.562, Wilson intervals all include 0.5; most pairs decided by position) and ship as '
        'supplements; bob_straight (P 0.00) and long_straight (0.13) lost and stay DiffLocks-only; long_wavy (0.50) '
        'and mid_curly (0.97, confounded: the DiffLocks groom there is a short crop) are not offered. Coily / afro '
        'supplements come from grow_coily (DiffLocks has almost no type 4). Procedural grooms are own-licence, not NC. '
        'v3 (S5): the grow-keep list is the prototype\'s GROW_KEEPS (proto/scene_doc.py), named here in full')
P('hair', 'grow_coily', 'Grow a coily groom (types 3b-4c) from own code on the current scalp.',
  [A('curl_type', 'enum', '', ['3b', '3c', '4a', '4b', '4c'], '4a'), A('length_mm', 'float', 'mm', [5.0, 250.0], 60.0,
     note='stretched strand length'), A('seed', 'int', '', [0, 2**31 - 1], 0)],
  '{ok, strands, curl_radius_mm, density_cm2}',
  C('regrow', '35.2-58.0 s (coilgen); placement of a stored coily style 2.27 s', S['tm'], 'measured'),
  hair_state, ['measure.hair'], I('h1c/coilgen.py:generate at 155 hairs/cm2', 'existing',
                                  ['hair.coilgen.generate', 'hair.coilgen.sample_scalp', 'hair.coilgen.resolve']),
  OWN, notes='coordinator D5 update: coilgen stays an own-licence generator; its parameters become arguments here')
P('hair', 'grow_twists', 'Two-strand twists (own P1 generator).',
  [A('length_mm', 'float', 'mm', [40.0, 400.0], 150.0), A('section_mm', 'float', 'mm', [8.0, 25.0], 14.0,
     note='estimated range'), A('seed', 'int', '', [0, 2**31 - 1], 0)],
  '{ok, strands}', C('regrow', 'twists 5.69 s (box), 10-14 s laptop', S['tm'], 'measured'), hair_state, ['measure.hair'],
  I('mh_hair2/mh_p1.py:groom_p1 family twists', 'existing', ['hair.mh_p1.groom_p1', 'hair.p1_hair.person_params']), OWN)
P('hair', 'grow_braids', 'Box braids (own P1 generator).',
  [A('length_mm', 'float', 'mm', [80.0, 600.0], 300.0), A('section_mm', 'float', 'mm', [8.0, 25.0], 15.0,
     note='estimated range'), A('seed', 'int', '', [0, 2**31 - 1], 0)],
  '{ok, strands}', C('regrow', 'braids 8.09 s (box), 16-20 s laptop', S['tm'], 'measured'), hair_state, ['measure.hair'],
  I('mh_hair2/mh_p1.py:groom_p1 family braids', 'existing', ['hair.mh_p1.groom_p1', 'hair.p1_hair.person_params']), OWN)
P('hair', 'set_length', 'Length field: target centre-line length of strands rooted in one region; shorter strands '
  'are continued along gravity, longer ones cut (layered when regions differ).',
  [A('region', 'enum', '', ['all', 'top', 'sides', 'nape', 'fringe'], 'all'),
   A('length_mm', 'float', 'mm', [10.0, 700.0], None)],
  '{ok, length_mm_p10_p50_p90}', c_hair_op, hair_state, ['measure.hair (length, extent)'],
  I('h1/hairfit.py:layered_cut / extend_length / scale_length / cap_length', 'buried',
    ['hair.hairfit.layered_cut', 'hair.hairfit.extend_length', 'hair.hairfit.scale_length', 'hair.hairfit.cap_length']))
P('hair', 'cut_below', 'Cut every strand where it first drops below a level, in mm below the chin (negative = above).',
  [A('below_chin_mm', 'float', 'mm', [-80.0, 400.0], None)], '{ok, strands_cut}', c_hair_cut, hair_state,
  ['measure.hair (extent)'], I('h1/hairfit.py:cut_below', 'buried', ['hair.hairfit.cut_below']))
P('hair', 'comb', 'Comb field: turn the root directions of one region toward an angle on the scalp (0 = back, 90 = '
  'toward the subject\'s left, 180 = forward), then rebuild strand shapes from the new root directions.',
  [A('region', 'enum', '', ['all', 'top', 'crown', 'sides', 'front'], 'all'), A('direction_deg', 'float', 'deg', [0.0, 360.0], 0.0),
   A('strength', 'float', 'share', [0.0, 1.0], 0.5)], '{ok}', c_hair_op, hair_state, ['measure.hair', 'zoom'],
  I('to build (no comb op exists; inventory: missing); E3\'s own-code flow field (part, whorl, comb mode; '
    'e3_hair/e3grow.py) can supply it', 'to_build', ['hair.mh_store.field']))
P('hair', 'part', 'Make or move a parting: side, offset from the midline, and how uneven the line is.',
  [A('side', 'enum', '', ['none', 'left', 'right', 'centre'], 'none'), A('offset_mm', 'float', 'mm', [0.0, 60.0], 0.0),
   A('wobble_mm', 'float', 'mm', [0.0, 4.0], 2.6),
   A('drop', 'bool', '', [False, True], False, note='advanced (generator equivalence): docs only; drop the strands rooted '
     'on the part line (fix-round parting arms; V2 parting_d8_fix1)')], '{ok, part_found}', c_hair_op, hair_state, ['zoom (hairline)'],
  I('h1-mh_store wobble_part bends an existing parting; making or moving one is to build', 'to_build',
    ['hair.mh_store.find_part', 'hair.mh_store.wobble_part']))
P('hair', 'set_wave', 'Wave: low-frequency bends along the strands (types 2a-2c).',
  [A('period_mm', 'float', 'mm', [20.0, 120.0], 50.0), A('amplitude_mm', 'float', 'mm', [0.0, 25.0], 0.0)],
  '{ok, wave_stats}', c_hair_op, hair_state, ['measure.hair (curl class: deferred to M3, absent until then)'],
  I('h1/hairfit.py:extend_length wave_amp_m / wave_len_m (inside extension only); general op to build (E3\'s '
    'curl_wave in e3_hair/e3grow.py)',
    'buried', ['hair.hairfit.extend_length']))
P('hair', 'set_curl', 'Curl: coil each strand about its centre line (types 3a-3c); the silhouette stays.',
  [A('radius_mm', 'float', 'mm', [0.0, 15.0], 0.0), A('pitch_mm', 'float', 'mm', [5.0, 60.0], 20.0)],
  '{ok}', c_hair_op, hair_state, ['measure.hair (curl class: deferred to M3, absent until then)'], I('h1/hairfit.py:curl_overlay', 'buried',
                                                                   ['hair.hairfit.curl_overlay']))
P('hair', 'clump', 'Gather strands into locks, strongest at the tips.',
  [A('lock_mm', 'float', 'mm', [3.0, 30.0], 10.0, note='mean spacing of lock centres on the scalp; becomes n_clumps'),
   A('strength', 'float', 'share', [0.0, 1.0], 0.5)], '{ok, n_clumps}', c_hair_op, hair_state, ['zoom'],
  I('h1/hairfit.py:clump', 'buried', ['hair.hairfit.clump']))
P('hair', 'frizz', 'Random small waviness growing toward the tips.',
  [A('amp_mm', 'float', 'mm', [0.0, 4.0], 0.0), A('wavelength_mm', 'float', 'mm', [4.0, 30.0], 12.0),
   A('share', 'float', 'share', [0.0, 1.0], 1.0)], '{ok}', c_hair_op, hair_state, ['zoom'],
  I('h1/hairfit.py:frizz', 'buried', ['hair.hairfit.frizz']))
P('hair', 'add_flyaways', 'Stray strands leaving the hair surface.',
  [A('share', 'float', 'share', [0.0, 0.05], 0.0), A('lift_mm', 'float', 'mm', [0.0, 30.0], 12.0)], '{ok, n}', c_hair_op,
  hair_state, ['zoom'], I('h1/hairfit.py:flyaways', 'buried', ['hair.hairfit.flyaways']))
P('hair', 'set_lift', 'Root lift: raise the hair off the scalp near the roots and fade the lift over the lift zone; the '
  'strand shape beyond the zone is kept. Check it on a front render: measure.hair prints r_temple, r_ear and crown_h '
  'with their percentile in the real-photo band of the style\'s class (a warning outside p5-p95), and warns when '
  'top_hat_share is above 0.75 (the top may read as a hat). Warnings only.',
  [A('root_lift_mm', 'float', 'mm', [0.0, 25.0], 0.0),
   A('lift_zone_mm', 'float', 'mm', [5.0, 40.0], 15.0, note='default estimated'),
   A('root_angle_deg', 'float', 'deg', [15.0, 70.0], 'auto', note='auto = the style\'s own exit angle (E3 round 2 leaves '
     'it unset everywhere: no R0 measure constrains it)'),
   A('crimp_bulk', 'float', '', [0.0, 1.5], 0.0, note='bulk from fine crimp near the roots'),
   A('spread_deg', 'float', 'deg', [0.0, 25.0], 0.0, note='E3 round 2 sets 0 everywhere')],
  '{ok, volume_l, half_width_eye_ear_chin_mm}', c_hair_op, hair_state,
  ['measure.hair (r_temple, r_ear, crown_h, top_hat_share)', 'the next front render (conventions.hair_guards)'],
  I('built for procedural grows in E3 round 2: the lift block inside e3grow.integrate() before curl (root_lift_mm, '
    'lift_zone_mm, region_gain, crimp_bulk; criteria_prereg_r2.txt), set from the R0 bands; to move into the hair '
    'library. coilgen grooms: to build (coilgen sets its volume through its own exit angle and volume settings, '
    'h1c/coilgen.py, not E3\'s block). Stored styles: a root-zone rotation of each strand about its root inside the '
    'lift zone, shape kept beyond it, tested in X7. NOT h1/hairfit.py:volume_field, which rebuilds whole centre lines '
    'and flattens waves by about (1 - lift) (graphics review 1 #5)', 'to_build', []),
  notes='replaces hair.set_volume(lift 0..1); v2 drops the packing argument (a grower setting, not part of E3 round 2\'s '
        'lift block) and renames spread_below_ears_deg to spread_deg. E3 round 2 used root_lift_mm 14-25, lift_zone_mm '
        '20-30, crimp_bulk 0-0.5 (e3_styles_r2.json); its silhouettes moved from 7/21 to 20/21 measures inside the R0 '
        'bands (DiffLocks 9/21), but the judge read stayed uninformative (P 0.391), so in-band is a check, not proof '
        'of realism. The returns are strand geometry (cheap); the band reading and the hat share print with the next '
        'front render (conventions.hair_guards), because the geometric proxy cannot see a top that reads as a hat. '
        'v3: warnings only (coordinator ruling): no refusal, filter, weight or reward from the bands or the hat share. '
        'v3.4 (SPEC Y-2; X7 FAIL on b1: short_wavy\'s r_temple was 0.073 u above its band before any lift and 0.120 u '
        'after; the waves held and the hat share stayed 0.000): set_lift stays procedural-only, so the stored-style '
        'rotation is not built; a temple guard (no lift where r_temple is already above its band) gets its own run '
        'with at least 3 repeats per style (jobs_v5 x7_temple_guard)')
PRIMS[-1]['check_targets'] = CHECK_LIFT
P('hair', 'set_lift_gain', 'Scale the root lift in one region (0 = flat, 1 = as set, 2 = double).',
  [A('region', 'enum', '', ['front', 'top', 'crown', 'sides', 'back', 'nape'], None),
   A('gain', 'float', '', [0.0, 2.0], 1.0, note='E3 round 2\'s bob used top 2.1 (outside this range): its top read as a '
     'hat to the segmenter on 8/8 renders (top_hat_share 0.876-0.924 front and three-quarter, measured) and the bob '
     'lost every pair')],
  '{ok}', c_hair_op, hair_state,
  ['measure.hair (r_temple, r_ear, crown_h, top_hat_share)', 'the next front render (conventions.hair_guards)'],
  I('built for procedural grows in E3 round 2: lift region_gain {front, top, crown, sides, back, nape} (e3grow.lift_gain, '
    'soft region weights, sigma 30 deg); coilgen and stored styles as set_lift (to build; X7)', 'to_build', []))
PRIMS[-1]['check_targets'] = CHECK_LIFT
P('hair', 'drape', 'Let the hair settle on the head, shoulders and body (collision is always on; this sets how far it '
  'may fall).',
  [A('settle', 'float', 'share', [0.0, 1.0], 0.6), A('max_drop_mm', 'float', 'mm', [0.0, 30.0], 10.0)], '{ok}',
  c_hair_op, hair_state, ['measure.hair (extent)'], I('h1/hairfit.py:relax_contact', 'buried', ['hair.hairfit.relax_contact']))
P('hair', 'set_density', 'Hairs per cm2 on the scalp (thins or densifies the groom, fibre radius compensated).',
  [A('hairs_cm2', 'float', 'per cm2', [40.0, 250.0], None, note='coilgen uses 155')], '{ok}', c_hair_op, hair_state,
  ['zoom (scalp show-through)'], I('to build: today only a removed share (thin)', 'to_build', ['hair.hairfit.thin']))
P('hair', 'thin', 'Remove a share of the hair in one region (age thinning).',
  [A('region', 'enum', '', ['crown', 'top', 'all'], 'crown'), A('share', 'float', 'share', [0.0, 0.97], 0.0)], '{ok}',
  C('rebuild', c_hair_place['seconds'], c_hair_place['source'], 'derived'), hair_state, ['zoom'],
  I('mh_hair2/mh_store.py:hairline_trim thin', 'existing', ['hair.mh_store.hairline_trim']))
P('hair', 'move_hairline', 'Move one part of the hairline (+ = higher / receded).',
  [A('region', 'enum', '', ['front', 'temple', 'sideburn', 'nape', 'peak'], 'front'),
   A('offset_mm', 'float', 'mm', [-6.0, 28.0], 0.0, note='mhc_spec HAIRLINE ranges -6..28')], '{ok}',
  C('rebuild', c_hair_place['seconds'], c_hair_place['source'], 'derived'), hair_state, ['zoom (hairline)'],
  I('mhc_tools.py:362 hairline offsets via hair.place', 'existing', ['hair.mh_store.hairline_trim',
                                                                      'hair.mh_topology.hairline_uv']), MH)
P('hair', 'set_hairline_edge', 'How soft and irregular the front hairline is.',
  [A('irregular_mm', 'float', 'mm', [0.0, 12.0], 4.0), A('width_mm', 'float', 'mm', [2.0, 15.0], 7.0),
   A('keep_min', 'float', 'share', [0.0, 1.0], 'auto', note='advanced (generator equivalence): docs only; least share of '
     'strands kept at the edge (mh_store.hairline_trim edge.keep_min)')], '{ok}',
  C('rebuild', c_hair_place['seconds'], c_hair_place['source'], 'derived'), hair_state, ['zoom (hairline)'],
  I('mh_hair2/mh_store.py:hairline_trim edge', 'existing', ['hair.mh_store.hairline_trim', 'hair.hairfit.hairline_edge']))
P('hair', 'add_baby_hairs', 'Short fine hairs along the front hairline.',
  [A('count', 'int', '', [0, 600], 'auto', note='auto = the style\'s baby line: n 300 x n_mul 1.0 (mh_run.py:596-601)'),
   A('length_mm', 'float', 'mm', [4.0, 15.0], 9.0)], '{ok}',
  C('rebuild', '0.19 s + re-place', S['pilot'] + '; hair.place timing.baby_s', 'measured'), hair_state, ['zoom (hairline)'],
  I('mh_hair/mh_groom.py:baby_hairs (hair.place passes only n_mul)', 'buried', ['hair.mh_groom.baby_hairs',
                                                                                'hair.hairfit.baby_hairs']))
P('hair', 'set_fringe', 'Cut hair that falls over the face to a fringe: height above the brows, arch, and how wide '
  'the cut blends into the side lengths.',
  [A('above_brow_mm', 'float', 'mm', [-10.0, 40.0], None), A('arch_mm', 'float', 'mm', [0.0, 15.0], 4.0),
   A('blend_mm', 'float', 'mm', [0.0, 80.0], 'auto', note='auto = the stored style\'s soft fringe; 0 = a rectangular cut, '
     'whose steps at the temples cost E3 its bob class (judge 11 Nov); the blended cut is E3 round 2\'s cut_lines '
     'fringe.blend_mm (bob_straight 70 mm: the largest step along the fringe edge fell from 146.1 to 14.2 mm per 5 mm, '
     'measured, fringe_step_check_final.json); v2 widens the range from 0-40 to 0-80 to hold it')], '{ok}',
  c_hair_cut, hair_state, ['measure.hair (extent)', 'zoom'], I('mh_hair2/mh_store.py:soft_fringe', 'buried',
                                                                ['hair.mh_store.soft_fringe']))
HAIR_COL = [A('melanin', 'float', 'H1 colour-block melanin', [0.3, 0.995], None, note='mhc_spec HAIR_COLOUR_BY_TONE 0.35-0.995'),
            A('redness', 'float', 'share', [0.0, 1.0], None), A('grey_share', 'float', 'share', [0.0, 0.95], 0.0)]
P('hair', 'set_colour', 'Hair colour: melanin concentration, red share, grey share.', HAIR_COL, '{ok, fibre_rgb}',
  C('instant', 'estimated <= 0.05 s (per-strand pigment attribute rewrite; in-place recolour exists, unused)',
    'estimated; today a colour change re-runs hair.place 2.27 s', 'estimated'),
  'doc.hair.colour; live: curves attribute h1_c; marks dirty (material edge): scalp tint (it follows the fibre colour)',
  ['measure.hair (colour)'],
  I('mh_hair/mh_strands.py:hair_material', 'buried', ['hair.mh_strands.hair_material', 'hair.groom.strand_pigment']))
P('hair', 'set_scalp_shade', 'Skin under the hair: tint strength, extra at partings, edge width.',
  [A('strength', 'float', 'share', [0.0, 1.0], 0.5), A('part_strength', 'float', 'share', [0.0, 1.0], 1.0),
   A('edge_mm', 'float', 'mm', [1.0, 15.0], 6.0),
   A('cool', 'float', 'share', [0.0, 1.0], 0.0, note='advanced (generator equivalence): docs only; pulls the whole tint '
     'colour toward the cool grey-blue (0.40, 0.47, 0.60) by this share (mh_scalp.tint_rgb; fix1 item D, a rejected '
     'bracket kept so its renders reproduce). Not the part tone: see hair.set_part_tone'),
   A('mottle_between', 'float', 'share', [0.0, 1.0], 0.5, note='advanced (generator equivalence): docs only; scalp mottle '
     'level between cells (mh_run.py:517)')], '{ok}',
  C('instant', '0.031 s (0.021-0.064)', S['pilot'] + '; hair.place timing.tint_s', 'measured'),
  'doc.hair.scalp; live: skin material tint', ['zoom (parting)'],
  I('mh_hair2/mh_store.py:tint_weights + mh_scalp.apply', 'existing', ['hair.mh_store.tint_weights', 'skin.mh_scalp.apply']))
P('hair', 'set_part_tone', 'Parting colour for grey hair: the skin at partings is tinted toward a set colour instead of '
  'the hair colour. No effect at grey_share <= 0.3, full effect at >= 0.8.',
  [A('tone', 'enum', '', ['off', 'cool', 'rgb'], 'off', note='cool = rgb (0.40, 0.47, 0.60); rgb = the r, g, b below'),
   A('r', 'float', 'share', [0.0, 1.0], 0.40), A('g', 'float', 'share', [0.0, 1.0], 0.47),
   A('b', 'float', 'share', [0.0, 1.0], 0.60),
   A('grey_keep', 'bool', '', [False, True], True, note='advanced (generator equivalence): docs only; keep the parting '
     'weight that grey hair would cut (mh_part_tone grey_keep)')], '{ok}',
  C('instant', '0.031 s (0.021-0.064)', S['pilot'] + '; hair.place timing.tint_s (the part tone is part of the tint)',
    'measured'),
  'doc.hair.scalp; live: skin material tint', ['zoom (parting)'],
  I('mh_hair2/mh_part_tone.py parse / resolve / split_weights via hair.place scalp_tint.part_tone (prep3, 11 Nov; '
    'postdates the inventory)', 'existing', []),
  notes='added in v2: offline E13 on sampler v2 found scalp_tint.part_tone = "cool" (19 specs) and {"rgb": [0.65, 0.72, '
        '0.85]} (19 specs) in parting_arms with no primitive (graphics review 1 #9)')
P('hair', 'set_fibre_radius', 'Hair fibre radius at the root (fine 30 .. coarse 60 um).',
  [A('root_um', 'float', 'um', [25.0, 60.0], 36.0, note='DiffLocks fibres 35-39 um; estimated range')], '{ok}',
  C('instant', 'estimated <= 0.05 s (radius attribute)', 'estimated', 'estimated'), hair_state, ['zoom'],
  I('h1/groom.py:strand_radius (baked in the store at build)', 'buried', ['hair.groom.strand_radius']))
P('hair', 'remove', 'No scalp hair (bald).', [], '{ok}', C('instant', 'estimated 0.01 s', 'estimated', 'estimated'),
  'doc.hair = none', ['measure.hair'], I('mh_hair/mh_groom.py:remove_all + mh_scalp.remove', 'buried',
                                         ['hair.mh_groom.remove_all', 'skin.mh_scalp.remove']))
for _p in PRIMS:
    if _p['namespace'] == 'hair':
        _p['tier1'] = HAIR_TIER1.get(_p['name'].split('.', 1)[1], STORED_OK)

# ================================================================================================ BROWS
brow_state = 'doc.brows; live: brow curves (regrown on the current neutral head), brow skin tint'
BROW_IDS = ['brows.mh_brows.build', 'brows.mh_brows.grow', 'brows.mhc_tools.t_brows_build']
P('brows', 'set_shape', 'Brow line: lift, arch and tail drop relative to the head\'s own brow spine.',
  [A('raise_mm', 'float', 'mm', [-4.0, 6.0], 0.0), A('arch_mm', 'float', 'mm', [-3.0, 6.0], 0.0),
   A('tail_drop_mm', 'float', 'mm', [-3.0, 6.0], 0.0)], '{ok, spine_mm}', c_brows, brow_state, ['measure.brows'],
  I('mh_topology.brow_shape keys; brows.build', 'existing', BROW_IDS + ['brows.mh_topology.brow_shape']), MH,
  notes='ranges estimated (defaults 0; no sampler range exists)')
P('brows', 'set_thickness', 'Brow band thickness at head, arch and tail.',
  [A('head_mm', 'float', 'mm', [4.0, 13.0], 8.5), A('arch_mm', 'float', 'mm', [3.0, 12.0], 7.5),
   A('tail_mm', 'float', 'mm', [1.0, 5.0], 2.5)], '{ok}', c_brows, brow_state, ['measure.brows (thickness)'],
  I('mh_brows.py:39 thickness_mm', 'existing', BROW_IDS + ['brows.mh_brows.defaults']), MH,
  notes='BROW_BAND head / arch / tail 7.0-9.5 / 6.2-8.5 / 2.0-3.0 mm (mhc_spec: the span of its values); ranges '
        'estimated around them')
P('brows', 'set_density', 'Brow hairs per cm2.',
  [A('hairs_cm2', 'float', 'per cm2', [120.0, 320.0], 240.0, note='215-255, x0.8-1.0 by age (mhc_spec)')], '{ok}',
  c_brows, brow_state, ['measure.brows'], I('mh_brows.py:39 density_cm2', 'existing', BROW_IDS), MH)
P('brows', 'set_angles', 'Hair direction at the brow head, lower edge, upper edge and tail.',
  [A('head_deg', 'float', 'deg', [50.0, 100.0], 80.0), A('lower_deg', 'float', 'deg', [0.0, 60.0], 32.0),
   A('upper_deg', 'float', 'deg', [-50.0, 0.0], -24.0), A('tail_deg', 'float', 'deg', [-30.0, 10.0], -8.0)], '{ok}',
  c_brows, brow_state, ['zoom (brows)'], I('mh_brows.py:39 angle_deg', 'existing', BROW_IDS), MH)
P('brows', 'set_hair_length', 'Brow hair length range (short at the tail, long at the head).',
  [A('min_mm', 'float', 'mm', [3.0, 10.0], 6.5), A('max_mm', 'float', 'mm', [6.0, 18.0], 11.5)], '{ok}', c_brows,
  brow_state, ['zoom (brows)'], I('mh_brows.py:39 length_mm', 'existing', BROW_IDS), MH)
P('brows', 'set_colour', 'Brow colour (same units as hair.set_colour).', HAIR_COL, '{ok}',
  C('rebuild', '1.96 s (pigment written at build); in-place recolour to build: estimated <= 0.05 s', S['pilot'],
    'measured'), brow_state, ['measure.brows (colour)'],
  I('mh_brows.py:218 pigment at build', 'buried', BROW_IDS + ['brows.mhc_spec.brow_colour']), MH)
P('brows', 'set_skin_shade', 'Darken the skin under the brows.',
  [A('strength', 'float', 'share', [0.0, 0.6], 0.25), A('radius_mm', 'float', 'mm', [1.0, 4.0], 2.2)], '{ok}',
  C('instant', 'estimated <= 0.05 s', 'estimated (tint weights inside brows.build)', 'estimated'), brow_state, ['zoom'],
  I('mh_brows.skin_weights + mh_scalp.apply', 'buried', ['brows.mh_brows.skin_weights', 'skin.mh_scalp.apply']), MH)
P('brows', 'add_glabella_hairs', 'Hairs between the brows (towards a monobrow).',
  [A('hairs_cm2', 'float', 'per cm2', [0.0, 80.0], 0.0)], '{ok}', c_brows, brow_state, ['zoom (brows)'],
  I('to build (inventory: missing; generator_v2_plan.md:177 wants monobrow >= 2 %)', 'to_build', BROW_IDS), MH)
P('brows', 'set_grooming', 'Brow grooming: strays, edge softness, direction jitter. Tidy = no strays, crisper '
  'edges.',
  [A('stray_share', 'float', 'share', [0.0, 0.2], 0.07), A('stray_spread_mm', 'float', 'mm', [0.0, 4.0], 2.2),
   A('edge_soft', 'float', 'share', [0.1, 1.0], 0.6), A('edge_soft_lower', 'float', 'share', [0.1, 1.0], 0.35),
   A('angle_jitter_deg', 'float', 'deg', [0.0, 20.0], 9.0)], '{ok}', c_brows, brow_state, ['zoom (brows)'],
  I('mh_brows.py:44-48 defaults; mh_looks.py:415 BROW_TIDY', 'existing', BROW_IDS + ['brows.mh_looks.brow_tidy']), MH,
  notes='added after the pilot coverage check (coverage.json): makeup "tidy" = stray 0/0, edges 0.4/0.2, jitter 6 deg; '
        'defaults = mh_brows.py:44-48; ranges estimated')
P('brows', 'remove', 'No brows (shaved).', [], '{ok}', C('instant', 'estimated 0.01 s', 'estimated', 'estimated'),
  'doc.brows = none', ['measure.brows'], I('mh_strands.remove + mh_scalp.remove', 'buried',
                                           ['hair.mh_strands.remove', 'skin.mh_scalp.remove']), MH)

# ================================================================================================ LASHES
lash_state = 'doc.lashes; live: eyelash card mesh (part of the 9 rest meshes) and lash material'
LASH_IDS = ['lashes.mh_lashes.apply', 'lashes.mhc_tools.t_lashes_apply']
P('lashes', 'set_length', 'Scale lash length.', [A('scale', 'float', '', [0.7, 1.4], 1.0)], '{ok}', c_lashes, lash_state,
  ['zoom (eyes)'], I('mh_lashes.py:scale_cards (one-shot guard mh_lash_length_applied to remove)', 'buried',
                     LASH_IDS + ['lashes.mh_lashes.scale_cards']), MH)
P('lashes', 'set_density', 'Share of lash cards shown.', [A('share', 'float', 'share', [0.4, 1.0], 1.0)], '{ok}',
  c_lashes, lash_state, ['zoom (eyes)'], I('mh_lashes.py:card_attribute', 'existing',
                                           LASH_IDS + ['lashes.mh_lashes.card_attribute']), MH)
P('lashes', 'set_curl', 'Lash curl angle.', [A('deg', 'float', 'deg', [0.0, 40.0], 0.0, note='estimated range')], '{ok}',
  c_lashes, lash_state, ['zoom (eyes)'], I('to build (inventory: missing)', 'to_build', LASH_IDS), MH)
P('lashes', 'set_colour', 'Lash colour (melanin, red share).',
  [HAIR_COL[0], HAIR_COL[1]], '{ok}', c_iris, lash_state, ['zoom (eyes)'],
  I('mh_lashes.py:lash_material colour key', 'existing', LASH_IDS + ['lashes.mh_lashes.lash_material']), MH)

# ================================================================================================ BEARD
beard_state = 'doc.beard; live: beard curves (regrown), beard shadow tint'
BEARD_IDS = ['beard.mh_beard.build', 'beard.mh_beard.grow', 'beard.mhc_tools.t_beard_build', 'beard.mh_beard.defaults']
BEARD_REG = ['all', 'moustache', 'soul_patch', 'chin', 'jaw', 'cheeks', 'sideburns', 'neck']
P('beard', 'grow_style', 'Start a beard from a named style (or clean_shaven: shadow only).',
  [A('style', 'enum', '', ['clean_shaven', 'light_stubble', 'heavy_stubble', 'patchy_young', 'short_boxed', 'goatee',
                           'moustache', 'full_beard', 'long_full_beard', 'sideburns', 'shaved_stubble'], None)],
  '{ok, strands}', c_beard, beard_state,
  ['zoom (beard)'], I('beard.build(style)', 'existing', BEARD_IDS + ['beard.styles_json.styles']))
P('beard', 'set_length', 'Beard hair length in one region (or all).',
  [A('region', 'enum', '', BEARD_REG, 'all'), A('length_mm', 'float', 'mm', [0.3, 150.0], None)], '{ok}', c_beard,
  beard_state, ['zoom (beard)'], I('mh_beard.py:84 length_mm / regions', 'existing', BEARD_IDS))
P('beard', 'set_coverage', 'Share of one region that grows hair.',
  [A('region', 'enum', '', BEARD_REG, 'all'), A('share', 'float', 'share', [0.0, 1.0], 1.0)], '{ok}', c_beard, beard_state,
  ['zoom (beard)'], I('mh_beard.py:84 coverage', 'existing', BEARD_IDS))
P('beard', 'set_density', 'Beard hairs per cm2.', [A('hairs_cm2', 'float', 'per cm2', [10.0, 120.0], 55.0)], '{ok}',
  c_beard, beard_state, ['zoom (beard)'], I('mh_beard.py:84 density_cm2', 'existing', BEARD_IDS))
P('beard', 'set_curl', 'Beard curl family and coil size.',
  [A('type', 'enum', '', ['straight', 'wavy', 'curly', 'coily'], 'straight'),
   A('radius_mm', 'float', 'mm', [0.0, 5.0], 'auto', note='auto = the family\'s own (styles.json curl_families)'),
   A('pitch_mm', 'float', 'mm', [2.0, 15.0], 'auto', note='auto = the family\'s own')], '{ok}', c_beard, beard_state, ['zoom (beard)'],
  I('mh_beard.py:84 curl', 'existing', BEARD_IDS + ['beard.styles_json.curl_families']))
P('beard', 'set_outline', 'Grow (+) or trim (-) one region\'s border, and how soft it is.',
  [A('region', 'enum', '', BEARD_REG[1:], None), A('grow_mm', 'float', 'mm', [-15.0, 15.0], 0.0),
   A('soft_mm', 'float', 'mm', [0.0, 10.0], 2.0)], '{ok}', c_beard, beard_state, ['zoom (beard)'],
  I('mh_beard_regions.weights', 'existing', BEARD_IDS + ['beard.mh_beard_regions.weights']))
P('beard', 'set_patchiness', 'Patchy growth: amount and patch size.',
  [A('amount', 'float', 'share', [0.0, 1.0], 0.0), A('wavelength_mm', 'float', 'mm', [6.0, 30.0], 14.0)], '{ok}',
  c_beard, beard_state, ['zoom (beard)'], I('mh_beard.py:84 patchy', 'existing', BEARD_IDS))
P('beard', 'set_lift', 'How far beard hairs stand off the skin.', [A('lift_deg', 'float', 'deg', [10.0, 70.0], 40.0)],
  '{ok}', c_beard, beard_state, ['zoom (beard)'], I('mh_beard.py:84 lift_deg', 'existing', BEARD_IDS))
P('beard', 'set_colour', 'Beard colour (same units as hair.set_colour).', HAIR_COL, '{ok}', c_beard, beard_state,
  ['zoom (beard)'], I('mh_beard.py:772-790 pigment at build', 'buried', BEARD_IDS + ['beard.mhc_spec.beard_colour']))
P('beard', 'set_shadow', 'Shaved-beard shadow on the skin: strength, reach beyond the roots, blur.',
  [A('strength', 'float', 'share', [0.0, 0.6], 0.3), A('reach_mm', 'float', 'mm', [0.5, 4.0], 1.0),
   A('blur_mm', 'float', 'mm', [0.0, 3.0], 0.0)], '{ok}',
  C('instant', '0.37 s (0.18-0.45)', 'inventory skin.mh_beard.shadow_tint cost', 'measured'), beard_state,
  [M_COL + ' (jaw)', 'zoom'], I('mh_beard.shadow_weights inside beard.build', 'buried',
                                ['beard.mh_beard.shadow_weights', 'skin.mh_beard.shadow_tint']),
  notes='fix2 SB: stubble hairs 0.6 mm long; the clean_shaven skill uses it')
P('beard', 'blend_sideburns', 'Blend beard sideburns into the scalp hair over a distance.',
  [A('over_mm', 'float', 'mm', [0.0, 30.0], 14.0)], '{ok}', c_beard, beard_state, ['zoom (beard)'],
  I('mh_beard.py:84 blend + hair_reach_at_sideburn', 'existing', BEARD_IDS + ['hair.mhc_tools.hair_reach_at_sideburn']))
P('beard', 'remove', 'No beard and no beard shadow.', [], '{ok}', C('instant', 'estimated 0.01 s', 'estimated', 'estimated'),
  'doc.beard = none', ['zoom (beard)'], I('to build: curves removal + mh_scalp.remove(tag mh_beard_)', 'to_build',
                                         ['skin.mh_scalp.remove']))

# ================================================================================================ MAKEUP
mk_state = 'doc.makeup (one slot per product); live: MHMK layer chain in the skin material (rebuilt)'
MK_IDS = ['makeup.mh_looks.products', 'makeup.mh_makeup.apply_layers', 'makeup.mh_looks.resolve']
COLS = 'makeup palette names: find(kind="makeup_colour")'
FIN = ['matte', 'satin', 'dewy', 'gloss', 'shimmer', 'metallic']
P('makeup', 'set_foundation', 'Foundation: coverage, shade shift and finish.',
  [A('coverage', 'float', 'share', [0.0, 1.0], 0.5), A('lighter', 'float', 'share', [-0.2, 0.2], 0.0),
   A('warmer', 'float', 'share', [-0.2, 0.2], 0.0), A('finish', 'float', 'share', [0.0, 1.0], 0.5, note='0 matte .. 1 dewy'),
   A('pore_fill', 'float', 'share', [0.0, 0.5], 0.15, note='advanced (generator equivalence): docs only'), A('neck_mm', 'float', 'mm', [10.0, 80.0], 30.0, note='advanced (generator equivalence): docs only')],
  '{ok}', c_makeup, mk_state, [M_COL + ' (cheeks)'], I('mh_looks.PRODUCTS foundation', 'existing', MK_IDS))
P('makeup', 'set_concealer', 'Concealer under the eyes and around the nose.',
  [A('coverage', 'float', 'share', [0.0, 1.0], 0.6),
   A('regions', 'list[enum]', '', ['under_eye', 'around_nose', 'chin'], ['under_eye', 'around_nose'], note='advanced (generator equivalence): docs only'),
   A('shade', 'enum', '', ['concealer', 'skin'], 'concealer', note='advanced (generator equivalence): docs only')], '{ok}', c_makeup, mk_state, [M_COL + ' (under_eye)'],
  I('mh_looks.PRODUCTS concealer', 'existing', MK_IDS))
P('makeup', 'set_powder', 'Powder on the T-zone or the whole face (less shine).',
  [A('amount', 'float', 'share', [0.0, 1.0], 0.5), A('region', 'enum', '', ['t_zone', 'face'], 't_zone')], '{ok}',
  c_makeup, mk_state, ['measure.skin_detail (highlights)'], I('mh_looks.PRODUCTS powder', 'existing', MK_IDS))
P('makeup', 'set_blush', 'Blush colour, strength, placement and size.',
  [A('colour', 'enum', '', COLS, 'blush_rose'), A('opacity', 'float', 'share', [0.0, 0.6], 0.3),
   A('placement', 'enum', '', ['apple', 'cheekbone', 'drape'], 'apple'), A('size_mm', 'float', 'mm', [8.0, 20.0], 13.0)],
  '{ok}', c_makeup, mk_state, [M_COL + ' (cheeks)'], I('mh_looks.PRODUCTS blush', 'existing', MK_IDS))
P('makeup', 'set_sculpt', 'Bronzer or contour strength.',
  [A('kind', 'enum', '', ['bronzer', 'contour'], None), A('opacity', 'float', 'share', [0.0, 0.5], 0.2),
   A('regions', 'list[enum]', '', ['cheek_hollow', 'jaw', 'temple', 'nose_sides'], 'auto',
     note='advanced (generator equivalence): docs only; contour default cheek_hollow, jaw, temple; nose_sides uses '
          'width 3 mm, soft 6 mm (glam, mh_looks.py:391)')],
  '{ok}', c_makeup, mk_state, [M_COL], I('mh_looks.PRODUCTS bronzer/contour', 'existing', MK_IDS))
P('makeup', 'set_highlighter', 'Highlighter strength, shine, sparkle and where it goes.',
  [A('opacity', 'float', 'share', [0.0, 0.3], 0.08), A('shine', 'float', 'share', [0.0, 1.0], 0.4),
   A('flake', 'float', 'share', [0.0, 1.0], 0.5, note='advanced (generator equivalence): docs only'),
   A('regions', 'list[enum]', '', ['cheekbone', 'nose_bridge', 'nose_tip', 'cupid_bow', 'inner_corner'],
     ['cheekbone', 'nose_bridge'])],
  '{ok}', c_makeup, mk_state, ['measure.skin_detail (highlights)'], I('mh_looks.PRODUCTS highlighter', 'existing', MK_IDS),
  notes='split from set_sculpt after the pilot coverage check (shine, flake, regions used by 58 / 23 / 58 pilot looks)')
P('makeup', 'set_eyeshadow', 'Eyeshadow on one part of the eye area.',
  [A('part', 'enum', '', ['lid', 'crease', 'outer', 'lower', 'inner_corner', 'brow_bone'], 'lid'),
   A('colour', 'enum', '', COLS, None), A('opacity', 'float', 'share', [0.0, 1.0], 0.6),
   A('finish', 'enum', '', FIN, 'auto', note='auto = the part\'s own: lid satin, crease/outer/lower matte, inner_corner '
     'shimmer, brow_bone satin (mh_looks.py:172-179)'),
   A('size_mm', 'float', 'mm', [0.0, 12.0], 'auto', note='advanced (generator equivalence): docs only; lid height, '
     'crease width, outer size or lower depth (mh_looks EYESHADOW_PARTS)'),
   A('lower_share', 'float', 'share', [0.0, 1.0], 'auto', note='advanced (generator equivalence): docs only; outer part '
     'only: how far it wraps under the eye')],
  '{ok}', c_makeup, mk_state, [M_COL + ' (eyelid)', 'zoom (eyes)'], I('mh_looks EYESHADOW_PARTS', 'existing', MK_IDS))
P('makeup', 'set_eyeliner', 'Eyeliner: upper thickness and wing, lower liner thickness.',
  [A('colour', 'enum', '', ['liner_black', 'liner_brown'], 'liner_black'), A('thickness_mm', 'float', 'mm', [0.0, 4.0], 1.0),
   A('wing_mm', 'float', 'mm', [0.0, 12.0], 0.0), A('lower_thickness_mm', 'float', 'mm', [0.0, 2.0], 0.0),
   A('opacity', 'float', 'share', [0.0, 1.0], 0.95, note='advanced (generator equivalence): docs only'),
   A('finish', 'enum', '', ['matte', 'liquid'], 'matte', note='advanced (generator equivalence): docs only'),
   A('start_share', 'float', 'share', [0.0, 0.5], 'auto', note='advanced (generator equivalence): docs only'),
   A('inner_taper', 'float', 'share', [0.0, 1.0], 'auto', note='advanced (generator equivalence): docs only'),
   A('wing_angle_deg', 'float', 'deg', [0.0, 45.0], 'auto', note='advanced (generator equivalence): docs only'),
   A('lower_start_share', 'float', 'share', [0.0, 0.5], 'auto', note='advanced (generator equivalence): docs only')], '{ok}', c_makeup, mk_state, ['zoom (eyes)'],
  I('mh_looks.PRODUCTS eyeliner (upper/lower blocks; wing_mm used by the pilot)', 'existing', MK_IDS))
P('makeup', 'set_kohl', 'Kohl on the waterline (lower, upper).',
  [A('lower', 'bool', '', [False, True], True), A('upper', 'bool', '', [False, True], False),
   A('opacity', 'float', 'share', [0.0, 1.0], 0.9)], '{ok}', c_makeup, mk_state, ['zoom (eyes)'],
  I('mh_looks.PRODUCTS kohl', 'existing', MK_IDS), notes='added after the pilot coverage check (8 pilot looks)')
P('makeup', 'set_mascara', 'Mascara: lash thickness, length, darkening.',
  [A('thickness', 'float', '', [1.0, 2.5], 1.5, note='glam look 2.1 (mh_looks.py:402)'), A('length', 'float', '', [1.0, 1.4], 1.15),
   A('darken', 'float', 'share', [0.0, 1.0], 0.4)], '{ok}',
  C('rebuild', '0.22 s (0.19-0.27)', S['pilot'] + '; makeup.apply timing.mascara_s, n=58', 'measured'), mk_state,
  ['zoom (eyes)'], I('mh_makeup.py:439 mascara', 'existing', ['lashes.mh_makeup.mascara']), MH)
P('makeup', 'set_lips', 'Lip colour, strength, finish, overdraw.',
  [A('colour', 'enum', '', COLS, 'lip_rose'), A('opacity', 'float', 'share', [0.0, 1.0], 0.8),
   A('finish', 'enum', '', FIN, 'satin'), A('overdraw_mm', 'float', 'mm', [-1.0, 2.0], 0.0)], '{ok}', c_makeup, mk_state,
  [M_COL + ' (lips)'], I('mh_looks.PRODUCTS lips', 'existing', MK_IDS))
P('makeup', 'set_lip_liner', 'Lip liner colour and strength.',
  [A('colour', 'enum', '', COLS, 'auto', note='auto = the lip colour'), A('opacity', 'float', 'share', [0.0, 1.0], 0.3)],
  '{ok}', c_makeup, mk_state, [M_COL + ' (lips)'], I('mh_looks.PRODUCTS lips.liner', 'existing', MK_IDS),
  notes='added after the pilot coverage check (31 pilot looks)')
P('makeup', 'set_lip_gloss', 'Gloss layer on the lips.', [A('amount', 'float', 'share', [0.0, 1.0], 0.0)], '{ok}',
  c_makeup, mk_state, [M_COL + ' (lips)', 'zoom (mouth)'], I('mh_looks.PRODUCTS lips.gloss', 'existing', MK_IDS),
  notes='added after the pilot coverage check (2 pilot looks)')
P('makeup', 'fill_brows', 'Brow pencil/powder fill.',
  [A('opacity', 'float', 'share', [0.0, 1.0], 0.0), A('thickness_scale', 'float', '', [0.8, 1.3], 1.0)], '{ok}', c_makeup,
  mk_state, ['measure.brows'], I('mh_looks.py:264-272 brow fill (only inside a look)', 'buried',
                                 MK_IDS + ['brows.mh_looks.brow_tidy']))
P('makeup', 'remove', 'Remove one product (or all).',
  [A('product', 'enum', '', ['all', 'foundation', 'concealer', 'powder', 'blush', 'sculpt', 'highlighter', 'eyeshadow',
                             'eyeliner', 'kohl', 'mascara', 'lips', 'lip_liner', 'lip_gloss', 'brows'], 'all')], '{ok}', c_makeup, mk_state, [M_COL],
  I('mh_makeup.remove (all) exists; one product: re-resolve without it (to build)', 'existing', ['makeup.mh_makeup.remove']))

# ================================================================================================ TOP (garment)
top_state = 'doc.top; live: garment overlay in the bust skin material'
TOP_IDS = ['garment.mh_top.apply', 'garment.mh_tops.defaults', 'garment.mhc_tools.t_garment_top']
P('top', 'set_neckline', 'Neckline shape and size of the top.',
  [A('kind', 'enum', '', ['crew', 'scoop', 'v', 'tank'], 'crew'), A('depth_mm', 'float', 'mm', [5.0, 120.0], 20.0, note='mh_tops.py:108-111 sampler: crew 12-28 .. tank 50-110'),
   A('width_mm', 'float', 'mm', [40.0, 110.0], 55.0),
   A('side_mm', 'float', 'mm', [0.0, 15.0], 5.0, note='advanced (generator equivalence): docs only'), A('back_mm', 'float', 'mm', [0.0, 20.0], 5.0, note='advanced (generator equivalence): docs only'),
   A('strap_extra_mm', 'float', 'mm', [0.0, 8.0], 3.0, note='advanced (generator equivalence): docs only'), A('binding_mm', 'float', 'mm', [3.0, 20.0], 10.0, note='advanced (generator equivalence): docs only')],
  '{ok}', c_top, top_state, ['measure.segment (clothes)'],
  I('mh_tops.DEFAULTS keys; garment.top', 'existing', TOP_IDS + ['garment.mh_tops.validate']), MH)
P('top', 'set_colour', 'Top colour (palette name) and melange.',
  [A('name', 'enum', '', 'find(kind="top_colour")', 'heather_grey'), A('melange', 'float', 'share', [0.0, 0.3], 0.14)],
  '{ok, contrast_de2000}', c_top, top_state, [M_COL + ' (clothes)'],
  I('mh_tops.palette', 'existing', TOP_IDS + ['garment.mh_tops.palette']), MH)
P('top', 'set_fabric', 'Fabric look: roughness, sheen, knit period, folds.',
  [A('roughness', 'float', '', [0.5, 0.95], 0.82), A('sheen', 'float', 'share', [0.0, 0.6], 0.4),
   A('knit_period_mm', 'float', 'mm', [0.8, 2.0], 1.2), A('folds', 'float', 'share', [0.0, 1.0], 0.6),
   A('knit_amp', 'float', 'share', [0.3, 1.2], 0.75, note='advanced (generator equivalence): docs only')], '{ok}', c_top,
  top_state, ['zoom'], I('mh_tops.DEFAULTS keys', 'existing', TOP_IDS), MH)
P('top', 'remove', 'No top (bare shoulders).', [], '{ok}', C('instant', 'estimated 0.05 s', 'estimated', 'estimated'),
  'doc.top = none', ['measure.segment'], I('mh_top.remove', 'existing', ['garment.mh_top.remove']), MH)

# ================================================================================================ EXPRESSION
ex_state = 'doc.shot.expression (per render view); live: rig controls, wrinkle masks, strands follow the skin'
EX_IDS = ['tool.expression_set', 'expression.mhc_spec.expressions', 'expression.ph_addon.rawposer.pose']
P('expr', 'set_preset', 'Named expression at an intensity (needs the rig; first call on an edited face builds it).',
  [A('name', 'enum', '', ['neutral', 'smile_mild', 'smile', 'open_smile', 'surprise', 'angry', 'sad', 'talk'], 'neutral'),
   A('intensity', 'float', '', [0.0, 1.2], 1.0)], '{ok, skin_moved_mm}', c_expr, ex_state, ['measure.expression'],
  I('mhc_spec.EXPRESSIONS + _scaled; expression.set', 'existing', EX_IDS + ['expression.mhc_spec._scaled']), MH)
P('expr', 'set_control', 'One raw rig control (251 CTRL_expressions names; docs("expr.controls")).',
  [A('name', 'enum', '', '251 CTRL_expressions names', None), A('value', 'float', '', [0.0, 1.0], 0.0)],
  '{ok, skin_moved_mm}', c_expr, ex_state, ['measure.expression'],
  I('ph_addon RawPoser.pose zeroes all others; per-control setter to build', 'buried', EX_IDS + ['expression.dna_raw_controls']), MH)
P('expr', 'blink', 'Close the eyes by amount (1 = closed).', [A('amount', 'float', 'share', [0.0, 1.0], 0.0)], '{ok}',
  c_expr, ex_state, ['measure.expression (eyeBlink)'], I('eyeBlinkL/R controls', 'buried', EX_IDS), MH)
P('expr', 'open_jaw', 'Open the jaw by mm at the incisors.', [A('mm', 'float', 'mm', [0.0, 35.0], 0.0, note='estimated range')],
  '{ok}', c_expr, ex_state, ['measure.expression (jawOpen)'],
  I('to build: control-to-mm calibration (inventory: missing)', 'to_build', EX_IDS), MH)
P('expr', 'set_gaze', 'Eye direction (both eyes).',
  [A('yaw_deg', 'float', 'deg', [-30.0, 30.0], 0.0), A('pitch_deg', 'float', 'deg', [-20.0, 20.0], 0.0)], '{ok}', c_expr,
  ex_state, ['measure.expression (eyeLook*)'], I('to build: degrees per control unit never measured', 'to_build',
                                                  EX_IDS + ['eyes.photostyle.session_gaze']), MH)
P('expr', 'turn_head', 'Head rotation on the neck.',
  [A('yaw_deg', 'float', 'deg', [-30.0, 30.0], 0.0), A('pitch_deg', 'float', 'deg', [-20.0, 20.0], 0.0),
   A('roll_deg', 'float', 'deg', [-15.0, 15.0], 0.0)], '{ok}', c_expr, ex_state, ['measure.camera_pose'],
  I('to build: 12 neck/head quaternion inputs exist in the DNA, unused', 'to_build', ['expression.dna_raw_controls']), MH)
P('expr', 'reset', 'Neutral face (all controls 0).', [], '{ok}', c_expr, ex_state, ['measure.expression'],
  I('expression.set neutral', 'existing', EX_IDS), MH)

# v3.3 (coordinator ruling 3, REVIEW1 must-fix 7; SPEC v3.3 scope note): expressions are not built until M6. Every
# expr.* call is refused with EXPR_REFUSAL (the canonical text, which the real backend and Sim2 use), tier-1
# references and renders are neutral-only, and the cheat sheets list no expr.* call (listing() keeps tier-1 calls).
EXPR_REFUSAL = 'expr.* is not built yet: tier-1 tasks are neutral-only until M6 (SPEC v3.3 scope note)'
EXPR_TIER1 = f'not built until M6: refused with "{EXPR_REFUSAL}"; tier-1 references are neutral-only'
EXPR_PREFIX = 'Not built until M6 (v3.3: refused; tier 1 is neutral-only). '
for _p in PRIMS:
    if _p['namespace'] == 'expr':
        _p['doc'] = EXPR_PREFIX + _p['doc']
        _p['tier1'] = EXPR_TIER1

# ================================================================================================ ENV (light)
env_state = 'doc.env; live: world shader and lights; the WORLD incident meter re-reads EV from the new light'
ENV_SRC = S['env']
P('env', 'set_hdri', 'Environment light from a CC0 HDRI: id, turn, strength (strength 1 = the HDRI normalised to mean '
  'luminance 1).',
  [A('hdri_id', 'enum', '', 'find(kind="hdri"): the pooled Poly Haven HDRIs that find() offers (750 pooled, mh_env '
     'commit 0f51567, about 18.7 GB at 744, incl. the CC0 studio vault; 352 offered under the R2 people rule, '
     'measured from the catalogue and people_detect.json); any other id is refused as unknown', None),
   A('rotation_deg', 'float', 'deg', [0.0, 360.0], 0.0), A('strength', 'float', '', [0.25, 4.0], 1.0)],
  '{ok, class, whitebalance_k, valid_kelvin, files_hash}',
  C('instant', '1.0-1.1 s first load; 0.01 s re-rotation of the same HDRI; E9R on a 4090: load 0.20-0.21 s + set '
    '0.23-0.25 s once per process', ENV_SRC + '; E9R_REPORT.md section 6', 'measured'), env_state,
  ['measure.light'], I('mh_env/env_prims.py:EnvPrims.env_hdri (postdates inventory 10abc35)', 'existing'),
  L('CC0', 'Poly Haven; vault Studio Scenarios released 2026-01-30, CC0 (review 1)'),
  notes='R2 (SPEC S63, G17; the coordinator\'s R2 rulings): the people rule now. v3.1 began it (pilot v2, look only: '
        'some street HDRIs contain real pedestrians). find(), the agent endpoint, the exporter and every dataset '
        'build (generator draws, /task references, E7 tasks) share one rule, serverlib/hdri_rule.offered() (TS1\'s '
        'reviewed rule), which leaves out: (1) HDRIs flagged people_tagged, from Poly Haven\'s own tags (people, '
        'person, crowd: place_053 and place_128; mh_env fix 5, 4fb6e2e, renamed the flag from people_visible, '
        'which it still accepts); (2) HDRIs flagged people_detected in the pinned people_detect.json of the detector '
        'run of 12 Nov (people_detect_2026-11-11; sha256 '
        'de3dc2dbc6629e9d3dafb6bc4bfa40a8d38416b487bdee9b85c4353789594db5; Apache-2.0 detectors), matched by id and '
        'md5 where recorded; a missing file, a sha or md5 mismatch or a missing or null record means not offered '
        '(fail closed); (3) until the user\'s look B clears some of them, every HDRI of the street, public_indoor and '
        'cafe_shop classes and the night HDRIs with a street place. A pinned user-cleared list, empty today, is the '
        'only way back in; Claude does not view flagged HDRIs or renders on them. Offered: 352 of 750 pooled '
        '(park_nature 192, beach_mountain 94, studio 40, night 16, home 9, office 1). What the detector misses stays '
        'a risk (SPEC R54). The agent endpoint refuses any hdri_id find() would not offer, as an unknown id, and the '
        'exporter refuses a record that set one. valid_kelvin: the '
        'interval camera.set_white_balance clamps to in this scene, rounded inward to whole kelvin (v3.2, '
        'serverlib/wb_rule.py).')
P('env', 'add_light', 'Add a practical light about the head (adds: up to 8 lights; env.remove_light / clear_lights '
  'take them away): kind, direction, distance, size, power, colour. A blackbody colour is relative to the scene\'s '
  'white (reference_k = the current HDRI\'s whitebalance_k).',
  [A('kind', 'enum', '', ['window', 'ceiling', 'pendant', 'lamp', 'screen', 'ring', 'flash', 'street_lamp', 'shop_window',
                          'fill', 'softbox'], None),
   A('azimuth_deg', 'float', 'deg', [-180.0, 180.0], 0.0), A('elevation_deg', 'float', 'deg', [-60.0, 90.0], 10.0),
   A('distance_m', 'float', 'm', [0.35, 10.0], 1.5, note='v3 E13: mh_env KINDS draw 0.35 m (screen) to 6.0 m (street '
     'lamp); ring and flash stand at the camera\'s distance, up to about 10 m with a 200 mm lens and a small face '
     '(derived from the framing rule; pilot v2 drew 0.38-5.92 m, measured)'),
   A('size_m', 'float', 'm', [0.01, 2.5], 0.5, note='v3 E13: mh_env KINDS sizes, 0.01 m (flash) to 2.5 m (shop window)'),
   A('power_w', 'float', 'W', [0.1, 10000.0], None, note='v3 E13: mh_env sets power from a ratio to the ambient light, '
     'with no fixed range; pilot v2 drew 0.17-6,759 W (measured); the range is that with margin (estimated)'),
   A('colour_k', 'float', 'K', [1800.0, 10000.0], 'white',
     note='white = untinted (the old rigs); else a blackbody. Colour model (v3.1; mh_env da36545, env_draw v5): '
          'Bradford chromatic adaptation of blackbody(colour_k) from reference_k\'s white to blackbody(6500 K), the '
          'shape of Blender\'s own view white-balance adaptation (relative to a lamp of the reference\'s colour: max '
          '0.003 u\'v\' over 6,302 drawn lights, mh_env fix 4, measured). It is not neutral: under Blender\'s view '
          'white balance a lamp at the camera\'s kelvin is offset by 0.025 u\'v\' at a 2200 K reference and 0.008 '
          'at 3000 K (mh_env review 4 finding 3, measured). The agent never chooses the model: the server passes '
          'colour_model \'bradford\' on every env.light, whatever its colour comes from (mh_env refuses one that '
          'names none), and writes it into the shot record (generator-only shot.record colour_model). \'rec709_div\' (the old '
          'ratio blackbody(colour_k) / blackbody(reference_k)) only replays records from before env_draw v5. A '
          'Bradford colour outside Rec.709 is moved toward white at the same luminance (bradford_gamut_mapped; power '
          'and EV unchanged; the call\'s result says so). mh_env fix 3 refuses a colour_k outside Blender 5.2\'s '
          'light range (800-20000 K). The old mired formula survives only in env_draw.blender_light_k, for reading '
          'Blender\'s own temperature'),
   A('reference_k', 'float', 'K', [2000.0, 20000.0], 'scene', note='advanced (one colour, one knob: training review '
     '3, 5.1): docs only; scene = the current HDRI\'s whitebalance_k (6500 K without one), which the server passes '
     'as a number, never None (mh_env reads None as 6500 K); mh_env fix 3 refuses a reference below 2000 K (Blender\'s blackbody has almost no blue there; '
     'the catalogue\'s whitebalances run 2200-17000 K, 647 of 997 entries)'),
   A('gel_rgb', 'list[float]', 'share', [0.0, 2.0], 'none', length=3, note='advanced (generator equivalence): docs '
     'only; exactly 3 values (r, g, b): mh_env reads rgb[:3]; mh_env env.light rgb: the light\'s colour as given, per '
     'channel. Colour, the first that applies (mh_env order): '
     'gel_rgb; colour_from; colour_k with reference_k; else white. gel_rgb with colour_k is refused (pilot v2: never '
     'both, 0 of 815 lights). The pilot window rig uses [1.0, 0.95, 0.88] (mhc_spec.py:361); a fill\'s record holds '
     'its resolved hdri_mean colour, up to 1.468 per channel (pilot v2, measured: 19 of 72 fills above 1.235), and '
     'replays from it'),
   A('colour_from', 'enum', '', ['none', 'hdri_mean'], 'none', note='advanced (generator equivalence): docs only; '
     'hdri_mean = the current HDRI\'s (or grey world\'s) mean colour at luminance 1, a bounce (mh_env fills)'),
   A('name', 'str', '', None, 'auto', note='advanced (generator equivalence): docs only; auto = light1, light2, ...: '
     'the server always passes its own name to mh_env, from a counter that is never reused and skips names the agent '
     'took, never None (mh_env\'s own automatic name repeats after a removal and would replace a light). A name in '
     'use is refused, and the refusal names env.remove_light and cg.doc.undo(cells=1), so env.add_light always adds. '
     'The generator never reuses a name between clears (pilot v2: 0 of 815, measured)')],
  '{ok}', c_light, env_state, ['measure.light'],   # R2 (P3 Q23): irradiance_at_face dropped
  I('mh_env/env_prims.py:EnvPrims.env_light (Bradford colour with colour_model, reference_k; mh_env da36545: fix 3 + fix 4, env_version v5, review 4 COMMIT; fix 5 pending)', 'existing'),
  OWN)
P('env', 'remove_light', 'Remove one light by name.', [A('name', 'str', '', None, None)], '{ok}', c_light, env_state,
  ['measure.light'], I('to build (inventory: missing)', 'to_build'), OWN)
P('env', 'clear_lights', 'Remove every practical light.', [], '{ok}', c_light, env_state, ['measure.light'],
  I('mh_env/env_prims.py:EnvPrims.env_lights_clear', 'existing'), OWN)
P('env', 'set_grey_world', 'Uniform grey surround instead of an HDRI (studio backdrop).',
  [A('level', 'float', '', [0.0, 1.0], 0.35),
   A('rgb', 'list[float]', 'share', [0.0, 1.0], [0.5, 0.5, 0.52], length=3, note='advanced (generator equivalence): '
     'docs only; exactly 3 values; mh_env RIG_WORLD_RGB, the studio rigs\' world colour (x level); pilot v2 always used the default')],
  '{ok}', c_light, env_state, ['measure.light'],
  I('mh_env/env_prims.py:EnvPrims.env_world_grey', 'existing'), OWN)

# ================================================================================================ CAMERA
cam_state = 'doc.shot.camera (per view); live: camera object'


def h3_band_note():
    """R2 (P4 Q7 / Q30; the H3 final check: never a literal band): camera.set_view's note, its numbers read from the
    sha-pinned H3 registration through serverlib hdri_rule (the server's own source); the build stops when the
    registration cannot be read."""
    sys.path.insert(0, os.path.join(HERE, 'serverlib'))
    import hdri_rule
    st, why = hdri_rule._h3_camera()
    if st is None:
        raise SystemExit(f'api_build: the H3 registration cannot be read for camera.set_view\'s note: {why}')
    lo, hi, pm = st['band']
    return (f'R2 (P4; H3, G26): views with {lo:g}-{hi:g} deg |yaw| at |pitch| <= {pm:g} deg are refused (the '
            f'held-out view band, read from the H3 registration); within {st["min_margin"]:g} deg of it they are '
            f'allowed and logged. render() checks every view as composed (this yaw plus the view\'s own: left34 adds '
            f'35) before anything renders. R2 (P4 Q3): the reply is {{ok}}; the scale and the applied framing are '
            f'resolved per view at render time and kept in the shot record')


CAM_IDS = ['camera.photostyle.camera', 'camera.mhc_tools.charstage_set_cam', 'camera.mhc_spec.camera_base']
P('camera', 'set_view', 'Camera orbit about the head (0,0 = straight in front; + yaw = toward the subject\'s left).',
  [A('yaw_deg', 'float', 'deg', [-95.0, 95.0], 0.0), A('pitch_deg', 'float', 'deg', [-30.0, 30.0], 0.0),
   A('roll_deg', 'float', 'deg', [-15.0, 15.0], 0.0)], '{ok}', c_camera, cam_state, ['measure.camera_pose'],
  I('photostyle.camera orbit via camera.set', 'buried', CAM_IDS), notes=h3_band_note())
P('camera', 'set_lens', 'Focal length (full-frame equivalent).', [A('focal_mm', 'float', 'mm', [24.0, 200.0], 85.0)],
  '{ok}', c_camera, cam_state, ['measure.camera_pose (focal)'], I('photostyle.camera focal', 'buried', CAM_IDS))
P('camera', 'set_aperture', 'F-number (depth of field); dof=False renders everything sharp.',
  [A('fstop', 'float', '', [1.4, 22.0], 5.6), A('dof', 'bool', '', [False, True], True)], '{ok}', c_camera,
  cam_state, ['zoom'], I('photostyle.camera fstop', 'buried', CAM_IDS),
  notes='review 1 s.9: f/11-f/16 for HDRI close-ups')
P('camera', 'set_framing', 'Face height as a share of the frame height and its vertical position.',
  [A('face_frac', 'float', 'share', [0.15, 0.7], 0.36), A('face_y', 'float', 'share', [0.3, 0.6], 0.45),
   A('offset_x', 'float', 'share', [-0.3, 0.3], 0.0, note='advanced (generator equivalence): docs only')],
  '{ok}',
  c_camera, cam_state, ['measure.camera_pose'], I('photostyle.camera face_frac / face_y', 'buried', CAM_IDS),
  notes='v3.1 bust-edge rule (SPEC S62; pilot v2, look only: the cut lower edge of the bust shows against HDRI '
        'backgrounds, a possible judge tell): clamp, never refuse (training review 3). The document keeps the '
        'face_frac asked for; at shot resolution (S56) each view gets face_frac_applied = max(asked, the floor for '
        'that view, lens and bust), tested on the held camera; both go in the shot record, and the call and the '
        'render print a note when it was raised ("face_frac raised from 0.25 to 0.31 in view front: a smaller face '
        'shows the bust\'s cut edge"). A pure function of the document, so live = rebuild holds and call order does '
        'not matter. It applies in HDRI shots; X10 also counts grey-world shots and the preset views at the default '
        'framing. The generator keeps its redraw (generator-only); task-builder references obey the same floor, so '
        'the agent can always match a reference framing. To build: the cut edge\'s height from the bust mesh and the '
        'projection test (X10 first). A longer bust or garment that reaches below the frame is the later fix.')
P('camera', 'set_white_balance', 'Camera white balance and tint, relative to the scene\'s white (kelvin = reference_k, '
  'the current HDRI\'s whitebalance_k or 6500 K without one, changes nothing). A higher kelvin renders '
  'warmer, a lower one bluer, as on a camera. A kelvin this scene cannot show is clamped to the scene\'s valid range, '
  'and the result reports the kelvin applied.',
  [A('kelvin', 'float', 'K', [1800.0, 50000.0], 'scene', note='scene = reference_k (no change: the view white balance '
     'is switched off, mh_env kelvin None). Range (v3 E13, derived): the generator draws kelvin = 1e6 / (mired('
     'reference_k) + shift), shift within +-35 mired, so 2043-41977 K over the catalogue\'s 2200-17000 K whitebalances '
     '(pilot v2: 2152-15170 K, measured); 1800 K is Blender\'s floor. Blender gets '
     '1e6 / (mired(6500) + mired(kelvin) - mired(reference_k)); a temperature outside Blender 5.2\'s 1800-100000 K '
     'or a mired sum <= 0 is illegal (v2\'s code sent 1e6 K: with a warm HDRI below about 3955 K, kelvin 10000 '
     'failed; below about 3260 K, even 6500; 33 and 13 of 470 HDRIs with a whitebalance). v3.1 (training review 3; '
     'SPEC S58): clamp, never refuse. The document keeps the kelvin asked for; at shot resolution the server applies '
     'the clamp, reports it, and records kelvin_applied in the shot record. v3.2 (SPEC S58, V-1): ' + _WB_NOTE + '. '
     'mh_env (da36545) still refuses an illegal value as a backstop, which the clamp never reaches, and refuses a '
     'reference_k below 2000 K. 1800-50000 K is a union over scenes; env.set_hdri and this call print the scene\'s '
     'valid_kelvin'),
   A('tint_offset', 'float', '', [-20.0, 20.0], 0.0, note='v3 E13: mh_env\'s name and form; Blender\'s tint = 10 + '
     'tint_offset (10 is neutral at 6500 K); fix 3 refuses a tint Blender would clamp (+-20 is far inside '
     'Blender\'s +-500)')],
  '{ok, kelvin_applied, blender_temperature_k, reference_k, valid_kelvin}', c_light,
  cam_state, [M_COL + ' (sclera, grey card)'],
  I('mh_env/env_prims.py:EnvPrims.camera_white_balance -> env_draw.blender_wb_temperature (fix 3 refuses a clamped '
    'shift: the backstop behind the server\'s clamp; mh_env da36545: fix 3 + fix 4, env_version v5, review 4 COMMIT)', 'existing'), OWN)
P('camera', 'set_ev_offset', 'Exposure offset in stops on top of the WORLD incident meter (to match a reference).',
  [A('ev', 'float', 'EV', [-2.0, 2.0], 0.0, note='the meter itself is WORLD; replay sets the recorded EV and eps from the '
     'WORLD shot record, never meters again (graphics review 1 #4)')], '{ok, ev_total}',
  c_light, cam_state, [M_COL + ' (face mean L*)'],
  I('render.frame ev_offset exists; incident meter (review 1) to build by the mh_env fixer', 'existing',
    ['render.mhc_tools.t_render_frame']), OWN)

# ================================================================================================ STATE (doc)
# v3.3 (REVIEW1 Q1): doc.* exists in the prototype authority, which the real server keeps unchanged
DOC_FN = ('proto/server.py Server._doc (the prototype authority; the real server keeps it unchanged, BUILD_PLAN v2 '
          's1) (v3.3)')
STATE = [
    {'name': 'doc.checkpoint', 'doc': 'Save the character document under a name (no scene copy).',
     'args': [A('name', 'str', '', None, None)], 'cost': C('instant', 'estimated < 0.01 s', 'estimated', 'estimated'),
     'implementation': I(DOC_FN, 'existing')},
    {'name': 'doc.restore', 'doc': 'Return to a saved document; dependents re-derive lazily before the next render. '
     'Images and measures made on the discarded branch are refused afterwards. A wrong name lists at most 8 nearest '
     'names.', 'args': [A('name', 'str', '', None, None)],
     'cost': C('rebuild', 'derived: like the face-edit table in SPEC D3 (0.06-8.9 s)', 'derived from pilot medians', 'derived'),
     'implementation': I(DOC_FN, 'existing')},
    {'name': 'doc.undo', 'doc': 'Undo the last n cells (or scripts) that changed the character; cells that only rendered '
     'or measured are skipped. A real stack: undo cells are not pushed, so two undos go back two steps. Images and '
     'measures made on undone states are refused afterwards.',
     'args': [A('cells', 'int', '', [1, 10], 1)],
     'cost': C('rebuild', 'as doc.restore', 'derived', 'derived'), 'implementation': I(DOC_FN, 'existing')},
    {'name': 'doc.show', 'doc': 'Print the parameters of one domain (never face feature values: measure renders instead).',
     'args': [A('domain', 'enum', '', ['face_edits', 'eyes', 'skin', 'hair', 'brows', 'lashes', 'beard', 'makeup', 'top',
                                        'env', 'camera'], None)],
     'cost': C('instant', 'estimated < 0.01 s', 'estimated', 'estimated'), 'implementation': I(DOC_FN, 'existing')},
    {'name': 'doc.get', 'doc': 'Current arguments of one call slot as a dict, e.g. get(call="hair.set_length", '
     'region="all"); a grown style answers with its own values. Face feature values are not readable: measure renders.',
     'args': [A('call', 'str', '', 'a primitive name'), A('region', 'str', '', 'selector', ''), A('part', 'str', '', 'selector', ''),
              A('product', 'str', '', 'selector', ''), A('kind', 'str', '', 'selector', '')],
     'cost': C('instant', 'estimated < 0.01 s', 'estimated', 'estimated'), 'implementation': I(DOC_FN, 'existing')},
    {'name': 'doc.export', 'doc': 'The canonical character file as text: every primitive in canonical order with '
     'literal arguments (what submit rebuilds from).', 'args': [],
     'cost': C('instant', 'estimated < 0.01 s', 'estimated', 'estimated'), 'implementation': I(DOC_FN, 'existing')},
]

# ================================================================================================ GENERATOR ONLY
# Calls the sampler-driven generator needs for exact equivalence (D11) that are NOT agent actions: the sandbox refuses them.
# doc.load_face's libraries: scene_server/facelib.py LIBRARIES (this file reads json only, so the names are written
# here; scene_server/tests/m1_p1_face_test.py checks that they match).
LOAD_LIBRARIES = ['identity_v1', 'identity_v2', 'identity_v21']
GEN_ONLY = [
    {'name': 'doc.load_face', 'doc': 'Set the face to a stored face state by id in a library (exact 1,397 numbers; the '
     'agent starts from face.start_from and edits in mm). library names the face library: face ids name different '
     'faces in different libraries (R2 ruling (j)).',
     'args': [A('face_id', 'str', '', None, None),
              A('library', 'enum', '', LOAD_LIBRARIES, None, note='scene_server/facelib.py LIBRARIES; the real server '
                'refuses a call without it and names the face\'s library in every face record')],
     'why': 'pilot heads are sampler states (preset weights); 24 feature controls cannot reproduce a 405-dim state exactly',
     'cost': C('mesh_update', '12 ms rest mesh (E2) + 6.5-13 s first import', 'E2 timing; pilot head.import', 'measured')},
    {'name': 'doc.set_seed', 'doc': 'Random seed of one grown part (strand roots, stray hairs, knit noise).',
     'args': [A('part', 'enum', '', ['hair', 'brows', 'beard', 'top', 'lashes'], None),
              A('seed', 'int', '', [0, 2147483647], None)],
     'why': 'the pilot sets seeds per part (coverage.json: brows.params.seed, beard.over.seed, top.seed); the agent never '
            'needs exact strands'},
    {'name': 'face.set_delta', 'doc': 'Export / replay form of a face feature\'s SUMMED delta since the start or fit, '
     'on the real server (R2 ruling 2 of 15 Nov 2026: Sim2 exports every face.adjust_* call, as in v3.3). v3.4 (SPEC '
     'Y-11): checked against the same +-R that bounds one call and the sum.',
     'args': [A('feature', 'enum', '', 'the 24 + 2 + 4 face controls', None),
              A('total_mm', 'float', 'mm', '+-R of the feature (its per-call range)', None)],
     'why': 'three legal adjust calls can sum beyond one call\'s range (rules review P11, graphics review 1 #1 case A); '
            'the canonical file writes the sum through this call and the replay applies it on the trusted side. v3.4: '
            'the apply-time clamp keeps every sum within +-R, so replay never clamps; no absolute pool p1-p99 box is '
            'built (R2 ruling (b)); doc.load_face and face.set_delta are M1\'s (WP1\'s M0 hand-back; SPEC S2)'},
    {'name': 'world.set_eye_occlusion', 'doc': 'Lid contact shadow strengths of the WORLD eye-occlusion look.',
     'args': [A('top_strength', 'float', 'share', [0.0, 1.0], 0.8, note='mh_eyes.OCC_DEFAULTS'),
              A('bottom_strength', 'float', 'share', [0.0, 1.0], 0.25, note='mh_eyes.OCC_DEFAULTS')],
     'why': 'one fix-round trace sets both to 0.0 (coverage.json; graphics review 1 #9); a generator arm, never an agent '
            'action'},
    {'name': 'shot.record', 'doc': 'The WORLD shot record of one shot: recorded EV and eps, face_box, the resolved '
     'camera (held through face edits, v3 G4), HDRI files hash, reference_k, stats sha256 and stats label, env_version, '
     'mask_source, the render build (GPU model, driver, Blender build, denoiser version; v3 G5), and (v3.1) the colour '
     'model, the applied kelvin and face_frac and the EV clip flag; v3.4 (SPEC Y-3; X1b): numpy\'s version and CPU '
     'dispatch, for the authority and for Blender\'s bundled numpy.',
     'args': [A('ev', 'float', 'EV', [-20.0, 20.0], None), A('eps', 'float', 'EV', [-0.7, 0.7], None),
              A('face_box', 'list[float]', 'px', None, None, length=3, note='mh_env camera.exposure face_box (pilot '
                'v2: 3 values in all 1,000 calls, measured)'),
              A('camera', 'list[float]', '', None, None, length=10, note='resolved camera: location (3), rotation (3), '
                'focal_mm, sensor_mm, shift_x, shift_y; set once per shot and held through face edits (the framing '
                'rule re-frames 12.3 mm per mm of brow-chin span, E9R); rebuild reads it and never frames again '
                '(v3.1, graphics review 3)'),
              A('hdri_files_hash', 'str', '', None, None, note='Poly Haven\'s files_hash (catalogue provenance)'),
              A('hdri_md5', 'str', '', None, None, note='mh_env env.hdri md5: the HDRI file the shot used; replay refuses '
                'any other file (v3 E13)'),
              A('reference_k', 'float', 'K', [2000.0, 100000.0], None, note='the scene\'s white (the HDRI\'s '
                'whitebalance_k; None = 6500 K): mh_env camera.white_balance reference_k, and every blackbody light\'s '
                '(pilot v2: equal in all 536, measured)'),
              A('stats_sha256', 'str', '', None, None),
              A('stats_label', 'enum', '', ['frozen', 'frozen_unpinned'], None, note='mh_env resolve_stats'),
              A('env_version', 'str', '', None, None),
              A('mask_source', 'enum', '', ['converter_atlas', 'epic_exported'], None),
              A('render_build', 'str', '', None, None, note='GPU model, driver, Blender build, denoiser version: the '
                'pixel rule\'s off-pixel count is set per GPU type (X5)'),
              A('numpy_authority', 'str', '', None, None, note='v3.4 (SPEC Y-3; X1b): the authority\'s numpy version '
                'and CPU dispatch (numpy.show_runtime(): the SIMD baseline and the extensions dispatched on this CPU); '
                'a schema item for WP1 in M1'),
              A('numpy_blender', 'str', '', None, None, note='v3.4 (SPEC Y-3; X1b): the same for Blender\'s bundled '
                'numpy (Blender 5.2.3: numpy 2.3.4, no OpenBLAS). X1b passed on one AVX-512 host only (max |W - '
                'W_ref| 9.3e-11); numpy\'s AVX2 dispatch and ARM are untested (review A N2)'),
              A('clipped_share', 'float', 'share', [0.0, 1.0], None, note='v3 highlight check (pilot v2, look only: '
                'bright windows clip up to 32 % of the frame): the share of frame pixels with any channel at the '
                'display maximum after the view transform, at the recorded EV'),
              A('face_clipped_share', 'float', 'share', [0.0, 1.0], None, note='the same inside the face mask '
                '(mask_source); both are logged on every shot (SPEC v3 S64). v3.1 (graphics review 3): one clip test '
                'for renders and photos, any channel >= 254 in the 8-bit sRGB output'),
              A('colour_model', 'enum', '', ['bradford', 'rec709_div'], None, note='v3.1 (mh_env fix 4; v3.2, V-2): '
                'the colour model of EVERY env.light of the shot, whatever its colour comes from (colour_k, gel_rgb, '
                'hdri_mean or white): mh_env refuses an env.light that names none. The agent never sets it: the agent '
                'server always passes \'bradford\' to mh_env and writes it here. The D11 converter applies mh_env\'s '
                'rule (da36545: env_draw.RECORD_VERSIONS and colour_model_problems; serverlib/colour_rule.py is an '
                'exact copy): env_version must be one of three exact strings, \'env_draw v3 (2026-11-11, fix2)\', '
                '\'env_draw v4 (2026-11-11, fix3)\' or \'env_draw v5 (2026-11-11, fix4)\', else the whole record '
                'is refused (none, None, an empty or edited string, v1, v2 or a later version); in a v3 / v4 record a '
                'light that names none (or None) replays as \'rec709_div\', one naming \'rec709_div\' is kept and '
                'one naming \'bradford\' is refused; in a v5 record every env.light names one; an unknown model is '
                'refused in any version (env_draw.with_colour_models)'),
              A('kelvin_applied', 'float', 'K', [1800.0, 50000.0], None, note='v3.1 (S58): the white balance after the '
                'clamp to the scene\'s legal interval (v3.2: serverlib/wb_rule.clamp_kelvin); None = white balance off'),
              A('face_frac_applied', 'list[float]', 'share', [0.15, 0.7], None, note='v3.1 (S62): per view, the '
                'framing after the bust-edge floor (the asked value stays in the document)'),
              A('ev_clipped', 'bool', '', [False, True], None, note='v3.1 (rules review 3 item 14): the incident meter '
                'asked for an EV beyond camera.exposure\'s +-10 clip, so the frame is that many stops off (e.g. 10,000 '
                'W at 0.35 m: E 6,496-25,978, EV -11.5 to -13.5, measured with mh_env\'s meter); logged, never a '
                'refusal')],
     'why': 'the character file excludes env, camera and expr, and no agent call sets an absolute EV; replay sets the '
            'EV from this record (graphics review 1 #4); written by the generator, the task builder and (v3.1, '
            'graphics review 3) the agent server for every agent render, since S57 compares the records of the '
            'agent\'s own renders; rebuild sets the EV and the camera from it and never meters or frames again; X1, '
            'S10 and E5 compare the resolved camera and assert an exact eps round trip (mh_env mutants N1 / N2b drop '
            'eps silently)'},
]

# ================================================================================================ MEASURES
LIC_SWAP = ('TODAY SCRFD + ArcFace run inside (this path calls compare.load: insightface buffalo_l det_10g crop and '
            'w600k_r50 embedding, non-commercial; rules review 1 P6). v2: BlazeFace short-range crop (Apache-2.0), the '
            'embedding dropped (no identity measure in the API); to do, with a test that all 13 measures answer with the '
            'buffalo_l files absent')
MP_ONLY = ('Apache-2.0: MediaPipe Face Landmarker (BlazeFace short-range, Face Mesh V2, Blendshape V2) through '
           'fidelity.detect / E9\'s detect code only, never compare.load (e9_observe/model_licences.json)')
# P13 (R3a batch 2): the data files the light and camera_pose bodies load at run time, their licences and their pins
LIC_MP_TASK = ('face_landmarker.task, sha256 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff '
               '(BlazeFace short-range, Face Mesh V2, Blendshape V2: Apache-2.0 model cards, '
               'e9_observe/model_licences.json), run through WP3\'s frozen mp.py detect_tta9; canon.py parses its '
               'member geometry_pipeline_metadata_landmarks.binarypb, MediaPipe face_geometry\'s canonical face '
               '(Apache-2.0, mediapipe/modules/face_geometry/data)')
LIC_SEG = ('selfie_multiclass_256x256.tflite, sha256 c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0 '
           '(Apache-2.0 model card, 2023-05-10), through the frozen colour.py region_masks')
LIC_PINNED = ('Pinned by measure.FROZEN\'s sha256 constants (pins.FROZEN_MODELS; model_problems and asset_problems '
              'before the service starts); frozen() hashes each file before its first use, and canon.py re-hashes the '
              'bundle bytes it parses. No face-ID model: the service refuses insightface and onnxruntime imports (S41)')
LIC_LIGHT = ('Apache-2.0 data, and one file read from your own Blender install. Loaded at run time: ' + LIC_MP_TASK +
             '; ' + LIC_SEG + '. ' + LIC_PINNED + '. Also loaded at run time, from your Blender 5.2.3 install and not '
             'distributed here: Blender\'s AgX tone curve file, datafiles/colormanagement/luts/AgX_Base_sRGB.cube '
             '(GPL-3.0-or-later, as Blender ships it; sha256 '
             'e707a36f3e90ee79bc342332febf91334c02ce3974cac700ece00ca9d4507491), found by $CHARGEN_AGX_LUT or beside '
             '$CHARGEN_BLENDER: light.py reads its neutral axis (57 values) to undo the AgX view, and without it the '
             'light measure is refused')
LIC_POSE = ('Apache-2.0 data only; the 478 points, never the 68-point (non-commercial) path. Loaded at run time: '
            + LIC_MP_TASK + '. The service\'s segmenter is not read. ' + LIC_PINNED + '. Code: OpenCV solvePnP '
            '(SQPNP) and solvePnPRefineLM (Apache-2.0)')
MEAS = [
    ('face_points', 'MediaPipe 478 points and head pose of one image, with test-time augmentation: each point has an sd '
     '(px) and a found flag. Profile views are often not found.', [A('image', 'str', '', 'ref id or render id')],
     'existing (TTA, sd and found flag to build on E9 code)', ['measure.fidelity.detect', 'measure.compare.mp_landmarks'],
     MP_ONLY, 'estimated 0.05-0.15 s CPU per image and TTA pass',
     'E9 measured on our renders: front NME 3.46 % IOD, mean 2.20 mm per point; yaw 8-35 deg 2.30-2.70 mm; profile '
     '(yaw 78) found in 14 of 39 (e9_summary.json q2)',
     'points (478 x [x_px, y_px]), sd_px (478), found (478), yaw_deg, pitch_deg, roll_deg'),
    # P13 batch-2 review N8, a note for face_points' builder: D4's reasoning applies to its pitch_deg too (a
    # rigid canonical face cannot tell the camera pitch from the face's own profile), so it should be None once built.
    # the fitter round: scene_server/measure/face_fit_body.py
    ('face_fit', 'One head shape fitted to 1-3 photos together (each photo its own camera and expression): the '
     'shape row\'s weights go to face.set_shape; per face control, the fitted shape\'s reading (fit_mm, from the '
     'start head); per photo, its fitted yaw, the expression read and how far the fitted points sit from the photo\'s '
     '(fit_pct and mouth_pct, % of the eye distance), and an overlay image (the photo with the fitted points and '
     'arrows to the photo\'s). rest holds a photo\'s expression at zero; exclude leaves a region of one photo out '
     '("ref2:mouth"). A photo turned past 60 deg is refused.',
     [A('images', 'list[str]', '', 'ref ids or render ids, 1-3'), A('rest', 'list[str]', '', 'ids from images', []),
      A('exclude', 'list[str]', '', '"<id>:<region>", region eyes, brows, nose, mouth or cheeks', [])],
     'to_build (tools/fitter, scene_server/measure/photo_fit.py)', [], MP_ONLY + '; own code',
     'estimated 1-3 s CPU per call',
     'the fitter gate of 29 Nov: on 147 dev and eval people the set shape of all photos is 1.51 mm (median, 3-D, '
     'the RL reward v3 points) from the true head; the Round A build 1.53',
     'shape (weights: 405 numbers), per control fit_mm, per photo (photo1-photo3): image, yaw_deg, expression, '
     'fit_pct, mouth_pct, overlay (an image id)'),
    ('compare_edit', 'Two renders of one shot, before and after edits (P1 or P2; P0 refused; a pair whose camera or '
     'light records differ is refused, and the camera is held through face edits, so the framing does not move). '
     'The server knows what changed (both images carry their document version). ONE feature changed: that feature '
     'gets a verdict, seen (the reading has the edit\'s sign and passes its threshold) or not seen, and at P2 an '
     'unedited front feature gets a star only when it moves beyond the largest real off-reading. "not seen in this '
     'shot" means the reading did not pass its threshold: the edit IS applied (edits of about 1 mm are often below '
     'what one shot shows). SEVERAL features changed, or a fit: readings without stars (a whole-edit test is logged '
     'on the server, not printed). Checkable in the view: yaw 0, the 9 front features (chin_height and jaw_width '
     'print a reading only, never a verdict or a star); yaw about 35, the projections; the widths, '
     'nose_width and forehead_height print "not checkable in this view".',
     [A('image_a', 'str', '', 'render id'), A('image_b', 'str', '', 'render id of the same view, camera and light')],
     'to_build (E9R code: detector responses measured on real edits, the emp_joint_white reading; thresholds from '
     'quantiles of real edit pairs, v3_checks/edit_thresholds.py)',
     ['measure.compare.landmark_compare', 'measure.fidelity.detect'], MP_ONLY + '; own code',
     'estimated 0.1-0.3 s',
     'measured on E9R\'s 920 real single-feature edits (10 heads, camera locked), held out by head '
     '(v3_checks/edit_thresholds.json). P2 yaw 0: unedited-feature stars at the largest real off-reading show on 4.6 % '
     'of calls (head-bootstrap 90 % CI 0-13 %; E9R\'s 3-rms rule on all 23 features: 16 %); the edited feature, '
     'threshold = p95 of real off-readings: seen at 0.5 / 1 / 2 mm in 32 / 78 / 95 % of edits, false "seen" 3.5 %; '
     'per feature at 1 mm 35 % (mouth_width) to 95 % (eye_height, lower_lip_height). P1 yaw 0: seen 23 / 63 / 85 %; '
     'unedited stars would show on 9.2 % of calls (CI 0.1-27 %), so P1 prints none. Yaw 35 (projections, P2): seen '
     '10 % at 1 mm and 35 % at 2 mm: only edits of 3 mm or more. The whole-edit test (matched form, threshold = p99 '
     'of correct edits) has NO power on 10-feature edits of 0.5-2 mm each: one edit missing or reversed, or the whole '
     'edit missing, is flagged no more often than a correct edit (2-3 %); v3.1 (training review 3): it is logged on '
     'the server for X2b and not printed until X2b shows power; never in the reward, the oracle or a retry rule. E9\'s modelled response is dropped: '
     'on real edits its MDCs were 4-10x too low (E9R). v3.4 (X2b; SPEC Y-4): chin_height and jaw_width were seen in '
     '7 and 12 of 20 edits of 3 mm (bar 80 %), so they print readings only, never a verdict or a star; after a fit, '
     'the whole-edit test uses a fit-sized threshold (X2b part 2: 3 of 80 false alarms, 79 of 80 half fits flagged) '
     'and stays logged, not printed, until jobs_v5 whole_edit_print confirms it; never E9R\'s summed threshold (it '
     'flags 0 of 80); edit_thresholds_x2b.json is not adopted (the bearded head p108 sets most of its star '
     'thresholds), so the stars keep v3_checks/edit_thresholds.json until jobs_v5 beard_aware_stars reports',
     'one feature: feature, asked_mm, reading_mm, threshold_mm, verdict (seen / not seen in this shot (the edit is '
     'applied) / not checkable in this view / reading only for chin_height and jaw_width); others: reading_mm, star '
     '(P2 only); several features: reading_mm per '
     'feature (no stars), note; tier, view'),
    ('compare_shape', 'References vs renders in matched views and light (P1 or P2; P0 refused): for each of the 13 '
     'observed features (10 named + 3 iris), an estimate of the TARGET\'s value in mm with its standard error. Every '
     'reference gets the pair form, y = f_current + (m_ref - m_render) / slope (v3.4: synthetic references too, until '
     'a light calibration per rig kind passes; then a synthetic reference, whose light record is known, gets the '
     'absolute form, y = (m_ref - intercept_light) / slope_light). The weak features are not printed. Its "fit_args" '
     'key holds the arguments of face.fit_measured, and is printed only when face.fit_measured is available on the '
     'renders\' face. Projections only in a view turned about 35 deg.',
     [A('refs', 'list[str]', ''), A('renders', 'list[str]', '')], 'to_build (on E9 code; reference: '
     'serverlib/fit_measured.py FaceFit.estimate, form "abs" or "pair")',
     ['measure.compare.landmark_compare', 'measure.fidelity.detect'], MP_ONLY + '; own code',
     'estimated 0.3-1 s (fit over 3+3 views)',
     'slopes and single-image sd: E9 q3c (10 named, r2 0.53-0.93) and v2_checks/front_measures.json (iris r2 '
     '0.72-0.85); se = sqrt((k x single_image_sd)^2 + (mdc_all / 2)^2). Training review 2 on E16r: the absolute form '
     'with k = 1 brings the median face 16.6 % below the start (10.7-22.1) with 15 % of targets worse; the pair form '
     'with k = 1 only 11.9 % with 24 % worse. E9R puts k_abs at 0.60-1.26 and k_pair at 0.85-1.79 (median 1.45, '
     'derived), so the pair form uses k = 1.45. Per-light calibration for synthetic references: E9R measured 6 lights '
     '(light floors 0.29-4.42 mm on the 10 named measures); E5 extends it to the data engine\'s light classes. v3.4 '
     '(X2b part 3; SPEC Y-4): the studio light\'s residual sd came out 1.21x its calibration (90 % interval '
     '1.13-1.32; bar 1.2), so the absolute form waits for jobs_v5 light_cal_rig_kind and every reference takes the '
     'pair form (SPEC claim 2: the median face about 12-13 % below the start instead of 16.6 %)',
     'per feature: target_mm, se_mm; form (abs / pair), light (abs only); fit_args (optional: the 26 keyword '
     'arguments of face.fit_measured, printed only when face.fit_measured is available on the renders\' face); views, '
     'tier'),
    ('skin_colour', 'Median CIELAB and ITA of a skin region (display pixels linearised; not de-lit).',
     [A('image', 'str', ''), A('region', 'enum', '', ['cheeks', 'forehead', 'nose', 'chin', 'jaw', 'neck'])],
     'existing', ['measure.fidelity.lab_stats', 'measure.face_regions.measure_image'],
     LIC_SWAP, 'estimated 0.05 s', 'render-vs-photo validity not established (E10)',
     'L, a, b, ita_deg, n_px'),
    ('compare_colour', 'Colour difference of one region between a reference and a render: dE2000, dL*, da*, db* and the '
     'ratio form (region / face mean, which cancels most exposure and white balance).',
     [A('ref', 'str', ''), A('render', 'str', ''), A('region', 'enum', '', ['cheeks', 'lips', 'eyelid', 'under_eye', 'jaw',
                                                                         'hair', 'brows', 'sclera', 'clothes'])],
     'to_build (compose two measure_image calls)', ['measure.face_regions.measure_image'], LIC_SWAP,
     'estimated 0.1 s', 'E10', 'de2000, dL, da, db, ratio_dL, ratio_da, ratio_db'),
    ('hair', 'Hair colour (melanin, red share), extent (below chin, above forehead, width; mm via the IOD scale), '
     'silhouette in u = the face width at the temple row (r_temple and r_ear: hair-to-face width at the temple and ear '
     'rows; crown_h: head top above the brow line; scalp: visible scalp share at the crown; below_chin_u; area_ratio), '
     'top_hat_share (the segmenter\'s hat class share of the head top: DiffLocks renders read 0.000 on 116, but dark '
     'coily hair often reads as hat, 20 of 77 coilgen renders above 0.05; a warning above 0.75 only) and length '
     'class; the curl class is deferred and not in the result. The silhouette prints its percentile bin in the '
     'class\'s FairFace band and warns outside p5-p95.',
     [A('image', 'str', '')], 'existing (colour, extent); silhouette and top_hat_share: E3 code (e3_hair/e3_obs.py, '
     'e3_segtop.py; run on R0 photos and renders alike), to move into measure; curl class deferred to M3, absent '
     'until then (v3.3, ruling Q6: needs a non-VLM classifier (silhouette features or a small CNN on synthetic '
     'grooms) or a GPU judge call; revisit at M3)',
     ['measure.hair_lut.invert', 'measure.look_features.extractor', 'measure.hair_from_photo.length_for'],
     LIC_SWAP.replace('this path calls compare.load', 'hair_from_photo uses compare.FaceID'),
     'estimated 0.1-0.3 s', 'hair LUT made on ICT studio renders; length calibrated on one ICT style; silhouette warn '
     'bands per class from FairFace R0 (frozen/r0_hair_bands_ff_r2b.json: 4 classes n 39-197, coily n 58 "mostly '
     'close-cropped, not afro"; api.json hair_check_targets); warnings never gate data, reward or retries; E10; '
     'E17 checks the silhouette against 3D volume; on P1 biased by the preview density until X6',
     'melanin, redness, below_chin_mm, above_forehead_mm, width_mm, r_temple, r_ear, crown_h, scalp, below_chin_u, '
     'area_ratio, top_hat_share, length_class (no curl_class: deferred)'),
    ('iris_colour', 'Iris colour (linear RGB, CIELAB) normalised by the sclera, and the category.',
     [A('image', 'str', '')], 'existing', ['measure.eyes_from_photo.eye_samples'],
     LIC_SWAP.replace('this path calls compare.load', 'eyes_from_photo uses compare.FaceID'), 'estimated 0.1 s',
     'right category 52 % on photo-style refs vs 99.6 % studio (notes/realism.md); E10',
     'rgb, L, a, b, sclera_L, category'),
    ('brows', 'Brow thickness (% IOD and mm) and colour.', [A('image', 'str', '')], 'buried',
     ['measure.face_regions.measure_image'], LIC_SWAP, 'estimated 0.05 s', 'E10',
     'thickness_iod_pct, thickness_mm, L, a, b'),
    ('light', 'Key light azimuth (deg) and key/fill ratio from the face\'s shading: a shading fit over the detected '
     'face mesh (MediaPipe\'s 468 points joined by its canonical face\'s triangles; skin of the forehead, cheeks and '
     'nose), the display pixels linearised through the AgX tone curve. The elevation is not measured: key_el_deg is '
     'always None. fit_r2 is the fit\'s R^2; a poor fit, or little direct light on the face, is refused with a fixed '
     'text.', [A('image', 'str', '')],
     'built (P13 R3a batch 2: scene_server/measure/light.py on canon.py and the frozen mp.py, colour.py and lab.py; '
     'new code after inventory 10abc35, not estimate_light or region_albedo)', [], LIC_LIGHT,
     'measured 0.47 s per P1 render (384 x 512, one CPU thread): the TTA9 detection 0.19 s and the segmentation 0.18 s '
     '(shared with the other measures of the image) and the fit 0.10 s',
     'P13 D3 fresh held-out (2 faces x 3 lights x 12 key azimuths, AgX renders, camera in front): 48 of 72 measured, '
     'azimuth error mean 3.9 deg, max 13.5; a third of each sweep refused: the 4 views per sweep with the key 132-168 '
     'deg from the front (20 poor fits and 4 with little direct light in all), while keys 102-108 deg from the front, '
     'behind the face plane but reaching it, were measured; the elevation failed (mean +4.1 deg, 8 of 48 over 8 deg), '
     'so it is not served. Re-checked on main 9f1ab68 (P3\'s environment chain): one face\'s 36 views again, the same '
     '24 measured, azimuth error mean 2.4 deg, max 7.6. Camera turned (S2, 17 Nov: 2 held-out faces, one key at 35 '
     'deg, camera yaw -35 to 35 and roll +-10): 18 of 18 measured, azimuth error mean 3.8 deg, max 14.0 (at yaw -35), '
     'at most 6.5 within yaw +-25; one face read 2-8.5 deg high at every view. Untested beyond camera yaw +-35 and '
     'roll +-10; E10',
     'key_az_deg (-180 to 180: 0 = the key in front of the face, + = towards the subject\'s left), key_el_deg (always '
     'None: not measured), key_fill_ratio (key plus fill over fill; at most 50), fit_r2'),
    ('camera_pose', 'Camera yaw and roll (deg) about the face, from a rigid fit of MediaPipe\'s canonical face to the '
     '468 face-mesh points at a nominal 85 mm lens. pitch_deg, distance_m and focal_mm are always None (not measured: '
     'a rigid canonical face cannot tell the camera pitch from the face\'s own profile). A face not found reliably, a '
     'face too small to fit (under 6 % of the image height), or points that do not fit a head, are refused with a '
     'fixed text.', [A('image', 'str', '')],
     'built (P13 R3a batch 2: scene_server/measure/pose.py on canon.py and the frozen mp.py; new code after inventory '
     '10abc35, not fit_head)', [], LIC_POSE,
     'measured 0.19 s per P1 render (384 x 512, one CPU thread): the TTA9 detection 0.19 s (shared with the other '
     'measures of the image) and the fit 0.002 s',
     'P13 D4 frozen test on 2 held-out faces x 3 front views at 85 mm: yaw within 0.6 deg, roll within 0.9 deg; the '
     'pitch was off by up to 7.0 deg, face-dependent, so it is not served. Camera turned (S2, 17 Nov: the same 2 '
     'faces, camera yaw -35 to 35 and roll +-10, 18 renders, all measured): within yaw +-25 the yaw error is at most '
     '2.7 deg (mean 0.8) and the roll error at most 1.2; at roll +-10 the roll error is at most 0.5; at yaw +-35 the '
     'yaw read 1.9-4.4 deg short of the turn (over the 3-deg bar). Tested range: yaw +-25 and roll +-10; untested '
     'beyond yaw +-35. Synthetic views at 50 and 135 mm read within 1.5 deg (35 mm within 3)',
     'yaw_deg, pitch_deg (always None: not measured), roll_deg, distance_m (always None), focal_mm (always None)'),
    ('expression', '52 scores of one image: _neutral plus 51 ARKit blendshape names (MediaPipe Blendshape V2 has no '
     'tongueOut).', [A('image', 'str', '')], 'existing',    # v3.3 (REVIEW1 should-fix 22)
     ['measure.fidelity.blendshape_summary', 'measure.fidelity.detect'], MP_ONLY, 'estimated 0.1 s',
     'vs rig GT on renders: pooled r 0.61; jawOpen 0.72, smile 0.87, blink 0.57-0.66',
     'one score 0..1 per name: _neutral and the 51 ARKit names MediaPipe gives (jawOpen, mouthSmileLeft, '
     'eyeBlinkLeft, ...; no tongueOut) (v3.3)'),
    ('skin_detail', 'Skin relief power in a band (2-11 mm) and highlight stats on a skin region.',
     [A('image', 'str', ''), A('region', 'enum', '', ['cheeks', 'forehead', 'nose']), A('band_mm', 'list[float]', 'mm', None, [2, 11])],
     'existing', ['measure.tell_lib.patch_spectrum', 'measure.tell_lib.highlight_stats'], 'own', 'estimated 0.1 s',
     'our skin has 34-53 % of real L* power at 4-16 mm (memory chargen-judge-tell)',
     'band_power, highlight_share, highlight_peak_L'),
    ('segment', 'Class shares: hair, face skin, body skin, clothes, background.', [A('image', 'str', '')], 'existing',
     ['measure.compare.mp_segment'], 'Apache-2.0 model (selfie multiclass 256x256 card, 2023-05-10); the full-image '
     'call only: compare.load\'s SCRFD crop is on the swap list', 'estimated 0.05 s', '256x256 internal: coarse at hair edges',
     'hair, face_skin, body_skin, clothes, background'),
]

# ================================================================================================ HARNESS (SPEC D1, D9)
# Coordinator, 11 Nov: the model writes code. PRIMARY = a CodeAct-style persistent Python session; v3.1 (the
# coordinator's ruling on R4): NO SHELL and no bash tool, since the harness denies fork and exec. The tool-call form
# below (META_XML) is the measured fallback that E7 can switch to.
# v3.3 fix round (REVIEW1 Q1, VERIFY1 A3): submit is new code; the old row cited render() and check_trace
SUBMIT_IMPL = ('to build (v3.3, REVIEW1 Q1): new code. No submit exists today: mh_character.py:135 is render(), :144 '
               'replay() re-runs a trace in the same process, and mhc_plan.py:259 check_trace is structural only; the '
               'rebuild pair replays the canonical file in a fresh process (BUILD_PLAN v2 s1.6)')
TOOLS = [
    {'name': 'python', 'doc': 'Run Python in your session; variables persist between calls. chargen is imported as cg and '
     'numpy as np. Returns what you print, the notes of your calls (clamps, guards, refusals), a status line, and the '
     'images you pass to cg.show().', 'args': [A('code', 'str', '', None, None)],
     'returns': 'text + images: the WHOLE tool result (printed output, call notes, traceback and message) is trimmed to '
                '4,000 characters / 80 lines, at most 20 notes per cell ("and N more"), special-token strings escaped; '
                'errors as ChargenError or a traceback trimmed to your own lines; the status line prints nominal times '
                'only (rules review 1 P2b, P4)',
     'cost': C('instant', 'kernel + RPC overhead estimated <= 50 ms per cell, <= 2 ms per call (E4) + the calls',
               'estimated', 'estimated'),
     'implementation': I('to build: harness kernel (prototype proto/kernel.py) + chargen library (prototype proto/chargen/, '
                         'generated by proto_build.py) + RPC to the Blender scene server (prototype proto/server.py)',
                         'to_build', ['tool.session.call', 'pipeline.mhc_tools.session'])},
    {'name': 'submit', 'doc': 'Finish: the kernel is stopped, the call log becomes the canonical character file; it is '
     'rebuilt in a fresh process (the file is parsed as literals, never executed), the rebuilt STATE is checked against '
     'the live state (face weights, rest-mesh hash, material node digest, eps round trip), the final shots are rendered '
     'and scored.', 'args': [],
     'returns': 'rebuild check, shots, end of episode',
     'cost': C('regrow', 'derived 40-60 s: import 6.5-13 s + parts ~10 s + rig 15-17 s (overlapped) + 5 x 4.05 s',
               'derived from pilot medians and E2 timing', 'derived'),
     'implementation': I(SUBMIT_IMPL, 'to_build')},
]

# v3.3 (coordinator ruling 3): render(expression=...) takes only "neutral" until M6
RENDER_EXPR_RANGE = ('"neutral" only until M6 (v3.3: any other name is refused, "not built yet"); after M6 an expr '
                     'preset name')
LIBRARY = [   # session functions of the chargen library (not tools); primitives, measures and doc.* are listed elsewhere
    {'name': 'cg.refs', 'doc': 'The reference images as a list [ref1, ref2, ...].'},
    {'name': 'Image.array', 'doc': 'The pixels of a reference or render as a float numpy array (H, W, 3), display RGB '
     '0..1, for the agent\'s own measurements. Pixels never go back into the character (no call takes them).'},
    {'name': 'cg.render', 'doc': 'Render the current head; returns images without showing them.',
     'args': [A('views', 'list[str]', '', ['front', 'left34', 'right34', 'left90', 'right90', 'match:<ref id>', 'close:<part>'], ['front']),
              A('tier', 'enum', '', ['P0', 'P1', 'P2'], 'P1'), A('expression', 'str', '', RENDER_EXPR_RANGE, 'neutral')],
     'cost': C('render', 'P0 0.2-0.4 s est.; P1 0.6-1.2 s est.; P2 4.05 s measured', 'TIERS', 'estimated'),
     'budget': 'every P0 view counts 0.25, every P1 view 1 and every P2 view 4 against the task budget; renders in a cell '
               'that is rolled back still count; the server enforces it',
     'stamping': 'every image and measure result carries the document version it was made on; using one made on an '
                 'undone cell, an undone state or a discarded branch is refused: "r4 was rendered on a state that was '
                 'undone; render again" (training review 1 #3)',
     'implementation': I('render.frame + Stage; tiers to build', 'existing', ['render.mhc_tools.t_render_frame'])},
    {'name': 'cg.show', 'doc': 'Attach images to this cell\'s output (at most 8 per cell).'},
    {'name': 'cg.zoom', 'doc': 'Crop a part of an image (no new render, no budget); returns an image.',
     'args': [A('image', 'str', ''), A('part', 'enum', '', ['eyes', 'eye_left', 'eye_right', 'brows', 'nose', 'mouth', 'ear',
                                                         'hairline', 'parting', 'beard', 'cheek', 'hair_ends'])],
     'implementation': I('to build on measure.face_regions label_map boxes', 'to_build', ['measure.face_regions.label_map'])},
    {'name': 'cg.find', 'doc': 'List assets by kind and text.',
     'args': [A('kind', 'enum', '', ['hair_style', 'hdri', 'skin', 'iris_pattern', 'makeup_colour', 'top_colour', 'preset',
                                      'expression']), A('query', 'str', '', None, '')],
     'implementation': I('to build over hdri_catalogue.json, styles2.json, skin_labels.json, palettes', 'to_build',
                         ['hair.mh_hair2.styles2_json', 'skin.skin_labels.labels_of'])},
    {'name': 'cg.budget', 'doc': 'Renders used and left.'},
    {'name': 'cg.face.adjust', 'doc': 'Several feature deltas in one call: adjust(nose_width=-1.5, jaw_width=2.0). The '
     'same as one adjust_<feature> call per item (each item is logged as that primitive). Deltas are relative: running '
     'the same cell twice applies them twice. For measured targets use face.fit_measured, which is absolute.'},
    {'name': 'chargen.skills', 'doc': 'The shipped skills as plain Python functions (source: /lib/chargen/skills/*.py; '
     'help(fn)). The agent may write its own helpers in /work/helpers.py (import helpers); they last one episode.'},
    {'name': 'ChargenError', 'doc': 'Raised when the scene server refuses a call; the message names the fix.'},
]

# The tool-call FALLBACK (E7 decides): primitives, measures, skills (skill.<name>) and doc.* are called as tools by
# their names (described in cheatsheet_xml.txt, not declared as JSON tools: +14.8K tokens measured); these are declared.
META_XML = [
    {'name': 'render', 'doc': 'Render the current head and show the images.',
     'args': [A('views', 'list[str]', '', ['front', 'left34', 'right34', 'left90', 'right90', 'match:<ref id>', 'close:<part>'], ['front']),
              A('tier', 'enum', '', ['P0', 'P1', 'P2'], 'P1'),
              A('expression', 'str', '', RENDER_EXPR_RANGE, 'neutral')],
     'returns': 'image ids r<n> + images (384x512, 192 image tokens each; close-ups 512x512, 256)',
     'cost': C('render', 'P0 0.2-0.4 s est.; P1 0.6-1.2 s est.; P2 4.05 s measured', 'TIERS', 'estimated'),
     'implementation': I('render.frame + Stage; tiers to build', 'existing', ['render.mhc_tools.t_render_frame'])},
    {'name': 'zoom', 'doc': 'Crop a part of an image already shown (no new render) and show it larger.',
     'args': [A('image', 'str', ''), A('part', 'enum', '', ['eyes', 'eye_left', 'eye_right', 'brows', 'nose', 'mouth', 'ear',
                                                         'hairline', 'parting', 'beard', 'cheek', 'hair_ends'])],
     'returns': 'image id + image (256x256, 64 image tokens)',
     'cost': C('instant', 'estimated < 0.05 s (crop of a stored image)', 'estimated', 'estimated'),
     'implementation': I('to build on measure.face_regions label_map boxes', 'to_build', ['measure.face_regions.label_map'])},
    {'name': 'find', 'doc': 'List assets by kind and text: hair_style, hdri, skin, iris_pattern, makeup_colour, top_colour, '
     'preset, expression.', 'args': [A('kind', 'enum', '', ['hair_style', 'hdri', 'skin', 'iris_pattern', 'makeup_colour',
                                                           'top_colour', 'preset', 'expression']),
                                     A('query', 'str', '', None, '')],
     'returns': 'up to 12 ids with one-line descriptions', 'cost': C('instant', 'estimated < 0.05 s', 'estimated', 'estimated'),
     'implementation': I('to build over hdri_catalogue.json, styles2.json, skin_labels.json, palettes', 'to_build',
                         ['hair.mh_hair2.styles2_json', 'skin.skin_labels.labels_of'])},
    {'name': 'docs', 'doc': 'Full doc of one call or skill: signature, ranges, one-line doc, cost, source of skills.',
     'args': [A('name', 'str', '')], 'returns': 'text', 'cost': C('instant', '< 0.01 s', 'estimated', 'estimated'),
     'implementation': I('generated from api.json + skills library', 'to_build')},
    {'name': 'submit', 'doc': 'Finish: rebuild the character from its document in a fresh process, check it against the '
     'live scene, render the final shots, score.', 'args': [A('note', 'str', '', None, '')],
     'returns': 'rebuild check, shots, end of episode',
     'cost': C('regrow', 'derived 40-60 s: import 6.5-13 s + parts ~10 s + rig 15-17 s (overlapped) + 5 x 4.05 s',
               'derived from pilot medians and E2 timing', 'derived'),
     'implementation': I(SUBMIT_IMPL, 'to_build')},
]

HARNESS = {   # SPEC D1, D9; every limit is an estimate that E4 / E8 replace
    'form': 'CodeAct: persistent Python session + submit (primary; no shell, v3.1); one XML tool call per primitive '
            '(fallback, E7)',
    'no_shell': 'v3.1 (the coordinator\'s ruling on R4): there is no shell and no bash tool. The agent writes Python '
                'cells against the chargen library (CodeAct) only; the harness denies fork and exec, so a shell tool '
                'would not run anyway. Library and skill sources (/lib/chargen) and /task are read, and /work is '
                'written, from Python (help(), open()); v3\'s four-command bash emulator is withdrawn',
    'agent_container': {
        'network': 'none',
        'filesystem': '/lib/chargen (library + skills source), /task (reference images, task text) and /renders (images '
                      'the server rendered this episode, for Image.array) read-only; /work writable: a real directory, '
                      'not a tmpfs, 256 MB with an absolute quota and a 20,000-entry cap (a run stopped for the quota '
                      'loses what it wrote), and not on sys.path in the prototype (whether helpers import from it is '
                      'SPEC S54); nothing else of the box is mounted (v3, rules review 2 fix 9; api.json v3.1)',
        'no_hidden_answers': 'no target state, document, reward data, oracle code or other episode in the container or '
                             'reachable from it; references are the only images of the target',
        'bpy': 'not importable; Blender runs only in the scene server',
        'limits': 'estimated: 2 CPU cores, 4 GB memory, 256 pids, 120 s wall time per cell (renders '
                  'included), 30 min per episode; a cell over its limit is killed and reported, the session restarts '
                  'with the character intact (it lives in the server)',
        'mechanism': 'E4+ decides per host, in this order (SPEC v2 D9; rules review 1 P5): (1) a Vast VM with Docker + '
                     'gVisor (systrap platform): very likely to work, fewer machines; (2) own uid per episode + seccomp + '
                     'Landlock (ABI >= 6 to scope abstract sockets and signals, else SO_PEERCRED behind them) + rlimits '
                     'in a Vast container: host by host, only where the box self-test passes; bubblewrap / nsjail in a '
                     'container: not the plan, because without CAP_SYS_ADMIN Docker\'s default seccomp profile refuses '
                     'mount, unshare, setns and the namespace flags of clone and clone3; the prototype\'s optional bwrap '
                     'mode is fine on hosts where unprivileged user namespaces work',
        'box_self_test': 'fail-closed at every box start: kernel version, Landlock ABI, /proc/self/status Seccomp, '
                         'NoNewPrivs, CapEff, user namespaces; no episode starts if the chosen mechanism\'s checks '
                         'fail. A harness is a rented box, with one-episode mode on, unless CHARGEN_LAPTOP is exactly '
                         '"1" (a root euid or CHARGEN_BOX keeps it a box; CHARGEN_BOX and CHARGEN_ONE_EPISODE count as '
                         'set for any non-empty value other than "0"). On a box it also fails unless the agent '
                         'processes run on a uid other than the harness\'s or one-episode mode is on, and the runner '
                         'starts only if the report says box: true and one_episode_per_container: true (sandbox.py '
                         '--self-test --box) (SPEC S66, rules review 3 item 8 and its verify pass; the default '
                         'inverted by the coordinator, 12 Nov). The box start script exports CHARGEN_BOX_LOCK as one '
                         'fixed absolute path; on a box the self-test fails with a lock path under TMPDIR or a relative '
                         'one, since harness processes with different TMPDIRs would lock different files, and the '
                         'report gives the path (box_lock; S66, round 2 of the follow-up)',
        'per_episode': 'one uid, /work, /task, /renders and one fresh scene-server process per episode; until a uid '
                       'per episode exists, one episode AT A TIME per container (sandbox.py BOX_LOCK, on by default on '
                       'every box, S66; the lock is released at close, so sequential episodes '
                       'are fine); the generator endpoint never runs in the agent\'s server process; targets are built in a separate process with '
                       'its own cache (or every asset pre-warmed), so timing cannot reveal the target (rules review 1 P2)',
        'task_images': 'every /task image re-encoded with only the IHDR, IDAT, IEND and sRGB chunks (Blender\'s text '
                       'chunks predicted hair style 0.34 vs 0.09 majority, rules review 1 P2a); random file names; no '
                       'target or task id in the task text, any path, argv or the environment',
        'secrets': 'environment scrubbed (CONTAINER_API_KEY, /proc/*/environ; /etc/environment on a VM); /proc denied '
                   'except /proc/self; no access to /dev/nvidia*, /dev/shm or /tmp; transcripts redact key patterns '
                   'before storage',
    },
    'scene_server': {
        'process': 'Blender (bpy) in a separate process / container; one Unix socket into the agent container',
        'agent_endpoint': 'only agent calls (primitives, measures, render/show/zoom/find/budget, doc.*); generator-only '
                          'calls (doc.load_face, doc.set_seed) exist only on the generator endpoint',
        'control_endpoint': 'harness only, never mounted in the agent container: begin / end of each cell '
                            '(the transaction), submit (export, fresh replay, scoring hand-off), reset, the episode '
                            'budget; the harness that feeds cells to the kernel sits outside the container and calls it',
        'authoritative': 're-validates every call (names, types, ranges with clamp-and-report, enums, the pixel rule), '
                         'keeps the call log and the character document, enforces the render budget, rolls back the '
                         'character calls of a cell that raised',
        'robustness': 'never raises to the caller and a refused call changes nothing (document, log, budget, images, '
                      'checkpoints); call and argument names <= 64 characters are checked before any nearest-name '
                      'search, which scans a bounded candidate list and lists at most 8 names; one call per message, '
                      'message size cap estimated 64 KB; unexpected exceptions become a refusal and are recorded (each '
                      'is a validation gap; E4 drives them to 0); string checks use re.fullmatch (rules review 1 P12)',
        'wire': 'JSON with size and depth caps, never pickle; the control endpoint is a pathname socket in a 0700 '
                'directory; both endpoints check SO_PEERCRED',
        'transactions': 'agent calls with no open transaction are refused; one agent connection at a time; the harness '
                        'kills the process group of every cell when it ends and calls end(False) on '
                        'any abnormal end (timeout, kill, SystemExit, os._exit); submit stops the kernel before the '
                        'export (rules review 1 P3)',
        'caps': '32 checkpoints, 64 images held, 8 lights, 20 notes per cell (then "and N more")',
        'stale_results': 'images and measure results carry their document version; results from undone cells, undone '
                         'states or discarded branches are refused (training review 1 #3)',
        'catalogues': 'styles, colours, presets and other catalogue names are enums checked for membership (rules review 1 P12)',
    },
    'output': {'max_chars': 4000, 'max_lines': 80, 'images_per_cell': 8,
               'tracebacks': 'trimmed to frames of the agent\'s own code (cells, /work files) plus the message; no '
                             'library frames or paths'},
    'pixel_rule': 'no call takes an image, texture, mask or per-pixel / per-vertex data: arguments are numbers, names '
                  '(<= 64 characters of letters, digits, spaces and _ . : -), booleans, and lists of at most 8 of '
                  'those; image arguments of measures, show and zoom are image ids. The agent may read pixels with '
                  'numpy for its own measurements. The character file has a fixed, small capacity '
                  '(counts.character_file_capacity).',
}

EXTENSIONS_LATER = [
    {'name': 'geometry layer (accessories)', 'what': 'code new mesh / curve / material objects (glasses, earrings, hats) '
     'through a safe subset: create primitives and curves, sweep, bevel, array, mirror, a fixed material node set; '
     'objects live in an accessories collection, parented to head-frame anchors so face edits and expressions carry '
     'them', 'never': 'the head mesh, the rig, the DNA, hair or any existing object',
     'server_checks': 'triangle budget, closed or tagged-open meshes, no self-intersection beyond a tolerance, '
                      'penetration depth into the head below a limit, material from the allowed node set only',
     'licence': 'own code; no asset import', 'status': 'later; not in tier 1'},
]

WORLD = [
    ('stage_setup', 'Cycles settings (128 spp max, adaptive 0.01, denoiser, clamp [0, 10]), device, colour pipeline',
     'tool.stage_setup'),
    ('stage_meter', 'replaced by the analytic incident meter (review 1): EV = log2(G / (0.18 E / pi)) + eps, G = 0.131, '
     'eps ~ N(0, 0.3) clipped +-0.7, stored; replay uses the recorded EV. Mode incident only: auto_face (it erases '
     'skin tone) is refused in coverage and dataset builds (v3.1, rules review 3 item 7); greycard is a check mode',
     'tool.stage_meter'),
    ('look_exposure_rule', 'REMOVED (review 1: it would darken dark faces a second time under an honest meter)',
     'tool.look_exposure_rule'),
    ('look_eye_occlusion', 'lid contact shadow on the eye shell; strengths set only through the generator-only '
     'world.set_eye_occlusion (top 0.8, bottom 0.25 by default; one fix-round arm sets 0.0); re-derived when the eyes '
     'change (material edge)', 'tool.look_eye_occlusion'),
    ('shot_record', 'per shot: recorded EV and eps, face_box, the resolved camera, HDRI files hash, reference_k, stats '
     'sha256 and label, env_version, mask_source, render build, numpy versions and CPU dispatch (v3.4), colour '
     'model, applied kelvin and face_frac, EV clip '
     'flag; written by the generator, the task builder and (v3.1) the agent server for every agent render '
     '(generator-only shot.record); replay sets the EV and the camera from it and never meters or frames again. '
     'v3.3 (REVIEW1 Q1): new code with no inventory id; no tool writes a shot record today (mhc_tools.py:293 is '
     't_stage_meter, whose rig argument is ignored)',
     None),
    ('look_eye_wet', 'tear film', 'tool.look_eye_wet'),
    ('look_bust_match', 'neck/bust colour seam', 'tool.look_bust_match'),
    ('look_skin_dark', 'dark-skin SSS and sheen rules', 'tool.look_skin_dark'),
    ('look_cornea', 'cornea shell (off)', 'tool.look_cornea'),
    ('follow_skin', 'brows, hair and beard ride the skin under expressions', 'expression.mhc_tools.follow_skin'),
    ('collision', 'strands pushed out of the head and body after every op (push_head, relax contact pass)',
     'hair.mh_groom.push_head'),
    ('wrinkle_maps', 'Texture Logic wrinkle/blood-flow maps follow the rig. Masks: today the converter atlas '
     'combined_masks.tga (mh_head.MASK_SOURCE "not for datasets"); Epic\'s exported masks are already in every trial '
     'export (byte-identical, not read: assemble_character.py:172), so the switch needs only the channel-to-region '
     'layout mapping, no Unreal VM (APPROVED, ruling 3). Until the switch: every render record carries mask_source, the '
     'generator refuses a dataset build while mask_source = converter_atlas, and the pilot\'s expression renders are '
     'not for datasets (rules review 1 P9)', 'head.mh_head.wire_animated'),
]
WORLD_PURE = ('every WORLD look is a pure function of the document: restore, then apply (look_skin_dark compounds when '
              'applied twice; scalp mottle is not idempotent alone), or rebuild from scratch (graphics review 1 #6)')


# ================================================================================================ build + validate
def validate(inv_ids_all):
    bad = []
    for p in PRIMS:
        for i in p['implementation']['inventory_ids']:
            if i not in inv_ids_all:
                bad.append((p['name'], i))
    for m in MEAS:
        for i in m[4]:
            if i not in inv_ids_all:
                bad.append(('measure.' + m[0], i))
    for t in TOOLS + META_XML + [x for x in LIBRARY if 'implementation' in x]:
        for i in t['implementation']['inventory_ids']:
            if i not in inv_ids_all:
                bad.append((t['name'], i))
    for w in WORLD:
        if w[2] is not None and w[2] not in inv_ids_all:     # None: new code, no inventory id (v3.3 shot_record)
            bad.append(('world.' + w[0], w[2]))
    names = [p['name'] for p in PRIMS]
    dup = {n for n in names if names.count(n) > 1}
    return bad, dup


def character_capacity():
    """Upper bound on what the canonical character file can hold (SPEC D9 pixel rule): one slot per call and selector
    value (selectors region/part/product/kind with listed values; each face control is one summed delta); numbers =
    float/int arguments + 8 per list[float]; names = enum/str/bool arguments + list[enum] items. env, camera and expr
    are shot settings, not part of the character file."""
    sel_names = ('region', 'part', 'product', 'kind')
    slots = numbers = names = 0
    for p in PRIMS:
        if p['namespace'] in ('env', 'camera', 'expr'):
            continue
        sel = [a for a in p['args'] if a['name'] in sel_names and isinstance(a.get('range'), list)]
        k = 1
        for a in sel:
            k *= len(a['range'])
        rest = [a for a in p['args'] if a not in sel]
        n = sum(1 for a in rest if a['type'] in ('float', 'int')) + 8 * sum(1 for a in rest if a['type'] == 'list[float]')
        m = sum(1 for a in rest if a['type'] in ('enum', 'str', 'bool')) + sum(
            min(8, len(a['range']) if isinstance(a.get('range'), list) else 8) for a in rest if a['type'] == 'list[enum]')
        slots, numbers, names = slots + k, numbers + k * n, names + k * m
    return {'slots': slots, 'numbers': numbers, 'names_or_bools': names,
            'label': 'derived from the primitive table (api_build.character_capacity)'}


def build():
    inv = json.load(open(INV))
    ids = {r['id'] for r in inv['records']}
    bad, dup = validate(ids)
    if bad or dup:
        print('INVALID inventory ids:', bad, 'duplicates:', dup)
        sys.exit(1)
    by_ns = {}
    for p in PRIMS:
        by_ns.setdefault(p['namespace'], 0)
        by_ns[p['namespace']] += 1
    status = {}
    for p in PRIMS:
        s = p['implementation']['status']
        status[s] = status.get(s, 0) + 1
    meas = [{'name': f'measure.{n}', 'doc': d, 'args': a, 'returns': ret, 'status': st, 'inventory_ids': ids_,
             'licence': lic, 'cost': {'seconds': sec, 'label': 'estimated' if 'estimated' in sec else 'measured'},
             'calibration': cal, 'same_on_refs_and_renders': True,
             'printed_as': 'key=value lines with exactly these dict keys (training review 1 #3)'}
            for n, d, a, st, ids_, lic, sec, cal, ret in MEAS]
    tier1 = {}
    for p in PRIMS:
        t = p.get('tier1', 'yes')
        tier1[t] = tier1.get(t, 0) + 1
    api = {
        'version': 'chargen_primitive_api v3.2 draft (SPEC v3.2), 2026-11-11 (design/primitives/api_build.py) + v3.3 '
                   'coordinator edits 2026-11-12 (REVIEW1 rulings; built by api_build.py) + v3.3 fix round '
                   '2026-11-12 (VERIFY1; ruling W-7) + v3.4 2026-11-12 (SPEC v3.4: the coordinator\'s rulings on '
                   'experiments batch 1 and the M0 hand-back; built by api_build.py) + post-E7 queue items e and f '
                   '2026-11-14 (WP1 rulings notes 3 and 5; amendments_post_e7) + proto-gates fix round 1 2026-11-14 '
                   '(amendments_post_e7)',
        'inventory': {'file': 'design/primitives/inventory.json', 'repo_head': inv['meta']['repo_head'],
                      'ids_checked': True},
        'conventions': {
            'call_style': 'Python in the agent session: cg.<ns>.<verb_object>(arg_unit=value), keyword arguments only '
                          '(tool-call fallback: one XML tool call per primitive, cheatsheet_xml.txt)',
            'units': {'_mm': 'millimetre', '_deg': 'degree', '_k / kelvin': 'kelvin', 'ev': 'stop', '_um': 'micrometre',
                      '_cm2': 'per square centimetre', '_w': 'watt', '_m': 'metre', 'share': '0..1'},
            'ranges': 'out-of-range numbers are clamped and the clamp is reported; unknown names are refused with the '
                      'nearest valid names (ChargenError)',
            'partial_updates': 'an optional argument left out keeps its current value (its default if never set)',
            # R1-8 (proto-gates fix round 1): what is built first, then the M1 plan (the real server neither
            # warns on the plan's prior d2 nor scales an edit back: backend.face_note returns None, and no server has
            # scale-back code; the synthetic worlds print their own d2 warnings)
            'face_guards': 'built (14 Nov): the real server refuses a face call whose face fails its checks, and the '
                           'call changes nothing. An edited face of a placed base (a v2.1 start, or a v2 / v2.1 load; '
                           'edits: the fit, mixes and summed deltas) must pass the placed guard '
                           '(scene_server/placed_guard.py, rulings Q2-Q4: the v1 guards; G1 no head edge under 0.25x '
                           'the presets\' minimum; G2 a predicted blink edge ratio of at most 14.85; G3 no more '
                           'eye-region edges under 0.5x and no more flipped triangles than its unedited base), else '
                           '"face: the edited face fails its guards (...); the call changed nothing"; every face is '
                           'also checked for head geometry problems ("face: <problems>; the call changed nothing"). '
                           'The real server prints no guard warning (its face_note is None), and no server scales an '
                           'edit back. The synthetic worlds of make_example.py have no mesh and refuse no face edit on '
                           'these grounds; they print their own d2 warning (Sim2: its 13-feature prior d2 above its '
                           'pool p99 27.7). Planned (M1, not built): after every face edit: joint prior d2 over 23 '
                           'features + 5 eyeball placement numbers under the pool covariance (pool p50/p99/max '
                           '25.4/68.5/105.9, joint.json): warn above 68.5, scale the edit back to 105.9; mixes also '
                           'get a 405-d weight-space d2 under the pool (the fit prior\'s shrunk covariance, '
                           'leave-one-out over the pool, v3_checks/d2_405.json): warn above the pool p99, scale back '
                           'to the pool max; the in-sample values are biased low and unused; rest-mesh quality: REFUSE only beyond the library extremes '
                           '(min edge ratio < 0.014, flipped triangles > 1,076), WARN between those and the old p1 / '
                           'p99 cuts (0.037, 357); lid-eyeball clearance (lid vertices inside the eyeball sphere vs '
                           'the source face) joins the check (graphics review 1 #7, #8; E14 checks both). v3.4 (SPEC '
                           'Y-10, R55): every planned threshold here comes from the L2 pool, whose sampler made '
                           'incoherent faces (eyes at or above the nasion in 67 of 1,200), so all are provisional '
                           'until re-derived from WP4\'s v2 library after its PREREG passes',
            'cells_are_transactions': 'a python cell or script that raises leaves the character unchanged (the server '
                                      'undoes its character calls); Python variables keep their values, but images and '
                                      'measure results made inside the undone cell are refused if used later',
            'pure_slots': 'every call is a slot write in the document: a later call to the same slot replaces it, except '
                          'face deltas, which sum (v3.4: the sum of a feature\'s deltas since the start or fit is '
                          'clamped at apply time to the per-call range, on both servers); remove is a state '
                          'that a later set call in the namespace clears; a region selector "all" is ordered first and '
                          'clears the region slots; the live state is evaluated from the document after every call '
                          '(graphics review 1 #1). adjust_* and env.add_light add; set_* replaces',
            'rerun_note': 'a cell (or XML call batch) identical to the previous one runs again, with a note: its '
                          'face.adjust_* calls moved the face again and its env.add_light calls added lights again '
                          '(N of each), and cg.doc.undo(cells=1) takes the run back. The XML form compares a canonical '
                          'call text (name plus sorted arguments), since it has no source (v3 S19)',
            'weight_basis': {'file': 'frozen/e2_zero_sum_basis_28.npy', 'sha256_raw_le_f64': WEIGHT_BASIS_SHA256,
                             'rule': 'the 405-d face-weight space uses this frozen basis everywhere (e2lib, fit_measured, '
                                     'the scene server, e9 code); never rebuilt by SVD at run time (it rotates with the '
                                     'BLAS kernel); across machines (v3.3, SPEC W-1): W within 1e-9 and e2lib\'s float64 '
                                     'rest within 1e-6 mm; float32 arrays (rest_from_presets\' rest, Blender '
                                     'positions, curves) equal bytes on one box and build, within 2 ulp across '
                                     'machines; anything compared with the DNA-import path within 1e-3 mm (1 '
                                     'micrometre); never by hash (v3 G1; v3_checks/basis_xkernel)'},
            'compare_pairs': 'compare_edit refuses a pair whose camera or light records differ (a light change alone '
                             'reads as a 0.6-4 mm edit, E9R); the camera is resolved once per shot and held through '
                             'face edits (v3 G4); the agent server writes a shot record for every agent render, so the '
                             'records exist to compare (v3.1, graphics review 3)',
            'scene_clamps': 'v3.1 (training review 3): camera.set_white_balance\'s kelvin and camera.set_framing\'s '
                            'face_frac are clamped at shot resolution to what the scene allows (the scene\'s legal '
                            'kelvin interval; each view\'s bust-edge floor in HDRI shots): the document keeps the asked '
                            'value, the result and the render report the applied one, and the shot record holds both. '
                            'Never a refusal, so no cell rolls back and call order does not matter',
            'hdri_ids': 'v3.1 (SPEC S63): env.set_hdri accepts only an id that find(kind="hdri") would offer; any other '
                        'id is refused as unknown, with the nearest offered names',
            'scripts': 'v3.1: no script mode. With no shell there is no `python FILE`: code kept in /work runs only '
                       'inside a cell (import or exec), as part of that cell\'s transaction',
            'hair_guards': 'after a front render (P1 or P2) of a lifted groom (a procedural class or a set_lift call), the '
                           'render result adds one line: measure.hair r_temple, r_ear and crown_h with their percentile '
                           'bin in the class band (hair_check_targets; a warning outside p5-p95), and the hat warning: '
                           + HAT_WARN + '. Warnings only: they never gate data, reward, retries or the oracle',
            'world_looks': WORLD_PURE,
            'the_program': 'the server\'s call log, folded into the character document, is the program, whatever code '
                           'computed the arguments; submit exports it as the canonical character file and replays it',
            'pixel_rule': HARNESS['pixel_rule'],
            'naming_table': 'this file is the one naming table for primitive names (review 1 fix 5); mh_env records use '
                            'these names',
            'v34': {   # v3.4: the coordinator's rulings of 12 Nov on experiments batch 1 and the M0 hand-back (SPEC Y)
                'face_deltas': 'a face delta is bounded per call AND in sum: the summed delta of a feature since '
                               'start_from or fit_measured is clamped at apply time to the per-call range (+-R), and '
                               'reported, on the prototype and the real server alike (SPEC Y-11; the summed rule on '
                               'the real server, the planner\'s reading of ruling 7, is confirmed by the coordinator: '
                               'SPEC Y-16). The absolute pool p1-p99 box of SPEC D2 is not built (R2 ruling (b) of 15 '
                               'Nov 2026); the real server\'s file writes each sum once as face.set_delta (R2 ruling 2)',
                'mix_region': 'refused with "' + MIX_REFUSAL + '" on the real server and in Sim2 after E7; the '
                              'prototype\'s document model keeps the op (SPEC Y-8)',
                'provisional': 'the pool-derived ranges and guards (D4\'s ranges, the Mahalanobis and pool p1-p99 '
                               'boxes, the 28-d and 405-d d2 thresholds, the rest-quality extremes, the fit prior, '
                               'E2\'s anchored control rows, X8\'s G1 references) are provisional until re-derived '
                               'from WP4\'s identity library (SPEC Y-10, R55: the L2 sampler mixes region patches in '
                               'absolute coordinates, and 67 of the 1,200 L2 faces have the eyes at or above the '
                               'nasion; Y-17: the v2 library passed its PREREG and its independent verify on 12 Nov, '
                               'and the re-derivation, jobs_v5 pool_rederive, waits for the v2.1 decision)',
                'eye_controls': 'eye_depth is redesigned to move the eyes and hold the nasion; eye_size gets an '
                                'absolute bound or a lid-clearance guard, never a per-call range; eyeball_size waits '
                                'for the limbus calibration; X8\'s per-call narrowings are dropped (SPEC Y-7, Y-9)',
                'compare': 'compare_edit: chin_height and jaw_width print readings only until jobs_v5 '
                           'beard_aware_stars reports; after a fit the whole-edit '
                           'test is logged with a fit-sized threshold and not printed until jobs_v5 whole_edit_print '
                           'passes, never with the E9R-sum threshold; edit_thresholds_x2b.json is not adopted; '
                           'compare_shape: the pair form for every reference until a light calibration per rig kind '
                           'passes (SPEC Y-4)',
                'shot_record': 'carries numpy\'s version and CPU dispatch for the authority and for Blender\'s bundled '
                               'numpy, beside the Blender build (SPEC Y-3; X1b)',
                'hair': 'set_lift stays procedural-only (X7 failed on b1); the hat share stays a warning; a paired '
                        'refusal only after jobs_v5 hat_paired_dark passes, never on braids, twists, locs or cornrows '
                        'and never on a single image (SPEC Y-2, Y-5)',
                'bust': 'before tier 1 the bust gets longer (its cut edge drops a median 165 mm, at most 184 mm) or a '
                        'garment reaches below the frame; S62\'s framing clamp stays the guard until then (SPEC Y-1; '
                        'X10)',
                'undo_evidence': 'an undo that the task\'s instruction asks for is justified by an \'instructed\' '
                                 'undo_evidence entry the runner writes from the task spec (never from model or user '
                                 'text); exporter.check_undos accepts it for the task kinds on its fixed list (R2: '
                                 'recovery/undo_replace and its clamp variants), in the first assistant turn after the '
                                 'instruction, with exactly one doc.undo and no doc.restore in that turn. R2 (SPEC D7, '
                                 'S59, S73; ruling C4 and the coordinator\'s ruling 1 of 15 Nov): the runner writes '
                                 'every entry, and builders never edit one. Two more kinds are re-derived from the '
                                 'server\'s call log: \'state\' (cleared_deltas above 0 in fit_measured\'s reply, '
                                 'or the N above 0 of a GROW call\'s pinned warning in the logged '
                                 'notes, since no reply gains a key; a replaced or strand-op note that matches no '
                                 'pinned form refuses the record) and \'rule\' (the keep or undo after an uninstructed '
                                 'fit, by the sha-pinned rule FIT-D adopts; refused until then). \'instructed\' and '
                                 '\'measured\' entries are the runner\'s, checked as written: \'measured\' holds '
                                 'target, before, after and repeat_sd (measured_undo\'s op-type rule with k per op; '
                                 'more than 3 repeat sds for fault recoveries). Every doc.restore counts as an undo '
                                 'that needs \'measured\' evidence (C4 names a restore to a pre-fit checkpoint; the '
                                 'log cannot show when a checkpoint was made), and an instructed entry never covers '
                                 'one; keep twins carry kind names outside the list; a rule mismatch stops the build; '
                                 'WP2 makes the exporter change, with tests and a reviewer\'s check, and M4\'s runner '
                                 'writes the entries (SPEC Y-11, Y-16, S59)',
            },
        },
        'cost_classes': COST_CLASSES,
        'render_tiers': TIERS,
        'hair_check_targets': R0_HAIR_BANDS,
        'counts': {'primitives': len(PRIMS), 'by_namespace': by_ns, 'by_status': status, 'tools': len(TOOLS),
                   'library_functions': len(LIBRARY), 'xml_fallback_declared_tools': len(META_XML),
                   'measures': len(MEAS), 'state_calls': len(STATE), 'world_items': len(WORLD), 'tier1': tier1,
                   'character_file_capacity': character_capacity()},
        'tools': TOOLS,
        'library': LIBRARY,
        'harness': HARNESS,
        'meta_tools_xml_fallback': META_XML,
        'extensions_later': EXTENSIONS_LATER,
        'primitives': PRIMS,
        'measures': meas,
        'state': STATE,
        'generator_only': GEN_ONLY,
        'world': [{'name': n, 'what': w, 'inventory_id': i, 'agent_callable': False} for n, w, i in WORLD],
        'reward_side_only': [
            {'name': 'reward.shape_error_mm', 'what': 'face p95 vertex error vs the target rest mesh (privileged; synthetic '
             'targets only); S_shape = clip((e_start - e_final) / S_FIXED, -1, 1), S_FIXED = the median oracle gain of '
             'the training set: 0.90 mm with the pair form, 1.10 mm with the absolute form (training review 2); '
             'targets with oracle gain < 0.5 mm leave the shape term out: 41 % of targets with the pair form, 32.5 % '
             'with the absolute form; w_shape <= 0.2 (serverlib/reward_v2.py). v3.4 (SPEC Y-4): compare_shape uses the '
             'pair form for every reference, so the pair form\'s values apply (S_FIXED 0.90 mm; 41 % left out). R2 '
             '(SPEC D8; ruling C10): S_FIXED will come from a fixed reference fit (always-fit at the server\'s SEs, '
             'code and SEs pinned by sha), floor 0.5 mm, pinned in a reward PREREG, with reward_v3 and the '
             'identity-library recalibration, before R1\'s PREREG fixes the reward version; the shape term is then '
             'signed on every target, or gated only on a target property that no run can change; until then '
             'reward_v2.py keeps the values above'},
            {'name': 'reward.look_delta', 'what': 'dE2000 per region, target vs candidate rendered in one evaluation '
             'shot: for scoring both documents lose every env.* and camera.* call; one evaluation light, one fixed '
             'camera (view, lens, framing, aperture), white balance off and a fixed EV (v3.1, rules review 3 edit 1: '
             'otherwise white balance, tint and EV offset would move S_look without fixing skin, lips or hair)'},
            {'name': 'reward.hair_stats', 'what': 'strand statistics vs the target groom (privileged)'},
            {'name': 'reward.makeup_extra', 'what': 'products the candidate wears that the target does not (privileged; '
             '0.1 each, cap 0.3)'},
            {'name': 'reward.realism', 'what': 'Qwen3.8-27B / Gemma 4 31B 2AFC log-odds vs matched real photos (box only); '
             'log only in tier 1 (the user\'s words, 11 Nov 2026): never selects or filters training data; FFHQ and LFW '
             '"never pick training data" (the user\'s words)'},
        ],
    }
    api['amendments_v3_3'] = [   # v3.3: the coordinator's rulings on REVIEW1
        'skin.set_redness: existing -> to_build; no redness control exists (REVIEW1 Q1, must-fix 11). Counts now '
        'existing %d / buried %d / to_build %d' % (status['existing'], status['buried'], status['to_build']),
        'measure.expression: 52 = _neutral + 51 ARKit names; MediaPipe has no tongueOut (REVIEW1 should-fix 22)',
        'state doc.*: to_build -> existing; implemented in proto/server.py Server._doc (REVIEW1 Q1)',
        'expr.* (7): not built until M6; refused; tier-1 references and render(expression=...) are neutral-only '
        '(coordinator ruling 3, REVIEW1 must-fix 7; SPEC v3.3 scope note)',
        'meta_tools_xml_fallback render: expression is "neutral" only until M6, as cg.render (the hand pass '
        'missed it; added when the edits were ported)',
        'ported 2026-11-12: api_build.py builds every edit above, so a fresh run reproduces api.json, '
        'cheatsheet.txt and cheatsheet_xml.txt byte for byte; neither cheat sheet lists an expr.* call (their '
        'EXPRESSION head says the namespace is not built yet), and proto_build.py\'s expr module line says the '
        'same',
        'fix round 2026-11-12 (VERIFY1; ruling W-7 IN): the 39 face rows mark a dependent dirty when a vertex it reads '
        'changed (exact reuse; the hair-reuse tolerance stays withdrawn; M3/E8 measure the re-place latency); '
        'conventions.weight_basis and face.fit_measured state SPEC W-1\'s tolerance tiers; submit and the XML '
        'submit are new code (to_build, no inventory ids: no submit exists today); world.shot_record is new code with '
        'no inventory id; measure.hair\'s curl class is deferred to M3 and absent until then (ruling Q6); '
        'env.set_hdri\'s notes name people_tagged (mh_env fix 5)',
    ]
    api['amendments_v3_4'] = [   # v3.4: the coordinator's rulings on batch 1 and the M0 hand-back
        'face.adjust_* (36), face.set_delta and conventions.pure_slots: a face delta is bounded per call and in sum '
        '(the sum since start_from or fit_measured within the per-call range on both servers; the real server also '
        'keeps the absolute pool box); both cheat sheets say so (SPEC Y-11)',
        'face.mix_region: pending its region-relative redesign; tier1 "refused with" the canonical text (MIX_REFUSAL), '
        'doc prefixed; both cheat sheets list neither mix_region nor reset_region and say mix_region is refused; the '
        'FACE head drops "region mixes" (SPEC Y-8)',
        'face.adjust_eye_depth / eye_size / eyeball_size / eye_height_in_head / eye_spread: provisional ranges and the '
        'redesign notes (SPEC Y-7, Y-9, Y-10); the 24 features, fit_measured and conventions.face_guards: provisional '
        '(SPEC Y-10, R55)',
        'measure.compare_edit: chin_height and jaw_width readings only (a new verdict value "reading only"); the '
        'whole-edit test after a fit logged with a fit-sized threshold, printed only after whole_edit_print; '
        'measure.compare_shape: the pair form for every reference; reward.shape_error_mm: the pair form\'s values '
        '(SPEC Y-4)',
        'generator-only shot.record: numpy_authority and numpy_blender (version and CPU dispatch); world.shot_record '
        'names them (SPEC Y-3)',
        'hair.set_lift notes and the hat warning (conventions.hair_guards, check_targets): X7 failed, set_lift stays '
        'procedural-only; the hat share stays a warning (SPEC Y-2, Y-5)',
        'conventions.v34 sums these up, plus the bust (SPEC Y-1) and instructed undo evidence (SPEC Y-11)',
        'the coordinator\'s follow-up before VERIFY3 (SPEC Y-16): conventions.v34.face_deltas records the summed rule '
        'as confirmed for both servers, and conventions.v34.undo_evidence names the owners (WP2 after E7; M4\'s '
        'runner)',
        'the VERIFY3 round (SPEC Y-17): conventions.v34.provisional names E2\'s anchored control rows and the '
        're-derivation\'s v2.1 gate; conventions.v34.compare keeps chin and jaw as readings until beard_aware_stars '
        'reports; face.reset_region\'s note: the prototype keeps both ops, so a recorded mix can still be removed '
        'there',
    ]
    api['amendments_post_e7'] = [   # post-E7 queue items e and f: WP1 rulings notes 3 and 5
        'face.fit_measured: returns {ok, moved_mm_p95, quality, cleared_deltas, text}, what the call did to the face '
        'before it, as the real server\'s FaceAuthority.fit_report and Sim2 (proto/fit_reply.py) compute it; '
        'cleared_deltas stays because both compute it (note 5 item 2); prior_d2, guard_scale and note are dropped '
        'and the notes no longer promise a guard-scaling note (note 3 (f))',
        'face.start_from: the pool is the 1,199 v2.1 faces of the pinned start table (L2_0865 held back), not 1,200 L2 '
        'faces; the fit is centred on the start face; returns {ok} '
        '(no server returns pool_size or prior_d2; a pool size would be the table row\'s n)',
        'the FACE heads of both cheat sheets and of cg.face drop "implausible faces are scaled back": no server '
        'scales a face back; a face edit that would break the mesh is refused on the real server',
        # proto-gates fix round 1: R1-1, R1-2, R1-11, R1-N6, R1-N14; R1-7; R1-8
        'face.fit_measured: the returns field holds the real server\'s definition only; the notes say how Sim2\'s '
        'numbers differ (another statistic on its 39 modelled values, not calibrated, tracking the true gain; no '
        'refusal of a fitted face) and add the real server\'s rehearsal counts (helped on 83 of 120 exact and 57 '
        'of 120 noisy targets)',
        'the 36 face.adjust_* calls: returns {ok}, what both servers return (the value is None); applied_mm, clamped, '
        'prior_d2 and quality were listed but no server returns them (a summed-delta clamp is reported in the cell\'s '
        'notes); mix_region\'s returns are unchanged until R2a',
        'conventions.face_guards: says what is built (the real server\'s placed guard G1-G3 and head geometry '
        'refusals; no server scales an edit back; the real server prints no guard warning) before the M1 plan',
    ]
    api['amendments_r2'] = [   # R2: the coordinator's R2 rulings (14-15 Nov 2026; SPEC "R2" marks)
        'env.set_hdri: hdri_id and the notes state the R2 people rule (SPEC S63, G17; TS1\'s reviewed rule): '
        'people_detected from the pinned people_detect.json, fail closed; the interim classes out until the user\'s '
        'look B; an empty pinned user-cleared list; 352 offered (v3.1: 530)',
        'conventions.v34.undo_evidence: four evidence kinds, instructed, state, rule and measured; state and rule are '
        're-derived from the call log (the N of the GROW calls\' pinned notes), instructed and '
        'measured are checked as the runner wrote them; every doc.restore needs measured evidence (SPEC D7, S59, '
        'S73; ruling C4 and the coordinator\'s ruling 1 of 15 Nov)',
        'reward_side_only reward.shape_error_mm: S_FIXED from a fixed reference fit, floor 0.5 mm, pinned in a reward '
        'PREREG with reward_v3; the shape term signed on every target (SPEC D8; ruling C10)',
        # P1: R2 rulings (b), (j) and the coordinator's rulings 2 and 3 of 15 Nov (16:29)
        'face.adjust_* (28 notes: the 24 features and the 4 eye placement controls), face.set_delta, '
        'conventions.pure_slots and conventions.v34.face_deltas: no absolute pool p1-p99 box is built, so none '
        'promises it (ruling (b)); the eye placement notes name the pool p1-p99 only as the source of the range; '
        'amendments_v3_4 keeps the v3.4 wording as history',
        'face.set_delta and the 24 feature notes: the file writes face.set_delta on the real server only; Sim2 keeps '
        'the v3.3 export of every face.adjust_* call and its clamp note (coordinator\'s rulings 2 and 3, 15 Nov)',
        'generator-only doc.load_face: the library argument (identity_v1, identity_v2, identity_v21), which the real '
        'server already needs; every face record names its library, and every result of a v2.1 start carries the '
        'flag "identity_v21 interim (C12)" (ruling (j))',
        # P5: P5 rulings Q2 and Q4 (18:29) and phase 2 Q2 (20:50)
        'eyes.set_iris_melanin, set_iris_pheomelanin and set_iris_scatter: returns {ok}, as every other eye row '
        '(iris_rgb is not returned; P5 ruling Q4)',
        'eyes.set_pupil_diameter: tier1 "not built until M1b"; the real server refuses it with the tier1 text and the '
        'cheat sheets drop it; Sim2 accepts it (X1 expected difference: scene_server/x1_expected/p5.json; P5 ruling '
        'Q2)',
        # P3: R2 rulings, P3 Q23
        'env.add_light returns {ok}: irradiance_at_face is dropped (no server answers it at call time; light '
        'measurement stays on the meter and the shot path: measure.light and the shot record) (P3 Q23)',
    ]
    # Appended here, not in the version literal above, so this hunk does not touch that literal's lines.
    api['version'] += ' + R2 rulings 2026-11-14/15 (SPEC R2 marks; amendments_r2)'
    with open(os.path.join(HERE, 'api.json'), 'w') as f:
        json.dump(api, f, indent=1)
    with open(os.path.join(HERE, 'cheatsheet.txt'), 'w') as f:
        f.write(cheatsheet_code())
    with open(os.path.join(HERE, 'cheatsheet_xml.txt'), 'w') as f:
        f.write(cheatsheet())
    print('api.json:', len(PRIMS), 'primitives', by_ns, status, '| tools', len(TOOLS), '| xml fallback', len(META_XML),
          '| measures', len(MEAS), '| state', len(STATE))


# ================================================================================================ cheat sheet
def rng_txt(a):
    r = a['range']
    if a['name'] == 'seed':
        return ''
    if isinstance(r, list) and len(r) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in r):
        lo, hi = r
        f = (lambda v: str(int(v)) if float(v).is_integer() else f'{v:g}')
        return f'{f(lo)}..{f(hi)}'
    if isinstance(r, list) and r and all(isinstance(x, str) for x in r) and any(x.startswith('Iris') for x in r):
        ir = [x for x in r if x.startswith('Iris')]
        return '|'.join([x for x in r if not x.startswith('Iris')] + [f'{ir[0]}..{ir[-1]}'])
    if isinstance(r, list):
        return '|'.join(str(x) for x in r)
    return ''


def sig(p):
    parts = []
    more = False
    for a in p['args']:
        if a['name'] == 'seed':
            continue
        if str(a.get('note', '')).startswith('advanced'):
            more = True
            continue
        t = rng_txt(a)
        parts.append(f"{a['name']}={t}" if t else a['name'])
    if more:
        parts.append('...')
    return f"{p['name']}({', '.join(parts)})"


STOP = {'of', 'the', 'a', 'an', 'and', 'by', 'to', 'in', 'on', 'at', 'or', 'with', 'for', 'from', 'its', 'one'}


def short(doc, n=72):
    """First sentence of a doc. If it is longer than n, cut at the last clause boundary (' (', ': ', '; ', ', ') at or
    before n, outside parentheses, preferring ' (', ': ', '; ' and never keeping less than half of n; else keep the
    whole sentence. Never cuts mid-clause (v2; training review 1 #3: cheatsheet.txt lines 53 and 161 were cut
    mid-sentence)."""
    d = re.split(r'(?<=[a-z0-9)])\.\s+(?=[A-Z])', doc)[0].rstrip('.')
    if len(d) <= n:
        return d
    strong = weak = None
    depth = 0
    for i, ch in enumerate(d):
        if ch == '(':
            if depth == 0 and 15 <= i <= n:
                strong = i
            depth += 1
        elif ch == ')':
            depth = max(0, depth - 1)
        elif depth == 0 and 15 <= i <= n:
            if d[i:i + 2] in (': ', '; '):
                strong = i
            elif d[i:i + 2] == ', ':
                weak = i
    cut = strong if strong and strong >= n // 2 else (weak if weak and weak >= n // 2 else None)
    return (d[:cut] if cut else d).rstrip(' ,;:')


FACE_GROUPS = [
    ('widths', ['face_width_cheekbones', 'forehead_width', 'midcheek_width', 'jaw_width', 'chin_width']),
    ('lengths', ['face_length', 'forehead_height', 'chin_height', 'philtrum_length', 'nose_length']),
    ('nose', ['nose_width', 'nose_bridge_height', 'nose_tip_projection']),
    ('eyes', ['eye_spacing', 'eye_width', 'eye_height', 'eye_size']),
    ('eye placement', ['eye_height_in_head', 'eye_depth', 'eye_spread', 'eyeball_size']),
    ('mouth', ['mouth_width', 'upper_lip_height', 'lower_lip_height', 'lip_fullness', 'upper_lip_projection']),
    ('profile', ['chin_projection', 'brow_ridge_projection', 'brow_height', 'cheek_projection']),
]
FACE_GENERATOR_ONLY_T1 = ['ear_length', 'ear_protrusion', 'ear_height', 'ear_depth', 'occiput_projection', 'crown_height']
NS_ORDER = ['face', 'eyes', 'skin', 'hair', 'brows', 'lashes', 'beard', 'makeup', 'top', 'expr', 'env', 'camera']
NS_HEADS = {
    'face': 'FACE (order: start_from, fit_measured, deltas; deltas in mm hold the other features and the '
            'eyeball placement; broken meshes refused)',   # v3.4: no mixes; post-E7 (f): no server scales a face back
    'eyes': 'EYES (one material for both eyes)',
    'skin': 'SKIN',
    'hair': 'HAIR (grow first, then ops; ops apply in a fixed order whatever order you call them; a new grow clears '
            'the strand ops and keeps set_colour, set_scalp_shade, set_part_tone, set_fibre_radius, move_hairline, '
            'set_hairline_edge, thin and add_baby_hairs)',
    'brows': 'BROWS', 'lashes': 'LASHES', 'beard': 'BEARD',
    'makeup': 'MAKEUP (colours: find(kind="makeup_colour"))', 'top': 'TOP',
    'expr': 'EXPRESSION: not built yet; every task is neutral, so expr.* calls are refused',   # v3.3
    'env': 'LIGHT (exposure is metered for you; strength 1 = average light)', 'camera': 'CAMERA',
}


def listing(pre, sep):
    """The namespace listing shared by both cheat sheets. pre: call prefix ('' or 'cg.'); sep: ': ' or '  # '."""
    out = []
    w = out.append
    byname = {p['name']: p for p in PRIMS}
    for ns in NS_ORDER:
        head = NS_HEADS[ns]
        if pre and ns == 'makeup':
            head = head.replace('find(', 'cg.find(')
        if pre and ns == 'expr':
            head = head.replace('expr.*', 'cg.expr.*')
        if pre and ns == 'face':
            head = head.replace('measure.compare_shape', 'cg.measure.compare_shape')
        w(head)
        if ns == 'face':
            w(pre + sig(byname['face.start_from']) + sep + short(byname['face.start_from']['doc'], 60))
            if pre:
                w(pre + 'face.fit_measured(**s["fit_args"])' + sep + 'set the face from compare_shape\'s target '
                  'estimates s (absolute; replaces an earlier fit, clears deltas)')
            else:
                w('face.fit_measured(result=<compare_shape result id>)' + sep + 'set the face from that result\'s '
                  'target estimates (absolute; replaces an earlier fit, clears deltas)')
            if pre:
                w(pre + 'face.adjust(nose_width=-1.5, jaw_width=2.0, ...)' + sep + 'several features at once; or '
                  'cg.face.adjust_<feature>(delta_mm=d). Largest |d| per call, and for the sum of a feature\'s deltas '
                  'since the start or fit:')   # v3.4 (SPEC Y-11)
            else:
                w('face.adjust_<feature>(delta_mm=d). Largest |d| per call, and for the sum of a feature\'s deltas '
                  'since the start or fit:')
            for g, names in FACE_GROUPS:
                items = []
                for n in names:
                    a0 = byname[f'face.adjust_{n}']['args'][0]
                    r = a0['range']
                    est = '~' if 'estimated' in a0.get('note', '') else ''
                    items.append(f'{n} {est}{max(abs(r[0]), abs(r[1])):.3g}')
                w(f'  {g}: ' + ', '.join(items))
            # v3.4 (SPEC Y-8, Y-17): mix_region is refused until its region-relative redesign, and where it is
            # refused reset_region has no mix to remove, so neither is listed as a call
            w(pre + 'face.mix_region' + sep + 'refused until its redesign; shape the face with fit_measured and the '
              'deltas')
            continue
        for p in PRIMS:
            if p['namespace'] != ns or p.get('tier1', 'yes') not in ('yes', STORED_OK):
                continue
            s = sig(p)
            s = s.replace("find(kind=\"hair_style\"): 28 stored (mhc_spec) + 3 procedural short classes "
                          "(E3 round 2 programs, e3_styles_r2.json)", 'find')
            w(f"{pre}{s}{sep}{short(p['doc'])}")
    return out


SKILL_NAMES = ('studio_light, shot, hair_style, hairline_for, coily_style, brows_for, beard_style, clean_shaven, '
               'sideburn_blend, makeup_look, top_for, iris_for')


def cheatsheet_code():
    """The agent's system text for the CodeAct harness (SPEC D1): tools, rules, session, then every call as code."""
    out = []
    w = out.append
    w('You build one photoreal head that matches the reference photos, then submit it.')
    w('')
    w('TOOLS')
    w('python(code): run code in your Python session; variables persist. chargen is imported as cg, numpy as np. You '
      'get back what you print, the notes of your calls and the images you pass to cg.show().')
    w('submit(): your call log becomes the character file; it is rebuilt in a fresh process and the final shots are '
      'rendered.')
    w('')
    w('RULES')
    w('- Keyword arguments. Units are in the names: _mm, _deg, _k (kelvin), ev, _um, _cm2 (per cm2), _w, _m; share = '
      '0..1. a|b means one of these strings.')
    w('- Out-of-range numbers are clamped and reported. A wrong name raises ChargenError with the nearest valid names.')
    w('- An optional argument you leave out keeps its current value.')
    w('- adjust_* and env.add_light add; set_* replaces.')
    w('- If a cell raises, none of its calls change the character; your variables keep their values.')
    w('- Calls take numbers and names, never pixels: measure the references, then set parameters.')
    w('- Your call log is the character. Variables and files are not saved; put helpers in /work/helpers.py.')
    w('- Images and measure results remember the state they were made on. Using one from an undone cell or state raises '
      'ChargenError: render and measure again.')
    w('- Compare like with like: a reference and your render of the same view and light, with the same call. To check an '
      'edit, compare_edit two renders of one shot.')
    w('- Renders cost budget (cg.budget()). Full docs: help(cg.hair.part). There is no shell: everything is Python.')
    w('')
    w('SESSION')
    w('cg.refs: the reference images [ref1, ref2, ...]; img.array() -> numpy (H, W, 3) floats for your own measurements')
    w('cg.render(views=["front"], tier="P1") -> images, not shown. views: front left34 right34 left90 right90 '
      'match:<ref> close:<part>. tier (budget per view): P0 grey clay (0.25; measures refuse it), P1 preview (1), '
      'P2 final (4)')
    w('cg.show(*images); cg.zoom(image, part) -> image. parts: eyes eye_left eye_right brows nose mouth ear hairline '
      'parting beard cheek hair_ends')
    w('cg.find(kind, query) -> ids. kinds: hair_style hdri skin iris_pattern makeup_colour top_colour preset expression')
    w('cg.doc.checkpoint(name), cg.doc.restore(name), cg.doc.undo(cells=1), cg.doc.show(domain), '
      'cg.doc.get(call, region=...), cg.doc.export()')
    w(f'Skills: from chargen.skills import hair_style. Shipped: {SKILL_NAMES}. Source: help(hair_style); files in '
      '/lib/chargen/skills/ (read-only)')
    w('')
    out += listing('cg.', '  # ')
    w('')
    w('MEASURES (results are dicts; print() shows key=value lines with the same keys; -> lists the keys)')
    for n, d, a, *_, ret in MEAS:
        w(f"cg.measure.{n}({', '.join(x['name'] for x in a)})  # {short(d, 80)}")
        w(f"  -> {ret}")
    return '\n'.join(out) + '\n'


def cheatsheet():
    """The tool-call FALLBACK (SPEC D1): every primitive, measure, skill and doc.* call is one XML tool call."""
    out = []
    w = out.append
    w('You build one photoreal head that matches the reference photos, then submit it.')
    w('')
    w('TOOLS')
    w('Every call listed below is a tool: call it by its name with keyword arguments, one tool call per call. Calls '
      'that do not depend on each other can go in one turn.')
    w('render(views, tier): render your head and show it. views: front, left34, right34, left90, right90, '
      'match:<ref>, close:<part>. tier (budget per view): P0 grey clay (0.25; measures refuse it), P1 preview (1), '
      'P2 final (4).')
    w('zoom(image, part): enlarge a part of a shown image: eyes, brows, nose, mouth, ear, hairline, parting, beard, '
      'cheek, hair_ends.')
    w('find(kind, query): hair_style, hdri, skin, iris_pattern, makeup_colour, top_colour, preset, expression.')
    w('docs(name): full doc, ranges and cost of a call; source of a skill; docs("skills") lists the skills.')
    w('submit(): rebuild from your parameters, render the final shots, end.')
    w('')
    w('RULES')
    w('- Out-of-range numbers are clamped and reported. Units are in the argument names: _mm, _deg, _k (kelvin), ev, '
      '_um, _cm2 (per cm2), _w, _m; share = 0..1.')
    w('- An optional argument you leave out keeps its current value.')
    w('- adjust_* and env.add_light add; set_* replaces.')
    w('- Measure references and your renders with the SAME call and compare them; never trust one absolute number.')
    w('- Image ids: references ref1, ref2, ...; your renders r1, r2, ...; measure results m1, m2, ...')
    w('- Images and measure results remember the state they were made on; one from an undone state is refused.')
    w('')
    out += listing('', ': ')
    w('')
    w('MEASURES (tools; results are key=value text; -> lists the keys)')
    for n, d, a, *_, ret in MEAS:
        w(f"measure.{n}({', '.join(x['name'] for x in a)}): {short(d, 80)}")
        w(f"  -> {ret}")
    w('')
    w('STATE: doc.checkpoint(name), doc.restore(name), doc.undo(cells=1), doc.show(domain), doc.get(call, region)')
    w(f'SKILLS: skill.<name>(...); docs("skills") lists them. Shipped: {SKILL_NAMES}.')
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    build()
