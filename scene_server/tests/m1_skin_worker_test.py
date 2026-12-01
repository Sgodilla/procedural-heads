"""P6: the skin part on the scene worker (BUILD_PLAN M1 C1-C5; R2 rulings P6 Q8-Q11, Q21, Q27-Q31, O18, R-P1-7;
15 Nov 2026). chargen scene_server.

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_skin_worker_test.py
    M0_BLENDER=1 P6_HEAVY_LOCK=1 P6_WORK=<a folder on D:> [CHARGEN_BLENDER=<blender>] bash <slot script> 1800 \
        ~/venvs/chargen-model/bin/python -I -B scene_server/tests/m1_skin_worker_test.py SkinInBlender
        (the Blender cases; laptop, one heavy-lock hold; a worktree names the main tree's Blender)

Plain Python (no data, no Blender):
  StubGate      the stub template is refused by a worker started without --test-stub; only main()'s --test-stub
                sets the flag, and no production launcher (backend.py, episode.py, r2/drive.py) passes it
  SpecCheck     SPEC_FIELDS['skin'] and spec_problems: every field's type and range, the redness/regions rule, the
                tints list, the upstream keys (ABSENT matches only a part the worker holds none of; None is refused)
  TintWire      tint_wire -> tint_unwire round trip; a changed array, colour, slot, part key or digest is refused
  BuildSpec     skinspec.build_spec on a stand-in library: the fields, the refusals (no table, a region without
                boxes, records out of slot order)
Blender (M0_BLENDER=1, D: mounted, the skin library present; no renders). One process runs the chain directly on the
stub head (this file inside Blender, phase A), a second FRESH process repeats the tinted build (phase B), then a
worker started with --test-stub is driven over its socket:
  B-1  the stub head carries 'DiffuseUV' on all 9 meshes; a head without UVs is refused (SkinBuildError)
  B-2  the chain's steps in looks.STEPS order; mask_source 'none'; the head's material is the skin material
  B-3  C5.1 fresh chain: the same spec built again gives the same material digest and node count
  B-4  tone offset: a different digest and the p6_tone_ node; back at the identity, the first digest and no p6_ node
  B-5  redness (cheeks and nose, from redness_table): p6_red_ nodes; removed, the first digest again
  B-6  tints (O18): the scalp (part tone + mottle), brow and beard records write their attributes with exactly the
       records' float32 values (T-7: foreach_set takes the read-only arrays); the generator's node tags appear
  B-7  Q28 in the chain: a brow record at strength 0 and a beard record with max(w) = 0 add no nodes and no attribute
  B-8  C5.9: built again without records, no tint attribute is left and the material digest is the untinted one
  B-9  C5.17: no orphan image, node group or material after the builds; the image count does not grow
  B-10 R-P1-7: a FRESH Blender with a freshly loaded stub, given the same records, gets the same attribute digests and
       the same material digest as phase A
  B-11 over the socket: materialize face + skin + env + camera (ABSENT hair/brows/beard/top); digests carry tint_attrs
       (all None) and mask_source 'none'; the same specs again build nothing; a stale tint record is refused
       and skin is rebuilt by the next good materialize
Timing: each build's per-step seconds go to the test output (numbers only; Q11 measures before any derived-input
cache). P-2 (the older character generator's own functions against the server chain) is not here: that generator
is not in this repository. Seeds: 20261455 (the skin draw), 20261456 (tint weights); P6 block.
"""
import json
import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
SEED_DRAW, SEED_W = 20261455, 20261456

try:
    import bpy  # noqa: F401
    INSIDE = True
except ImportError:
    INSIDE = False


def tint_fixtures(nv, np, LK, part_keys):
    """Synthetic tint records (no data): scalp with the part tone and mottle, brow, beard; plus the two 'no tint'
    records of Q28 (brow at strength 0, beard with all-zero weights)."""
    rng = np.random.default_rng(SEED_W)

    def w(lo=0.0):
        x = rng.random(nv).astype(np.float32)
        x[x < 0.5] = 0.0
        return np.maximum(x, np.float32(lo))
    scalp = LK.TintRecord('scalp', part_keys['hair'], w(), (0.12, 0.08, 0.05), {'spec_cut': 0.6},
                          part_share=rng.random(nv).astype(np.float32), part_rgb=(0.3, 0.27, 0.25),
                          spec_w=w(), mottle={'cell_mm': 1.1, 'between': 0.8, 'blotch': 0.25, 'blotch_mm': 14.0},
                          nv=nv)
    brow = LK.TintRecord('brow', part_keys['brows'], w(), (0.1, 0.07, 0.05), {'strength': 0.5, 'spec_cut': 0.3},
                         nv=nv)
    beard = LK.TintRecord('beard', part_keys['beard'], w(), (0.2, 0.22, 0.26), {'spec_cut': 0.3}, nv=nv)
    brow0 = LK.TintRecord('brow', part_keys['brows'], w(), (0.1, 0.07, 0.05), {'strength': 0.0, 'spec_cut': 0.3},
                          nv=nv)
    beard0 = LK.TintRecord('beard', part_keys['beard'], np.zeros(nv, np.float32), (0.2, 0.22, 0.26),
                           {'spec_cut': 0.3}, nv=nv)
    return {'tinted': [scalp, brow, beard], 'none': [brow0, beard0]}


PART_KEYS = {'hair': '1' * 64, 'brows': '2' * 64, 'beard': '3' * 64}
EDITS_IN_PICK = ('head_forward_5mm', 'head_back_5mm', 'head_wider_1.3', 'lateral_0.8')


def face_edit(rest, kind, offs, to_blender, np):
    """B-15 / B-11's registered face edits that can move face_albedo's pick (DNA cm rows; the head mesh's rows are
    offs[0]:offs[1]). The DNA axes come from worker.to_blender: Blender x (lateral) and -y (forward)."""
    tb = to_blender(np.eye(3, dtype=np.float32) * 100)
    lat, fwd = int(np.argmax(np.abs(tb[:, 0]))), int(np.argmax(np.abs(tb[:, 1])))
    sgn = -float(np.sign(tb[fwd, 1]))                  # + moves forward (Blender -y)
    r = np.array(rest, np.float32)
    h = slice(offs[0], offs[1])
    if kind == 'head_forward_5mm':
        r[h, fwd] += np.float32(0.5 * sgn)
    elif kind == 'head_back_5mm':
        r[h, fwd] -= np.float32(0.5 * sgn)
    elif kind == 'head_wider_1.3':
        r[h, lat] *= np.float32(1.3)
    elif kind == 'lateral_0.8':
        r[:, lat] *= np.float32(0.8)
    else:
        raise ValueError(kind)
    return r


# ===================================================================================================== inside Blender
if INSIDE:
    import hashlib
    import shutil
    import tempfile
    import time
    import types
    import unittest

    import numpy as np

    sys.path.insert(0, SS)
    import digest as DG  # noqa: E402
    import worker as WK  # noqa: E402
    from prim import looks as LK  # noqa: E402
    from prim import skin as SK  # noqa: E402
    from prim import skin_build as SB  # noqa: E402
    from prim import skinlib as SL  # noqa: E402
    from prim import skinspec as SKS  # noqa: E402

    ARGS = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []

    def arg(name):
        return ARGS[ARGS.index(name) + 1]
    PHASE, REST, OUT, LIB = arg('--phase'), arg('--rest'), arg('--out'), arg('--lib')
    QUICK = '--quick' in ARGS                       # mutant runs: B-3/B-7's 18 + 40 builds are skipped
    WK.module_paths()
    TMP = tempfile.mkdtemp(prefix='p6bl-', dir=os.path.dirname(REST))     # inside the parent's folder (D:), which
    #                                                                      the parent removes even if this child dies
    SCENE = WK.Scene({'device': 'CPU', 'lib': LIB, 'out': TMP, 'raw': TMP, 'test_stub': True})
    with open(REST, 'rb') as f:
        _rest = np.frombuffer(f.read(), '<f4').reshape(-1, 3)
    SCENE.load_template('stub', face_rest=_rest, lib=LIB)
    LIBRARY = SL.Library(os.path.join(LIB, 'skins2k'), sha_fn=WK.file_sha256)
    NV = len(SCENE.head.head.data.vertices)
    FIX = tint_fixtures(NV, np, LK, PART_KEYS)
    INDEX, TONE = SK.skin_draw(SEED_DRAW, 'p6-blender')
    RESULT = {'phase': PHASE, 'seconds': []}

    def slots(**rows):
        out = {('skin.set_texture', ()): {'index': INDEX}, ('skin.set_tone', ()): {'tone': TONE}}
        for k, v in rows.items():
            if k == 'redness':
                for r, s in v.items():
                    out[('skin.set_redness', (('region', r),))] = {'region': r, 'share': s}
            else:
                out[(f'skin.set_{k}', ())] = v
        return out

    def build(records=(), **rows):
        spec = SKS.build_spec(slots(**rows), None, LIBRARY, records,
                              region_table=lambda: SL.redness_table())
        boxes = SL.redness_table()[0] if spec['redness'] else None
        t = time.perf_counter()
        rec = SB.build(SCENE, spec, list(records), LIBRARY, boxes, cid='stub')
        RESULT['seconds'].append({'total': round(time.perf_counter() - t, 3), **rec['seconds']})
        return rec

    def mat():
        return SCENE.head.skin_material

    def mdig():
        return DG.material_digest(WK.describe_material(mat()))

    def tagged(prefix):
        return sorted(n.name for n in mat().node_tree.nodes if n.name.startswith(prefix))

    def attr_values(name):
        at = SCENE.head.head.data.attributes.get(name)
        if at is None:
            return None
        v = np.empty(len(at.data), np.float32)
        at.data.foreach_get('value', v)
        return (at.domain, at.data_type, v)

    SEED_EDITS = 20261461

    def edit_documents():
        """B-3 (S36): 6 rows x 3 values = 18 edits in a seeded random order; document k is the start document plus
        edits 1..k (each edit replaces its row's slot). Returns [(k, rows)] for k = 1..18."""
        rng = np.random.default_rng(SEED_EDITS)
        idx = rng.choice(153, 3, replace=False).tolist()
        edits = [('texture', {'index': i}) for i in idx] + \
            [('tone', {'tone': t}) for t in ('T1_light', 'T2_medium', 'T4_deep')] + \
            [('tone_offset', {'lighter_share': a, 'warmer_share': b}) for a, b in ((0.1, 0.0), (-0.15, 0.1),
                                                                                   (0.0, -0.1))] + \
            [('oiliness', {'share': x}) for x in (0.0, 0.25, 1.0)] + \
            [('redness', {r: x}) for r, x in (('cheeks', 0.3), ('nose', 0.6), ('forehead', 0.15))] + \
            [('detail', {'strength': x}) for x in (0.5, 1.2, 1.5)]
        order = rng.permutation(len(edits)).tolist()
        doc, out = {}, []
        for k, j in enumerate(order, 1):
            row, v = edits[j]
            doc = dict(doc, **{row: dict(doc.get('redness', {}), **v) if row == 'redness' else v})
            out.append((k, dict(doc)))
        return out

    def state_digest():
        return {'material': mdig(), 'attrs': SB.tint_attr_digests(SCENE.head.head)}

    def data_counts():
        return {k: len(getattr(bpy.data, k)) for k in ('images', 'node_groups', 'materials', 'meshes', 'objects')}

    class ChainA(unittest.TestCase):
        """Phase A: the chain on the stub head, in one process (the cases share the scene and run in name order)."""

        def test_b01_uvs_and_refusal(self):
            for name in WK.MESH_NAMES:
                me = SCENE.head.meshes[name].data
                self.assertEqual([u.name for u in me.uv_layers], ['DiffuseUV'], name)
            me = bpy.data.meshes.new('p6_no_uv')
            me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
            ob = bpy.data.objects.new('p6_no_uv', me)
            fake = types.SimpleNamespace(head=types.SimpleNamespace(head=ob))
            with self.assertRaises(SB.SkinBuildError) as cm:
                SB.build(fake, {}, [], LIBRARY)
            self.assertIn('no UV map', str(cm.exception))
            bpy.data.objects.remove(ob)
            bpy.data.meshes.remove(me)

        def test_b02_b03_base_and_fresh_chain(self):
            rec = build()
            self.assertEqual(rec['steps'], list(LK.STEPS))
            self.assertEqual(SCENE.mask_source, 'none')
            self.assertIs(SCENE.head.head.material_slots[0].material, mat())
            self.assertEqual(rec['redness'], [])
            self.assertIsNone(rec['tone_gain'])
            d0, n0 = mdig(), len(mat().node_tree.nodes)
            build()
            self.assertEqual(mdig(), d0)                                       # C5.1: one fresh chain per build
            self.assertEqual(len(mat().node_tree.nodes), n0)
            self.assertEqual(tagged('p6_'), [])
            RESULT['d0'] = d0
            RESULT['images_after_base'] = len(bpy.data.images)

        def test_b04_tone_offset(self):
            build(tone_offset={'lighter_share': 0.1, 'warmer_share': -0.05})
            self.assertNotEqual(mdig(), RESULT['d0'])
            self.assertEqual(tagged(SB.TONE_TAG), [SB.TONE_TAG + 'mul'])
            build(tone_offset={'lighter_share': 0.0, 'warmer_share': 0.0})
            self.assertEqual(mdig(), RESULT['d0'])
            self.assertEqual(tagged('p6_'), [])

        def test_b05_redness(self):
            rec = build(redness={'cheeks': 0.3, 'nose': 0.2, 'chin': 0.0})
            self.assertEqual(rec['redness'], ['cheeks', 'nose'])
            self.assertNotEqual(mdig(), RESULT['d0'])
            names = tagged(SB.RED_TAG)
            self.assertIn(SB.RED_TAG + 'out', names)
            self.assertTrue(any(n.startswith(SB.RED_TAG + 'cheeks1_') for n in names))     # two cheek boxes
            self.assertTrue(any(n.startswith(SB.RED_TAG + 'nose0_') for n in names))
            self.assertFalse(any(n.startswith(SB.RED_TAG + 'chin') for n in names))         # share 0: no node
            build()
            self.assertEqual(mdig(), RESULT['d0'])

        def test_b06_b07_tints(self):
            for r in FIX['tinted']:
                self.assertFalse(r.w.flags.writeable)
            rec = build(FIX['tinted'])
            self.assertEqual([t[1] for t in rec['tints']], ['applied'] * 3)
            for r in FIX['tinted']:
                sl = LK.SLOT[r.slot]
                dom, typ, v = attr_values(sl.attr)
                self.assertEqual((dom, typ), ('POINT', 'FLOAT'))
                self.assertEqual(v.tobytes(), r.w.tobytes(), r.slot)                   # T-7: exactly the record's
                self.assertTrue(tagged(sl.tag), r.slot)
            s = FIX['tinted'][0]
            self.assertEqual(attr_values('mh_scalp_w_part')[2].tobytes(), s.part_share.tobytes())
            self.assertEqual(attr_values('mh_scalp_w_spec')[2].tobytes(), s.spec_w.tobytes())
            got = SB.tint_attr_digests(SCENE.head.head)
            self.assertEqual(sorted(got), sorted(LK.TINT_ATTRS))
            self.assertTrue(all(got[a] for a in LK.TINT_ATTRS))
            want = hashlib.sha256(b'POINT:FLOAT:' + FIX['tinted'][1].w.tobytes()).hexdigest()
            self.assertEqual(got['mh_brow_w'], want)
            RESULT['tinted'] = {'attrs': got, 'material': mdig()}
            n_with = len(mat().node_tree.nodes)
            rec = build(FIX['none'])                                                   # Q28 in the chain
            self.assertEqual([t[1] for t in rec['tints']], ['skipped (the generator\'s rule)'] * 2)
            self.assertEqual(tagged('mh_brow_') + tagged('mh_beard_'), [])
            self.assertIsNone(attr_values('mh_brow_w'))
            self.assertIsNone(attr_values('mh_beard_w'))
            self.assertLess(len(mat().node_tree.nodes), n_with)

        def test_b08_removed_is_never_had(self):
            build(FIX['tinted'])
            build()
            self.assertEqual(SB.tint_attr_digests(SCENE.head.head), {a: None for a in LK.TINT_ATTRS})
            self.assertEqual(mdig(), RESULT['d0'])

        def test_b12_q14b_landmarks(self):
            """Q14 (b) on the stub head: the convention by the nose tip (inside the side
            table's nose box; with y = 1 - v in no skin_labels box, with y = v in 'upper_lip'), the ear landmark inside
            an ears box; the cheek landmark (at the nasolabial fold by construction) is recorded, not asserted: its
            distance from the cheek box in feathers. Names, booleans and that one number only."""
            import mh_head
            L = SCENE.head.landmarks
            ho = SCENE.head.head
            V = mh_head.eval_world_verts(ho)
            uv = np.empty(len(ho.data.loops) * 2, np.float32)
            ho.data.uv_layers['DiffuseUV'].data.foreach_get('uv', uv)
            uv = uv.reshape(-1, 2)
            lv = np.empty(len(ho.data.loops), np.int64)
            ho.data.loops.foreach_get('vertex_index', lv)
            table, _ = SL.redness_table()
            labels = SK.label_regions(SL.LABELS_PY)

            def within(bs, u, v, f=0.0):
                return any(u0 - f <= u <= u1 + f and v0 - f <= v <= v1 + f for (u0, u1, v0, v1) in bs)

            def cheb(bs, u, v):                  # Chebyshev distance from the nearest box (0 inside)
                return min(max(u0 - u, u - u1, v0 - v, v - v1, 0.0) for (u0, u1, v0, v1) in bs)
            RESULT['q14b'] = {}
            got = {}
            for lm, region in (('cheek_key_side', 'cheeks'), ('nose_tip', 'nose'), ('ear_plus_x', 'ears')):
                p = L.get(lm)
                self.assertIsNotNone(p, lm)
                i = int(np.argmin(((V - np.asarray(p)) ** 2).sum(1)))
                uvs = uv[lv == i]
                self.assertGreater(len(uvs), 0, lm)
                u, v = (float(x) for x in uvs[0])
                got[lm] = {
                    'inside': any(within(table[region], float(a), float(b_)) for a, b_ in uvs),
                    'label_regions_y_flipped': sorted(n for n, bs in labels.items()
                                                      if within([SK.uv_box(b) for b in bs], u, v)),
                    'label_regions_unflipped': sorted(n for n, bs in labels.items()
                                                      if within([(b[0], b[1], b[2], b[3]) for b in bs], u, v))}
                if lm == 'cheek_key_side':
                    got[lm]['feathers_from_cheek_box'] = round(cheb(table['cheeks'], u, v) / SK.FEATHER_UV, 1)
                RESULT['q14b'][lm] = got[lm]
            n = got['nose_tip']
            self.assertTrue(n['inside'], 'the nose tip is not inside the nose box (y = 1 - v)')
            self.assertNotIn('upper_lip', n['label_regions_y_flipped'])
            self.assertIn('upper_lip', n['label_regions_unflipped'])       # the other convention reads it as lip
            self.assertTrue(got['ear_plus_x']['inside'], 'the ear landmark is not inside an ears box')

        def test_b13_chain_order(self):
            """B-1 (draft 2 §9.3): the Base Color feed is wrapped in looks.STEPS' order: tone offset, then redness,
            then the bust match, then the scalp, brow and beard tints; each step's node is upstream of the next's."""
            build(FIX['tinted'], tone_offset={'lighter_share': 0.05, 'warmer_share': 0.0}, redness={'cheeks': 0.3})
            nt = mat().node_tree

            def ancestors(names):
                seen, todo = set(), [nt.nodes[n] for n in names]
                while todo:
                    n = todo.pop()
                    for i in n.inputs:
                        for lk in i.links:
                            if lk.from_node.name not in seen:
                                seen.add(lk.from_node.name)
                                todo.append(lk.from_node)
                return seen
            steps = [[SB.TONE_TAG + 'mul'], [SB.RED_TAG + 'out'], tagged('mh_bust_'), ['mh_scalp_mix'],
                     ['mh_brow_mix'], ['mh_beard_mix']]
            self.assertTrue(all(steps), steps)
            for a_, b_ in zip(steps, steps[1:]):
                self.assertTrue(set(a_) & ancestors(b_), f'{a_[0]} is not upstream of {b_[0]}')
            self.assertIn('mh_beard_mix', ancestors(['skin_bsdf']))
            feed = nt.nodes['skin_bsdf'].inputs['Base Color'].links[0].from_node.name
            self.assertEqual(feed, 'mh_beard_mix')                                     # the last wrap feeds the BSDF

        def test_b14_edits_live(self):
            """B-3 live side: documents 1..18 built in order on one scene; B-7: then 40 random rebuilds (stream
            [20261461, 1]) and the bpy.data counts."""
            if QUICK:
                self.skipTest('quick run')
            docs = edit_documents()
            RESULT['edits'] = {}
            for k, rows in docs:
                build(**rows)
                RESULT['edits'][str(k)] = state_digest()
            rng = np.random.default_rng([SEED_EDITS, 1])          # a second stream of the registered seed
            for k in rng.integers(0, len(docs), 40).tolist():
                build(**docs[k][1])
            build(**docs[-1][1])
            RESULT['counts'] = data_counts()
            self.assertEqual(state_digest(), RESULT['edits'][str(len(docs))])

        def test_b15_q11_face_edit(self):
            """Q11 (draft 2 §4): the worker's exact derived-input cache. Same inputs keep the material; new part keys
            on the same record contents keep it; a face edit away from the albedo pick keeps it, and equals a forced
            fresh chain; a face edit inside the pick changes the albedo (the memo's value is the generator's) and
            rebuilds, equal to a forced fresh chain; back to the first face gives the first digests; a material or
            attribute changed outside the chain is never kept. Timings recorded (report-only)."""
            import mh_head
            import mh_render
            ho = SCENE.head.head
            Vw = np.asarray(mh_head.eval_world_verts(ho))
            rest_h = np.asarray(_rest[:WK.OFFS[1]], np.float64)
            col = int(np.argmax([abs(np.corrcoef(rest_h[:, j], Vw[:, 0])[0, 1]) for j in range(3)]))
            self.assertEqual(col, int(np.argmax(np.abs(WK.to_blender(np.eye(3, dtype=np.float32) * 100)[:, 0]))))
            side = np.where(np.abs(Vw[:, 0]) > 0.075)[0]
            self.assertGreater(len(side), 100)
            small = np.array(_rest)
            small[side] += np.float32(0.05)                    # 0.5 mm, on the sides of the head only
            regions = lambda: SL.redness_table()      # noqa: E731
            rows = {'tone_offset': {'lighter_share': 0.05, 'warmer_share': 0.0}, 'redness': {'cheeks': 0.3}}
            spec = SKS.build_spec(slots(**rows), None, LIBRARY, FIX['tinted'], region_table=regions)
            other = tint_fixtures(NV, np, LK, {'hair': '7' * 64, 'brows': '8' * 64, 'beard': '9' * 64})['tinted']
            spec_o = SKS.build_spec(slots(**rows), None, LIBRARY, other, region_table=regions)
            maps = LIBRARY.get(INDEX, TONE).mh_skin_maps()

            def gen_alb():
                L = {k: (None if v is None else np.array(v)) for k, v in SCENE.head.landmarks.items()}
                return mh_render.face_albedo(ho, maps, L)

            def skin(sp=spec, recs=FIX['tinted']):
                return SCENE.build_skin(sp, list(recs))
            q = RESULT['q11'] = {}
            SCENE.skin_last = None
            r = skin()
            q['full'] = r['seconds']
            d1 = state_digest()
            self.assertFalse(r['reused'])
            r = skin()
            q['kept_same'] = r['seconds']
            self.assertTrue(r['reused'])
            self.assertEqual(r['steps'], [])
            self.assertEqual(state_digest(), d1)
            self.assertTrue(skin(spec_o, other)['reused'])                 # new part keys, the same contents
            a0 = gen_alb()
            SCENE.write_face(small)                                         # (i) away from the pick
            self.assertTrue(gen_alb() == a0, 'the edit away from the pick moved the albedo')    # values unprinted
            r = skin()
            q['kept_face_edit'] = r['seconds']
            self.assertTrue(r['reused'])
            d3 = state_digest()
            SCENE.skin_last = None
            r = skin()                                                      # forced: a fresh chain
            self.assertFalse(r['reused'])
            self.assertEqual(state_digest(), d3)
            chosen = None                                                   # (ii) inside the pick: the first
            for kind in EDITS_IN_PICK:                                      # registered edit that moves the albedo
                try:
                    SCENE.write_face(face_edit(_rest, kind, WK.OFFS, WK.to_blender, np))
                except WK.Refusal:
                    continue
                if gen_alb() != a0:
                    chosen = kind
                    break
            RESULT['q11_edit'] = chosen
            self.assertIsNotNone(chosen, 'no registered face edit moved the albedo')
            a2 = gen_alb()
            self.assertTrue(SB.albedo(SCENE, spec, maps) == a2, "the memoised albedo is not the generator's")
            r = skin()
            q['rebuilt_face_edit'] = r['seconds']
            self.assertFalse(r['reused'])
            d4 = state_digest()
            self.assertNotEqual(d4['material'], d3['material'])
            SCENE.skin_last = None
            skin()
            self.assertEqual(state_digest(), d4)
            SCENE.write_face(_rest)                                         # back to the first face
            self.assertTrue(SB.albedo(SCENE, spec, maps) == a0, "the memoised albedo is not the first face's")
            r = skin()
            self.assertFalse(r['reused'])
            self.assertEqual(state_digest(), d1)
            self.assertTrue(skin()['reused'])
            b = SB._bsdf(mat().node_tree)                                   # changed outside the chain: rebuilt
            r0 = float(b.inputs['Roughness'].default_value)
            b.inputs['Roughness'].default_value = r0 - 0.125 if r0 > 0.5 else r0 + 0.125      # inside [0, 1]
            self.assertNotEqual(mdig(), d1['material'])
            self.assertFalse(skin()['reused'])
            self.assertEqual(state_digest(), d1)
            ho.data.attributes.remove(ho.data.attributes[next(a for a in LK.TINT_ATTRS
                                                              if ho.data.attributes.get(a) is not None)])
            self.assertFalse(skin()['reused'])
            self.assertEqual(state_digest(), d1)
            q['memo'] = dict(SB.STATS)
            SCENE.skin_last = None

        def test_b09_purge(self):
            for coll in (bpy.data.images, bpy.data.node_groups, bpy.data.materials):
                self.assertEqual([d.name for d in coll if d.users == 0 and not d.use_fake_user], [])
            self.assertEqual(len(bpy.data.images), RESULT['images_after_base'])

    class ChainB(unittest.TestCase):
        """Phase B (R-P1-7): a fresh Blender, a freshly loaded stub, the same records."""

        def test_b10_fresh_template_load(self):
            build(FIX['tinted'])
            RESULT['tinted'] = {'attrs': SB.tint_attr_digests(SCENE.head.head), 'material': mdig()}
            self.assertTrue(all(RESULT['tinted']['attrs'].values()))

        def test_b14_edits_other_order(self):
            """B-3 other side: the same 18 documents built in REVERSE order in this fresh process (a history-
            dependent chain gives different digests); B-7: the counts after the last one."""
            if QUICK:
                self.skipTest('quick run')
            docs = edit_documents()
            RESULT['edits'] = {}
            for k, rows in reversed(docs):
                build(**rows)
                RESULT['edits'][str(k)] = state_digest()
            build(**docs[-1][1])
            RESULT['counts'] = data_counts()

    if __name__ == '__main__':
        suite = unittest.TestLoader().loadTestsFromTestCase({'A': ChainA, 'B': ChainB}[PHASE])
        res = unittest.TextTestRunner(verbosity=2).run(suite)
        RESULT['ok'] = res.wasSuccessful()
        with open(OUT, 'w') as f:
            json.dump(RESULT, f)
        print('@@P6_CHAIN@@', PHASE, 'ok' if res.wasSuccessful() else 'FAILED', flush=True)
        shutil.rmtree(TMP, ignore_errors=True)
        sys.exit(0 if res.wasSuccessful() else 1)


# ===================================================================================================== plain Python
else:
    import shutil
    import subprocess
    import tempfile
    import types
    import unittest

    import numpy as np

    sys.dont_write_bytecode = True
    for _p in (SS, TESTS):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    sys.path.append(os.path.join(os.path.dirname(SS), 'design', 'primitives', 'serverlib'))   # P4: wb_rule
    import cache as C  # noqa: E402
    import worker as W  # noqa: E402
    from prim import camera as PC  # noqa: E402       (P4: the camera part's spec)
    from prim import looks as LK  # noqa: E402
    from prim import skin as SK  # noqa: E402
    from prim import skinspec as SKS  # noqa: E402

    H = {k: c * 64 for k, c in (('a', 'a'), ('b', 'b'), ('c', 'c'), ('d', 'd'), ('e', 'e'))}

    def good_spec(**over):
        s = {'index': 17, 'tone': 'T3_tan', 'tone_offset': {'lighter_share': 0.0, 'warmer_share': 0.0},
             'oiliness': 0.5, 'detail': 1.0, 'redness': {}, 'set': {'basecolor': H['a'], 'normal': H['b'],
                                                                   'srmf': H['c']},
             'roughness_base': 0.9, 'regions': None, 'tints': []}
        s.update(over)
        return s

    def order(skin, face_key=H['d'], **up):
        sk = dict(skin, part='skin', key=H['e'], up=dict({'face': face_key, 'hair': C.ABSENT, 'brows': C.ABSENT,
                                                          'beard': C.ABSENT, 'top': C.ABSENT}, **up))
        return [('face', {'part': 'face', 'key': face_key, 'up': {}, 'template': 'topo:x', 'rest_sha256': None,
                          'source': None}), ('skin', sk)]

    class StubGate(unittest.TestCase):
        def test_production_cannot_select_the_stub(self):
            w = W.Worker({'lib': '/nonexistent', 'device': 'CPU'})
            with self.assertRaises(W.Refusal) as cm:
                w.op_load_template([], kind='stub')
            self.assertIn('tests only', str(cm.exception))
            with open(W.__file__, encoding='utf-8') as f:
                src = f.read()
            self.assertEqual(src.count("'--test-stub' in args"), 1)
            self.assertEqual(src.count("self.opts.get('test_stub')"), 2)       # op_load_template and Scene
            root = os.path.dirname(SS)
            for rel in ('scene_server/backend.py', 'scene_server/episode.py', 'design/primitives/r2/drive.py'):
                with open(os.path.join(root, rel), encoding='utf-8') as f:
                    t = f.read()
                self.assertNotIn('--test-stub', t, rel)
                self.assertNotIn('test_stub', t, rel)
                self.assertNotIn("'stub'", t, rel)

    class SpecCheck(unittest.TestCase):
        def problem(self, skin, cache=None, **up):
            return W.spec_problems(order(skin, **up), cache or C.PartCache())

        def test_good(self):
            self.assertIsNone(self.problem(good_spec()))
            self.assertIsNone(self.problem(good_spec(redness={'cheeks': 0.2}, regions=H['a'])))
            t = [{'slot': 'scalp', 'part_key': H['a'], 'digest': H['b']},
                 {'slot': 'beard', 'part_key': H['c'], 'digest': H['d']}]
            self.assertIsNone(self.problem(good_spec(tints=t)))

        def test_bad_fields(self):
            for k, v in (('index', 153), ('index', -1), ('index', True), ('index', 17.0), ('tone', 'T5_dark'),
                         ('tone_offset', {'lighter_share': 0.2, 'warmer_share': 0.0}),
                         ('tone_offset', {'lighter_share': 0.0}),
                         ('tone_offset', {'lighter_share': 0.0, 'warmer_share': 0.0, 'x': 1}),
                         ('oiliness', float('nan')), ('oiliness', 1.5), ('detail', 0.4), ('detail', '1.0'),
                         ('redness', {'neck': 0.2}), ('redness', {'cheeks': 0.0}), ('redness', {'cheeks': 0.7}),
                         ('redness', []), ('set', {'basecolor': H['a'], 'normal': H['b']}),
                         ('set', {'basecolor': H['a'], 'normal': H['b'], 'srmf': 'x'}), ('roughness_base', 0.0),
                         ('roughness_base', float('inf')), ('regions', 'abc'),
                         ('tints', [{'slot': 'beard', 'part_key': H['a'], 'digest': H['b']},
                                    {'slot': 'scalp', 'part_key': H['a'], 'digest': H['b']}]),
                         ('tints', [{'slot': 'brow', 'part_key': H['a'], 'digest': H['b']}] * 2),
                         ('tints', [{'slot': 'lash', 'part_key': H['a'], 'digest': H['b']}]),
                         ('tints', [{'slot': 'brow', 'part_key': H['a'].upper(), 'digest': H['b']}]),
                         ('tints', [{'slot': 'brow', 'part_key': H['a']}]), ('tints', None)):
                bad = self.problem(good_spec(**{k: v}))
                self.assertIsNotNone(bad, (k, v))
                self.assertIn(f'spec field {k}', bad, (k, v))
            s = good_spec()
            del s['regions']
            self.assertIn('spec field regions', self.problem(s))
            self.assertIn('unknown spec fields', self.problem(dict(good_spec(), gloss=1)))

        def test_redness_names_its_table(self):
            for sp in (good_spec(redness={'nose': 0.2}), good_spec(regions=H['a'])):
                bad = self.problem(sp)
                self.assertIsNotNone(bad)                       # review NIT 6: an assertion, not a TypeError
                self.assertIn('regions must name', bad)

        def test_upstream_keys(self):
            self.assertIn('not built', self.problem(good_spec(), hair=None))
            self.assertIn('another hair', self.problem(good_spec(), hair=H['a']))     # the worker holds no hair
            pc = C.PartCache()
            pc.begin('hair')
            pc.commit('hair', H['a'])
            self.assertIsNone(self.problem(good_spec(), cache=pc, hair=H['a']))
            self.assertIn('another hair', self.problem(good_spec(), cache=pc))         # ABSENT, but hair is held
            pc.drop('hair')
            self.assertIsNone(self.problem(good_spec(), cache=pc))                     # dropped == never had
            self.assertIn('another face', W.spec_problems([order(good_spec())[1]], C.PartCache()))   # no face held
            sk = dict(order(good_spec())[1][1])
            sk['up'] = {k: v for k, v in sk['up'].items() if k != 'top'}
            self.assertIn('upstream keys must name', W.spec_problems([('skin', sk)], C.PartCache()))

        def test_skin_is_built_by_this_worker(self):
            self.assertIn('skin', W.BUILT)
            self.assertEqual(W.VERSION, 'scene_worker_m0_v7')          # v2 P22, v3 P6, v4 P5, v5 P4, v6 P3, v7 P6b (O3)
            self.assertIs(W.SPEC_FIELDS['skin'], SKS.FIELDS)

    class RenderGuard(unittest.TestCase):
        """Review S4: op_render refuses any held part that is not OK (skin included); M0's parts must be OK; a part
        never built (EMPTY) is fine. Plain Python: the worker's own op with the scene's render replaced."""

        def setUp(self):
            self.raw = tempfile.mkdtemp(prefix='p6rg-', dir=os.environ.get('CHARGEN_SESSION_BASE') or None)
            os.chmod(self.raw, 0o700)
            self.w = W.Worker({'raw': self.raw})
            self.rendered = []
            self.w.scene.render = (lambda tier, v, path, face_key, parts, match=None:     # P4: match (S68)
                                   self.rendered.append((v, parts)) or path)
            for p in C.M0_PARTS:
                self.w.cache.begin(p)
                self.w.cache.commit(p, H['a'])

        def tearDown(self):
            shutil.rmtree(self.raw, ignore_errors=True)

        def render(self):
            return self.w.op_render([], tier='P0', views=['front'])

        def test_held_parts_must_be_ok(self):
            self.render()                                         # skin EMPTY (never built): renders
            self.assertEqual(len(self.rendered), 1)
            self.w.cache.begin('skin')                            # a failed or half-built skin chain
            with self.assertRaises(W.Refusal) as cm:
                self.render()
            self.assertIn('render: part skin is UNKNOWN', str(cm.exception))
            self.assertEqual(len(self.rendered), 1)
            self.w.cache.commit('skin', H['b'])
            self.render()
            self.assertEqual(self.rendered[-1][1].get('skin'), H['b'])
            self.w.cache.drop('skin')                             # removed == never had
            self.render()
            self.assertNotIn('skin', self.rendered[-1][1])

        def test_m0_parts_and_any_held_part(self):
            self.w.cache.drop('env')                              # an M0 part must be OK, EMPTY included
            with self.assertRaises(W.Refusal):
                self.render()
            self.w.cache.begin('env')
            self.w.cache.commit('env', H['a'])
            self.w.cache.begin('eyes')                            # any other held part: OK or EMPTY only
            with self.assertRaises(W.Refusal) as cm:
                self.render()
            self.assertIn('part eyes is UNKNOWN', str(cm.exception))

        def test_a_face_only_materialize_after_skin(self):
            c = self.w.cache                                      # the scenario: face rebuilt, skin not sent
            for p, k in (('face', H['a']), ('skin', H['b'])):
                c.begin(p)
                c.commit(p, k)
            sp = [(p, s) for p, s in C.with_keys({'face': {'template': 'stub:test', 'rest_sha256': H['c']},
                                                    'env': {'rig': 'studio', 'az_offset_deg': 20.0},
                                                    'camera': PC.default_spec()}, absent=())]
            c.materialize(sp, lambda p, s: None)
            with self.assertRaises(W.Refusal) as cm:
                self.render()
            self.assertIn('render: part skin is UNKNOWN', str(cm.exception))

    class TintWire(unittest.TestCase):
        def setUp(self):
            self.recs = tint_fixtures(50, np, LK, PART_KEYS)['tinted']
            self.spec_t = [{'slot': r.slot, 'part_key': r.part_key, 'digest': r.digest()} for r in self.recs]

        def test_round_trip(self):
            metas, blobs, blob_of = SKS.tint_wire(self.recs, first_blob=1)
            self.assertEqual(sorted(blob_of), ['tint:beard:w', 'tint:brow:w', 'tint:scalp:part_share',
                                               'tint:scalp:spec_w', 'tint:scalp:w'])
            self.assertEqual(min(blob_of.values()), 1)
            json.dumps(metas, allow_nan=False)                          # the JSON part is JSON
            back = SKS.tint_unwire(self.spec_t, metas, [b''] + blobs, blob_of, nv=50)
            self.assertEqual(back, self.recs)
            self.assertEqual([r.digest() for r in back], [r.digest() for r in self.recs])
            self.assertEqual(SKS.tint_unwire([], [], [], {}, nv=50), [])

        def test_tampering_is_refused(self):
            metas, blobs, blob_of = SKS.tint_wire(self.recs)
            b2 = list(blobs)
            x = bytearray(b2[blob_of['tint:scalp:w']])
            x[0] ^= 1
            b2[blob_of['tint:scalp:w']] = bytes(x)
            cases = [('stale', self.spec_t, metas, b2, blob_of)]
            m2 = [dict(m) for m in metas]
            m2[1]['rgb'] = [0.1, 0.07, 0.06]
            cases.append(('stale', self.spec_t, m2, blobs, blob_of))
            m3 = [dict(m) for m in metas]
            m3[0]['part_key'] = H['e']
            cases.append(('slot', self.spec_t, m3, blobs, blob_of))
            cases.append(('type', self.spec_t, metas[:2], blobs, blob_of))
            cases.append(('type', self.spec_t, metas, blobs, {k: v for k, v in blob_of.items() if k != 'tint:brow:w'}))
            cases.append(('type', self.spec_t, metas, blobs[:-1], blob_of))
            t2 = [dict(t) for t in self.spec_t]
            t2[2]['digest'] = H['a']
            cases.append(('stale', t2, metas, blobs, blob_of))
            b3 = list(blobs)
            b3[blob_of['tint:beard:w']] = b3[blob_of['tint:beard:w']][:-2]
            cases.append(('type', self.spec_t, metas, b3, blob_of))
            for k, (reason, st, ms, bs, bo) in enumerate(cases):
                with self.assertRaises(LK.TintError, msg=str(k)) as cm:
                    SKS.tint_unwire(st, ms, bs, bo, nv=50)
                self.assertEqual(cm.exception.reason, reason, k)
            with self.assertRaises(LK.TintError):                         # the head's vertex count
                SKS.tint_unwire(self.spec_t, metas, blobs, blob_of, nv=51)

        def test_unknown_input_is_refused(self):
            """Review NIT 11: a record field tint_wire does not write, or a 'tint:' blob name no spec entry has."""
            metas, blobs, blob_of = SKS.tint_wire(self.recs)
            m2 = [dict(m) for m in metas]
            m2[0]['gloss'] = 1.0
            bo = dict(blob_of, **{'tint:top:w': blob_of['tint:brow:w']})
            m3 = [dict(m) for m in metas]
            del m3[2]['mottle']
            for ms, b_of in ((m2, blob_of), (metas, bo), (m3, blob_of)):
                with self.assertRaises(LK.TintError) as cm:
                    SKS.tint_unwire(self.spec_t, ms, blobs, b_of, nv=50)
                self.assertEqual(cm.exception.reason, 'type')
            self.assertEqual(SKS.tint_unwire(self.spec_t, metas, blobs, dict(blob_of, face=0), nv=50), self.recs)

        def test_the_worker_refuses_tints_without_skin(self):
            raw = tempfile.mkdtemp(prefix='p6mt-', dir=os.environ.get('CHARGEN_SESSION_BASE') or None)
            try:
                w = W.Worker({'raw': raw})
                w.scene.head = types.SimpleNamespace()                    # past the template check; nothing built
                no_skin = [s for p, s in C.with_keys({'face': {'template': 'stub:test', 'rest_sha256': None,
                                                                'source': None},
                                                       'env': {'rig': 'studio', 'az_offset_deg': 20.0},
                                                       'camera': PC.default_spec()})]
                for kw in ({'tints': []}, {'blob_of': {'tint:scalp:w': 0}}):
                    try:                                   # any other outcome is a FAIL, not an ERROR
                        w.op_materialize([b'x'], specs=no_skin, **kw)
                    except W.Refusal as e:
                        self.assertIn('tint records are sent only with a skin spec', str(e))
                    except Exception as e:                 # noqa: BLE001
                        self.fail(f'{sorted(kw)}: materialize raised {type(e).__name__}, not the refusal')
                    else:
                        self.fail(f'{sorted(kw)}: materialize took tint input without a skin spec')
                self.assertEqual(C.PartCache().report(), w.cache.report())   # refused before any part
            finally:
                shutil.rmtree(raw, ignore_errors=True)

    class BuildSpec(unittest.TestCase):
        class Lib:
            def get(self, index, tone):
                return types.SimpleNamespace(spec_fields=lambda: {'set': {'basecolor': H['a'], 'normal': H['b'],
                                                                          'srmf': H['c']}, 'roughness_base': 0.9})

        START = {('skin.set_texture', ()): {'index': 17}, ('skin.set_tone', ()): {'tone': 'T3_tan'}}

        def test_fields_and_refusals(self):
            s = SKS.build_spec(self.START, None, self.Lib())
            self.assertEqual(sorted(s), sorted(SKS.FIELDS))
            self.assertTrue(all(SKS.FIELDS[k](v) for k, v in s.items()))
            self.assertIsNone(SKS.spec_problem(s))
            red = {**self.START, ('skin.set_redness', (('region', 'nose'),)): {'region': 'nose', 'share': 0.2}}
            with self.assertRaises(SK.SkinRefused):
                SKS.build_spec(red, None, self.Lib())                     # no table
            with self.assertRaises(SK.SkinRefused) as cm:
                SKS.build_spec(red, None, self.Lib(), region_table=lambda: ({'cheeks': []}, H['d']))
            self.assertIn("'nose' has no UV boxes", str(cm.exception))
            s = SKS.build_spec(red, None, self.Lib(), region_table=lambda: ({'nose': [(0, 1, 0, 1)]}, H['d']))
            self.assertEqual((s['redness'], s['regions']), ({'nose': 0.2}, H['d']))
            recs = tint_fixtures(50, np, LK, PART_KEYS)['tinted']
            s = SKS.build_spec(self.START, None, self.Lib(), recs)
            self.assertEqual([t['slot'] for t in s['tints']], ['scalp', 'brow', 'beard'])
            self.assertTrue(SKS.FIELDS['tints'](s['tints']))
            with self.assertRaises(ValueError):
                SKS.build_spec(self.START, None, self.Lib(), recs[::-1])
            with self.assertRaises(ValueError):
                SKS.build_spec(self.START, None, self.Lib(), [recs[1], recs[1]])
            with self.assertRaises(SK.SkinRefused):
                SKS.build_spec({}, None, self.Lib())                      # Q16: no skin source

    # ------------------------------------------------------------------------------------------------- Blender
    from m0_common import B, BLENDER_OK, TEMPLATE_FACE, data_ok, face_authority  # noqa: E402
    from m0_worker_test import mem_available_gb, slot_free  # noqa: E402

    class Q11Plain(unittest.TestCase):
        """Q11's exact derived-input cache, without Blender: the pick is face_albedo's own statements; the keys
        change with every input the chain reads and with nothing else; the px memo is exact, read-only and scoped."""

        def test_pick_is_face_albedos(self):
            import ast
            from prim import skin_build as SB
            with open(os.path.join(os.path.dirname(SS), 'mh_trial', 'blender', 'mh_render.py')) as f:
                gen = next(n for n in ast.walk(ast.parse(f.read())) if isinstance(n, ast.FunctionDef) and
                           n.name == 'face_albedo')
            with open(os.path.join(SS, 'prim', 'skin_build.py')) as f:
                ours = next(n for n in ast.walk(ast.parse(f.read())) if isinstance(n, ast.FunctionDef) and
                            n.name == 'albedo_pick')
            dump = [ast.dump(x) for x in gen.body]
            first = dump.index(ast.dump(ast.parse('me = head.data').body[0]))
            last = dump.index(ast.dump(ast.parse('if not uvs:\n    return None').body[0]))
            body = ours.body[1:] if isinstance(ours.body[0], ast.Expr) else ours.body          # the docstring
            self.assertEqual(ast.dump(body[0]), ast.dump(ast.parse('import numpy as np').body[0]))
            self.assertEqual([ast.dump(x) for x in body[1:-1]], dump[first:last + 1])
            self.assertEqual(ast.dump(body[-1]), ast.dump(ast.parse('return uvs').body[0]))
            self.assertEqual([a.arg for a in gen.args.args], ['head', 'maps', 'L'])
            self.assertEqual([a.arg for a in ours.args.args], ['head', 'L'])

        def test_record_content(self):
            from prim import skin_build as SB
            a = tint_fixtures(51, np, LK, PART_KEYS)
            b = tint_fixtures(51, np, LK, {'hair': '4' * 64, 'brows': '5' * 64, 'beard': '6' * 64})
            for x, y in zip(a['tinted'] + a['none'], b['tinted'] + b['none']):
                self.assertNotEqual(x.digest(), y.digest())
                self.assertEqual(SB.record_content(x), SB.record_content(y))      # the part key is not read
            sc = a['tinted'][0]
            kw = {'part_share': sc.part_share, 'part_rgb': sc.part_rgb, 'spec_w': sc.spec_w, 'mottle': sc.mottle}
            base = SB.record_content(sc)
            w2 = np.array(sc.w)
            w2[3] += np.float32(0.25)
            changed = [LK.TintRecord('scalp', sc.part_key, w2, sc.rgb, sc.params, nv=51, **kw),
                       LK.TintRecord('scalp', sc.part_key, sc.w, (0.13, 0.08, 0.05), sc.params, nv=51, **kw),
                       LK.TintRecord('scalp', sc.part_key, sc.w, sc.rgb, {'spec_cut': 0.61}, nv=51, **kw),
                       LK.TintRecord('scalp', sc.part_key, sc.w, sc.rgb, sc.params, nv=51,
                                     **dict(kw, mottle=dict(sc.mottle, blotch=0.3))),
                       LK.TintRecord('scalp', sc.part_key, sc.w, sc.rgb, sc.params, nv=51,
                                     **dict(kw, part_rgb=(0.31, 0.27, 0.25))),
                       LK.TintRecord('scalp', sc.part_key, sc.w, sc.rgb, sc.params, nv=51,
                                     **dict(kw, spec_w=np.zeros(51, np.float32))),
                       LK.TintRecord('scalp', sc.part_key, sc.w, sc.rgb, sc.params, nv=51,
                                     **dict(kw, part_share=np.zeros(51, np.float32))),
                       LK.TintRecord('scalp', sc.part_key, sc.w, sc.rgb, sc.params, nv=51, mottle=sc.mottle)]
            got = [SB.record_content(r) for r in changed]
            self.assertNotIn(base, got)
            self.assertEqual(len(set(got)), len(got))
            br = a['tinted'][1]
            self.assertNotEqual(SB.record_content(LK.TintRecord('beard', PART_KEYS['beard'], br.w, br.rgb, br.params,
                                                                nv=51)), SB.record_content(br))     # the slot

        def test_chain_key(self):
            from prim import skin_build as SB
            spec = good_spec(redness={'cheeks': 0.3}, regions=H['d'])
            recs = tint_fixtures(51, np, LK, PART_KEYS)['tinted']
            alb = [0.41, 0.3, 0.25]
            k0 = SB.chain_key(spec, recs, alb)
            self.assertEqual(k0, SB.chain_key(dict(spec), list(recs), list(alb)))
            self.assertEqual(k0, SB.chain_key(dict(spec, part='skin', key=H['e'], up={'face': H['a']},
                                                    tints=[{'slot': 'x'}]), recs, alb))   # not read by the chain
            other = tint_fixtures(51, np, LK, {'hair': '4' * 64, 'brows': '5' * 64, 'beard': '6' * 64})['tinted']
            self.assertEqual(k0, SB.chain_key(spec, other, alb))
            changes = {'index': 18, 'tone': 'T2_medium', 'tone_offset': {'lighter_share': 0.1, 'warmer_share': 0.0},
                       'oiliness': 0.6, 'detail': 1.1, 'redness': {'cheeks': 0.31}, 'regions': H['c'],
                       'set': {'basecolor': H['a'], 'normal': H['b'], 'srmf': H['d']}, 'roughness_base': 0.91}
            self.assertEqual(set(changes), set(SB.CHAIN_FIELDS))
            self.assertEqual(set(SB.CHAIN_FIELDS) | {'tints'}, set(SKS.FIELDS))   # every skin field but the tints
            keys = [SB.chain_key(dict(spec, **{f: v}), recs, alb) for f, v in changes.items()]
            keys += [SB.chain_key(spec, recs, [0.41, 0.3, 0.2501]), SB.chain_key(spec, recs[:2], alb),
                     SB.chain_key(spec, recs[::-1], alb), SB.chain_key(spec, recs, alb, uv_map='UVMap'),
                     SB.chain_key(spec, recs, None)]
            self.assertNotIn(k0, keys)
            self.assertEqual(len(set(keys)), len(keys))
            LK._REGISTERED['makeup'] = lambda scene, spec: None          # an M3 step turns the skip off
            try:
                self.assertIsNone(SB.chain_key(spec, recs, alb))
            finally:
                LK._REGISTERED.pop('makeup', None)
            self.assertEqual(SB.chain_key(spec, recs, alb), k0)

        def test_albedo_key(self):
            from prim import skin_build as SB
            uvs = [(0.5, 0.25), (0.51, 0.26), (0.52, 0.25)]
            k = SB.albedo_key(H['a'], 'sRGB', uvs)
            self.assertEqual(k, SB.albedo_key(H['a'], 'sRGB', [list(x) for x in uvs]))
            for other in (SB.albedo_key(H['b'], 'sRGB', uvs), SB.albedo_key(H['a'], 'Non-Color', uvs),
                          SB.albedo_key(H['a'], 'sRGB', uvs[:2]), SB.albedo_key(H['a'], 'sRGB', uvs[::-1]),
                          SB.albedo_key(H['a'], 'sRGB', [(0.5, 0.25), (0.51, 0.26), (0.52, 0.2500001)])):
                self.assertNotEqual(k, other)

        def test_px_memo(self):
            from prim import skin_build as SB
            d = tempfile.mkdtemp(prefix='p6px-', dir=os.environ.get('CHARGEN_SESSION_BASE') or None)
            try:
                path = os.path.join(d, 'base.png')
                with open(path, 'wb') as f:
                    f.write(b'x' * 64)
                calls = []

                def load_px(p, size=1024, srgb=True):
                    calls.append((p, size, srgb))
                    return np.full((4, 4, 3), float(len(calls)), np.float32)
                mod = types.SimpleNamespace(load_px=load_px)
                SB._PX.clear()
                with SB.px_memo(mod, H['a']):
                    self.assertIsNot(mod.load_px, load_px)
                    a = mod.load_px(path)
                    b = mod.load_px(path)
                    c = mod.load_px(path, 512)
                    e = mod.load_px(path, 1024, False)
                self.assertIs(mod.load_px, load_px)                      # restored
                self.assertEqual(len(calls), 3)
                self.assertIs(a, b)
                self.assertEqual(float(a[0, 0, 0]), 1.0)
                self.assertEqual((float(c[0, 0, 0]), float(e[0, 0, 0])), (2.0, 3.0))
                with self.assertRaises(ValueError):
                    a[0, 0, 0] = 5.0
                with self.assertRaises(ValueError):
                    a.flags.writeable = True
                with SB.px_memo(mod, H['b']):                            # another content sha: a miss
                    mod.load_px(path)
                self.assertEqual(len(calls), 4)
                k0 = SB.px_key(path, 1024, True, H['a'])
                st = os.stat(path)
                with open(path, 'wb') as f:                              # changed in place: same size, new mtime
                    f.write(b'y' * 64)
                os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
                self.assertNotEqual(SB.px_key(path, 1024, True, H['a']), k0)
                with SB.px_memo(mod, H['a']):
                    mod.load_px(path)
                self.assertEqual(len(calls), 5)
                with self.assertRaises(KeyError):
                    with SB.px_memo(mod, H['a']):
                        raise KeyError('inside')
                self.assertIs(mod.load_px, load_px)                      # restored after an exception too
                SB._PX.clear()
                for k in range(SB.PX_KEEP + 1):                          # bounded
                    with SB.px_memo(mod, H['a']):
                        mod.load_px(path, 64 + k)
                self.assertEqual(len(SB._PX), SB.PX_KEEP)
            finally:
                SB._PX.clear()
                shutil.rmtree(d, ignore_errors=True)

    def skin_lib_ok():
        return os.path.isfile(os.path.join(B.MH_LIB, 'skins2k', 'skins_index.json'))

    def laptop_slot():
        """Under a heavy-lock slot script (P6_HEAVY_LOCK=1) the lock and its memory watchdog stand in for the one-
        laptop-Blender rule; memory is still checked. Otherwise m0_worker_test's slot rule."""
        if os.environ.get('P6_HEAVY_LOCK') == '1':
            return (True, '') if mem_available_gb() >= 6.0 else (False, f'MemAvailable {mem_available_gb():.1f} GB')
        return slot_free()

    def template_rest():
        fa = face_authority()
        lf = fa.load('identity_v1', TEMPLATE_FACE)
        ev = fa.evaluate({'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': {}, 'sum': {}})
        return ev

    @unittest.skipUnless(BLENDER_OK and data_ok() and skin_lib_ok(),
                         'needs Blender 5.2.3, the MetaHuman data and its skin library: set M0_BLENDER=1 and '
                         f'$CHARGEN_BLENDER (one Blender at a time), with {B.MH_LIB}/face_model_presets.npz, '
                         f'{B.E2_OUT}/controls_anchored.npz and {B.MH_LIB}/skins2k/skins_index.json present (set '
                         '$CHARGEN_MH_LIB and $CHARGEN_E2_OUT to the folders)')
    class SkinInBlender(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            ok, why = laptop_slot()
            if not ok:
                raise unittest.SkipTest(f'laptop Blender slot busy ({why})')
            work = os.environ.get('P6_WORK')            # the face rest is MetaHuman-derived: on D: (draft 2 §11)
            if work:
                os.makedirs(work, exist_ok=True)
            cls.dir = tempfile.mkdtemp(prefix='p6skin-', dir=work or os.environ.get('CHARGEN_SESSION_BASE') or None)
            os.chmod(cls.dir, 0o700)
            cls.ev = template_rest()
            cls.rest_path = os.path.join(cls.dir, 'rest.f32')
            with open(cls.rest_path, 'wb') as f:
                f.write(cls.ev.rest.tobytes())
            cls.results = {}

        @classmethod
        def tearDownClass(cls):
            shutil.rmtree(cls.dir, ignore_errors=True)

        def phase(self, ph):
            out = os.path.join(self.dir, f'phase_{ph}.json')
            cmd = ['nice', '-n', '19', B.BLENDER, '-b', '--factory-startup', '--offline-mode', '-t', '2',
                   '--python-exit-code', '1', '-P', os.path.abspath(__file__), '--', '--phase', ph,
                   '--rest', self.rest_path, '--out', out, '--lib', B.MH_LIB] + \
                (['--quick'] if os.environ.get('P6_QUICK') == '1' else [])
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500,
                               env=B.worker_environment(os.environ))
            lines = [ln for ln in (r.stderr + '\n' + r.stdout).splitlines()
                     if ' ... ' in ln or ln.startswith(('FAIL', 'ERROR', '@@', 'AssertionError', 'Ran ', 'OK'))]
            print('\n' + '\n'.join(lines)[-6000:], flush=True)
            res = None
            if os.path.isfile(out):
                with open(out) as f:
                    res = json.load(f)
                for s in res.get('seconds', []):
                    print('P6 build seconds', ph, json.dumps(s), flush=True)
            self.assertEqual(r.returncode, 0, r.stderr[-6000:])      # unittest's report (stderr), not the generator's
            self.assertIn(f'@@P6_CHAIN@@ {ph} ok', r.stdout)          # prints (stdout: their records stay unread)
            return res

        def test_1_chain_then_fresh_template(self):
            res, errs = {}, []
            for ph in ('A', 'B'):                       # both phases always run, then the asserts
                try:
                    res[ph] = self.phase(ph)
                except AssertionError as e:
                    errs.append(f'phase {ph}: {str(e)[-3000:]}')
                    p = os.path.join(self.dir, f'phase_{ph}.json')
                    if os.path.isfile(p):
                        with open(p) as f:
                            res[ph] = json.load(f)
            type(self).phase_a = res.get('A')
            self.assertEqual(errs, [])
            a, b = res['A'], res['B']
            self.assertEqual(b['tinted']['attrs'], a['tinted']['attrs'])            # B-10 (R-P1-7)
            self.assertEqual(b['tinted']['material'], a['tinted']['material'])
            if os.environ.get('P6_QUICK') == '1':
                return
            self.assertEqual(sorted(a['edits'], key=int), [str(k) for k in range(1, 19)])
            bad = [k for k in a['edits'] if a['edits'][k] != b['edits'].get(k)]
            self.assertEqual(bad, [], 'B-3: these documents built differently live and in the other order')
            self.assertEqual(a['counts'], b['counts'])                                # B-7

        def test_4_report(self):
            """Prints phase A's Q14 (b) record (names, booleans, one distance) and Q11's timings (after test_1)."""
            res = getattr(type(self), 'phase_a', None)
            if res is None:
                self.skipTest('phase A did not run')
            for lm, r in (res.get('q14b') or {}).items():
                print('Q14b', lm, json.dumps(r), flush=True)
            for k, r in (res.get('q11') or {}).items():
                print('Q11', k, json.dumps(r), flush=True)

        def test_2_socket(self):
            ok, why = laptop_slot()
            if not ok:
                self.skipTest(f'laptop Blender slot busy ({why})')
            from prim import skinlib as SL
            w = B.WorkerClient.start(threads=2, nice=19, extra_args=['--device', 'CPU', '--lib', B.MH_LIB,
                                                                      '--test-stub'])
            try:
                w.call('begin', episode='p6-skin')
                w.call('load_template', blobs=[self.ev.rest.tobytes()], timeout=900.0, kind='stub', blob=0)
                lib = SL.Library(os.path.join(B.MH_LIB, 'skins2k'))
                i, t = SK.skin_draw(SEED_DRAW, 'p6-socket')
                slots = {('skin.set_texture', ()): {'index': i}, ('skin.set_tone', ()): {'tone': t},
                         ('skin.set_oiliness', ()): {'share': 0.7}}
                face = {'template': 'stub', 'rest_sha256': self.ev.key, 'source': None}
                env, cam = {'rig': 'studio', 'az_offset_deg': 20.0}, PC.default_spec()
                absent = ('hair', 'brows', 'beard', 'top')

                def mat(skin, tints=None, extra=()):
                    specs = C.with_keys({'face': face, 'skin': skin, 'env': env, 'camera': cam}, absent=absent)
                    return w.call('materialize', blobs=[self.ev.rest.tobytes()] + list(extra),
                                  specs=[s for _, s in specs], blob_of={'face': 0}, tints=tints or [])
                skin = SKS.build_spec(slots, None, lib)
                out = mat(skin)
                self.assertIn('skin', out['built'])
                self.assertEqual(out['skin']['steps'], list(LK.STEPS))
                print('P6 socket build seconds', json.dumps(out['skin']['seconds']), flush=True)
                d = w.call('digests')
                self.assertEqual(d['tint_attrs'], {a: None for a in LK.TINT_ATTRS})
                self.assertEqual(d['mask_source'], 'none')
                self.assertEqual(mat(skin)['built'], [])                               # the cache holds it
                # Q31: a record written for another hair than the one the worker holds (none: ABSENT) is refused
                rec = tint_fixtures(W.OFFS[1] - W.OFFS[0], np, LK, PART_KEYS)['tinted'][0]     # the head's verts
                metas, blobs, blob_of = SKS.tint_wire([rec], first_blob=1)
                stale = SKS.build_spec(slots, None, lib, [rec])
                specs = C.with_keys({'face': face, 'skin': stale, 'env': env, 'camera': cam}, absent=absent)
                case = 'case s_q31_stale: a tint record for another hair is refused'     # P6b NIT 5: M-13 names it
                with self.assertRaises(B.WorkerRefused, msg=case) as cm:
                    w.call('materialize', blobs=[self.ev.rest.tobytes()] + blobs, specs=[s for _, s in specs],
                           blob_of=dict(blob_of, face=0), tints=metas)
                self.assertIn('stale', str(cm.exception), case)
                again = mat(skin)
                self.assertIn('skin', again['built'])                                  # UNKNOWN, rebuilt
                d2 = w.call('digests')
                self.assertEqual(d2['materials'], d['materials'])                      # the same chain again
                self.assertEqual(d2['tint_attrs'], d['tint_attrs'])
                # Q11 over the socket, timed: a face edit that leaves the head mesh as it was (the teeth rows) keeps
                # the skin; a much smaller face rebuilds it; the first face again gives the first digests
                import hashlib

                def face_mat(rest):
                    blob = np.ascontiguousarray(rest, '<f4').tobytes()
                    f2 = dict(face, rest_sha256=hashlib.sha256(blob).hexdigest())
                    specs = C.with_keys({'face': f2, 'skin': skin, 'env': env, 'camera': cam}, absent=absent)
                    return w.call('materialize', blobs=[blob], specs=[s for _, s in specs], blob_of={'face': 0},
                                  tints=[])
                rest = np.array(self.ev.rest, np.float32)
                teeth = rest.copy()
                teeth[W.OFFS[1]:W.OFFS[2]] += np.float32(0.01)
                out = face_mat(teeth)
                self.assertIn('skin', out['built'])
                self.assertTrue(out['skin']['reused'])
                print('P6 socket Q11 kept', json.dumps({'skin': out['skin']['seconds'], 'all': out['seconds']}),
                      flush=True)
                kind = (getattr(type(self), 'phase_a', None) or {}).get('q11_edit') or EDITS_IN_PICK[0]
                out = face_mat(face_edit(rest, kind, W.OFFS, W.to_blender, np))      # B-15's edit inside the pick
                print('P6 socket Q11 inside-pick edit', json.dumps({'kind': kind, 'reused': out['skin']['reused'],
                                                                    'skin': out['skin']['seconds'],
                                                                    'all': out['seconds']}), flush=True)
                out = face_mat(rest)
                self.assertFalse(out['skin']['reused'])
                d3 = w.call('digests')
                self.assertEqual(d3['materials'], d['materials'])
                self.assertEqual(d3['tint_attrs'], d['tint_attrs'])
            finally:
                w.close()

        def test_5_backend_socket(self):
            """B-16: the backend's own hooks over the socket. A BlenderBackend on the stub template (built by the
            template: face and skin) sends the start document's skin with ABSENT upstream keys and the tint wire; the
            real worker accepts it and builds the whole chain; the same document builds nothing; a changed tone
            rebuilds skin; doc.undo back gives the first digests (materials, tint attributes, mask source). The test
            names skin in built: backend.py never names the test-only template."""
            ok, why = laptop_slot()
            if not ok:
                self.skipTest(f'laptop Blender slot busy ({why})')
            import server as S
            w = B.WorkerClient.start(threads=2, nice=19, extra_args=['--device', 'CPU', '--lib', B.MH_LIB,
                                                                      '--test-stub'])
            try:
                w.call('begin', episode='p6-backend')
                w.call('load_template', blobs=[self.ev.rest.tobytes()], timeout=900.0, kind='stub', blob=0)
                b = B.BlenderBackend(worker=w, face=face_authority(), template={'kind': 'stub', 'id': 'stub:p6'},
                                     built=('face', 'skin'))
                srv = S.Server(b, budget=24)
                b.bind(srv)
                tok = srv.attach('p6')

                def cell(calls):
                    srv.begin('cell', client=tok)
                    out = [srv.handle(n, dict(kw), client=tok) for n, kw in calls]
                    self.assertTrue(all(not (isinstance(r, dict) and 'error' in r) for r in out), out)
                    return srv.end(True)
                i, t = SK.skin_draw(SEED_DRAW, 'p6-backend')
                cell([('skin.set_texture', {'index': i}), ('skin.set_tone', {'tone': t}),
                      ('skin.set_oiliness', {'share': 0.3})])
                out = b.materialize()
                self.assertIn('skin', out['built'])
                self.assertEqual(out['skin']['steps'], list(LK.STEPS))
                d1 = b.digests()
                self.assertEqual(d1['tint_attrs'], {a: None for a in LK.TINT_ATTRS})
                self.assertEqual(d1['mask_source'], 'none')
                self.assertEqual(d1['parts']['skin'], d1['spec_keys']['skin'])
                self.assertEqual(b.materialize()['built'], [])                       # the cache holds it
                other = next(x for x in SK.tones_active() if x != t)
                cell([('skin.set_tone', {'tone': other})])
                out = b.materialize()
                self.assertIn('skin', out['built'])
                d2 = b.digests()
                self.assertNotEqual(d2['spec_keys']['skin'], d1['spec_keys']['skin'])
                self.assertNotEqual(d2['materials'], d1['materials'])
                cell([('doc.undo', {'cells': 1})])
                d3 = b.digests()
                for k in ('spec_keys', 'materials', 'tint_attrs', 'mask_source', 'parts'):
                    self.assertEqual(d3[k], d1[k], k)
                print('P6 backend socket', json.dumps({'built': out['built'], 'skin_s': out['skin']['seconds']}),
                      flush=True)
            finally:
                w.close()

    if __name__ == '__main__':
        unittest.main()
