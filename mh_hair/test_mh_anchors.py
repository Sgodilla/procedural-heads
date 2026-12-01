"""The UV values read off or drawn on a MetaHuman head come from one file you build (mh_anchor_uv_v1.json), never
from the code.

Checks, with no MetaHuman data (the anchor file here is made up: its numbers are not read off or drawn on any head;
the drawn shapes are regular polygons and round numbers):
  * the code holds none of the read-off or drawn names until the file is read, and refuses without the file;
  * mh_topology, hairlib's copy, mh_makeup's regions, mh_beard's regions, e2lib, mh_look's eyes and bust match and
    the redness side-table script read their sets from the file, in the types the code used before;
  * a hand-drawn polygon or place that names a read-off point gets that point;
  * a file without the hand-measured or hand-drawn sets refuses where they are needed and says which are missing;
  * the builder's own rules (joint UV fold and midline, the slit and nose-tip rules) on a small made-up mesh, its
    check of a --drawn file (types, lengths, ranges, names) and how build() puts the drawn sets in the file.

    cd procedural-heads && python3 -I -B mh_hair/test_mh_anchors.py
"""
import copy
import importlib
import json
import math
import os
import sys
import tempfile
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, 'mh_makeup'), os.path.join(ROOT, 'mh_beard'), os.path.join(ROOT, 'mh_look'),
           os.path.join(ROOT, 'design', 'primitives', 'e2_face'), os.path.join(ROOT, 'scene_server')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_mh_anchors as bma  # noqa: E402
import mh_beard_regions as br  # noqa: E402
import mh_body_match as mbm  # noqa: E402
import mh_eyes as me  # noqa: E402
import mh_topology as mt  # noqa: E402
import redness_regions as rr  # noqa: E402
from hairlib import topology as ht  # noqa: E402

READ_OFF = ('LMK_UV', 'BROW_ROW1_UV', 'BROW_ROW2_UV', 'HAIRLINE_UV')


def ring(cu, cv, r, n):
    """A regular n-gon of radius r round (cu, cv), 4 places: a made-up drawing, not a head's."""
    return [[round(cu + r * math.cos(2 * math.pi * k / n), 4), round(cv + r * math.sin(2 * math.pi * k / n), 4)]
            for k in range(n)]


def made_up_drawn():
    """A complete --drawn document with made-up shapes: regular polygons and round numbers."""
    regions = {r: ring(0.6 + 0.05 * i, 0.2 + 0.1 * i, 0.05, 20 if r == 'neck' else 8)
               for i, r in enumerate(br.REGION_NAMES)}
    regions['sideburns'].insert(1, 'hairline:sideburn_front')
    hl = [f'hairline:{n}' for n in bma.HAIRLINE[:7]]
    face = hl + ring(0.7, 0.45, 0.1, 3) + [['u:lmk:jawline_6', 0.35], ['u:lmk:jawline_4', 0.33], [0.6, 0.3],
                                         ['u:lmk:jawline_1', 0.3], [0.5, 0.3]]
    return {
        'BEARD_REGIONS_UV': regions,
        'BEARD_EXCLUDE_UV': {'lips': ring(0.75, 0.25, 0.05, 6)},
        'BEARD_BARE_UV': {n: 'lmk:nose_tip' if n == 'nose_tip' else [0.55 + 0.05 * i, 0.5]
                          for i, n in enumerate(br.BARE_NAMES)},
        'BEARD_BOXES_UV': {'vertex': [0.9, 0.1, 0.7], 'lower_face': [0.8, 0.2, 0.6], 'skin': [0.85, 0.15, 0.65],
                           'skin_cut': [0.7, 0.55]},
        'MAKEUP_WIN_UV': {'mouth': [0.35, 0.65, 0.3, 0.5], 'eye_L': [0.55, 0.75, 0.55, 0.7],
                          'eye_R': [0.25, 0.45, 0.55, 0.7], 'brow': [0.3, 0.7, 0.65, 0.75],
                          'face': [0.1, 0.9, 0.2, 0.9]},
        'MAKEUP_DRAWN_UV': {
            'face_poly': face, 'jaw_line': ring(0.65, 0.35, 0.05, 2) + [['u:lmk:jawline_4', 0.33]],
            'face_fade_v': [0.25, 0.75], 't_zone_top': [0.5, 0.75], 'forehead': [0.5, 0.85],
            'nose_bridge': [[0.5, 0.7], [0.5, 0.6]], 'nose_tip': 'lmk:nose_tip', 'nose_sides': ring(0.55, 0.6, 0.05, 4),
            'cheek_hollow': ring(0.75, 0.5, 0.05, 3), 'temple': [0.75, 0.75], 'bronzer_temple': [0.7, 0.75],
            'bronzer_cheek': ring(0.7, 0.6, 0.05, 3), 'around_nose': [0.55, 0.5], 'wing_offset': [0.05, 0.05],
            'outer_v_du': -0.01, 'inner_corner_du': -0.01},
        'EYE_UV': {'iris_radius': 0.2, 'pupil_radius': 0.05, 'limbal_min_to_edge': 1.1, 'pupil_fallback': 0.06,
                   'inner_zone_max': 0.1, 'limbal_search': [0.1, 0.2], 'iris_window': [0.15, 0.25],
                   'cornea_iris_radius': 0.21, 'dark_disk_radius': 0.19, 'dark_disk_soft': 0.02},
        'BUST_UV': {'seam_v': 0.2, 'columns': [0.45, 0.55], 'columns_span': [0.3, 0.7], 'jaw_v': [0.25, 0.35],
                    'face_boxes': [[0.15, 0.3, 0.45, 0.5], [0.7, 0.85, 0.45, 0.5], [0.45, 0.55, 0.8, 0.9]]},
        'SKIN_BANDS': {'eyes_y': [0.3, 0.4], 'lips': [0.45, 0.65, 0.5, 0.6]},
    }


def made_up_sets():
    """A complete anchor document with made-up values: points on a 0.05 grid of the left half (distinct per point)."""
    grid = iter([[round(0.5 + 0.05 * (k % 9), 2), round(0.1 + 0.05 * (k // 9 % 17), 2)] for k in range(9 * 17)])

    def p():
        return next(grid)
    sets = {
        'BEARD_ANCHOR_UV': {n: p() for n, _ in br.ANCHOR_JOINTS},
        'BROW_ROW1_UV': [p() for _ in range(5)], 'BROW_ROW2_UV': [p() for _ in range(5)],
        'HAIRLINE_UV': [[n] + p() for n in bma.HAIRLINE],
        'LMK_UV': {n: p() for n, _ in bma.LMK_UV},
        'MAKEUP_LMK': {n: p() for n, _ in bma.MAKEUP_LMK},
        'MAKEUP_SCALARS': {'MM_U': 100.0, 'MM_V': 200.0, 'MOUTH_V': 0.25, 'EYE_V': 0.75, 'EYE_U': [0.6, 0.9]},
        'MAKEUP_RING_MM': {k: [float(i) for i in range(33)] for k in ('EYE_UP_MM', 'EYE_LO_MM', 'LIP_UP_MM',
                                                                         'LIP_LO_MM')},
        'HAIRLINE_SCALE_M_PER_UV': 0.25}
    drawn, missing = bma.check_drawn(made_up_drawn())
    assert not missing, missing
    sets.update(drawn)
    return sets


class AnchorFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_env = os.environ.get(mt.ANCHORS_ENV)
        self.sets = made_up_sets()
        self.path = os.path.join(self.tmp.name, mt.ANCHORS_FILE)
        self.write(self.sets)
        os.environ[mt.ANCHORS_ENV] = self.tmp.name
        self.clear()

    def tearDown(self):
        if self.old_env is None:
            os.environ.pop(mt.ANCHORS_ENV, None)
        else:
            os.environ[mt.ANCHORS_ENV] = self.old_env
        self.clear()
        self.tmp.cleanup()

    @staticmethod
    def clear():
        mt._ANCHORS.clear()
        ht._ANCHORS.clear()

    def write(self, sets, missing=()):
        with open(self.path, 'w') as f:
            json.dump({'format': 'mh_anchor_uv_v1', 'sets': sets, 'missing': list(missing)}, f)
        self.clear()

    def fresh_regions(self):
        """mh_makeup's regions as a new import (a reload keeps the names an earlier load put in)."""
        sys.modules.pop('mh_regions', None)
        return importlib.import_module('mh_regions')

    def test_no_read_off_name_is_held_in_the_code(self):
        for k in READ_OFF:
            self.assertNotIn(k, vars(mt), k)
        mr = self.fresh_regions()
        for k in ('LMK', 'WIN', 'FACE_POLY_DRAWN', 'JAW_LINE_DRAWN', 'PLACES'):
            self.assertNotIn(k, vars(mr), k)
        self.assertFalse(hasattr(br, 'ANCHOR_UV'))
        for mod, names in ((br, ('REGIONS_UV', 'EXCLUDE_UV', 'BARE_UV')), (rr, ('EYE_Y', 'LIPS')),
                           (me, ('IRIS_RADIUS_UV', 'PUPIL_RADIUS_UV', 'LIMBAL_MIN_TO_EDGE')),
                           (mbm, ('DEFAULTS', 'FACE_BOXES'))):
            for k in names:
                self.assertNotIn(k, vars(mod), (mod.__name__, k))
        for k in ('seam_v', 'columns', 'columns_span', 'jaw_v'):
            self.assertEqual(mbm.BASE_DEFAULTS[k], f'anchor:{k}')

    def test_without_the_file_every_use_refuses_with_the_script_to_run(self):
        os.environ[mt.ANCHORS_ENV] = os.path.join(self.tmp.name, 'nowhere')
        self.clear()
        px = np.full((64, 64, 3), 0.5)
        checks = [lambda: mt.LMK_UV, lambda: mt.anchor_set('MAKEUP_LMK'), br.anchor_uv,
                  lambda: self.fresh_regions().LMK, lambda: self.fresh_regions().WIN, lambda: br.REGIONS_UV,
                  br.bare_uv, br.boxes_uv, lambda: me.IRIS_RADIUS_UV, lambda: me.analyse_map(px),
                  lambda: me.iris_stats(px), lambda: mbm.DEFAULTS, lambda: mbm.FACE_BOXES,
                  lambda: mbm.gain_for(px), rr.bands, lambda: rr.LIPS]
        for fn in checks:
            with self.assertRaises(FileNotFoundError) as cm:
                fn()
            msg = str(cm.exception)
            self.assertIn('not built', msg)
            self.assertIn('mh_hair/build_mh_anchors.py', msg)
            self.assertIn('own MetaHuman access', msg)

    def test_the_env_names_the_file_or_its_folder(self):
        self.assertEqual(mt.anchors_path(), self.path)
        os.environ[mt.ANCHORS_ENV] = '/x/y/other.json'
        self.assertEqual(mt.anchors_path(), '/x/y/other.json')

    def test_topology_sets_in_their_types(self):
        s = self.sets
        self.assertEqual(mt.LMK_UV, {k: tuple(v) for k, v in s['LMK_UV'].items()})
        self.assertEqual(mt.BROW_ROW2_UV, tuple(tuple(p) for p in s['BROW_ROW2_UV']))
        self.assertEqual(mt.HAIRLINE_UV, tuple(tuple(r) for r in s['HAIRLINE_UV']))
        self.assertEqual(mt._anchor('HAIRLINE_SCALE_M_PER_UV'), 0.25)

    def test_hairlib_reads_the_same_file(self):
        self.assertEqual(ht.BROW_ROW1_UV, mt.BROW_ROW1_UV)
        self.assertEqual(ht.HAIRLINE_UV, mt.HAIRLINE_UV)

    def test_makeup_regions_load_on_first_use(self):
        mr = self.fresh_regions()
        s = self.sets
        self.assertEqual(mr.MM_U, 100.0)
        self.assertEqual(mr.EYE_U, (0.6, 0.9))
        self.assertEqual(mr.EYE_UP_MM, tuple(float(i) for i in range(33)))
        self.assertEqual(mr.LMK, {k: tuple(v) for k, v in s['MAKEUP_LMK'].items()})
        self.assertEqual(list(mr.LMK), [n for n, _ in bma.MAKEUP_LMK])
        hl = {r[0]: (r[1], r[2]) for r in s['HAIRLINE_UV']}
        d = s['MAKEUP_DRAWN_UV']
        self.assertEqual(mr.FACE_POLY[0], hl['front_mid'])
        self.assertEqual(mr.FACE_POLY[6], hl['sideburn_bottom_f'])
        self.assertEqual(mr.FACE_POLY[7], tuple(d['face_poly'][7]))
        self.assertEqual(mr.FACE_POLY[10], (s['MAKEUP_LMK']['jawline_6'][0], d['face_poly'][10][1]))
        self.assertEqual(mr.FACE_POLY_DRAWN[10], ('u:lmk:jawline_6', d['face_poly'][10][1]))
        self.assertEqual(mr.JAW_LINE[2], (s['MAKEUP_LMK']['jawline_4'][0], d['jaw_line'][2][1]))
        self.assertEqual(len(mr.DEFINITION), 8)

    def test_makeup_windows_and_places(self):
        mr = self.fresh_regions()
        d = self.sets['MAKEUP_DRAWN_UV']
        self.assertEqual(mr.WIN, {k: tuple(v) for k, v in self.sets['MAKEUP_WIN_UV'].items()})
        self.assertEqual(list(mr.WIN), list(mr.WIN_NAMES))
        P = mr.PLACES
        self.assertEqual(set(P), set(bma.DRAWN['MAKEUP_DRAWN_UV']) - {'face_poly', 'jaw_line'})
        self.assertEqual(P['nose_tip'], tuple(self.sets['MAKEUP_LMK']['nose_tip']))       # a named point
        self.assertEqual(P['nose_bridge'], tuple(tuple(p) for p in d['nose_bridge']))
        self.assertEqual(P['forehead'], tuple(d['forehead']))
        self.assertEqual(P['face_fade_v'], tuple(d['face_fade_v']))
        self.assertEqual(P['outer_v_du'], -0.01)
        self.assertIsInstance(P['wing_offset'][0], float)

    def test_a_changed_point_changes_the_makeup_cache_name(self):
        d0 = self.fresh_regions().DEFINITION
        self.sets['MAKEUP_LMK']['masseter'][1] += 0.0001
        self.write(self.sets)
        d1 = self.fresh_regions().DEFINITION
        self.assertNotEqual(d1, d0)
        self.sets['MAKEUP_WIN_UV']['brow'][3] += 0.01
        self.write(self.sets)
        self.assertNotEqual(self.fresh_regions().DEFINITION, d1)

    def test_beard_anchors_and_the_named_sideburn_point(self):
        rows = br.anchor_uv()
        self.assertEqual([(n, e) for n, _, _, e in rows], list(br.ANCHOR_JOINTS))
        self.assertEqual({n: [u, v] for n, u, v, _ in rows}, self.sets['BEARD_ANCHOR_UV'])
        side = br.resolve_points(br.REGIONS_UV['sideburns'])
        hl = {r[0]: (r[1], r[2]) for r in self.sets['HAIRLINE_UV']}
        self.assertEqual(side[1], hl['sideburn_front'])
        self.assertIn('hairline:sideburn_front', br.REGIONS_UV['sideburns'])
        self.assertEqual(br.bare_uv()['nose_tip'], tuple(self.sets['LMK_UV']['nose_tip']))

    def test_beard_drawn_sets_in_their_types(self):
        d = self.sets
        R = br.REGIONS_UV
        self.assertEqual(list(R), list(br.REGION_NAMES))
        self.assertEqual(R['neck'], tuple(tuple(p) for p in d['BEARD_REGIONS_UV']['neck']))
        self.assertEqual(br.EXCLUDE_UV, {'lips': tuple(tuple(p) for p in d['BEARD_EXCLUDE_UV']['lips'])})
        self.assertEqual(list(br.BARE_UV), list(br.BARE_NAMES))
        self.assertEqual(br.BARE_UV['ear'], tuple(d['BEARD_BARE_UV']['ear']))
        self.assertEqual(br.boxes_uv(), {k: tuple(v) for k, v in d['BEARD_BOXES_UV'].items()})

    def test_beard_boxes_select_the_triangles(self):
        topo, V = grid(20)
        rg = br.Regions.__new__(br.Regions)                       # the box helpers read topo only
        rg.topo = topo
        c = br.mirror_u(topo.TUV.mean(1))
        got = rg.lower_face_tris()
        self.assertEqual(got.tolist(), np.nonzero((c[:, 0] < 0.8) & (c[:, 1] > 0.2) & (c[:, 1] < 0.6))[0].tolist())
        skin = rg.skin_tris()
        cut = (c[:, 1] > 0.55) & (c[:, 0] < 0.7)
        want = (c[:, 0] < 0.85) & (c[:, 1] > 0.15) & (c[:, 1] < 0.65) & ~cut
        self.assertEqual(skin.tolist(), np.nonzero(want)[0].tolist())
        self.assertGreater(len(got), 0)

    def test_e2_landmarks_come_from_the_named_sets(self):
        import e2lib
        mid, side = e2lib.landmark_places()
        self.assertEqual(mid['nasion'], tuple(self.sets['MAKEUP_LMK']['nose_bridge']))
        self.assertEqual(side['brow_mid'], tuple(self.sets['BROW_ROW2_UV'][2]))
        self.assertEqual(side['pre_ear'], tuple(self.sets['LMK_UV']['pre_ear_L']))
        self.assertEqual(set(mid), set(e2lib.LMK_MID_FROM))

    def test_eye_layout_values(self):
        self.assertEqual((me.IRIS_RADIUS_UV, me.PUPIL_RADIUS_UV, me.LIMBAL_MIN_TO_EDGE), (0.2, 0.05, 1.1))
        # no dark centre, no limbal ring; big enough that every radius bin of the analysis holds texels (an empty
        # bin reads as dark)
        flat = np.full((1024, 1024, 3), 0.5)
        an = me.analyse_map(flat)
        self.assertEqual((an['pupil_radius_uv'], an['iris_radius_uv'], an['edge_method']),
                         (0.06, 0.2, 'layout_default'))
        h = 256
        yy, xx = np.mgrid[0:h, 0:h]
        r = np.hypot((xx + 0.5) / h - 0.5, (yy + 0.5) / h - 0.5)
        ringed = np.where((r > 0.165) & (r < 0.175), 0.1, np.where(r < 0.04, 0.0, 0.5))[..., None] * np.ones(3)
        an = me.analyse_map(ringed)                                   # a dark ring at 0.17: its radius x the ratio
        self.assertEqual(an['edge_method'], 'limbal_min')
        self.assertLess(abs(an['iris_radius_uv'] - 0.17 * 1.1), 0.005)
        self.assertEqual(me.iris_stats(flat)['all'], [0.5, 0.5, 0.5])

    def test_bust_values_and_the_gain(self):
        D = mbm.DEFAULTS
        self.assertEqual(list(D), list(mbm.BASE_DEFAULTS))
        self.assertEqual((D['seam_v'], D['columns'], D['columns_span'], D['jaw_v']), (0.2, (0.45, 0.55), (0.3, 0.7),
                                                                                       (0.25, 0.35)))
        self.assertEqual(mbm.FACE_BOXES, tuple(tuple(b) for b in self.sets['BUST_UV']['face_boxes']))
        h = 200
        v = (np.arange(h) + 0.5) / h                                  # row 0 = v 0
        neck, bust = np.array([0.6, 0.4, 0.25]), np.array([0.5, 0.25, 0.2])
        px = np.where((v < 0.2)[:, None, None], bust, neck) * np.ones((h, h, 3))
        g, info = mbm.gain_for(px)
        self.assertTrue(np.allclose(g, neck / bust, rtol=0, atol=1e-12), g)
        self.assertTrue(np.allclose(info['face_lin'], neck, rtol=0, atol=1e-12))

    def test_skin_label_bands(self):
        self.assertEqual((rr.EYE_Y, rr.LIPS), ((0.3, 0.4), (0.45, 0.65, 0.5, 0.6)))
        regions = {'crows_feet': [(0.1, 0.25, 0.3, 0.4), (0.75, 0.9, 0.3, 0.4)],
                   'under_eye': [(0.25, 0.4, 0.4, 0.45), (0.6, 0.75, 0.4, 0.45)]}
        self.assertEqual(rr.eye_rects(regions), [(0.1, 0.4, 0.3, 0.4), (0.6, 0.9, 0.3, 0.4)])

    def test_a_file_without_the_hand_measured_sets(self):
        sets = {k: v for k, v in self.sets.items() if k in ('BEARD_ANCHOR_UV', 'BROW_ROW1_UV', 'BROW_ROW2_UV')}
        self.write(sets, missing=['HAIRLINE_UV.mastoid'])
        self.assertEqual(len(br.anchor_uv()), len(br.ANCHOR_JOINTS))
        self.assertEqual(len(mt.BROW_ROW1_UV), 5)
        with self.assertRaises(KeyError) as cm:
            mt.HAIRLINE_UV
        self.assertIn('--measured', str(cm.exception))
        self.assertIn('HAIRLINE_UV.mastoid', str(cm.exception))

    def test_a_file_without_the_hand_drawn_sets(self):
        sets = {k: v for k, v in self.sets.items() if k not in bma.DRAWN}
        self.write(sets, missing=sorted(bma.DRAWN))
        for fn, name in ((lambda: br.REGIONS_UV, 'BEARD_REGIONS_UV'), (br.boxes_uv, 'BEARD_BOXES_UV'),
                         (lambda: me.IRIS_RADIUS_UV, 'EYE_UV'), (lambda: mbm.DEFAULTS, 'BUST_UV'),
                         (rr.bands, 'SKIN_BANDS'), (lambda: self.fresh_regions().WIN, 'MAKEUP_WIN_UV')):
            with self.assertRaises(KeyError) as cm:
                fn()
            self.assertIn(f'no set {name}', str(cm.exception))
            self.assertIn('--drawn', str(cm.exception))
        self.assertEqual(len(mt.LMK_UV), len(bma.LMK_UV))             # the read-off sets still load


def grid(n=20):
    """A flat quad grid in the x-z plane (the face looks down -y), UV = (x, z)."""
    s = np.linspace(0.0, 1.0, n + 1)
    X, Z = np.meshgrid(s, s, indexing='ij')
    V = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1)
    idx = np.arange(V.shape[0]).reshape(n + 1, n + 1)
    F = np.stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()], 1)
    return mt.Topology(F, V[F][:, :, [0, 2]], len(V)), V


class StubHead:
    """Stands in for head_lod0_mesh in build(): the joint and topology rules are tested on their own below."""
    nv, nf = mt.HEAD_VERTS, mt.HEAD_FACES

    @staticmethod
    def is_metahuman_head():
        return True


class BuilderRules(unittest.TestCase):
    def test_joint_uv_folds_snaps_and_rounds(self):
        topo, V = grid()
        J = {'FACIAL_L_A': (0.81234, 0.004, 0.25006), 'FACIAL_R_A': (0.18766, -0.003, 0.25006),
             'FACIAL_C_B': (0.50321, 0.002, 0.3)}
        uv = bma.joint_uv(topo, V, J, sorted(J))
        self.assertEqual(uv['FACIAL_L_A'], [0.8123, 0.2501])
        self.assertEqual(uv['FACIAL_R_A'], [0.8123, 0.2501])            # the right side folds onto the left
        self.assertEqual(uv['FACIAL_C_B'], [0.5, 0.3])                   # a centre joint sits on the midline
        with self.assertRaises(SystemExit):
            bma.joint_uv(topo, V, J, ['FACIAL_L_Missing'])

    def test_a_head_that_is_not_the_metahuman_layout_is_refused(self):
        topo, V = grid(4)
        with self.assertRaises(SystemExit):
            bma.build(topo, V, {})

    def test_every_hand_measured_value_is_described(self):
        for set_name, items in (('LMK_UV', bma.LMK_UV), ('MAKEUP_LMK', bma.MAKEUP_LMK)):
            for name, where in items:
                if where == 'measured':
                    self.assertIn(name, bma.MEASURED[set_name], (set_name, name))
        self.assertEqual(len(bma.MEASURED['HAIRLINE_UV']), len(bma.HAIRLINE) - len(bma.HAIRLINE_JOINTS))

    def test_every_drawn_value_has_a_form_and_a_description(self):
        forms = {'uv', 'line', 'polygon', 'box', 'boxes', 'range', 'size', 'ratio', 'offset', 'du', 'ubox', 'corner'}
        for s, spec in bma.DRAWN.items():
            for n, (form, what) in spec.items():
                self.assertIn(form, forms, (s, n))
                self.assertGreater(len(what), 10, (s, n))
        self.assertEqual(set(made_up_drawn()), set(bma.DRAWN))
        for s, d in made_up_drawn().items():
            self.assertEqual(set(d), set(bma.DRAWN[s]), s)

    def test_check_drawn_keeps_a_good_file(self):
        drawn = made_up_drawn()
        sets, missing = bma.check_drawn(drawn)
        self.assertEqual(missing, [])
        self.assertEqual(sets['BEARD_REGIONS_UV']['sideburns'][1], 'hairline:sideburn_front')
        self.assertEqual(sets['MAKEUP_DRAWN_UV']['face_poly'][10], ['u:lmk:jawline_6', 0.35])
        self.assertEqual(sets['EYE_UV']['limbal_search'], [0.1, 0.2])
        self.assertEqual(json.loads(json.dumps(sets)), sets)                  # stored as plain JSON

    def test_check_drawn_lists_what_is_missing(self):
        drawn = made_up_drawn()
        del drawn['SKIN_BANDS']
        del drawn['EYE_UV']['dark_disk_soft']
        sets, missing = bma.check_drawn(drawn)
        self.assertEqual(sorted(missing), ['EYE_UV.dark_disk_soft', 'SKIN_BANDS'])
        self.assertNotIn('EYE_UV', sets)
        self.assertIn('BUST_UV', sets)
        self.assertEqual(bma.check_drawn(None), ({}, list(bma.DRAWN)))

    def test_check_drawn_refuses_wrong_values(self):
        def bad(change, *words):
            d = made_up_drawn()
            change(d)
            with self.assertRaises(SystemExit) as cm:
                bma.check_drawn(d)
            for w in words:
                self.assertIn(w, str(cm.exception))
        bad(lambda d: d['BEARD_REGIONS_UV']['chin'].__setitem__(0, [1.2, 0.3]), 'BEARD_REGIONS_UV.chin', 'point 0')
        bad(lambda d: d['BEARD_REGIONS_UV']['chin'].__setitem__(2, [0.3, 0.3]), 'BEARD_REGIONS_UV.chin')  # right half
        bad(lambda d: d['BEARD_REGIONS_UV']['chin'].__setitem__(1, 'hairline:nowhere'), 'BEARD_REGIONS_UV.chin')
        bad(lambda d: d['BEARD_REGIONS_UV']['jaw'].__setitem__(1, ['u:lmk:jawline_4', 0.3]), 'BEARD_REGIONS_UV.jaw')
        bad(lambda d: d['BEARD_REGIONS_UV'].__setitem__('neck', ring(0.7, 0.3, 0.05, 12)), 'neckline', '19')
        bad(lambda d: d['BEARD_REGIONS_UV'].__setitem__('chin', ring(0.7, 0.3, 0.05, 2)), 'BEARD_REGIONS_UV.chin')
        bad(lambda d: d['MAKEUP_WIN_UV'].__setitem__('brow', [0.7, 0.3, 0.65, 0.75]), 'MAKEUP_WIN_UV.brow')
        bad(lambda d: d['MAKEUP_WIN_UV'].__setitem__('brow', [0.3, 0.7, 0.65]), 'MAKEUP_WIN_UV.brow')
        bad(lambda d: d['MAKEUP_DRAWN_UV'].__setitem__('wing_offset', [0.6, 0.0]), 'MAKEUP_DRAWN_UV.wing_offset')
        bad(lambda d: d['MAKEUP_DRAWN_UV'].__setitem__('nose_tip', 'lmk:nowhere'), 'MAKEUP_DRAWN_UV.nose_tip')
        bad(lambda d: d['EYE_UV'].__setitem__('iris_radius', 0.0), 'EYE_UV.iris_radius')
        bad(lambda d: d['EYE_UV'].__setitem__('limbal_min_to_edge', True), 'EYE_UV.limbal_min_to_edge')
        bad(lambda d: d['EYE_UV'].__setitem__('iris_window', [0.25, 0.15]), 'EYE_UV.iris_window')
        bad(lambda d: d['BUST_UV'].__setitem__('face_boxes', [[0.15, 0.3, 0.5, 0.45]]), 'BUST_UV.face_boxes', 'box 0')
        bad(lambda d: d['BEARD_BOXES_UV'].__setitem__('vertex', [0.9, 0.7, 0.1]), 'BEARD_BOXES_UV.vertex')
        bad(lambda d: d['SKIN_BANDS'].__setitem__('extra', [0.1, 0.2]), 'SKIN_BANDS.extra')
        bad(lambda d: d.__setitem__('MADE_UP_SET', {}), 'MADE_UP_SET')
        with self.assertRaises(SystemExit):
            bma.check_drawn([1, 2, 3])

    def test_build_puts_the_drawn_sets_in_the_file(self):
        names = sorted({n for n, _ in br.ANCHOR_JOINTS} | set(bma.HAIRLINE_JOINTS.values())
                       | {bma.brow_joint(r, j) for r in '12' for j in bma.BROW_JOINTS}
                       | {w[6:] for _, w in bma.LMK_UV + bma.MAKEUP_LMK if w.startswith('joint:')})
        J = {n: [0.6, 0.5] for n in names}
        T = {'EYE_U': [0.6, 0.9], 'EYE_V': 0.75, 'MOUTH_V': 0.25, 'eye_inner': [0.6, 0.75], 'eye_outer': [0.9, 0.75],
             'nose_tip': [0.5, 0.5]}
        real = bma.joint_uv, bma.topology_points
        bma.joint_uv, bma.topology_points = (lambda topo, V, joints, nm: {n: J[n] for n in nm}), (lambda topo, V: T)
        try:
            doc = bma.build(StubHead(), None, {}, None, made_up_drawn())
            bare = bma.build(StubHead(), None, {}, None, None)
        finally:
            bma.joint_uv, bma.topology_points = real
        want, _ = bma.check_drawn(made_up_drawn())
        for s in bma.DRAWN:
            self.assertEqual(doc['sets'][s], want[s], s)
            self.assertEqual(doc['source'][s], f'drawn:{s}')
            self.assertNotIn(s, bare['sets'])
            self.assertIn(s, bare['missing'])
            self.assertNotIn(s, doc['missing'])


if __name__ == '__main__':
    unittest.main()
