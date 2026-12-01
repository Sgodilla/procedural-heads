"""P3 stage C, Blender: the worker's env step (P3 PREREG draft 1 section 9.3 B-1 .. B-12; draft 2 section 8.2
P-3's Blender half; the match rule). chargen scene_server, 16 Nov 2026. LAPTOP ONLY (the trusted side: it reads the
pinned drawable manifest, its subset and maps and the local Poly Haven 4K files).

    blender -b --factory-startup -t 2 --python-exit-code 1 -P scene_server/tests/m1_env_worker_test.py -- <out dir>
        [--only test_b01,test_p3,...]

A stub head (an 18 % grey sphere of radius 0.1 m at the face centre; no MetaHuman data) and a camera in fresh scenes;
NO RENDERS (the light check's render-mode pass renders nothing for these scenes; the meter is 'incident', numpy).
The worker's mh_env pin is the live one (stage C review MUST 1: git's tree id of ROOT/mh_env from its files, which
PE.MH_ENV_TREE pins; no .git needed): read once here, recorded in the report and asserted by B-0; E-11 (the plain
suite) tests the pin on a throwaway repository and its git archive extract. Strict frozen mode is on from the first
env build (the worker's _env_process), on the manifest's subset; mh_env's CACHE_DIR is a folder in the out dir.

HYGIENE: no HDRI id, md5, path or group name is printed or written: the local HDRIs are picked in memory (the first
two manifest rows by sorted md5 whose 4K file is local) and every message gives counts, indices and digests only. No
image, thumbnail or HTML page is opened (the HDRI files are read by mh_env's env.hdri only).

B-1  each env row builds through the method env_draw.TOOLS names (a logged EnvPrims.table): the call log is
     calls_of(spec), env.hdri carries the manifest row's md5, colour_model on every light, the document's names.
B-2  restore, then apply twice: the same env digest (S37).
B-3  remove_light gives the env of never having had the light (after building it with the light).
B-4  set_hdri <-> set_grey_world: one world; the swap back gives the first digest.
B-5  a face edit re-places the lights by the target delta; the EV is unchanged for the same env and card.
B-6  the commit check: (a) report-only, colour_k x reference_k corners of the api ranges and each local HDRI's
     'scene' reference build (the mired edge refuses nothing: blender_light_k is for reading only); (b) a value only
     mh_env refuses is a Refusal with an agent-safe text, and the previous env rebuilds to its digest; (c) a light
     the env did not set fails the light check (a Refusal, the fixed text); without it the digest is the previous.
B-7  the incident EV equals env_meter on the subset map (numpy) to 4 places; the eps round trip (eps_of, replay
     sets the recorded EV with metered False).
B-8  card_az / card_el are the given ones, not the scene camera's; a driver reading the scene camera: 'cannot
     check' (a Refusal) at the meter and at the build.
B-9  strict: a row whose md5 the subset does not hold is a server fault (RuntimeError); CACHE_DIR's listing does not
     change; the file's image is not loaded.
B-10 the shot record's env fields (draft 2 section 4.6) present, typed and equal to their sources.
B-11 timings (report only): the first HDRI build, a warm rebuild, the rebuild after a face edit.
B-12 an id that is not a manifest row, or a row's id with another md5, is refused before any file access (no
     find_hdri, no file_md5, no EnvPrims call).
B-13 (rebase, worker v6) P4's shot code on a P3 env, no render: prim/shot.exposure meters through prim/env.meter on
     the worker's EnvPrims (metered; the env step's own EV and ev group for the same eps), and the backend's env
     block (prim/camera.env_block: this server's versions, frozen pin and manifest sha256) equals the env step's own
     shot fields on every env key, for an HDRI and a grey world; n_lights_built is the number of lights built, in
     the env step's fields and in P4's shot record (shot_record, its image reads stubbed), and absent without a P3
     build.
P-2  (generator path against server path on pilot records) is not here: it redraws the records with the older
     character generator, which is not in this repository.
P-3  set_grey_world() on the start document, and an add_light with every default explicit: the env digest equals the
     omitted form's.
MATCH a materialize of the same env on another face rebuilds env around the new face (a fresh EnvPrims); the lights
     are never the ones built for the other face.
"""
import collections
import copy
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import types
import unittest

import bpy
import bmesh
import numpy as np
from mathutils import Vector

sys.dont_write_bytecode = True
ARGV = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
OUT = ARGV[0] if ARGV and not ARGV[0].startswith('--') else os.path.join(bpy.app.tempdir, 'p3_env_worker')
ONLY = ARGV[ARGV.index('--only') + 1].split(',') if '--only' in ARGV else None
TESTS = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(TESTS)
ROOT = os.path.dirname(SS)
PRIMS = os.path.join(ROOT, 'design', 'primitives')
for _p in (os.path.join(PRIMS, 'proto'), PRIMS, os.path.join(ROOT, 'mh_character'), os.path.join(ROOT, 'mh_env'),
           SS, TESTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import worker as W  # noqa: E402
W.module_paths()
import cache as C  # noqa: E402
import env_draw as D  # noqa: E402
import env_meter as M  # noqa: E402
import env_prims as EP  # noqa: E402
import env_stats as S  # noqa: E402
import scene_doc as SD  # noqa: E402
from prim import env as PE  # noqa: E402
from prim import hdri_manifest as HMF  # noqa: E402

os.makedirs(OUT, exist_ok=True)
MFST_DIR = os.environ.get('P3_HDRI_MANIFEST_DIR', PE.HDRI_MANIFEST_DIR)
CTR = Vector((0.0, 0.0, 1.6))
FACE = {'template': 'topo', 'rest_sha256': None, 'source': None}
REPORT = {}
EP.CACHE_DIR = os.path.join(OUT, 'mh_env_cache')                 # never the real cache, mutant or not
os.makedirs(EP.CACHE_DIR, exist_ok=True)

# ---- the logged table (B-1): what EnvPrims' methods received, in order
LOG = []
_TABLE = EP.EnvPrims.table


def _logged_table(self):
    t = _TABLE(self)

    def wrap(api, f):
        def call(**kw):
            LOG.append({'tool': api, 'args': json.loads(json.dumps(kw))})
            return f(**kw)
        return call
    return {api: wrap(api, f) for api, f in t.items()}


EP.EnvPrims.table = _logged_table


# ---- the worker, its process state, the manifest and the local HDRIs
PIN = W.mh_env_pin(W.ROOT, PE.MH_ENV_TREE)                          # the live pin (see the module docstring)
REPORT['mh_env_pin'] = [PIN[0], (PIN[1] or '')[:12], PIN[2]]
W._ENV_PROC['pin'] = PIN
WS = W.Scene({'out': OUT, 'device': 'CPU', 'hdri_manifest_dir': MFST_DIR})
PROC = WS._env_process()
MFST = PROC['manifest']


def _local(hid, md5):
    for d in EP.HDRI_DIRS:
        for ext in ('hdr', 'exr'):
            if os.path.exists(os.path.join(d, f'{hid}_4k.{ext}')):
                return True
    return False


LOCAL_HDRI = []                                                         # at most two, the first by sorted md5
for _r in sorted(MFST.rows.values(), key=lambda r: r['md5']):
    if _local(_r['id'], _r['md5']):
        LOCAL_HDRI.append(_r['id'])
        if len(LOCAL_HDRI) == 2:
            break


# ---- stub stage
def _head_mesh():
    me = bpy.data.meshes.get('p3_stub_head')
    if me is None:
        me = bpy.data.meshes.new('p3_stub_head')
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=0.1)
        bm.to_mesh(me)
        bm.free()
        mat = bpy.data.materials.new('p3_stub_grey')         # an 18 % diffuse (env_prims._grey_material's form)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        df = nt.nodes.new('ShaderNodeBsdfDiffuse')
        df.inputs['Color'].default_value = (0.18, 0.18, 0.18, 1.0)
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        nt.links.new(df.outputs[0], out.inputs['Surface'])
        me.materials.append(mat)
    return me


SCN = bpy.context.scene        # the factory scene (its view layer is synced; a bpy.data.scenes.new() scene's layer
#                                collection is None until Blender syncs it, which mh_env's walk does not ask for)


def wipe():
    """A fresh env in the one scene: every object removed (the factory cube, light and camera too), the world unset
    and removed, orphan lights and worlds removed (light names are global)."""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    SCN.world = None
    for w in list(bpy.data.worlds):
        if w.users == 0:
            bpy.data.worlds.remove(w)
    for l in list(bpy.data.lights):
        if l.users == 0:
            bpy.data.lights.remove(l)
    SCN.view_settings.exposure = 0.0


def stage(name, ctr=CTR):
    """The scene, wiped, with the stub head at ctr and a camera 0.617 m in front (-Y) looking at it; the worker's
    stage."""
    wipe()
    scn = SCN
    scn.render.engine = 'CYCLES'
    head = bpy.data.objects.new('p3_head_' + name, _head_mesh())
    head.location = ctr
    scn.collection.objects.link(head)
    cam = bpy.data.objects.new('p3_cam_' + name, bpy.data.cameras.new('p3_cam_' + name))
    cam.location = ctr + Vector((0.0, -0.617, 0.0))
    cam.rotation_euler = (math.pi / 2, 0.0, 0.0)
    scn.collection.objects.link(cam)
    scn.camera = cam
    scn.view_layers[0].update()
    WS.stage = types.SimpleNamespace(env=scn, ctr=Vector(ctr))
    WS.env_prims = WS.env_record = WS.env_calls = WS.env_body = None
    return scn


def doc_of(calls):
    d = SD.Document(sums=True)
    for i, (n, kw) in enumerate(calls):
        d.apply(n, dict(kw), i + 1)
    return d


def spec(calls, face=FACE):
    """The env part spec (with part, up and key) of a document of these api calls."""
    return dict(C.with_keys({'face': face, 'env': PE.spec_of(doc_of(calls).slots, MFST)}))['env']


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(',', ':'), default=repr)


def sha(o):
    return hashlib.sha256(canon(o).encode()).hexdigest()


def env_state(scn):
    """The scene's env, read from the scene (not from EnvPrims): the world's render state and EVERY light object."""
    return {'world': None if scn.world is None else EP.world_state(scn.world),
            'lights': {o.name: EP.light_state(o) for o in scn.objects if o.type == 'LIGHT'}}


def env_digest(scn):
    return sha(env_state(scn))


HEX32 = re.compile(r'[0-9a-f]{32,64}')


def clean(text):
    """A message as a log may hold it: no catalogue id, md5 or path."""
    t = HEX32.sub('<hex>', str(text))
    t = re.sub(r'/[^\s\'"]+', '<path>', t)
    for h in sorted(MFST.ids, key=len, reverse=True):
        t = t.replace(h, '<id>')
    return t


def outcome(fn):
    """('ok', value) | ('refused', Refusal) | ('fault', worker.EnvFault) | ('runtime', another RuntimeError) |
    ('error', other): every case's outcome is an assertion's input, so a wrong outcome FAILS (an exception never stands
    in for a failure). A server fault of the env step is EnvFault (stage C review SHOULD 3: the reply's fault 'env')."""
    try:
        return 'ok', fn()
    except W.Refusal as e:
        return 'refused', e
    except W.EnvFault as e:
        return 'fault', e
    except RuntimeError as e:
        return 'runtime', e
    except Exception as e:  # noqa: BLE001
        return 'error', clean(f'{type(e).__name__}: {str(e)[:160]}')


def hdri_calls(i, rot=30.0, strength=1.0):
    return [('env.set_hdri', {'hdri_id': LOCAL_HDRI[i], 'rotation_deg': rot, 'strength': strength})]


LIGHTS3 = [('env.add_light', {'kind': 'softbox', 'power_w': 40.0, 'azimuth_deg': -35.0, 'elevation_deg': 20.0,
                              'name': 'key'}),
           ('env.add_light', {'kind': 'fill', 'power_w': 6.0, 'azimuth_deg': 50.0, 'colour_from': 'hdri_mean',
                              'name': 'fill'}),
           ('env.add_light', {'kind': 'lamp', 'power_w': 25.0, 'azimuth_deg': 150.0, 'elevation_deg': 35.0,
                              'colour_k': 2700.0, 'name': 'rim'})]
GEL = ('env.add_light', {'kind': 'screen', 'power_w': 8.0, 'azimuth_deg': 80.0, 'gel_rgb': [0.4, 0.6, 1.2],
                         'name': 'gel'})


def no_text_leak(text, own=None):
    """An agent text holds no path, no 32-hex md5 and no catalogue id but the agent's own (own: the id it gave)."""
    t = str(text) if own is None else str(text).replace(own, '')
    if '/' in t or HEX32.search(t):
        return False
    return not any(h in t for h in MFST.ids)


@unittest.skipUnless(len(LOCAL_HDRI) == 2, 'two local drawable HDRIs are needed')
class Worker(unittest.TestCase):

    def setUp(self):
        wipe()
        LOG.clear()

    # ---------------------------------------------------------------------------------------------------- B-1
    def test_b00_the_live_mh_env_pin_holds(self):
        """MUST 1: ROOT/mh_env is the pinned tree (computed from the files), so every env build here passed the pin."""
        self.assertEqual(PIN, (True, PE.MH_ENV_TREE, None))
        self.assertEqual(W._ENV_PROC['pin'], PIN)

    def test_b01_rows_build_through_tools_with_colour_model_and_names(self):
        stage('b01')
        sp = spec(hdri_calls(0) + LIGHTS3 + [GEL])
        st, rec = outcome(lambda: WS.build_env(sp))
        self.assertEqual(st, 'ok', clean(rec))
        body = {k: v for k, v in sp.items() if k not in PE.SPEC_META}
        self.assertEqual(LOG, json.loads(json.dumps(PE.calls_of(body))))
        self.assertEqual([c['tool'] for c in LOG], ['env.lights_clear', 'env.hdri'] + ['env.light'] * 4)
        self.assertEqual(LOG[1]['args']['md5'], MFST.row(LOCAL_HDRI[0])['md5'])       # M-8: the row's md5, not None
        self.assertEqual({c['args']['colour_model'] for c in LOG[2:]}, {'bradford'})
        self.assertEqual([c['args']['name'] for c in LOG[2:]], ['key', 'fill', 'rim', 'gel'])
        scn = WS.stage.env
        self.assertEqual(sorted(o.name for o in scn.objects if o.type == 'LIGHT'),
                         sorted(EP.PREFIX + 'light_' + n for n in ('key', 'fill', 'rim', 'gel')))
        self.assertEqual(sorted(D.TOOLS.values()), sorted(EP.EnvPrims(scn).table()))
        self.assertEqual(rec['world']['md5'], MFST.row(LOCAL_HDRI[0])['md5'])
        self.assertEqual(rec['world']['subset_entry_sha256'], MFST.row(LOCAL_HDRI[0])['entry_sha256'])
        self.assertEqual(rec['lights_check'], 4)

    # ---------------------------------------------------------------------------------------------------- B-2
    def test_b02_restore_then_apply_twice_gives_the_same_digest(self):
        scn = stage('b02')
        a, b = spec(hdri_calls(0) + LIGHTS3), spec(hdri_calls(1, 200.0, 0.7) + LIGHTS3[:1])
        got = []
        for s in (a, b, a, a):
            st, _ = outcome(lambda: WS.build_env(s))
            got.append((st, env_digest(scn)))
        self.assertEqual([g[0] for g in got], ['ok'] * 4)
        self.assertNotEqual(got[0][1], got[1][1])
        self.assertEqual(got[2][1], got[0][1])
        self.assertEqual(got[3][1], got[0][1])

    # ---------------------------------------------------------------------------------------------------- B-3
    def test_b03_remove_light_is_never_had(self):
        scn = stage('b03')
        full = hdri_calls(0) + LIGHTS3
        removed = spec(full + [('env.remove_light', {'name': 'fill'})])
        never = spec(hdri_calls(0) + [LIGHTS3[0], LIGHTS3[2]])
        self.assertEqual(PE.env_spec_sha256(removed), PE.env_spec_sha256(never))
        out = [outcome(lambda: WS.build_env(spec(full)))[0], outcome(lambda: WS.build_env(removed))[0]]
        d_removed = env_digest(scn)
        scn2 = stage('b03b')
        out.append(outcome(lambda: WS.build_env(never))[0])
        self.assertEqual(out, ['ok', 'ok', 'ok'])                        # M-14: the old light fails the light check
        st = env_state(scn2)
        self.assertEqual(sorted(st['lights']), sorted(EP.PREFIX + 'light_' + n for n in ('key', 'rim')))
        self.assertEqual(d_removed, env_digest(scn2))

    # ---------------------------------------------------------------------------------------------------- B-4
    def test_b04_world_swap_q7(self):
        scn = stage('b04')
        h = hdri_calls(0) + LIGHTS3[:1]
        g = h + [('env.set_grey_world', {'level': 0.4})]                  # Q7: the grey world replaces the HDRI
        back = g + hdri_calls(0)                                          # and the HDRI replaces it again
        sp_h, sp_g, sp_back = spec(h), spec(g), spec(back)
        self.assertEqual(sp_g['world']['kind'], 'grey')
        self.assertEqual(PE.env_spec_sha256(sp_back), PE.env_spec_sha256(sp_h))
        res = []
        for s in (sp_h, sp_g, sp_back):
            st, _ = outcome(lambda: WS.build_env(s))
            res.append((st, env_digest(scn), WS.env_prims.state['world']['kind'] if st == 'ok' else None))
        self.assertEqual([r[0] for r in res], ['ok'] * 3)
        self.assertEqual([r[2] for r in res], ['hdri', 'grey', 'hdri'])
        self.assertEqual(res[2][1], res[0][1])
        self.assertNotEqual(res[1][1], res[0][1])

    # ---------------------------------------------------------------------------------------------------- B-5
    def test_b05_a_face_edit_re_places_the_lights_and_keeps_the_ev(self):
        scn = stage('b05')
        sp = spec(hdri_calls(0) + LIGHTS3)
        self.assertEqual(outcome(lambda: WS.build_env(sp))[0], 'ok')
        loc0 = {o.name: Vector(o.location) for o in scn.objects if o.type == 'LIGHT'}
        ev0 = WS.env_meter(10.0, 2.0, 0.0)
        t_first = WS.env_record['seconds']
        delta = Vector((0.012, -0.007, 0.021))
        WS.stage.ctr = CTR + delta                                       # what refresh() does after a face write
        self.assertEqual(outcome(lambda: WS.build_env(sp))[0], 'ok')
        REPORT['b11_rebuild_after_face_edit_s'] = WS.env_record['seconds']
        loc1 = {o.name: Vector(o.location) for o in scn.objects if o.type == 'LIGHT'}
        self.assertEqual(sorted(loc0), sorted(loc1))
        self.assertTrue(all((loc1[n] - loc0[n] - delta).length < 1e-6 for n in loc0))
        ev1 = WS.env_meter(10.0, 2.0, 0.0)
        self.assertEqual((ev1['ev'], ev1['E']), (ev0['ev'], ev0['E']))
        self.assertEqual(WS.env_record['target'], [round(x, 9) for x in (CTR + delta)])
        REPORT['b05_first_build_s'] = t_first

    # ---------------------------------------------------------------------------------------------------- B-6
    def test_b06_commit_check_refusals_are_agent_safe_and_leave_the_env(self):
        scn = stage('b06')
        # (a) report only: the api's colour corners and each local HDRI's 'scene' reference build
        corners = collections.Counter()
        for i in (0, 1):
            for ck in (1800.0, 10000.0):
                for ref in ('scene', 2000.0, 20000.0):
                    st, _ = outcome(lambda: WS.build_env(spec(hdri_calls(i) + [
                        ('env.add_light', {'kind': 'lamp', 'power_w': 20.0, 'colour_k': ck, 'reference_k': ref})])))
                    corners[st] += 1
        REPORT['b06a_colour_corners'] = dict(corners)
        # (b) a value only mh_env refuses (a reference_k under REFERENCE_K_MIN; spec_of never makes one)
        good = spec(hdri_calls(0) + LIGHTS3)
        self.assertEqual(outcome(lambda: WS.build_env(good))[0], 'ok')
        d0 = env_digest(scn)
        bad = copy.deepcopy(good)
        bad['lights'][2]['reference_k'] = 1900.0
        st, e = outcome(lambda: WS.build_env(bad))
        self.assertEqual(st, 'refused', clean(e))
        self.assertTrue(e.agent_text and no_text_leak(e.agent_text))
        self.assertTrue(e.agent_text.startswith('env.light: reference_k'))
        self.assertEqual(outcome(lambda: WS.build_env(good))[0], 'ok')
        self.assertEqual(env_digest(scn), d0)
        # (c) a light the env did not set: the light check refuses the build, with the fixed text
        foreign = bpy.data.objects.new('p3_foreign_light', bpy.data.lights.new('p3_foreign_light', 'POINT'))
        scn.collection.objects.link(foreign)
        st, e = outcome(lambda: WS.build_env(good))
        self.assertEqual(st, 'refused', clean(e))
        self.assertEqual(e.agent_text, W.LIGHT_CHECK_TEXT)
        bpy.data.objects.remove(foreign, do_unlink=True)
        self.assertEqual(outcome(lambda: WS.build_env(good))[0], 'ok')
        self.assertEqual(env_digest(scn), d0)

    # ---------------------------------------------------------------------------------------------------- B-7
    def test_b07_incident_ev_is_env_meter_on_the_subset_map_and_eps_round_trips(self):
        scn = stage('b07')
        key = {'view': 'front', 'doc': 'b07'}
        eps = PE.eps_of(key)
        self.assertEqual(eps, PE.eps_of(key))                            # M-19: a pure function of the key
        self.assertEqual(eps, M.draw_eps(random.Random(int.from_bytes(
            hashlib.sha256(b'chargen p3 eps v1|' + PE.canonical(key)).digest()[:8], 'big'))))
        row = MFST.row(LOCAL_HDRI[0])
        mp = S.read_map(os.path.join(MFST_DIR, HMF.MAPS_DIR, HMF.map_name(row['md5'])), None)
        wrong = []
        for calls, rot, strength in ((hdri_calls(0, 30.0, 1.2), 30.0, 1.2), (hdri_calls(0, 250.0, 0.6) + LIGHTS3,
                                                                              250.0, 0.6)):
            self.assertEqual(outcome(lambda: WS.build_env(spec(calls)))[0], 'ok')
            for yaw, pitch in ((0.0, 3.0), (35.0, -8.0)):
                n = M.unit(yaw, pitch)
                e_w = M.world_irradiance(mp, WS.env_prims.state['world']['world_strength'], rot, n)
                e_l = []
                for x in WS.env_body['lights']:
                    ob = scn.objects[EP.PREFIX + 'light_' + x['name']]
                    ld = ob.data
                    area = 0.0 if ld.type != 'AREA' else M.light_area_m2(
                        ld.shape, ld.size, ld.size_y if ld.shape in ('RECTANGLE', 'ELLIPSE') else None)
                    lum = sum(float(c) * float(w) for c, w in zip(ld.color, M.LUM))
                    e_l.append(M.light_irradiance(ld.type, x['power_w'], x['distance_m'], area, x['azimuth_deg'],
                                                  x['elevation_deg'], n) * lum)
                E = e_w + sum(e_l)
                want = round(float(max(-10.0, min(10.0, M.incident_ev(E) + eps))), 4)
                m = WS.env_meter(yaw, pitch, eps)
                if abs(m['ev'] - want) > 1.01e-4 or abs(m['E'] - E) > 1e-6 * max(1.0, E) or not m['metered']:
                    wrong.append(('meter', yaw, pitch, m['ev'], want))
                r = WS.env_replay(m['ev'], m['eps'], yaw, pitch, m['ev_meter'], m['ev_clipped'])
                if r['metered'] is not False or r['ev'] != m['ev'] or abs(scn.view_settings.exposure -
                                                                       float(r['ev'])) > 1e-6 or m['eps'] != eps:
                    # M-18: replay never meters (the exposure is a float32 property)
                    wrong.append(('replay', yaw, pitch, r['metered']))
                if (r['ev_meter'], r['ev_clipped']) != (m['ev_meter'], m['ev_clipped']) or \
                        abs(m['ev_meter'] - round(M.incident_ev(E), 4)) > 1.01e-4 or \
                        m['ev_clipped'] is not (abs(m['ev_meter'] + eps) > 10.0):
                    wrong.append(('ev group', yaw, pitch))       # SHOULD 1: mh_env's ev_meter, passed through
        self.assertEqual(wrong, [])

    # ---------------------------------------------------------------------------------------------------- B-8
    def test_b08_card_is_the_given_one_and_a_scene_camera_driver_cannot_be_checked(self):
        scn = stage('b08')
        self.assertEqual(outcome(lambda: WS.build_env(spec(hdri_calls(0) + LIGHTS3)))[0], 'ok')
        m = WS.env_meter(-60.0, 12.0, 0.0)                               # the scene camera faces the head from -Y
        self.assertEqual((m['call']['args']['card_az_deg'], m['call']['args']['card_el_deg']), (-60.0, 12.0))
        cam_az, cam_el = M.az_el_of(np.array(scn.camera.matrix_world.translation - WS.stage.ctr))
        m_cam = WS.env_meter(cam_az, cam_el, 0.0)
        self.assertNotEqual(m['E'], m_cam['E'])
        # a driver that reads the scene camera and writes what the walk reads (an object's hide_render: the light
        # check's animation gate runs the pass, which stops at the camera read: 'cannot check'). A driver on a value
        # the walk does not read (an empty's display size) gates nothing and is accepted (fix 8's rows force the pass).
        e = bpy.data.objects.new('p3_driver_empty', None)
        scn.collection.objects.link(e)
        fc = e.driver_add('hide_render')
        fc.driver.type = 'SCRIPTED'
        fc.driver.expression = '0.0 * v'
        v = fc.driver.variables.new()
        v.name, v.type = 'v', 'SINGLE_PROP'
        v.targets[0].id_type = 'SCENE'
        v.targets[0].id = scn
        v.targets[0].data_path = 'camera.location[1]'
        fc.driver.expression = fc.driver.expression
        scn.view_layers[0].update()
        st_m, e_m = outcome(lambda: WS.env_meter(-60.0, 12.0, 0.0))
        st_b, e_b = outcome(lambda: WS.build_env(spec(hdri_calls(0) + LIGHTS3)))
        bpy.data.objects.remove(e, do_unlink=True)
        self.assertEqual((st_m, st_b), ('refused', 'refused'))
        self.assertEqual((e_m.agent_text, e_b.agent_text), (W.LIGHT_CHECK_TEXT, W.LIGHT_CHECK_TEXT))
        self.assertIn('cannot check', str(e_m.__cause__))
        self.assertIn('scene camera', str(e_m.__cause__))

    # ---------------------------------------------------------------------------------------------------- B-9
    def test_b09_strict_a_row_the_subset_does_not_hold_is_a_server_fault(self):
        scn = stage('b09')
        d = os.path.join(OUT, 'hdri_syn')
        os.makedirs(d, exist_ok=True)
        sid = 'p3_synthetic_strict'
        p = os.path.join(d, f'{sid}_4k.hdr')
        if not os.path.exists(p):
            img = bpy.data.images.new('p3_synthetic_strict', 256, 128, float_buffer=True, alpha=True)
            px = [0.05, 0.05, 0.05, 1.0] * (256 * 128)
            img.pixels.foreach_set(px)
            img.filepath_raw = p
            img.file_format = 'HDR'
            img.save()
            bpy.data.images.remove(img)
        md5 = M.file_md5(p)
        fm = copy.copy(MFST)
        fm.rows = dict(MFST.rows)
        fm.rows[sid] = dict(MFST.row(LOCAL_HDRI[0]), id=sid, md5=md5)
        sp = spec(hdri_calls(0))
        sp['world'] = dict(sp['world'], hdri_id=sid, md5=md5)
        keep_dirs, keep_mfst = list(EP.HDRI_DIRS), PROC['manifest']
        listing0 = sorted(os.listdir(EP.CACHE_DIR))
        try:
            EP.HDRI_DIRS.insert(0, d)
            PROC['manifest'] = fm
            st, e = outcome(lambda: WS.build_env(sp))
        finally:
            EP.HDRI_DIRS[:] = keep_dirs
            PROC['manifest'] = keep_mfst
        self.assertEqual(st, 'fault', clean(e))                           # M-20: no fall back to a computed stat
        self.assertEqual(sorted(os.listdir(EP.CACHE_DIR)), listing0)
        self.assertFalse([i for i in bpy.data.images if sid in i.name or sid in i.filepath])
        self.assertTrue(S.strict_active())

    # ---------------------------------------------------------------------------------------------------- B-10
    def test_b10_shot_record_env_fields(self):
        stage('b10')
        sp = spec(hdri_calls(1, 120.0, 0.9) + LIGHTS3)
        self.assertEqual(outcome(lambda: WS.build_env(sp))[0], 'ok')
        m = WS.env_meter(15.0, 4.0, PE.eps_of({'view': 'front', 'doc': 'b10'}))
        f = WS.env_shot_fields(m)
        row = MFST.row(LOCAL_HDRI[1])
        want = {'world_kind': 'hdri', 'hdri_id': LOCAL_HDRI[1], 'hdri_md5': row['md5'], 'hdri_files_hash': row['files_hash'],
                'rotation_deg': 120.0, 'strength': 0.9, 'stats_label': 'frozen',
                'stats_subset_sha256': MFST.subset['sha256'], 'manifest_sha256': PE.HDRI_MANIFEST_SHA256,
                'env_version': D.ENV_VERSION, 'mh_env_commit': PE.MH_ENV_COMMIT, 'colour_model': 'bradford',
                'stats_sha256': MFST.sources['frozen_sha256'], 'ev': m['ev'], 'eps': m['eps'],
                'face_box': list(D.FACE_BOX), 'ev_clipped': False, 'metered': True, 'n_lights_built': 3,
                'env_spec_sha256': PE.env_spec_sha256(sp), 'ev_meter': m['ev_meter']}
        self.assertEqual({k: f[k] for k in want}, want)
        self.assertEqual(f['reference_k'], PE.reference_of(sp['world']))
        self.assertEqual([x['name'] for x in f['lights']], ['key', 'fill', 'rim'])
        self.assertTrue(all(x['colour_model'] == 'bradford' for x in f['lights']))
        self.assertEqual(set(f) - set(want), {'reference_k', 'lights'})
        # MUST 2 (the 08:51 ruling): a grey world's fields hold level and rgb and none of the hdri_* / stats keys
        sg = spec([('env.set_grey_world', {'level': 0.4, 'rgb': [0.5, 0.5, 0.52]})] + LIGHTS3[:1])
        self.assertEqual(outcome(lambda: WS.build_env(sg))[0], 'ok')
        g = WS.env_shot_fields(WS.env_meter(15.0, 4.0, 0.0))
        self.assertEqual(set(g), {'world_kind', 'level', 'rgb', 'reference_k', 'manifest_sha256', 'env_version',
                                  'mh_env_commit', 'colour_model', 'env_spec_sha256', 'lights', 'ev', 'ev_meter', 'eps',
                                  'face_box', 'ev_clipped', 'metered', 'n_lights_built'})
        self.assertEqual((g['world_kind'], g['level'], g['rgb'], g['mh_env_commit'], g['n_lights_built']),
                         ('grey', 0.4, [0.5, 0.5, 0.52], PE.MH_ENV_COMMIT, 1))

    # ---------------------------------------------------------------------------------------------------- B-13
    def test_b13_p4s_exposure_and_env_block_agree_with_the_env_step(self):
        from serverlib import hdri_rule                 # (design/primitives is on this process's path)
        from prim import camera as PC
        from prim import shot as SH
        stage('b13')
        cs = dict(PC.DEFAULTS)
        d = {'yaw': 15.0, 'pitch': 4.0}
        wrong = []
        for label, calls, n in (('hdri', hdri_calls(1, 120.0, 0.9) + LIGHTS3, 3),
                                ('grey', [('env.set_grey_world', {'level': 0.4, 'rgb': [0.5, 0.5, 0.52]})] +
                                 LIGHTS3[:1], 1)):
            sp = spec(calls)
            WS.build_env_as({k: v for k, v in sp.items() if k not in W.SPEC_META})     # P4's one entry
            ex = SH.exposure(WS, d, cs, PC.eps_seed(d, WS.env_spec), None)
            m = WS.env_meter(d['yaw'], d['pitch'], ex['eps'])
            # P4's record keeps the metered EV WITH eps as its 'ev_meter' (shot.exposure: ev_meter = meter()['ev']);
            # the env step's own shot fields keep the reading before eps (env_meter's 'ev_meter'): they differ by eps
            if not ex['metered'] or ex['ev_meter'] != m['ev'] or ex['eps'] != m['eps'] or \
                    ex['ev_clipped'] is not m['ev_clipped'] or abs(ex['ev'] - (m['ev'] + float(cs['ev']))) > 1e-9 or \
                    ex['face_box'] != list(D.FACE_BOX):
                wrong.append((label, 'exposure'))
            f = WS.env_shot_fields(m)
            eb = PC.env_block(WS.env_spec, D.ENV_VERSION, PE.MH_ENV_COMMIT, hdri_rule.FROZEN_STATS_SHA256,
                              manifest_sha256=MFST.sha256)
            keys = sorted(set(eb) | (set(f) & set(PC.ENV_KEYS)))
            bad = [k for k in keys if canon(eb.get(k)) != canon(f.get(k))]
            if bad:
                wrong.append((label, 'env block', bad))
            if f['n_lights_built'] != n or len(WS.env_prims.state['lights']) != n:
                wrong.append((label, 'n_lights_built'))
            if f['env_spec_sha256'] != PC.env_spec_sha256(WS.env_spec):
                wrong.append((label, 'env_spec_sha256'))
            rec = self.shot_record()                     # P4's record (its image reads stubbed: no render)
            if rec.get('n_lights_built') != n or rec['env_spec_sha256'] != f['env_spec_sha256']:
                wrong.append((label, 'shot_record', rec.get('n_lights_built')))
        keep = WS.env_prims                              # the M0 rig's state: no P3 build, no n_lights_built
        try:
            WS.env_prims = None
            if 'n_lights_built' in self.shot_record():
                wrong.append(('no P3 env', 'shot_record writes n_lights_built'))
        finally:
            WS.env_prims = keep
        self.assertEqual(wrong, [])

    def shot_record(self):
        from unittest import mock
        from prim import shot as SH
        with mock.patch.object(SH, 'camera_dict', return_value={}),                 mock.patch.object(SH, 'clip_shares', return_value={'clipped_share': 0.0, 'face_clipped_share': None}),                 mock.patch.object(WS, '_face_box', return_value=None):
            return WS.shot_record('P0', 'front', {}, 1.0, 'b13', [], os.path.join(OUT, 'b13_unused.png'))

    # ---------------------------------------------------------------------------------------------------- B-11
    def test_b11_timings_report_only(self):
        stage('b11')
        sp = spec(hdri_calls(1, 10.0) + LIGHTS3)
        t = []
        for _ in range(2):
            self.assertEqual(outcome(lambda: WS.build_env(sp))[0], 'ok')
            t.append({'seconds': WS.env_record['seconds'], 'steps': WS.env_record['steps']})
        REPORT['b11_builds'] = t

    # ---------------------------------------------------------------------------------------------------- B-12
    def test_b12_a_non_row_is_refused_before_any_file_access(self):
        scn = stage('b12')
        self.assertEqual(outcome(lambda: WS.build_env(spec(hdri_calls(0))))[0], 'ok')
        d0 = env_digest(scn)
        good = spec(hdri_calls(0))
        cases = {'not_a_row': dict(good['world'], hdri_id='zz_not_a_row_p3', md5='0' * 32),
                 'other_md5': dict(good['world'], md5=MFST.row(LOCAL_HDRI[1])['md5'])}
        touched = collections.Counter()
        keep_find, keep_md5 = EP.find_hdri, EP.M.file_md5

        def find(*a, **k):
            touched['find_hdri'] += 1
            return keep_find(*a, **k)

        def fmd5(*a, **k):
            touched['file_md5'] += 1
            return keep_md5(*a, **k)
        # stage C review NIT: the spec's manifest and subset pins are checked first (a server fault, whatever the row)
        pins = {'other_manifest_not_a_row': dict(good['world'], hdri_id='zz_not_a_row_p3', manifest_sha256='0' * 64),
                'other_subset': dict(good['world'], subset_sha256='0' * 64)}
        got, got_pins = {}, {}
        try:
            EP.find_hdri, EP.M.file_md5 = find, fmd5
            for name, world in cases.items():
                LOG.clear()
                st, e = outcome(lambda: WS.build_env(dict(good, world=world)))
                got[name] = (st, len(LOG), bool(st == 'refused' and e.agent_text and
                                                no_text_leak(e.agent_text, world['hdri_id'])))
            for name, world in pins.items():
                LOG.clear()
                st, e = outcome(lambda: WS.build_env(dict(good, world=world)))
                got_pins[name] = (st, len(LOG))
        finally:
            EP.find_hdri, EP.M.file_md5 = keep_find, keep_md5
        self.assertEqual(got, {k: ('refused', 0, True) for k in cases})   # M-7
        self.assertEqual(got_pins, {k: ('fault', 0) for k in pins})
        self.assertEqual(dict(touched), {})
        self.assertEqual(env_digest(scn), d0)

    # ---------------------------------------------------------------------------------------------------- P-3
    def test_p3_defaults_build_the_same_env(self):
        pairs = []
        start = PE.start_calls()
        pairs.append((spec(start), spec(start + [('env.set_grey_world', {})])))
        A = [a for a in (PE.DEFAULTS.get('env.add_light') or {}).items() if a[0] not in ('name',)]
        explicit = dict({k: v for k, v in A if v is not None}, kind='softbox', power_w=30.0)
        pairs.append((spec(hdri_calls(0) + [('env.add_light', {'kind': 'softbox', 'power_w': 30.0})]),
                      spec(hdri_calls(0) + [('env.add_light', explicit)])))
        digests = []
        for i, (a, b) in enumerate(pairs):
            row = []
            for s in (a, b):
                scn = stage(f'p3_{i}')
                st, _ = outcome(lambda: WS.build_env(s))
                row.append((st, env_digest(scn)))
            digests.append(row)
        self.assertEqual([[r[0] for r in row] for row in digests], [['ok', 'ok']] * 2)
        self.assertEqual([row[0][1] == row[1][1] for row in digests], [True, True])

    # ---------------------------------------------------------------------------------------------------- MATCH
    def test_match_never_reuses_an_env_built_for_another_face(self):
        """P4's match renders a document on another face: the env part is keyed on the face (C-1), and the worker
        builds it around the face it is given with a fresh EnvPrims; the same env spec on face B never keeps the
        lights placed around face A."""
        scn = stage('match')
        env = PE.spec_of(doc_of(hdri_calls(0) + LIGHTS3).slots, MFST)
        faces = {'A': (dict(FACE, rest_sha256='a' * 64), CTR), 'B': (dict(FACE, rest_sha256='b' * 64),
                                                                    CTR + Vector((0.03, 0.01, -0.02)))}
        cache = C.PartCache()
        placed, rebuilt, prims = {}, {}, {}
        for f in ('A', 'B'):
            def build(part, s, f=f):
                if part == 'face':
                    WS.stage.ctr = Vector(faces[f][1])                    # the stub face write: refresh()'s centre
                elif part == 'env':
                    WS.build_env(s)
            rebuilt[f] = cache.materialize(C.with_keys({'face': faces[f][0], 'env': env}), build)
            placed[f] = {o.name: Vector(o.location) for o in scn.objects if o.type == 'LIGHT'}
            prims[f] = WS.env_prims
        self.assertEqual(rebuilt['B'], ['face', 'env'])
        self.assertIsNot(prims['A'], prims['B'])
        delta = faces['B'][1] - faces['A'][1]
        self.assertTrue(all((placed['B'][n] - placed['A'][n] - delta).length < 1e-6 for n in placed['A']))
        self.assertEqual(WS.env_record['target'], [round(x, 9) for x in faces['B'][1]])
        # the same env spec built directly for B after A (no cache): still around B
        WS.stage.ctr = Vector(faces['A'][1])
        WS.build_env(dict(C.with_keys({'face': faces['A'][0], 'env': env}))['env'])
        WS.stage.ctr = Vector(faces['B'][1])
        WS.build_env(dict(C.with_keys({'face': faces['B'][0], 'env': env}))['env'])
        again = {o.name: Vector(o.location) for o in scn.objects if o.type == 'LIGHT'}
        self.assertTrue(all((again[n] - placed['B'][n]).length < 1e-9 for n in again))


def main():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in (Worker,):
        for name in loader.getTestCaseNames(cls):
            if ONLY is None or any(name.startswith(o) for o in ONLY):
                suite.addTest(cls(name))
    t0 = time.time()
    res = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    REPORT.update({'local_hdris': len(LOCAL_HDRI), 'ran': res.testsRun, 'failures': len(res.failures),
                   'errors': len(res.errors), 'skipped': len(res.skipped), 'seconds': round(time.time() - t0, 1),
                   'strict_active': S.strict_active()})
    with open(os.path.join(OUT, 'm1_env_worker_report.json'), 'w') as f:
        json.dump(REPORT, f, sort_keys=True, indent=1, default=repr)
    print('M1_ENV_WORKER', json.dumps({k: REPORT[k] for k in ('ran', 'failures', 'errors', 'skipped', 'seconds')}))
    sys.stdout.flush()
    if not res.wasSuccessful():
        raise SystemExit(1)


main()
