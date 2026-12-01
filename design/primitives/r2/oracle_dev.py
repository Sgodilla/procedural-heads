"""oracle_r2 dev runs on the real scene server (package R2h-a). DEV ONLY: every record is
stamped not_for_training, and nothing here is a training example, a reward, a judge, a measurement or a label.

The real server at d3e9a27 serves the face only: skin, eyes, env and camera calls are refused ("not built yet"), the
measures are refused (M2), match: views are refused (P4), and find() lists presets only. Until P3-P6, P12-P14 and P4
land, DevBackend (a BlenderBackend subclass) stands in for exactly those parts and says so in every record:
  - skin / eyes / env / camera calls: accepted and kept at document level (the proto Server's slots), not rendered;
  - render(views=['match:ref1']): the worker renders 'front' on its fixed stage, the stage the stand-in references
    were made on, so the camera, light and ev records match (S57); the shot record carries match='ref1';
  - find('hdri'): P3's rules over STANDIN_HDRIS (the proto catalogue's stand-in ids, invented classes and
    key directions); find('skin'): P6's format (['skin_012', 'index 12: ...'], id order; the oracle never calls it);
  - measures: camera_pose, light, skin_colour and compare_colour from the render's document slots and the stand-in
    tables (exact, no noise; cheek Lab = STANDIN_TONE_LAB[tone] + 100 x the tone offsets, the texture ignored);
    compare_shape from the real authority: current_mm = PlacedFit.observe_placed of the live
    face, target_mm = the same of the target face, se_mm = hypot(K_PAIR * single_image_sd_mm, shot_sd_mm) from the
    fitter's calibration, weak features (a calibration r2 below 0.5, if the calibration has one) left out, plus
    fit_args (P13's print with Q1's current_mm);
  - submit: the kernel and worker close; no rebuild (the stand-in namespaces would not replay on a real backend).
The face edits, the renders, the kernel and the cells are real. e_start / e_final (report-only) = the mean absolute
error of the 10 named features of the live face vs the target face (the authority's numbers, not P25's rebuild).

    CHARGEN_LAPTOP=1 nice -n 19 ~/venvs/chargen-model/bin/python -I -B design/primitives/r2/oracle_dev.py \\
        --out /data/chargen_data/agent_tmp/r2h_oracle/dev/<run> --pairs L2_0101:L2_0202,... [--device GPU]
        [--deadline-s 900] [--small]
MetaHuman-derived files (renders, session folders) stay on D: (CHARGEN_SESSION_BASE under --out); the records hold
cells, printed text and summary numbers only.
"""
import argparse
import collections
import contextlib
import hashlib
import json
import math
import os
import re
import resource
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PRIM = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PRIM))
SS = os.path.join(ROOT, 'scene_server')

STANDIN_NS = ('skin', 'eyes', 'env', 'camera')
STANDIN_HDRIS = [('hdri_011', 'park_nature', 150.0, 35.0), ('hdri_023', 'park_nature', -60.0, 25.0),
                 ('hdri_037', 'park_nature', 20.0, 45.0), ('hdri_052', 'urban_street', 100.0, 20.0),
                 ('hdri_064', 'urban_street', -130.0, 30.0), ('hdri_078', 'urban_street', 5.0, 15.0),
                 ('hdri_091', 'indoor_warm', 60.0, 40.0), ('hdri_105', 'indoor_warm', -20.0, 30.0),
                 ('hdri_118', 'indoor_warm', 170.0, 50.0), ('hdri_131', 'studio', 30.0, 30.0),
                 ('hdri_144', 'studio', -35.0, 35.0), ('hdri_157', 'studio', 0.0, 20.0)]
STANDIN_TONE_LAB = {'T1_light': (68.0, 11.0, 15.0), 'T2_medium': (60.0, 13.0, 18.0), 'T3_tan': (52.0, 15.0, 21.0),
                    'T4_deep': (40.0, 15.0, 20.0)}
START_TONE, SCLERA_L0 = 'T2_medium', 88.0
REFUSED_IDS = re.compile(r'gen0[0-4][0-9]|eval', re.I)        # eval_people and test people never run here
DEV_LIBRARY = 'identity_v21'
TEMPLATE = 'topo:L2_1048'
STANDINS = ('skin/eyes/env/camera calls kept at document level, not rendered', 'match:ref1 = front on the fixed stage',
            'find hdri/skin: stand-in tables (hdri query case and _/space normalised, as P3 will)',
            'dev start rows (stand-in for R3a start draw): the sclera and tone-offset rows set to their api defaults '
            'before the episode', 'measures: stand-in (compare_shape from the authority)',
            'submit: close, no rebuild', 'oracle_tables K/noise/slopes: STANDIN', 'step API: oracle_ports.StepEpisode')


def fold(a):
    return (a + 180.0) % 360.0 - 180.0


def norm(s):
    return ' '.join(str(s).lower().replace('_', ' ').split())


def draw_reference(target_id):
    """The stand-in reference record of a target (deterministic in its id): pose, key light, cheek Lab, sclera L*, and
    the light class the task names."""
    h = hashlib.sha256(f'r2h-dev-ref:{target_id}'.encode()).digest()
    u = [b / 255.0 for b in h[:10]]
    cls = sorted({x[1] for x in STANDIN_HDRIS})[h[10] % 4]
    return {'yaw_deg': round(-12 + 24 * u[0], 1), 'pitch_deg': round(-4 + 8 * u[1], 1),
            'roll_deg': round(-2 + 4 * u[2], 1), 'focal_mm': round(60 + 40 * u[3], 1),
            'key_az_deg': round(-170 + 340 * u[4], 1), 'key_el_deg': round(15 + 40 * u[5], 1),
            'lab': (round(48 + 24 * u[6], 1), round(10 + 6 * u[7], 1), round(13 + 10 * u[8], 1)),
            'sclera_l': round(80 + 12 * u[9], 1), 'light_class': cls,
            'key_fill_ratio': round(4 + 12 * h[11] / 255.0, 2)}


def standin_ratio(h):
    """The stand-in key/fill ratio of a STANDIN_HDRIS row (deterministic in its elevation; the real measure.light
    serves the ratio and no elevation)."""
    return round(3.0 + h[3] / 5.0, 2)


def slots_of(rec):
    """{call: kwargs} of the env, camera, skin and eyes slots in an image record's document snapshot."""
    out = {}
    for (call, _sel), kw in ((rec.get('state') or {}).get('slots') or {}).items():
        if call.split('.', 1)[0] in STANDIN_NS:
            out[call] = dict(kw)
    return out


def make_backend_class(B, S):
    class DevBackend(B.BlenderBackend):
        """BlenderBackend with the R2h-a stand-ins (module docstring). dev: {'target', 'ref'}."""
        dev = None

        def on_prim(self, name, kw, server):
            if name.split('.', 1)[0] in STANDIN_NS:
                self.server = server
                self.standin_calls = getattr(self, 'standin_calls', 0) + 1
                return None
            return super().on_prim(name, kw, server)

        def find(self, kind, query):
            q = norm(query or '')
            if kind == 'hdri':
                rows = sorted((h for h in STANDIN_HDRIS if q in norm(h[0]) or q in norm(h[1])), key=lambda h: h[0])
                return [[h[0], f'{h[1]} HDRI (env.set_hdri)'] for h in rows[:8]]
            if kind == 'skin':
                return [[f'skin_{i:03d}', f'index {i}: stand-in'] for i in range(8)]
            return super().find(kind, query)

        def render(self, views, tier, expression='neutral', server=None):
            real = ['front' if str(v).startswith('match:') else v for v in views]
            out = super().render(real, tier, expression=expression, server=server)
            for v, o in zip(views, out):
                o['shot'] = dict(o['shot'], match=v[6:] if str(v).startswith('match:') else None)
            return out

        # ---- stand-in measures
        def _ref(self):
            return self.dev['ref']

        def _is_match(self, rec):
            return rec.get('kind') == 'reference' or (rec.get('shot') or {}).get('match') == 'ref1'

        def _lab(self, rec):
            if rec.get('kind') == 'reference':
                return tuple(self._ref()['lab'])
            sl = slots_of(rec)
            base = STANDIN_TONE_LAB[(sl.get('skin.set_tone') or {}).get('tone', START_TONE)]
            off = sl.get('skin.set_tone_offset') or {}
            return (base[0] + 100.0 * off.get('lighter_share', 0.0), base[1],
                    base[2] + 100.0 * off.get('warmer_share', 0.0))

        def _sclera(self, rec):
            if rec.get('kind') == 'reference':
                return self._ref()['sclera_l']
            g = (slots_of(rec).get('eyes.set_sclera_brightness') or {}).get('gain', 1.0)
            return SCLERA_L0 + 100.0 * (g - 1.0)

        def features(self, ev):
            fit = self.face.fitter()
            vals = fit.observe_placed(ev.W, ev.t_place)
            return {f: float(v) for f, v in zip(OBSERVED, vals)}

        def target_features(self):
            if self.dev.get('target_f') is None:
                lf = self.face.load(DEV_LIBRARY, self.dev['target'])
                ev = self.face.evaluate({'load': dict(lf.ref), 'start': None, 'fit': None, 'mix': {}, 'sum': {}})
                self.dev['target_f'] = self.features(ev)
            return self.dev['target_f']

        def face_error(self):
            self.update_face()
            cur, tgt = self.features(self.live), self.target_features()
            return sum(abs(cur[f] - tgt[f]) for f in NAMED) / len(NAMED), {f: cur[f] - tgt[f] for f in NAMED}

        def outcomes(self):
            """Q8, report-only: the final light and camera differences from the reference (stand-in numbers from the
            document's slots, as the agent-view measures read them)."""
            sl = slots_of({'state': {'slots': self.server.doc.slots}})
            r, hd = self._ref(), sl.get('env.set_hdri') or {}
            h = next((x for x in STANDIN_HDRIS if x[0] == hd.get('hdri_id')), ('none', 'studio', 0.0, 30.0))
            view = sl.get('camera.set_view') or {}
            return {'light_diff_az_deg': round(fold(h[2] + hd.get('rotation_deg', 0.0) - r['key_az_deg']), 2),
                    'light_diff_el_deg': round(h[3] - r['key_el_deg'], 2),
                    'pose_diff_yaw_deg': round(view.get('yaw_deg', 0.0) - r['yaw_deg'], 2),
                    'pose_diff_pitch_deg': round(view.get('pitch_deg', 0.0) - r['pitch_deg'], 2)}

        def measure(self, name, kw, server):
            self.server = server
            m = name.split('.', 1)[1]
            img = lambda k: server.images[kw[k]]                                      # noqa: E731
            r = self._ref()
            if m == 'camera_pose':
                rec = img('image')
                if self._is_match(rec):
                    yaw, roll, fr = r['yaw_deg'], r['roll_deg'], r
                else:
                    view = slots_of(rec).get('camera.set_view') or {}
                    yaw, roll, fr = view.get('yaw_deg', 0.0), view.get('roll_deg', 0.0), \
                        slots_of(rec).get('camera.set_framing') or {}
                # the real body's keys (scene_server/measure/pose.py): yaw and roll; pitch, distance and lens are
                # always None; Round A: the framing numbers (here the applied ones; None where the stand-in has none)
                return {'kind': 'camera_pose', 'value': {'yaw_deg': round(yaw, 1), 'pitch_deg': None,
                                                         'roll_deg': round(roll, 1), 'distance_m': None,
                                                         'focal_mm': None, 'face_frac': fr.get('face_frac'),
                                                         'face_y': fr.get('face_y'), 'offset_x': fr.get('offset_x')}}
            if m == 'light':
                rec = img('image')
                if self._is_match(rec):
                    az, ratio = r['key_az_deg'], r['key_fill_ratio']
                else:
                    sl = (slots_of(rec).get('env.set_hdri') or {})
                    h = next((x for x in STANDIN_HDRIS if x[0] == sl.get('hdri_id')), ('none', 'studio', 0.0, 30.0))
                    az, ratio = fold(h[2] + sl.get('rotation_deg', 0.0)), standin_ratio(h)
                # the real body's keys (scene_server/measure/light.py): no elevation (key_el_deg is always None)
                return {'kind': 'light', 'value': {'key_az_deg': round(az, 1), 'key_el_deg': None,
                                                   'key_fill_ratio': round(ratio, 2), 'fit_r2': 0.8}}
            if m == 'skin_colour':
                L, a, b = self._lab(img('image'))
                return {'kind': 'colour', 'value': {'L': round(L, 1), 'a': round(a, 1), 'b': round(b, 1),
                                                    'ita_deg': round(math.degrees(math.atan2(L - 50.0, b)), 1)}}
            if m == 'compare_colour':
                r0, r1 = img('ref'), img('render')
                if not self._is_match(r1):
                    raise S.Refused(f'{name}: the render does not match the reference camera, light and ev records '
                                    f'(S57): render match:ref1')
                if kw['region'] == 'sclera':
                    d = (self._sclera(r1) - self._sclera(r0), 0.0, 0.0)
                else:
                    d = tuple(y - x for x, y in zip(self._lab(r0), self._lab(r1)))
                return {'kind': 'colour', 'value': {'de2000': round(math.sqrt(sum(x * x for x in d)), 2),
                                                    'dL': round(d[0], 2), 'da': round(d[1], 2), 'db': round(d[2], 2)}}
            if m == 'compare_shape':
                recs = [server.images[i] for i in kw['renders']]
                if not all(self._is_match(x) for x in recs):
                    raise S.Refused(f'{name}: the renders do not match the references\' camera, light and ev records '
                                    f'(S57): render match:<ref id>')
                self.update_face()
                cur, tgt = self.features(self.live), self.target_features()
                cal = self.face.fitter().cal
                v = {}
                for f in NAMED:
                    c = cal.get(f, {})
                    if isinstance(c.get('r2'), (int, float)) and c['r2'] < 0.5:
                        continue
                    se = math.hypot(K_PAIR * c.get('single_image_sd_mm', 0.5), c.get('shot_sd_mm', 0.0))
                    v[f] = {'target_mm': round(tgt[f], 2), 'se_mm': round(se, 2), 'current_mm': round(cur[f], 2)}
                v['fit_args'] = {**{f'{f}_mm': round(tgt[f], 2) for f in OBSERVED},
                                 **{f'{f}_se_mm': 1.0 for f in OBSERVED}}
                return {'kind': 'shape', 'value': v}
            raise S.Refused(f'{name}: not served by the R2h-a dev stand-in')
    return DevBackend


OBSERVED = NAMED = K_PAIR = None
DEV_START_LABEL = 'dev start rows (stand-in for R3a start draw)'
DOC_NS = ('face', 'skin', 'eyes', 'camera')


def dev_start_rows(ep, O):
    """Dev holds only (13:0x ruling): R3a start documents always set the sclera-brightness and tone-offset
    rows (P5's and P6's start draw); until that lands this hook sets both rows to their api defaults before the
    episode, in a cell outside the transcript. Frozen mode refuses it. Returns the record's 'dev_start_rows'."""
    import importlib
    if O.frozen_mode():
        raise RuntimeError(f'{DEV_START_LABEL}: refused in frozen mode')
    C = importlib.import_module(O.__name__.rsplit('.', 1)[0] + '.oracle_cells')
    api = C.CF._api_args(C.CF._api())
    rows = {call: {a: d['default'] for a, d in api[call].items()} for call in O.BASE_ROWS}
    code = '\n'.join(f'cg.{call}(' + ', '.join(f'{a}={v!r}' for a, v in kw.items()) + ')' for call, kw in rows.items())
    r = ep.run_cell(code)
    if not r.get('ok'):
        raise RuntimeError(f'{DEV_START_LABEL}: the cell failed: {str(r.get("text"))[:300]}')
    return {'label': DEV_START_LABEL, 'rows': rows}


def sclera_state(ep, ref):
    """Report-only (16 Nov rule (d), data for full R3): (the sclera gain, the stand-in sclera dL = the render's L* -
    the reference's) of the document now."""
    g = (slots_of({'state': {'slots': ep.server.doc.slots}}).get('eyes.set_sclera_brightness') or {}).get('gain', 1.0)
    return g, round(SCLERA_L0 + 100.0 * (g - 1.0) - ref['sclera_l'], 3)


def summary(recs):
    """The run's summary.json: counts (oracle_failed by kind among them), clip hits and peak RSS; for full R3 (16
    Nov rule (d)) how often the sclera gate fired and the |dL| left after the single sclera step, over the done
    episodes. Report-only."""
    done = [r for r in recs if (r.get('oracle') or {}).get('status') == 'done' and r.get('sclera')]
    left = sorted(abs(r['sclera']['dL_after']) for r in done)
    return {'not_for_training': True, 'n': len(recs), 'crashes': sum(1 for r in recs if r['crash']),
            'done': sum(1 for r in recs if (r.get('oracle') or {}).get('status') == 'done'),
            'small_done': sum(1 for r in recs if r.get('status') == 'done'),
            'oracle_failed_by_kind': dict(sorted(collections.Counter(
                (r.get('oracle') or {}).get('fail_kind') for r in recs
                if (r.get('oracle') or {}).get('status') == 'oracle_failed').items(), key=lambda kv: str(kv[0]))),
            'episodes_with_clip_hits': sum(1 for r in recs if r.get('clip_hits')),
            'sclera_clip_targets': [r.get('target') for r in recs if any(
                h['call'] == 'eyes.set_sclera_brightness' for h in r.get('clip_hits') or [])],
            'max_worker_rss_kb': max([r.get('worker_maxrss_kb') or 0 for r in recs] or [0]),
            'max_process_rss_kb': max([r.get('process_maxrss_kb') or 0 for r in recs] or [0]),
            'max_children_rss_kb': max([r.get('children_maxrss_kb') or 0 for r in recs] or [0]),
            'sclera_gate_fired': sum(1 for r in done if r['sclera']['gate_fired']), 'sclera_episodes': len(done),
            'sclera_abs_dL_after': {'sorted': left, 'median': statistics.median(left) if left else None,
                                    'max': max(left) if left else None}}


def doc_calls(ep):
    """The document's program over DOC_NS as [(name, kwargs)] (for oracle_r2.clip_hits)."""
    return [(c[0], dict(c[1])) for c in ep.server.doc.program(DOC_NS)]


class DevRunner:
    def __init__(self, ep):
        self.ep = ep

    def run(self, code):
        return self.ep.run_cell(code)

    def submit(self):
        return {'text': 'submit: the episode is over (dev stand-in: no rebuild)', 'images': [], 'ok': True}


def task_content(ref):
    text = (f'Build the person in the references: an adult, photographed under {ref["light_class"]} light. Match the '
            f'face, the skin and the eyes; set the camera and the light to the references. Budget: 24 render units.')
    return [{'type': 'text', 'text': text}] + [{'type': 'image', 'size': [384, 512]} for _ in range(3)]


@contextlib.contextmanager
def patched(mod, name, value):
    old = getattr(mod, name)
    setattr(mod, name, value)
    try:
        yield
    finally:
        setattr(mod, name, old)


def run_episode(EP, B, DevBackend, O, P, start, target, device, log):
    ref = draw_reference(target)
    refs = [{'image_id': f'ref{i}', 'view': v, 'size': [384, 512]}
            for i, v in ((1, 'front'), (2, 'three-quarter left'), (3, 'right 12 deg'))]
    t0 = time.time()
    DevBackend.dev = {'target': target, 'ref': ref, 'target_f': None}
    wenv = {'LD_LIBRARY_PATH': '/usr/lib/wsl/lib', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1'}
    with patched(B, 'BlenderBackend', DevBackend):
        ep = EP.Episode(TEMPLATE, mode='generator', budget=24, threads=2, device=device, kernel=True,
                        label=f'r2h-dev-{start}-{target}', nice=19, worker_env=wenv, refs=refs)
    rec = {'not_for_training': True, 'dev': True, 'standins': list(STANDINS), 'start': start, 'target': target,
           'library': DEV_LIBRARY, 'ref_standin': ref, 'timing': dict(ep.timing)}
    try:
        rec['load'] = {k: v for k, v in ep.load_face(start, library=DEV_LIBRARY).items() if k in ('face', 'library',
                                                                                                 'version', 'placed')}
        rec['dev_start_rows'] = dev_start_rows(ep, O)
        g0, dl0 = sclera_state(ep, ref)
        e0, d0 = ep.backend.face_error()
        step = P.StepEpisode(DevRunner(ep), task_content(ref))
        out, info = P.run_oracle(O.OraclePolicy(task_content(ref)), step)
        e1, d1 = ep.backend.face_error()
        rec['report_only'] = ep.backend.outcomes()
        g1, dl1 = sclera_state(ep, ref)
        gate = O.TB.CONSTANTS['k: eyes.sclera'] * O.TB.CONSTANTS['noise: measure.compare_colour.dL.sclera']
        rec['sclera'] = {'gain_start': g0, 'dL_start': dl0, 'gate': gate, 'gate_fired': abs(dl0) > gate,
                         'gain_final': g1, 'gain_changed': g1 != g0, 'dL_after': dl1,
                         'standin': 'dL from the stand-in sclera measure (slope 100; it reads the gain only, so the '
                                    'measured dL is dL_start), report-only'}
        rec['clip_hits'] = O.clip_hits(doc_calls(ep))
        st = ep.stats()
        rec.update(oracle=info, stop=out['stop'], turns=out['turns'], cells_failed=out['cells_failed'],
                   n_tokens=out['n_tokens'], c13_ok=out['c13_ok'], kept_if_frozen=out['kept_if_frozen'],
                   kept=out['kept'], submit_ok=out['submit_ok'], n_retries=out['n_retries'],
                   e_start=round(e0, 3), e_final=round(e1, 3), gain_mm=round(e0 - e1, 3),
                   face_residual_mm={f: round(x, 2) for f, x in d1.items()},
                   worker_maxrss_kb=(st.get('worker') or {}).get('hwm_kb'),
                   episode_maxrss_kb=st.get('episode_maxrss_kb'), infra_faults=st.get('infra_faults'),
                   cells=[{'code': c['args']['code'] if c['name'] == 'python' else '(submit)', 'ok': c['result']['ok'],
                           'text': c['result']['text']} for t in step.turns for c in t['calls']])
        rec['crash'] = None
    except Exception as e:                                       # noqa: BLE001  (a crash is a result: count it)
        rec['crash'] = f'{type(e).__name__}: {str(e)[:600]}'
    finally:
        try:
            ep.close()
        except Exception as e:                                   # noqa: BLE001
            rec['close_error'] = f'{type(e).__name__}: {str(e)[:300]}'
    rec['wall_s'] = round(time.time() - t0, 1)
    rec['process_maxrss_kb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rec['children_maxrss_kb'] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    log(f'{start}->{target}: crash {rec["crash"]} status {(rec.get("oracle") or {}).get("status")} '
        f'turns {rec.get("turns")} failed {rec.get("cells_failed")} tokens {rec.get("n_tokens")} '
        f'e {rec.get("e_start")}->{rec.get("e_final")} wall {rec["wall_s"]} s')
    return rec


SMALL_TASKS = [   # R3a small families on the real server (R-5: instructed undo only); history = the earlier cell
    {'id': 'dev_undo_face', 'family': 'undo_replace', 'call': 'face.adjust_nose_length', 'args': {'delta_mm': 2.0},
     'history': 'cg.face.adjust_nose_length(delta_mm=1.5)',
     'instruction': '(dev) Undo the last change, then lengthen the nose by 2.0 mm.'},
    {'id': 'dev_edit_skin', 'family': 'instructed_edit', 'call': 'skin.set_tone_offset',
     'args': {'lighter_share': 0.05}, 'history': 'cg.skin.set_tone(tone="T2_medium")',
     'instruction': '(dev) Make the skin lighter: lighter_share 0.05.'},
]


def run_small_episode(EP, B, DevBackend, O, P, start, task, device, log):
    """One small task: load the start face, run the task's history cell (shown as context), then the solver's cells
    and submit. Checks on the document: after undo_replace the history edit is gone and the instructed one is in."""
    t0 = time.time()
    DevBackend.dev = {'target': start, 'ref': draw_reference(start), 'target_f': None}
    wenv = {'LD_LIBRARY_PATH': '/usr/lib/wsl/lib', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1'}
    with patched(B, 'BlenderBackend', DevBackend):
        ep = EP.Episode(TEMPLATE, mode='generator', budget=24, threads=2, device=device, kernel=True,
                        label=f'r2h-dev-small-{task["id"]}', nice=19, worker_env=wenv)
    rec = {'not_for_training': True, 'dev': True, 'standins': list(STANDINS), 'start': start, 'task': task}
    try:
        ep.load_face(start, library=DEV_LIBRARY)
        h = ep.run_cell(task['history'])
        rec['history_ok'] = h['ok']
        step = P.StepEpisode(DevRunner(ep), task['instruction'])
        out = P.run_small({k: task[k] for k in ('id', 'family', 'call', 'args', 'instruction')}, step, frozen=False)
        ops = [[c[0], dict(c[1])] for c in ep.server.doc.program(('face', 'skin'))]
        rec.update(status=out['oracle_status'], undo_kind=out['undo_kind'], cells_failed=out['cells_failed'],
                   n_tokens=out['n_tokens'], doc_program=ops, submit_ok=out['submit_ok'],
                   cells=[{'code': c['args'].get('code', '(submit)'), 'ok': c['result']['ok'],
                           'text': c['result']['text']} for t in step.turns for c in t['calls']])
        rec['crash'] = None
    except Exception as e:                                       # noqa: BLE001
        rec['crash'] = f'{type(e).__name__}: {str(e)[:600]}'
    finally:
        try:
            ep.close()
        except Exception as e:                                   # noqa: BLE001
            rec['close_error'] = f'{type(e).__name__}: {str(e)[:300]}'
    rec['wall_s'] = round(time.time() - t0, 1)
    log(f'small {task["id"]} on {start}: crash {rec["crash"]} status {rec.get("status")} '
        f'program {rec.get("doc_program")}')
    return rec


def main(argv=None):
    global OBSERVED, NAMED, K_PAIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--pairs', required=True, help='start:target,... (identity_v21 ids; dev faces only)')
    ap.add_argument('--device', default='GPU', choices=('GPU', 'CPU'))
    ap.add_argument('--deadline-s', type=float, default=900.0, help='start no episode after this many seconds')
    ap.add_argument('--small', action='store_true', help='also run SMALL_TASKS on the first pair\'s start face')
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out)
    if not out.startswith('/data/chargen_data/agent_tmp/r2h_oracle/'):
        raise SystemExit('--out must be under /data/chargen_data/agent_tmp/r2h_oracle/ (renders are MetaHuman-'
                         'derived)')
    pairs = [tuple(p.split(':')) for p in a.pairs.split(',') if p]
    for p in pairs:
        if len(p) != 2 or any(REFUSED_IDS.search(x) for x in p):
            raise SystemExit(f'refused pair {p!r}: dev faces only (never eval_people, never gen000-gen049)')
    os.makedirs(out, exist_ok=True)
    sess = os.path.join(out, 'sessions')
    os.makedirs(sess, mode=0o700, exist_ok=True)
    os.environ['CHARGEN_SESSION_BASE'] = sess
    os.environ['CHARGEN_LAPTOP'] = '1'
    if SS not in sys.path:
        sys.path.insert(0, SS)
    import episode as EP
    import backend as B
    import server as S
    sys.path.insert(0, os.path.dirname(PRIM))
    import importlib.util
    spec = importlib.util.spec_from_file_location('r2', os.path.join(HERE, '__init__.py'),
                                                  submodule_search_locations=[HERE])
    mod = importlib.util.module_from_spec(spec)
    sys.modules['r2'] = mod
    spec.loader.exec_module(mod)
    import importlib
    O = importlib.import_module('r2.oracle_r2')
    P = importlib.import_module('r2.oracle_ports')
    sys.path.insert(0, os.path.join(PRIM, 'serverlib'))
    import fit_measured as FM
    OBSERVED, NAMED, K_PAIR = tuple(FM.OBSERVED), tuple(FM.OBSERVED[:10]), FM.K_PAIR
    assert NAMED == O.FACE_FEATURES, (NAMED, O.FACE_FEATURES)
    DevBackend = make_backend_class(B, S)
    logf = open(os.path.join(out, 'dev.log'), 'a')

    def log(s):
        line = f'{time.strftime("%H:%M:%S")} {s}'
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()
    t0 = time.time()
    recs = []
    for start, target in pairs:
        if time.time() - t0 > a.deadline_s:
            log(f'deadline: {start}->{target} not started')
            break
        r = run_episode(EP, B, DevBackend, O, P, start, target, a.device, log)
        recs.append(r)
        with open(os.path.join(out, f'ep_{start}_{target}.json'), 'w') as f:
            json.dump(r, f, indent=1, default=str)
    if a.small:
        for task in SMALL_TASKS:
            if time.time() - t0 > a.deadline_s:
                log(f'deadline: small {task["id"]} not started')
                break
            r = run_small_episode(EP, B, DevBackend, O, P, pairs[0][0], task, a.device, log)
            recs.append(r)
            with open(os.path.join(out, f'small_{task["id"]}.json'), 'w') as f:
                json.dump(r, f, indent=1, default=str)
    summ = summary(recs)
    with open(os.path.join(out, 'summary.json'), 'w') as f:
        json.dump(summ, f, indent=1)
    log(f'summary {json.dumps(summ)}')
    return 0 if not summ['crashes'] else 1


if __name__ == '__main__':
    sys.exit(main())
