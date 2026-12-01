"""GATE A of the fitter round: the full-shape result reached through the tools end to end. Per person of
the dev and eval truth packs: a generator-mode server on the R3a start (the pooled-mean head, runner/r3a_faces'
authority) with the person's reference photos, the real measure service (venv_tools), then the two calls the model
would make in one cell:

    f = cg.measure.face_fit(images=[ref1, ref2, ref3], rest=[...], exclude=[...])
    cg.face.set_shape(weights=f['shape']['weights'])

GT_AUTO=1: the call names the photos only (no rest, no exclude): the tool's own read decides, as the served
measure.face_fit now does; the rows' reads are kept.
A photo the service refuses as turned too far (yaw > 60) is left out and the fit called again, as the refusal says
(gate.py's (c) used it). rest and exclude are gate.py (c)'s choices (a photo read at rest holds its expression at zero; a smile or parted lips
leaves its mouth points out), from gate_a.jsonl's stored flags. The call log is then scored by reward v3 as a record
(rl0_lib.Scorer: the shape term's g3 on the seen points), and the built head is compared with gate.py's (c) all-photos
head (the same fit outside the tools). One overlay image of the first person is kept for looking at.
Authority python (the authority venv), no Blender. Outputs hold mm against true heads: D: only, never git.

    <python> -I -B gate_tool.py TREE GATE_A.jsonl PHOTOS.jsonl OUT.jsonl OVERLAY_DIR [N]
"""
import hashlib
import json
import os
import re
import shutil
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
TREE, GATE, PHOTOS, OUT, OVDIR = sys.argv[1:6]
N = int(sys.argv[6]) if len(sys.argv) > 6 else 0
START = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev/pool/pool_mean_state.json'
PACKS = ('/data/chargen_data/agent_tmp/rl0/truth_ra1_dev', '/data/chargen_data/agent_tmp/rl0/truth_ra1_eval')
FITM = os.path.join(os.environ.get('CHARGEN_FITTER_DIR') or '/data/chargen_data/agent_tmp/fitter/model', 'fit_model_v2.npz')


def main():
    for p in (os.path.join(TREE, 'scene_server'), os.path.join(TREE, 'tools', 'rl0'), TREE):
        sys.path.insert(0, p)
    import numpy as np
    import backend as B
    import server as S
    import rl0_lib as RL
    import runner.r3a_faces as F
    from scene_server.measure import photo_fit as PF
    M = RL.FaceModel(TREE, START, {})
    scorers = {pk: RL.Scorer(TREE, pk, M) for pk in PACKS}
    owner = {str(p): pk for pk in PACKS for p in np.load(pk + '.npz')['pids']}
    FM = PF.FitModel(FITM)
    sha = hashlib.sha256(open(START, 'rb').read()).hexdigest()
    fa = F.authority_class()({F.POOL_MEAN_FACE: {'path': START, 'sha256': sha}}, screening=True)
    gate = {json.loads(ln)['pid']: json.loads(ln) for ln in open(GATE)}
    photos = {}
    for ln in open(PHOTOS):
        r = json.loads(ln)
        if r.get('found') and r.get('pts') and r.get('mp_pose'):
            photos.setdefault(r['pid'], []).append(r)
    pids = [p for p in sorted(gate) if p in owner and p in photos and 'c_all' in gate[p]]
    if N:
        pids = pids[:N]
    if os.environ.get('GT_PIDS'):                           # 'pid,pid,...': only these people (a second pass)
        want = set(os.environ['GT_PIDS'].split(','))
        pids = [p for p in pids if p in want]
    if os.environ.get('GT_SLICE'):                          # 'a:b': one shard of the people (parallel runs)
        a, b_ = (int(x) for x in os.environ['GT_SLICE'].split(':'))
        pids = pids[a:b_]
    os.makedirs(OVDIR, exist_ok=True)
    print('people', len(pids), flush=True)
    with open(OUT, 'w') as out:
        for k, pid in enumerate(pids):
            t0 = time.time()
            g = gate[pid]
            phs = sorted(photos[pid], key=lambda x: x['ref'])
            flags = {r['ref']: r['flags'] for r in g['photos']}
            refs = [{'image_id': ph['ref'], 'view': ph['shot'], 'size': [ph['W'], ph['H']], 'file': ph['path']}
                    for ph in phs]
            b = B.BlenderBackend(worker=None, face=fa, built=('face',), mode='generator', refs=refs,
                                 template={'kind': 'topo', 'face': F.POOL_MEAN_FACE, 'library': F.LIBRARY_NAME,
                                           'id': f'topo:{F.POOL_MEAN_FACE}'})
            s = S.Server(b, budget=24)
            b.bind(s)
            b.load_face(F.POOL_MEAN_FACE, F.LIBRARY_NAME, sha256=sha)
            tok = s.attach('gate')
            ids = [ph['ref'] for ph in phs]
            rest = [i for i in ids if not any(flags[i].values())]
            excl = [f'{i}:mouth' for i in ids if flags[i]['smile'] or flags[i]['lips_apart']]
            row = {'pid': pid, 'photos': len(ids), 'rest': rest, 'exclude': excl, 'dropped': []}
            while True:
                s.begin('cell', client=tok)
                args = {'images': ids} if os.environ.get('GT_AUTO') else {'images': ids, 'rest': rest, 'exclude': excl}
                fit = s.handle('measure.face_fit', args, client=tok)
                turned = re.match(r'face_fit: (ref\d) is turned too far', fit.get('error', ''))
                if not turned or len(ids) == 1:
                    break
                s.end(False)                           # as the refusal says: fit on the other photos (a new cell)
                drop = turned.group(1)
                row['dropped'].append(drop)
                ids = [i for i in ids if i != drop]
                rest = [i for i in rest if i != drop]
                excl = [e for e in excl if not e.startswith(drop + ':')]
            if 'error' in fit:
                s.end(False)
                row['error'] = fit['error'][:300]
                row['service_down'] = [d.get('detail', '')[:600] for d in b.details.items][-2:]
            else:
                fit = fit['ok']
                w = fit['value']['shape']['weights']
                r = s.handle('face.set_shape', {'weights': w}, client=tok)
                end = s.end('error' not in r)
                row['set_shape'] = 'ok' if 'error' not in r else r['error'][:300]
                row['text'] = fit.get('text', '')[:1500]
                row['reads'] = {v['image']: {k: v.get(k) for k in ('reads', 'mouth', 'call')}
                                for k_, v in fit['value'].items() if k_.startswith('photo')}
                row['shown'] = end.get('shown') if isinstance(end, dict) else None
                calls = [{'turn': 0, 'name': n, 'args': a} for n, a in s.doc.program(B.SD.CHAR_NS)]
                rec = {'meta': {'person_id': pid, 'runner': {'submitted': True, 'rebuild_ok': True, 'same': True,
                                                             'rebuild': {'status': 'ok'},
                                                             'start_face': {'sha256': M.start_sha256}}},
                       'turns': [], 'server_calls': calls}
                rw, priv = scorers[owner[pid]].score(rec, tokens=0)
                row['calls'] = [c['name'] for c in calls]
                row['reward_shape'] = (rw.get('terms') or {}).get('shape')
                row['g3_tool'] = priv['shape']['final']['g3']
                row['g3_start'] = priv['shape']['start']['g3']
                row['regions_tool'] = priv['shape']['final']['regions']
                row['g3_gate_c_all'] = (g['c_all'].get('shape') or {}).get('g3')
                zg = np.asarray(g['c_all']['z'], np.float64)
                hg = M.built({}, shape=FM.weights(zg))
                row['max_mm_vs_gate_head'] = round(float(np.abs(b.update_face().rest - hg).max()), 5)
                row['max_w_vs_gate'] = round(float(np.abs(np.asarray(w) - np.asarray(FM.weights(zg))).max()), 5)
                if k == 0 and not os.environ.get('GT_SLICE', '0:').startswith(tuple('123456789')):
                    for oid in (row['shown'] or []):
                        im = s.images.get(oid)
                        if im and im.get('kind') == 'overlay' and im.get('path'):
                            shutil.copyfile(im['path'], os.path.join(OVDIR, f'{pid}_{oid}_of_{im["source"]}.png'))
            row['seconds'] = round(time.time() - t0, 2)
            out.write(json.dumps(row) + '\n')
            out.flush()
            s.close()
            b.close()
            print(k, pid, row.get('g3_tool'), row.get('g3_gate_c_all'), row.get('error', ''), row['seconds'],
                  flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
