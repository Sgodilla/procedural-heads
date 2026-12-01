"""Write a lk_render job from a fit folder.  mkjob.py FIT_DIR OUT_DIR JOB.json MODE [albedo.png] [extra.json]
MODE: clay | skin | textured"""
import json
import sys

fit_dir, out_dir, job, mode = sys.argv[1:5]
alb = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != '-' else None
extra = json.load(open(sys.argv[6])) if len(sys.argv) > 6 else {}
fit = json.load(open(f'{fit_dir}/fit.json'))
TEMPLATE = '/data/chargen_data/agent_tmp/r3b/b/stage_rv6_dev/template/mh01'
LIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'


def fitted_view(name, vname, scale):
    v = fit['views'][vname]
    out = {'name': name, 'cam': v['cam'], 'center': v['center'], 'scale': scale, 'spp': extra.get('spp', 96)}
    if 'ev' in extra:
        out['ev'] = extra['ev']
    return out


heads = []
skin = extra.get('skin', {'index': 0, 'tone': 'T3_tan'})
if mode == 'clay':
    # neutral head, front/side/3-4 with the front camera's distance; posed q34 at the photo camera
    import numpy as np
    v = fit['views']['front']
    R = np.array(v['cam']['R'])
    views = []
    for nm, yaw in (('clay_front', 0.0), ('clay_side', 90.0), ('clay_q34', 40.0)):
        a = np.radians(yaw)
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        flip = np.diag([1.0, -1.0, -1.0])
        cam = dict(v['cam'], R=(flip @ Ry.T).tolist(), t=[0.0, 0.0, v['cam']['t'][2]], W=900, H=1100,
                   f=v['cam']['f'] * 900 / v['cam']['W'] * 0.8)
        views.append({'name': nm, 'cam': cam, 'center': v['center'], 'scale': 1.0, 'spp': 64})
    heads.append({'name': 'clay', 'rest_npy': f'{fit_dir}/neutral.npy', 'clay': True, 'skin': skin, 'views': views})
    heads.append({'name': 'clay_posed', 'rest_npy': f'{fit_dir}/posed_q34.npy', 'clay': True, 'skin': skin,
                  'views': [fitted_view('clay_q34_photo', 'q34', 0.5)]})
else:
    h = {'name': mode, 'skin': skin, 'eyes': extra.get('eyes', {}), 'hair': extra.get('hair'),
         'brows': extra.get('brows'), 'albedo_png': alb, 'env': extra.get('env'), 'sss_mult': extra.get('sss_mult')}
    heads.append(dict(h, name=mode + '_q34', rest_npy=f'{fit_dir}/posed_q34.npy', views=[fitted_view(f'{mode}_q34', 'q34', 0.5)]))
    heads.append(dict(h, name=mode + '_front', rest_npy=f'{fit_dir}/posed_front.npy',
                      views=[fitted_view(f'{mode}_front', 'front', 0.6)]))
json.dump({'template': TEMPLATE, 'lib': LIB, 'out_dir': out_dir, 'heads': heads}, open(job, 'w'), indent=1)
print('wrote', job)
