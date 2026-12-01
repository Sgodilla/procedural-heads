"""Job: every library hair style on the library mean head, front camera (for the hair-choice table)."""
import json
import os
import numpy as np

O = '/data/chargen_data/agent_tmp/studio/likeness'
z = np.load(f'{O}/model/pca.npz')
np.save(f'{O}/model/mean.npy', z['mean'].astype(np.float32))
styles = list(json.load(open(os.path.expandvars('${CHARGEN_REPO}/mh_hair2/styles2.json')))['styles'])
ctr = z['mean'][:24049].mean(0).tolist()
cam = {'W': 900, 'H': 1100, 'R': np.diag([1.0, -1.0, -1.0]).tolist(), 't': [0.0, 1.5, 110.0], 'f': 2400.0}
heads = []
for s in styles + ['none']:
    heads.append({'name': f'hair_{s}', 'rest_npy': f'{O}/model/mean.npy', 'skin': {'index': 0, 'tone': 'T3_tan'},
                  'hair': None if s == 'none' else {'style': s, 'melanin': 0.95, 'redness': 0.1},
                  'brows': {'melanin': 0.95, 'redness': 0.1},
                  'views': [{'name': f'hair_{s}', 'cam': cam, 'center': ctr, 'scale': 1.0, 'spp': 32}]})
json.dump({'template': '/data/chargen_data/agent_tmp/r3b/b/stage_rv6_dev/template/mh01',
           'lib': '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib', 'out_dir': f'{O}/hairtable', 'heads': heads},
          open(f'{O}/job_hairtable.json', 'w'), indent=1)
print(len(heads), styles)
