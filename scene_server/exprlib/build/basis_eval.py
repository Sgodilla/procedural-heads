"""One preset rig -> the posed deltas of every table row (all 9 LOD0 meshes, DNA cm). Blender + the converter.
blender -b ... -P basis_eval.py -- TREE DNA OUT.npz"""
import json, os, sys, time
argv = sys.argv[sys.argv.index('--') + 1:]
tree, dna, out = argv[:3]
sys.path.insert(0, os.path.join(tree, 'mh_trial', 'blender'))
sys.path.insert(0, os.path.join(tree, 'scene_server', 'exprlib'))
import bpy, numpy as np
import ph_addon, mh_head
import table as T
NAMES = ['head_lod0_mesh', 'teeth_lod0_mesh', 'saliva_lod0_mesh', 'eyeLeft_lod0_mesh', 'eyeRight_lod0_mesh',
         'eyeshell_lod0_mesh', 'eyelashes_lod0_mesh', 'eyeEdge_lod0_mesh', 'cartilage_lod0_mesh']
t0 = time.time()
ph_addon.enable()
ph_addon.check_dna(dna)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
inst = ph_addon.import_head(dna, face_board=True)
ph_addon.suspend(inst)
ph_addon.import_shape_keys(inst)
poser = ph_addon.RawPoser(inst)
meshes = {ph_addon.dna_mesh_name(inst, o): o for o in ph_addon.meshes_of(inst)}
t1 = time.time()


def ev():
    V = np.concatenate([mh_head.eval_world_verts(meshes[n]) for n in NAMES])
    return np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1) * 100.0          # Blender m -> DNA cm (x, y up, z front)


poser.pose({})
V0 = ev()
rows = T.rows()
D = np.zeros((len(rows), len(V0), 3), np.float32)
missing, masks = {}, {}
for k, (name, ctrl) in enumerate(rows):
    r = poser.pose(ctrl)
    if r['missing']:
        missing[name] = r['missing']
    masks[name] = r['masks_nonzero']
    D[k] = (ev() - V0).astype(np.float32)
poser.pose({})
back = float(np.abs(ev() - V0).max())
np.savez(out + '.tmp.npz', V0=V0.astype(np.float32), D=D, rows=np.array([n for n, _ in rows]),
         meta=np.array(json.dumps({'dna': os.path.basename(dna), 'table': T.VERSION, 'missing': missing, 'masks': masks,
                                   'neutral_back_cm': back, 'import_s': round(t1 - t0, 1),
                                   'pose_s': round(time.time() - t1, 1), 'finite': bool(np.isfinite(D).all())})))
os.replace(out + '.tmp.npz', out)
print('@@BASIS_EVAL@@', os.path.basename(out), 'missing', len(missing), 'back', back, 'max cm', float(np.abs(D).max()),
      round(time.time() - t0, 1), 's', flush=True)
