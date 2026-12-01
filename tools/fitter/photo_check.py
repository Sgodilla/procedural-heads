"""GATE C's photo check (the fitter round): the new fit steps on a real photo, rendered with LIBRARY skin
only (no photo pixels on the head). Evaluation only: nothing here is training data, and the outputs stay on D:.

One generator session on the MetaHuman template (Round A's dev stage, the pooled-mean start, studio rig, grey world,
no HDRI) with two reference images: ref1 the build photo, ref2 the unseen test photo (cropped to the one person).
  1  measure.face_fit(images=[ref1], rest=REST, exclude=EXCLUDE), then face.set_shape(weights) (the overlay is kept)
  2  hair: a library groom and colour given as numbers (HAIR); eyes at their default
  3  skin: library texture SKIN_INDEX; the tone of the four whose front render's cheek L* (measure.skin_colour) is
     nearest the build photo's (a colour rule, never the likeness score)
  4  renders at P2: the front view, and the test photo's pose: camera.set_view(yaw, roll) from measure.camera_pose of
     ref2 (pitch is not measured: 0)
Laptop under the Blender lock (the caller holds it); CPU or GPU.

    <python> -I -B photo_check.py TREE BUILD_PHOTO TEST_PHOTO OUT_DIR [GPU|CPU]
"""
import hashlib
import json
import os
import sys
import time

TREE, BUILD, TEST, OUT = sys.argv[1:5]
DEVICE = sys.argv[5] if len(sys.argv) > 5 else 'CPU'
STAGE = '/data/chargen_data/agent_tmp/r3b/b/stage_ra_dev'
START = f'{STAGE}/pool/pool_mean_state.json'
CHAR = f'{STAGE}/template/mh01'
REST, EXCLUDE = [], ['ref1:mouth']            # the build photo smiles: no rest, its mouth points left out
HAIR = [('hair.grow_style', {'style': 'twa_4c', 'seed': 0}),
        ('hair.set_colour', {'melanin': 0.97, 'redness': 0.0, 'grey_share': 0.4})]
SKIN_INDEX = 0
TONES = ('T1_light', 'T2_medium', 'T3_tan', 'T4_deep')


def as_png(src, dst):
    from PIL import Image
    im = Image.open(src).convert('RGB')
    im.save(dst)
    return list(im.size)


def main():
    sys.path.insert(0, os.path.join(TREE, 'runner'))
    import r3a_render as R
    os.makedirs(OUT, exist_ok=True)
    refs = []
    for iid, src in (('ref1', BUILD), ('ref2', TEST)):
        dst = os.path.join(OUT, f'{iid}.png')
        size = as_png(src, dst)
        refs.append({'image_id': iid, 'view': 'photo', 'size': size, 'file': dst})
    sha = hashlib.sha256(open(START, 'rb').read()).hexdigest()
    s = R.Session({R._imports()[2].POOL_MEAN_FACE: {'path': START, 'sha256': sha}}, 'fitter-photo-check',
                  device=DEVICE, threads=6, template=f'mh:{CHAR}')
    log = {'device': DEVICE}
    try:
        b = s.backend
        b._refs = [dict(r) for r in refs]                      # the references, then a server that serves them
        s.server = s.S.Server(b, budget=400)
        b.bind(s.server)
        s.tok = s.server.attach('control')
        s.load_face(s.F.POOL_MEAN_FACE, sha)
        s.cell('start', [(r['name'], r['args']) for r in R.pool_start_rows({'skin': [], 'ref': 'front'}, s.built)])
        r = s.cell('fit', [('measure.face_fit', {'images': ['ref1'], 'rest': REST, 'exclude': EXCLUDE})])[0]['ok']
        log['fit_text'] = r['text']
        w = r['value']['shape']['weights']
        if os.environ.get('PC_WEIGHTS'):               # 29 Nov: a variant's weights (obama_fit.py), in place of the fit's
            w = json.load(open(os.environ['PC_WEIGHTS']))
            log['weights_from'] = os.environ['PC_WEIGHTS']
        ov = r['value'].get('photo1', {}).get('overlay')
        if ov and s.server.images.get(ov, {}).get('path'):
            import shutil
            shutil.copyfile(s.server.images[ov]['path'], os.path.join(OUT, 'overlay_ref1.png'))
        s.cell('shape', [('face.set_shape', {'weights': w})])
        s.cell('hair', HAIR)
        photo = s.cell('photo skin read', [('measure.skin_colour', {'image': 'ref1', 'region': 'cheeks'})])[0]['ok']
        log['photo_skin'] = photo['text']
        L_photo = float(photo['value']['L'])
        trials = {}
        for tone in TONES:
            s.cell(f'tone {tone}', [('skin.set_texture', {'index': SKIN_INDEX}), ('skin.set_tone', {'tone': tone})])
            img = s.render(f'tone {tone} render', 'P1')
            m = s.cell(f'tone {tone} read', [('measure.skin_colour', {'image': img['image_id'], 'region': 'cheeks'})])
            v = m[0]['ok']['value']
            trials[tone] = float(v['L']) if v.get('L') is not None else None
        log['tone_L'] = trials
        log['photo_L'] = L_photo
        tone = min((t for t in TONES if trials[t] is not None), key=lambda t: abs(trials[t] - L_photo))
        log['tone'] = tone
        pose = s.cell('test pose', [('measure.camera_pose', {'image': 'ref2'})])[0]['ok']
        log['test_pose'] = pose['text']
        pv = pose['value']
        yaw = float(pv.get('yaw_deg') or 0.0)
        roll = float(pv.get('roll_deg') or 0.0)
        log['view'] = {'yaw_deg': round(yaw, 1), 'roll_deg': round(roll, 1)}
        view = {'yaw_deg': round(max(-95.0, min(95.0, yaw)), 1), 'pitch_deg': 0.0,
                'roll_deg': round(max(-15.0, min(15.0, roll)), 1)}
        # PC_TONES (after the first run): the photo's cheeks read L* 71 under its flash, so the L* rule picked
        # the lightest class; the run renders each class named here (the likeness build's library tone is T2_medium)
        extra = [t for t in os.environ.get('PC_TONES', '').split(',') if t]
        for t in extra or [tone]:
            sfx = f'_{t}' if extra else ''
            s.cell(f'skin {t}', [('skin.set_texture', {'index': SKIN_INDEX}), ('skin.set_tone', {'tone': t}),
                                 ('camera.set_view', {'yaw_deg': 0.0, 'pitch_deg': 0.0, 'roll_deg': 0.0})])
            R.keep_image(s.render(f'front render {t}', 'P2'), os.path.join(OUT, f'render_front{sfx}.png'))
            s.cell(f'test view {t}', [('camera.set_view', view)])
            R.keep_image(s.render(f'test pose render {t}', 'P2'), os.path.join(OUT, f'render_test_pose{sfx}.png'))
    finally:
        s.close()
        json.dump(log, open(os.path.join(OUT, 'log.json'), 'w'), indent=1)
    print(json.dumps(log, indent=1)[:3000])
    print('done', flush=True)


if __name__ == '__main__':
    main()
