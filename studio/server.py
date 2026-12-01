"""The chargen studio server (127.0.0.1:6490): a local 3D viewer of MetaHuman heads and the likeness-v1 photo fitter.

Localhost only: the MetaHuman meshes, strands and textures it serves are built from your own MetaHuman export and stay
on your machine. Serves:
  - the 6-part UV-split LOD0 MetaHuman topology (head, teeth, eyeL, eyeR, eyeShell, eyelashes)
  - 51 ARKit blendshapes baked from the MetaHuman rig (if CHARGEN_STUDIO_DEMO holds arkit50_deltas.npz)
  - strand hair and skin-bound strand eyebrows (/api/groom/<head>/<style>)
  - eye colour presets (/api/tex/eye/<preset>) and the MetaHuman skin maps
  - photo upload -> likeness-v1 (general_fitter.py -> likeness/pipeline.py)
  - the demo's comparison heads and pictures from CHARGEN_STUDIO_DEMO (not shipped)
"""
import base64
import io
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np
from PIL import Image

STUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(STUDIO_DIR, 'web')
JOBS_DIR = os.path.join(STUDIO_DIR, 'jobs')
# The demo's data (not shipped): the demo photos (photos/front.jpg, photos/q34.jpg), the comparison heads
# (heads/dna_slider_fit.npy: the earlier DNA-slider fit; heads/round_a_fit.npy; heads/mean_rest.npy) and their pictures.
DEMO_DIR = os.environ.get('CHARGEN_STUDIO_DEMO', '/data/chargen_data/studio_demo')
MH_LIB = '/data/chargen_data/metahuman/lib_2026-11-10/mh_lib'
LFM3_PY = os.path.expanduser('~/venvs/chargen-model/bin/python')

sys.path.insert(0, STUDIO_DIR)
import mesh_pack as MP  # noqa: E402
import groom_pack as GP  # noqa: E402

os.makedirs(JOBS_DIR, exist_ok=True)
TOPO = MP.load_or_build_topology()
TOPO_BIN = MP.pack_topology_binary(TOPO)
ARKIT_BIN_CACHE = {'data': None}
GROOM_CACHE = {}
EYE_TEX_CACHE = {}


def get_arkit_bin():
    if ARKIT_BIN_CACHE['data'] is None:
        ARKIT_BIN_CACHE['data'] = MP.pack_arkit_binary(TOPO)
    return ARKIT_BIN_CACHE['data']


def get_eye_texture_png(preset='dark_brown'):
    """Serve realistic MetaHuman eye textures with pure white sclera and true iris pigmentation."""
    if preset in EYE_TEX_CACHE:
        return EYE_TEX_CACHE[preset]
    preset_paths = {
        'dark_brown': os.path.join(MH_LIB, 'eyes', 'colours', 'preset_001_brown', 'Eyes_Color.png'),
        'brown': os.path.join(MH_LIB, 'eyes', 'colours', 'preset_001_brown', 'Eyes_Color.png'),
        'hazel': os.path.join(MH_LIB, 'eyes', 'colours', 'preset_007_hazel_green', 'Eyes_Color.png'),
        'blue': os.path.join(MH_LIB, 'eyes', 'colours', 'preset_004_blue_grey', 'Eyes_Color.png'),
        'grey': os.path.join(MH_LIB, 'eyes', 'colours', 'preset_012_light_grey', 'Eyes_Color.png'),
    }
    fp = preset_paths.get(preset, preset_paths['dark_brown'])
    im = Image.open(fp).convert('RGB')
    if preset == 'dark_brown':
        # Deepen ONLY the central iris disk to rich dark espresso brown while keeping sclera pure! The disk's outer
        # radius and soft width (UV) are set on Epic's eye layout, so they come from the anchor file (EYE_UV).
        hair_dir = os.path.join(os.path.dirname(STUDIO_DIR), 'mh_hair')
        if hair_dir not in sys.path:
            sys.path.append(hair_dir)
        import mh_topology
        disk = mh_topology.anchor_set('EYE_UV')
        arr = np.asarray(im, dtype=np.float32) / 255.0
        H, W = arr.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        r = np.sqrt(((xx / W) - 0.5) ** 2 + ((yy / H) - 0.5) ** 2)
        iris_m = np.clip((float(disk['dark_disk_radius']) - r) / float(disk['dark_disk_soft']), 0.0, 1.0)[..., None]
        # Rich espresso dark brown darkening on iris only, crisp clean sclera outside!
        dark_iris = np.power(np.clip(arr, 0.0, 1.0), 1.95) * np.array([0.48, 0.36, 0.28], dtype=np.float32)
        arr = arr * (1.0 - iris_m) + dark_iris * iris_m
        im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format='PNG', compress_level=3)
    data = buf.getvalue()
    EYE_TEX_CACHE[preset] = data
    return data


def resolve_head_npy(hid):
    if hid == 'obama_new':
        return os.path.join(DEMO_DIR, 'heads', 'dna_slider_fit.npy')
    if hid == 'obama_old':
        return os.path.join(DEMO_DIR, 'heads', 'round_a_fit.npy')
    if hid == 'mean':
        return os.path.join(DEMO_DIR, 'heads', 'mean_rest.npy')
    if re.fullmatch(r'[a-zA-Z0-9_-]{4,40}', hid):
        p = os.path.join(JOBS_DIR, hid, 'fitted_neutral.npy')
        if os.path.isfile(p):
            return p
    return None


def likeness_rules(npy):
    """Hair rule of a likeness-v1 job (from the likeness.json next to its fitted_neutral.npy), or None."""
    lp = os.path.join(os.path.dirname(npy), 'likeness.json')
    if not os.path.isfile(lp):
        return None
    try:
        h = json.load(open(lp)).get('hair') or {}
        return {'style': h.get('style') or 'none', 'grey_frac': h.get('grey_frac')}
    except Exception:  # noqa: BLE001
        return None


class Handler(BaseHTTPRequestHandler):
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, data, ctype='application/octet-stream', code=200, cache='public, max-age=3600'):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', cache)
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path, ctype=None, cache='no-store'):
        if not path or not os.path.isfile(path):
            self.send_json({'error': 'not found'}, 404)
            return
        if ctype is None:
            ctype = mimetypes.guess_type(path)[0] or 'application/octet-stream'
        with open(path, 'rb') as f:
            data = f.read()
        self.send_bytes(data, ctype=ctype, cache=cache)

    def do_GET(self):
        parsed = urlparse(self.path)
        p = parsed.path

        if p in ('/', '/index.html'):
            return self.send_file(os.path.join(WEB_DIR, 'index.html'), 'text/html; charset=utf-8')
        if p.startswith('/static/'):
            rel = p[len('/static/'):]
            if '..' in rel or rel.startswith('/'):
                return self.send_json({'error': 'bad path'}, 400)
            return self.send_file(os.path.join(WEB_DIR, rel))

        if p == '/api/topology':
            return self.send_bytes(TOPO_BIN, 'application/octet-stream')
        if p == '/api/arkit':
            data = get_arkit_bin()
            if data is None:
                return self.send_json({'error': 'ARKit blendshape basis unavailable'}, 503)
            return self.send_bytes(data, 'application/octet-stream')

        if p.startswith('/api/head/'):
            hid = p[len('/api/head/'):]
            npy = resolve_head_npy(hid)
            if not npy or not os.path.isfile(npy):
                return self.send_json({'error': f'head {hid} not found'}, 404)
            rest = np.load(npy)
            return self.send_bytes(MP.pack_head_positions_binary(rest, TOPO), 'application/octet-stream', cache='no-store')

        # Strand hair and skin-bound eyebrow strands for the viewer (groom_pack.py)
        m_g = re.fullmatch(r'/api/groom/([a-zA-Z0-9_-]{3,40})/([a-zA-Z0-9_-]{3,32})', p)
        if m_g:
            hid, style = m_g.group(1), m_g.group(2)
            npy = resolve_head_npy(hid)
            if not npy or not os.path.isfile(npy):
                return self.send_json({'error': 'head not found'}, 404)
            mtime = int(os.path.getmtime(npy))
            grey = 0.26 if style == 'obama_fade' else 0.08
            lk = likeness_rules(npy)
            if lk is not None:
                # likeness-v1 job: 'auto' = the hair style chosen by the photo rule; grey share measured from the photo
                if style == 'auto':
                    style = lk['style']
                if lk.get('grey_frac') is not None:
                    grey = float(lk['grey_frac'])
            elif style == 'auto':
                style = 'obama_fade'
            ckey = (hid, style, mtime)
            if ckey not in GROOM_CACHE:
                rest = np.load(npy)
                GROOM_CACHE[ckey] = GP.pack_groom_binary(rest, style=style, grey_frac=grey)
            return self.send_bytes(GROOM_CACHE[ckey], 'application/octet-stream', cache='no-store')

        # MetaHuman 2K skin textures
        m = re.fullmatch(r'/api/tex/skin/(\d{1,3})/(s[0-3])/(basecolor|normal|cavity)', p)
        if m:
            idx, tone, kind = int(m.group(1)), m.group(2), m.group(3)
            if not 0 <= idx < 153:
                return self.send_json({'error': 'bad skin index'}, 400)
            if kind == 'basecolor':
                fp = os.path.join(MH_LIB, 'skins2k', f'i{idx:03d}', tone, 'Face_Basecolor.png')
            elif kind == 'normal':
                fp = os.path.join(MH_LIB, 'skins2k', f'i{idx:03d}', 'index', 'Face_Normal.png')
            else:
                fp = os.path.join(MH_LIB, 'skins2k', f'i{idx:03d}', 'index', 'Face_Cavity.png')
            return self.send_file(fp, 'image/png', cache='public, max-age=86400')

        # MetaHuman eye colour textures (dark_brown, brown, hazel, blue, grey; see get_eye_texture_png)
        if p == '/api/tex/eye' or p.startswith('/api/tex/eye/'):
            preset = p[len('/api/tex/eye/'):] if p.startswith('/api/tex/eye/') else 'dark_brown'
            return self.send_bytes(get_eye_texture_png(preset), 'image/png', cache='public, max-age=86400')

        if p.startswith('/api/job/'):
            parts = p[len('/api/job/'):].split('/')
            jid = parts[0]
            if not re.fullmatch(r'[a-zA-Z0-9_-]{4,40}', jid):
                return self.send_json({'error': 'bad job id'}, 400)
            jdir = os.path.join(JOBS_DIR, jid)
            if len(parts) == 2 and parts[1] == 'overlay':
                return self.send_file(os.path.join(jdir, 'overlay_front.png'), 'image/png')
            # likeness-v1 outputs: photo-painted albedo (DiffuseUV, 2048, sRGB), its coverage map, and the summary
            if len(parts) == 2 and parts[1] == 'albedo':
                return self.send_file(os.path.join(jdir, 'lk', 'fit', 'tex', 'albedo.png'), 'image/png')
            if len(parts) == 2 and parts[1] == 'coverage':
                return self.send_file(os.path.join(jdir, 'lk', 'fit', 'tex', 'coverage.png'), 'image/png')
            if len(parts) == 2 and parts[1] == 'likeness':
                lp = os.path.join(jdir, 'likeness.json')
                if not os.path.isfile(lp):
                    return self.send_json({'error': 'no likeness result for this job'}, 404)
                return self.send_json(json.load(open(lp)))
            st_p = os.path.join(jdir, 'status.json')
            if not os.path.isfile(st_p):
                return self.send_json({'error': 'job not found'}, 404)
            return self.send_json(json.load(open(st_p)))

        if p.startswith('/api/compare/'):
            name = p[len('/api/compare/'):]
            allow = {
                'real_front': os.path.join(DEMO_DIR, 'photos', 'front.jpg'),
                'real_3q': os.path.join(DEMO_DIR, 'photos', 'q34.jpg'),
                'old_front': os.path.join(DEMO_DIR, 'pictures', 'round_a_front.png'),
                'old_3q': os.path.join(DEMO_DIR, 'pictures', 'round_a_3q.png'),
                'new_front': os.path.join(DEMO_DIR, 'pictures', 'dna_slider_front.png'),
                'new_3q': os.path.join(DEMO_DIR, 'pictures', 'dna_slider_3q.png'),
                'new_posed_3q': os.path.join(DEMO_DIR, 'pictures', 'dna_slider_posed_3q.png'),
                'sheet_v3': os.path.join(DEMO_DIR, 'pictures', 'comparison.png'),
                'sheet_v2': os.path.join(DEMO_DIR, 'pictures', 'comparison.png'),
                'overlay_front': os.path.join(DEMO_DIR, 'pictures', 'overlay_front.png'),
                'overlay_3q': os.path.join(DEMO_DIR, 'pictures', 'overlay_3q.png'),
            }
            if name in allow:
                return self.send_file(allow[name])
            return self.send_json({'error': 'unknown asset'}, 404)

        if p == '/api/fit_report':
            fp = os.path.join(DEMO_DIR, 'fit_report.json')
            return self.send_json(json.load(open(fp)) if os.path.isfile(fp) else {})

        return self.send_json({'error': 'not found'}, 404)

    def do_POST(self):
        parsed = urlparse(self.path)
        p = parsed.path
        n = int(self.headers.get('Content-Length') or 0)
        if n > 30 * 1024 * 1024:
            return self.send_json({'error': 'payload too large'}, 413)
        raw = self.rfile.read(n)

        if p == '/api/upload':
            try:
                body = json.loads(raw.decode('utf-8'))
                front_b64 = body.get('front_b64') or ''
                tq_b64 = body.get('tq_b64') or ''
                if not front_b64:
                    return self.send_json({'error': 'front photo is required'}, 400)
                jid = 'u_' + uuid.uuid4().hex[:10]
                jdir = os.path.join(JOBS_DIR, jid)
                os.makedirs(jdir, exist_ok=True)
                if ',' in front_b64:
                    front_b64 = front_b64.split(',', 1)[1]
                front_path = os.path.join(jdir, 'upload_front.jpg')
                with open(front_path, 'wb') as f:
                    f.write(base64.b64decode(front_b64))
                tq_path = ''
                if tq_b64:
                    if ',' in tq_b64:
                        tq_b64 = tq_b64.split(',', 1)[1]
                    tq_path = os.path.join(jdir, 'upload_3q.jpg')
                    with open(tq_path, 'wb') as f:
                        f.write(base64.b64decode(tq_b64))

                with open(os.path.join(jdir, 'status.json'), 'w') as f:
                    json.dump({'step': 'queued', 'pct': 5, 'message': 'Queued for the likeness fit...'}, f)

                cmd = [LFM3_PY, os.path.join(STUDIO_DIR, 'general_fitter.py'), '--front', front_path, '--out', jdir]
                if tq_path:
                    cmd += ['--three-quarter', tq_path]
                subprocess.Popen(cmd, stdout=open(os.path.join(jdir, 'fit.log'), 'w'), stderr=subprocess.STDOUT)
                return self.send_json({'job_id': jid, 'status': 'queued'})
            except Exception as e:
                return self.send_json({'error': str(e)}, 500)

        return self.send_json({'error': 'not found'}, 404)

    def log_message(self, fmt, *args):
        pass


def _prewarm_default_groom():
    try:
        npy = resolve_head_npy('obama_new')
        if npy and os.path.isfile(npy):
            mtime = int(os.path.getmtime(npy))
            ckey = ('obama_new', 'obama_fade', mtime)
            if ckey not in GROOM_CACHE:
                GROOM_CACHE[ckey] = GP.pack_groom_binary(np.load(npy), style='obama_fade', grey_frac=0.26)
                print('[studio] pre-warmed obama_new/obama_fade groom cache', flush=True)
    except Exception as e:
        print('[studio] pre-warm note:', e, flush=True)


def main():
    port = int(os.environ.get('STUDIO_PORT', 6490))
    threading.Thread(target=_prewarm_default_groom, daemon=True).start()
    srv = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'[studio] listening on http://127.0.0.1:{port}/ (localhost only)', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
