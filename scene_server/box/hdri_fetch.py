"""Box side: the drawable HDRIs by name and md5, from Poly Haven's public API only (P3; BUILD_PLAN M1 exit 8: "re-checked
by name and md5 before the fetch"; R2 ruling P3 Q1). chargen scene_server/box, 15 Nov 2026. Python 3 standard library
plus scene_server/prim/hdri_manifest.py. Adapted from mh_trial/pilot_v2/pv2_hdri_fetch.py.

  python3 -I hdri_fetch.py --manifest <hdri_manifest.json> --sha256 <its pin> --out <dir> [--ids <ids.json>]
                           [--streams 2] [--report <json>]

The ids are the drawable manifest's rows (all of them, or the --ids list, which must be a subset): ANY other id is
refused before any request, with the one text for an id that is not a row (no reason). The manifest must load at its
pin (hdri_manifest.load: fail closed). For each id:
  GET https://api.polyhaven.com/files/<id> (a generic User-Agent; a 0.1 s pause after every API call)
  -> its 4K .hdr entry: the url must be on dl.polyhaven.org and the API's md5 must equal the manifest row's md5, else
     md5_changed: not downloaded (that id cannot be drawn on this box)
  -> download to <id>_4k.hdr.part, md5 checked against the row's, renamed to <id>_4k.hdr; <out>/manifest.json
     [{file, md5}] (env_prims.find_hdri / manifest_md5 check the API md5 beside each file at load) rewritten atomically
     after each file.
Nothing else is fetched: no listing, no web page, no thumbnail. A file already present with the row's md5 is kept. At
most 2 streams and 3 tries per file. Ends with '@@HDRI_FETCH_DONE@@ ok N failed M bytes B seconds S'; exit 0 when all
are ok. The report names ids (they are drawable ids: the manifest's own).
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)
if SS not in sys.path:
    sys.path.insert(0, SS)
from prim import hdri_manifest as HM  # noqa: E402
from prim import env as E  # noqa: E402

UA = 'chargen-scene-server/1.0'
API = 'https://api.polyhaven.com/files/'
ALLOWED_HOSTS = ('dl.polyhaven.org',)
MAX_STREAMS, MAX_TRIES, API_PAUSE_S = 2, 3, 0.1


class FetchRefused(ValueError):
    """An id that is not a manifest row, or a manifest that is not at its pin: nothing is requested."""


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def md5_file(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def plan(mfst, ids=None):
    """[(id, md5)] to fetch: every row, or the given ids in their order. Any id that is not a row is refused (the one
    text, whatever the reason) before anything is requested."""
    if ids is None:
        return [(i, mfst.rows[i]['md5']) for i in mfst.ids]
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise FetchRefused('the id list is not a list of strings')
    for i in ids:
        if i not in mfst:
            raise FetchRefused(E.unknown_hdri_text(i))
    return [(i, mfst.rows[i]['md5']) for i in dict.fromkeys(ids)]


class Fetcher:
    """One fetch run. opener: urllib.request.urlopen (a test passes its own, for a local fake server); api, hosts and
    pause are overridable for the same reason."""

    def __init__(self, out, opener=None, api=API, hosts=ALLOWED_HOSTS, pause=API_PAUSE_S, retry_wait=2.0):
        self.out, self.api, self.hosts, self.pause, self.retry_wait = out, api, tuple(hosts), pause, retry_wait
        self.opener = opener or urllib.request.urlopen
        self.api_lock, self.mfst_lock = threading.Lock(), threading.Lock()
        self.done, self.rows = {}, []
        self.requests = []                      # (kind, url) of every request made, in order

    def api_files(self, hid):
        with self.api_lock:
            url = self.api + urllib.parse.quote(hid, safe='')
            self.requests.append(('api', url))
            try:
                req = urllib.request.Request(url, headers={'User-Agent': UA})
                with self.opener(req, timeout=60) as r:
                    return json.loads(r.read())
            finally:
                time.sleep(self.pause)

    def download(self, url, dst):
        host = urllib.parse.urlparse(url).hostname
        if host not in self.hosts:
            raise ValueError(f'url host {host} is not one of {self.hosts}')
        self.requests.append(('file', url))
        req = urllib.request.Request(url, headers={'User-Agent': UA})
        h, n = hashlib.md5(), 0
        with self.opener(req, timeout=120) as r, open(dst, 'wb') as f:
            for b in iter(lambda: r.read(1 << 20), b''):
                f.write(b)
                h.update(b)
                n += len(b)
        return h.hexdigest(), n

    def write_manifest(self):
        with self.mfst_lock:
            tmp = os.path.join(self.out, '.manifest.json.tmp')
            with open(tmp, 'w') as f:
                json.dump([{'file': k, 'md5': v} for k, v in sorted(self.done.items())], f, indent=1)
            os.replace(tmp, os.path.join(self.out, 'manifest.json'))

    def one(self, hid, want):
        fn = f'{hid}_4k.hdr'
        dst = os.path.join(self.out, fn)
        t0 = time.time()
        if os.path.exists(dst) and md5_file(dst) == want:
            self.done[fn] = want
            self.write_manifest()
            self.rows.append({'id': hid, 'status': 'present', 'bytes': os.path.getsize(dst), 's': 0.0})
            return True
        last = None
        for attempt in range(1, MAX_TRIES + 1):
            try:
                d = self.api_files(hid)
                ent = ((d.get('hdri') or {}).get('4k') or {}).get('hdr') or {}
                url, api_md5 = ent.get('url'), ent.get('md5')
                if not url or not api_md5:
                    raise ValueError('no 4k hdr in the API record')
                if api_md5 != want:
                    self.rows.append({'id': hid, 'status': 'md5_changed', 'api_md5': api_md5, 'row_md5': want})
                    log(f'MD5_CHANGED {hid}: not downloaded')
                    return False
                got, n = self.download(url, dst + '.part')
                if got != want:
                    os.remove(dst + '.part')
                    raise ValueError(f'downloaded md5 {got} is not the row md5')
                os.replace(dst + '.part', dst)
                self.done[fn] = want
                self.write_manifest()
                dt = time.time() - t0
                self.rows.append({'id': hid, 'status': 'ok', 'bytes': n, 's': round(dt, 2), 'attempt': attempt})
                log(f'ok {hid} {n / 1e6:.1f} MB {dt:.1f} s')
                return True
            except Exception as ex:  # noqa: BLE001  (a network fault: tried again, reported, never raised)
                last = repr(ex)[:300]
                log(f'retry {hid} attempt {attempt}: {last}')
                if os.path.exists(dst + '.part'):
                    os.remove(dst + '.part')
                time.sleep(self.retry_wait * attempt)
        self.rows.append({'id': hid, 'status': 'failed', 'why': last})
        return False

    def run(self, todo, streams=MAX_STREAMS):
        if not 1 <= streams <= MAX_STREAMS:
            raise FetchRefused(f'at most {MAX_STREAMS} streams')
        os.makedirs(self.out, exist_ok=True)
        t0 = time.time()
        with cf.ThreadPoolExecutor(streams) as ex:
            res = list(ex.map(lambda t: self.one(*t), todo))
        ok = sum(1 for r in res if r)
        tot = sum(r.get('bytes') or 0 for r in self.rows if r['status'] in ('ok', 'present'))
        return {'n': len(todo), 'ok': ok, 'failed': len(todo) - ok, 'bytes': tot,
                'seconds': round(time.time() - t0, 1), 'user_agent': UA, 'streams': streams,
                'rows': sorted(self.rows, key=lambda r: r['id'])}


def main(argv=None):
    ap = argparse.ArgumentParser(prog='hdri_fetch.py')
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--sha256', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', default='')
    ap.add_argument('--streams', type=int, default=MAX_STREAMS)
    ap.add_argument('--report', default='')
    a = ap.parse_args(argv)
    try:
        mfst = HM.load(a.manifest, a.sha256)
        ids = None
        if a.ids:
            with open(a.ids) as f:
                ids = json.load(f)
        todo = plan(mfst, ids)
    except (HM.ManifestError, FetchRefused, OSError, ValueError) as e:
        print(f'@@HDRI_FETCH_REFUSED@@ {str(e)[:300]}', flush=True)
        return 2
    log(f'{len(todo)} HDRIs, {a.streams} streams, User-Agent {UA}')
    rep = Fetcher(a.out).run(todo, a.streams)
    rep['manifest_sha256'] = mfst.sha256
    with open(a.report or os.path.join(a.out, 'fetch_report.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    print(f"@@HDRI_FETCH_DONE@@ ok {rep['ok']} failed {rep['failed']} bytes {rep['bytes']} seconds {rep['seconds']}",
          flush=True)
    return 0 if rep['ok'] == rep['n'] else 1


if __name__ == '__main__':
    sys.exit(main())
