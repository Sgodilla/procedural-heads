"""The explorer's HTTP server: Python standard library, bound to 127.0.0.1 only (anything else is refused). It knows
nothing about the data's files: every answer comes from r3b.Sets (the sets of people with hair) or data.Store (R3a).
Read-only, except for one small local write: a review flag (POST /api/s/<set>/flag).

  /                        the page of the people sets (sets.html + app.css + sets.css + sets.js + fonts/)
  /api/sets                the sets of the config: key, name, people, examples, flags
  /api/s/<set>/wall        every shown person of a set as one row, the labels and the "fixed or weak" evidence
  /api/s/<set>/person/<id> one person: photos, drawn values, full build, short task, the model's answers
  /api/s/<set>/trace/<id>  one example as the model reads it
  /api/s/<set>/model       the trained model on the held-out people, the live probes, the live builds
  /api/s/<set>/flags       the review flags of the set; POST /api/s/<set>/flag {person, picture?, on, note?} sets one
  /s/<set>/img/<key>       one picture of a shown person; /s/<set>/thumb/<s|m>/<key> a small copy of it
  /api/live                the Live page's state: the data run, the training, the money (explorer.live);
                           ?run= shows another training run of its list in place of the newest
  /api/live/sample         one training sample's trace and numbers (?run=&step=&person=)
  /live/pic/<s|m|f>/<tok>  one picture the Live state named (after the place check)
  /r3a                     the old set's page (page.html + app.css + app.js), with the routes below
  /api/gallery[?ds=N]      every example of one dataset in plain words, and the run's totals
  /api/varies[?ds=N]       the "what varies" tallies of one dataset
  /api/overview            every dataset's counts and the list of attempts (technical)
  /api/episode/<id>        one attempt: task, steps (code, reply, parsed numbers), pictures, failure, faces, the
                           plain-word story and the training text
  /img/<id>/<name>         one picture that attempt names (<sha256>.jpg from its batch, refN.png / sceneN.png from
                           the stage)
  /thumb/<s|m>/<id>/<name> a small copy of that picture (explorer.thumbs makes them; the picture itself until then)
  /mesh/topology           the head's triangles and face mask (explorer.meshes wrote them)
  /mesh/<key>              one face's head vertices (float32, cm)
  /healthz                 'ok'
A request whose Host is not localhost / 127.0.0.1 on our port is refused (DNS rebinding); cross-site requests to
/api/, /img/ and /mesh/ are refused (Sec-Fetch-Site / Origin); CORP same-origin and a strict CSP on every response.
"""
import html
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse

from . import data
from . import live as livemod
from . import r3b

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, 'page.html')
SETS_PAGE = os.path.join(HERE, 'sets.html')
SET_ROUTE = re.compile(r'^/api/s/([a-z][a-z0-9_]{1,23})/(wall|model|flags|person|trace|flag)(?:/([A-Za-z0-9_.]{1,160}))?$')
LIVE_PIC = re.compile(r'^/live/pic/([smf])/([0-9a-f]{32})$')
PIC_ROUTE = re.compile(r'^/s/([a-z][a-z0-9_]{1,23})/(img|thumb/[sm])/([A-Za-z0-9_.]{1,100})$')
MAX_POST = 4096
BIND = '127.0.0.1'
CSP = ("default-src 'none'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; font-src 'self'; "
       "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
STATIC = {'/app.css': ('app.css', 'text/css; charset=utf-8'), '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
          '/sets.css': ('sets.css', 'text/css; charset=utf-8'), '/sets.js': ('sets.js', 'text/javascript; charset=utf-8'),
          '/live.css': ('live.css', 'text/css; charset=utf-8'), '/live.js': ('live.js', 'text/javascript; charset=utf-8'),
          '/fonts/Archivo.ttf': ('fonts/Archivo.ttf', 'font/ttf'),
          '/fonts/JetBrainsMono.ttf': ('fonts/JetBrainsMono.ttf', 'font/ttf')}
MAINTAIN_S = 20                   # how often the server looks for thumbnails and face meshes to make
IMMUTABLE = 'private, max-age=31536000, immutable'
QUIET = False                     # the tests set it: nothing on stderr


def _log(msg):
    if not QUIET:
        print(f'explorer: {msg}', file=sys.stderr, flush=True)


class Handler(http.server.BaseHTTPRequestHandler):
    server_version = 'chargen-explorer/1'
    sys_version = ''

    def log_message(self, fmt, *args):            # quiet: errors only
        if not QUIET and len(args) > 1 and str(args[1]).startswith(('4', '5')):
            super().log_message(fmt, *args)

    def _host_ok(self):
        host = (self.headers.get('Host') or '').strip().lower()
        port = self.server.server_address[1]
        return host in {f'localhost:{port}', f'127.0.0.1:{port}'}

    def _same_site(self):
        sfs = self.headers.get('Sec-Fetch-Site')
        if sfs is not None and sfs.strip().lower() not in ('same-origin', 'none'):
            return False
        origin = self.headers.get('Origin')
        if origin is not None:
            port = self.server.server_address[1]
            return origin.strip().lower() in {f'http://localhost:{port}', f'http://127.0.0.1:{port}'}
        return True

    def _send(self, code, body, ctype='application/json', cache='no-store'):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', cache)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Content-Security-Policy', CSP)
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, allow_nan=False, default=str, separators=(',', ':')).encode())

    def _err(self, code, msg):
        self._json({'error': msg}, code)

    def send_error(self, code, message=None, explain=None):
        try:
            self.close_connection = True
            self._err(code, str(message or 'error')[:120])
        except Exception:                         # noqa: BLE001 - the client went away
            pass

    def do_GET(self):
        store = self.server.store
        try:
            if not self._host_ok():
                return self._err(403, 'host not allowed')
            u = urllib.parse.urlsplit(self.path)
            path = urllib.parse.unquote(u.path)
            if path.startswith(('/api/', '/img/', '/mesh/', '/thumb/', '/s/', '/live/')) and not self._same_site():
                _log(f'refused a cross-site request (Sec-Fetch-Site {self.headers.get("Sec-Fetch-Site")!r}, '
                     f'Origin {self.headers.get("Origin")!r})')
                return self._err(403, 'cross-site')
            sets = self.server.sets.get() if self.server.sets is not None else None
            if path == '/' or path == '/r3a':
                has_sets = sets is not None and bool(sets.order)
                with open(SETS_PAGE if has_sets and path == '/' else PAGE, 'rb') as f:
                    page = f.read()
                if has_sets and path == '/r3a':           # the old set says that it is old, on every view of it
                    note = html.escape(sets.cfg.get('old_note') or 'An older set, kept for reference.')
                    page = page.replace(b'<body>', (
                        '<body class="old">\n<div id="oldset"><b>Old set.</b> <span>' + note + '</span> '
                        '<a href="/">Go to the current set</a></div>').encode('utf-8'), 1)
                return self._send(200, page, 'text/html; charset=utf-8')
            lv = self.server.live.get() if getattr(self.server, 'live', None) is not None else None
            if path == '/api/live':
                if lv is None:
                    return self._err(404, 'no live page in the config')
                return self._json(lv.state(urllib.parse.parse_qs(u.query).get('run', [None])[0]))
            if path == '/api/live/sample':
                q = urllib.parse.parse_qs(u.query)
                got = lv.sample(q.get('run', [''])[0], q.get('step', [''])[0], q.get('person', [''])[0]) if lv is not None else None
                return self._json(got) if got is not None else self._err(404, 'no such sample')
            m = LIVE_PIC.match(path)
            if m:
                got = lv.picture(m.group(2), m.group(1)) if lv is not None else None
                if not got:
                    return self._err(404, 'no such picture')
                return self._send(200, got[0], got[1], cache=IMMUTABLE)
            if path == '/api/sets':
                old = bool(store.cfg.get('datasets'))
                return self._json({'sets': sets.listing() if sets is not None else [], 'old': old, 'live': lv is not None,
                                   'old_name': sets.cfg.get('old_name') if sets is not None and old else None,
                                   'old_note': sets.cfg.get('old_note') if sets is not None and old else None})
            m = SET_ROUTE.match(path) if sets is not None else None
            if m and m.group(2) != 'flag':
                st, what, arg = sets.get(m.group(1)), m.group(2), m.group(3)
                if st is None:
                    return self._err(404, 'no such set')
                got = st.wall() if what == 'wall' and not arg else st.model() if what == 'model' and not arg else \
                    {'flags': sets.flags[st.key].read()} if what == 'flags' and not arg else \
                    st.person(arg) if what == 'person' and arg else st.trace(arg) if what == 'trace' and arg else None
                return self._json(got) if got is not None else self._err(404, 'not found')
            m = PIC_ROUTE.match(path) if sets is not None else None
            if m:
                st = sets.get(m.group(1))
                got = None if st is None else st.image(m.group(3)) if m.group(2) == 'img' else \
                    st.thumb(m.group(3), m.group(2)[-1])
                if not got:
                    return self._err(404, 'no such picture')
                return self._send(200, got[0], got[1], cache=IMMUTABLE if got[2] else 'no-store')
            if path == '/healthz':
                return self._send(200, b'ok', 'text/plain; charset=utf-8')
            if path == '/favicon.ico':
                return self._send(204, b'', 'image/x-icon')
            if path in STATIC:
                name, ctype = STATIC[path]
                with open(os.path.join(HERE, name), 'rb') as f:
                    return self._send(200, f.read(), ctype,
                                      cache='private, max-age=86400' if path.startswith('/fonts/') else 'no-store')
            if path in ('/api/gallery', '/api/varies'):
                q = urllib.parse.parse_qs(u.query).get('ds', ['0'])[0]
                got = (store.gallery if path == '/api/gallery' else store.varies)(int(q)) if q.isdigit() and len(q) < 4 \
                    else None
                return self._json(got) if got else self._err(404, 'no such dataset')
            if path == '/api/overview':
                return self._json(store.overview())
            if path.startswith('/api/episode/'):
                ep = store.episode(path[len('/api/episode/'):])
                return self._json(ep) if ep else self._err(404, 'no such episode')
            if path.startswith('/img/') and path.count('/') == 3:
                eid, name = path[5:].split('/')
                got = store.image(eid, name)
                if not got:
                    return self._err(404, 'no such picture')
                return self._send(200, got[0], got[1], cache=IMMUTABLE if got[2] else 'private, max-age=600')
            if path.startswith('/thumb/') and path.count('/') == 4:
                size, eid, name = path[7:].split('/')
                got = store.thumb(eid, name, size)
                if not got:
                    return self._err(404, 'no such picture')
                return self._send(200, got[0], got[1], cache=IMMUTABLE if got[2] else 'no-store')
            if path.startswith('/mesh/') and path.count('/') == 2:
                got = store.mesh(path[6:])
                if got is None:
                    return self._err(404, 'no such mesh (run the exporter)')
                return self._send(200, got, 'application/octet-stream',
                                  cache='no-store' if path.endswith('topology') else IMMUTABLE)
            return self._err(404, 'not found')
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as e:                    # noqa: BLE001
            _log(f'{type(e).__name__}: {e}')
            try:
                return self._err(500, 'internal error')
            except Exception:                     # noqa: BLE001
                return None

    def do_HEAD(self):
        return self._err(405, 'GET only')

    def do_POST(self):
        """The one write: a review flag. Same machine, same page (Host, Origin and Sec-Fetch-Site checked, and a
        header a plain cross-site form cannot send), a small JSON body, a person and picture the set really has."""
        try:
            sets = self.server.sets.get() if self.server.sets is not None else None
            m = SET_ROUTE.match(urllib.parse.unquote(urllib.parse.urlsplit(self.path).path))
            origin = (self.headers.get('Origin') or '').strip().lower()
            port = self.server.server_address[1]
            if sets is None or not m or m.group(2) != 'flag' or m.group(3):
                return self.do_HEAD()                 # nothing else is ever written: 405, as for every other method
            if not self._host_ok() or not self._same_site() or self.headers.get('X-Explorer') != 'flag' or \
                    origin not in {f'http://localhost:{port}', f'http://127.0.0.1:{port}'}:
                return self._err(403, 'not allowed')
            n = self.headers.get('Content-Length') or ''
            if not n.isdigit() or not 0 < int(n) <= MAX_POST or \
                    'application/json' not in (self.headers.get('Content-Type') or ''):
                return self._err(400, 'a small JSON body is expected')
            try:
                body = json.loads(self.rfile.read(int(n)))
            except ValueError:
                return self._err(400, 'not JSON')
            got = sets.flag(m.group(1), body)
            return self._json(got) if got is not None else self._err(400, 'no such person or picture, or flags are off')
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as e:                    # noqa: BLE001
            _log(f'{type(e).__name__}: {e}')
            try:
                return self._err(500, 'internal error')
            except Exception:                     # noqa: BLE001
                return None

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class SetsHolder:
    """The people sets of the config file, read again when the file changes (a new set is a config edit, no restart).
    A config that does not parse keeps the sets already loaded."""

    def __init__(self, config):
        self.config, self._sig, self._sets, self._checked, self._lock = config, None, None, 0.0, threading.Lock()

    def get(self):
        with self._lock:
            now = time.time()
            if self._sets is not None and now - self._checked < 5.0:
                return self._sets
            self._checked = now
            sig = data._sig(self.config)
            if sig != self._sig or self._sets is None:
                try:
                    new = r3b.Sets(r3b.load_config(self.config))
                    for k, st in (self._sets.stores.items() if self._sets is not None else ()):
                        if k in new.stores and new.stores[k].cfg == st.cfg:
                            new.stores[k] = st                     # unchanged: keep its index
                    self._sets, self._sig = new, sig
                    _log(f'sets: {", ".join(new.order) or "none"}')
                except Exception as e:            # noqa: BLE001
                    _log(f'the config did not load ({type(e).__name__}: {str(e)[:120]}); keeping the sets as they were')
                    self._sig = sig
                    if self._sets is None:
                        self._sets = r3b.Sets(None)
            return self._sets


class LiveHolder:
    """The Live reader of the config file's "live" object, made again when the file changes."""

    def __init__(self, config):
        self.config, self._sig, self._live, self._checked, self._lock = config, None, None, 0.0, threading.Lock()

    def get(self):
        with self._lock:
            now = time.time()
            if now - self._checked < 5.0:
                return self._live
            self._checked = now
            sig = data._sig(self.config)
            if sig != self._sig:
                self._sig = sig
                try:
                    new = livemod.load(self.config)
                except Exception as e:            # noqa: BLE001
                    _log(f'live: the config did not load ({type(e).__name__}: {str(e)[:120]})')
                    return self._live
                if new is None or self._live is None or new.cfg != self._live.cfg:
                    if self._live is not None:
                        self._live.stop()
                    self._live = new
                    if new is not None:
                        new.start()
                        _log('live: on')
            return self._live


def make_server(store, port=None, bind=BIND, sets=None, live=None):
    if bind != '127.0.0.1':
        raise ValueError(f'refusing to bind {bind!r}: the explorer binds 127.0.0.1 only')
    srv = Server((bind, data.PORT if port is None else port), Handler)
    if srv.server_address[0] != '127.0.0.1':
        srv.server_close()
        raise RuntimeError('bound to something other than 127.0.0.1')
    srv.store = store
    srv.sets = sets
    srv.live = live
    return srv


def maintain(store, cfg, config, stop, sets=None):
    """Keep the small pictures and the face meshes up to date while a run is still writing: every MAINTAIN_S seconds,
    when something is missing, run the offline thumbnailer and the mesh exporter (low priority, one at a time) with
    the Python the config names. Nothing runs without thumb_python and cache_root."""
    py = cfg.get('thumb_python')
    if not py or not cfg.get('cache_root') or not os.path.isfile(py):
        _log('no thumb_python in the config: thumbnails and meshes are made by hand (see thumbs.py, meshes.py)')
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
    while not stop.is_set():
        try:
            jobs = (sets.get().thumb_jobs() if sets is not None else []) + store.thumb_jobs()
            for k in range(0, len(jobs), 400):   # in parts, the wall's pictures first, so they appear while it works
                r = subprocess.run([py, '-I', '-B', os.path.join(HERE, 'thumbs.py'), '--jobs', '-'], env=env,
                                   input=json.dumps(jobs[k:k + 400]).encode(), capture_output=True, timeout=1800)
                if stop.is_set() or r.returncode not in (0, 1):
                    break
            if jobs:
                _log(f'thumbnails: {len(jobs)} asked')
            if store.faces_missing():
                r = subprocess.run([py, '-I', '-B', os.path.join(HERE, 'meshes.py'), '--config', config], env=env,
                                   capture_output=True, timeout=1800, cwd=os.path.dirname(HERE))
                _log(f'face meshes: exit {r.returncode}')
        except Exception as e:                    # noqa: BLE001 - the page works without them
            _log(f'maintain: {type(e).__name__}: {str(e)[:160]}')
        stop.wait(MAINTAIN_S)


def main(config, port=None):
    try:
        os.nice(max(0, 15 - os.nice(0)))
    except OSError:
        pass
    cfg = data.load_config(config)
    store = data.Store(cfg)
    sets = SetsHolder(os.path.abspath(config))
    live = LiveHolder(os.path.abspath(config))
    srv = make_server(store, cfg['port'] if port is None else port, sets=sets, live=live)
    live.get()
    stop = threading.Event()
    threading.Thread(target=maintain, args=(store, cfg, os.path.abspath(config), stop, sets), daemon=True).start()

    def warm():                                   # read everything before anyone asks: the first page does not wait
        for st in sets.get().stores.values():
            try:
                st.wall()
                st.model()
            except Exception as e:                # noqa: BLE001
                _log(f'warm {st.key}: {type(e).__name__}: {str(e)[:160]}')
        if cfg['datasets']:
            store.gallery(0)
            store.varies(0)
    threading.Thread(target=warm, daemon=True).start()
    print(f'chargen explorer on http://127.0.0.1:{srv.server_address[1]} (bound {srv.server_address[0]}, '
          f'{len(cfg["datasets"])} dataset(s))', flush=True)
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        srv.server_close()
