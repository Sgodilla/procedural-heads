"""The measure client: the authority's side of the measure service (BUILD_PLAN 1.1, 1.2 and 1.5).
Episode process (Python 3.12), standard library only. BlenderBackend.measure(name, kw, server) is its measure().

One call, in order (every step fails closed; the agent sees fixed words and a ref, the detail stays in `details`):
  1. the spec: a name the table does not build is refused with registry.NOT_BUILT (no service start for it);
  2. the images: each id of the call resolves to its record in server.images; a zoom id is refused (Q8: no file);
     the file is the worker's raw render (rec['file']) or the reference's file, else the published copy (pngstrip
     keeps the pixels byte-identical, Q7); its sha256 goes with the request;
  3. the pre-checks (rules.pre_check: tiers, S57), here and again in the service;
  4. the trusted inputs: each provider the spec names (PROVIDERS; P13 adds them) runs on the authority; a missing
     provider or a non-finite output refuses the call;
  5. the service call (60 s): each record goes with every field but the version, the camera group and
     rules.CLEAR_VARIES as keyed tokens (no-leak ruling,
     16 Nov: the bodies never see an env or EV value); the reply's value is checked again (rules.check_result) and
     scanned for the hidden strings of the references' and match renders' records (rules.leak_problems);
  6. the server-only log goes to the client's priv_log (P24a: EpisodeResult['measure_priv_log'] through
     priv_entries(backend); S59), never into the value or the text.
The service process: $CHARGEN_MEASURE_PYTHON (else <repo>/venv_tools/bin/python) runs service.py; its frozen data
files come from $CHARGEN_MEASURE_ASSETS when set (a worktree or a box without <repo>/assets), else <repo>/assets.
measure.light reads Blender's AgX LUT from the user's Blender install ($CHARGEN_AGX_LUT, else beside $CHARGEN_BLENDER:
light.py), so both variables are passed to the service; without the LUT only measure.light is refused.
The service starts lazily at the first measure that needs it. A crash, a timeout, a reply out of step, a start
that fails, or a hello that does not match (specs digest, pins, face-ID block) marks the client DOWN: no restart in
R3a; the fault goes to infra_faults (kind 'measure_service') and every later measure is refused.
"""
import copy
import hashlib
import hmac
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from . import providers, registry, rules

HERE = os.path.dirname(os.path.abspath(__file__))
SS = os.path.dirname(HERE)                                   # scene_server/
REPO = os.path.dirname(SS)
SERVICE_PY = os.path.join(HERE, 'service.py')
CALL_TIMEOUT = 60.0                                          # Q12
MAX_ENTRY_BYTES = 900 * 1024        # one priv_log entry as JSON: P24a's paged 'privlog' sends whole entries, and one
#                                     entry must fit a 1 MiB control reply with its envelope
START_TIMEOUT = 60.0
SERVICE_VERSION = 'measure_service_p12_v1'
ENV_KEEP = ('PATH', 'LANG', 'LC_ALL', 'TMPDIR', 'HOME', 'CHARGEN_SESSION_BASE',
            'CHARGEN_FITTER_DIR',                        # face_fit's files
            'CHARGEN_AGX_LUT', 'CHARGEN_BLENDER')        # the light measure's AgX LUT (light.lut_path)
INFRA_KIND = 'measure_service'

# authority-side providers of trusted inputs: name -> fn(server, backend, images, kw) -> JSON-able. P13's rows live in
# providers.py (the renders' f_current from their document state through backend.face, and fit_ok: whether a fit is
# served on that face; compare_edit's later).
PROVIDERS = providers.PROVIDERS


def default_python():
    """The service's interpreter: $CHARGEN_MEASURE_PYTHON, else <repo>/venv_tools/bin/python (BUILD_PLAN 1.1)."""
    return os.environ.get('CHARGEN_MEASURE_PYTHON') or os.path.join(REPO, 'venv_tools', 'bin', 'python')


def _proto_refused():
    import server as S                                       # proto/server.py's Refused: raising it rolls the call back
    return S.Refused


class _Details:
    """backend.Details' interface (add(where, e, **extra) -> ref), for a client made without the backend's."""

    def __init__(self):
        self.items, self.n = [], 0

    def add(self, where, e, **extra):
        self.n += 1
        self.items.append(dict({'ref': f'm{self.n}', 'where': str(where)[:64], 'type': type(e).__name__,
                                'detail': str(e)[:4000]}, **extra))
        return self.items[-1]['ref']


class MeasureFault(Exception):
    """What `details` records for a refused measure: the reason and its detail (server side only)."""


class TransportError(Exception):
    def __init__(self, msg, kind='the service stopped'):
        super().__init__(msg)
        self.kind = kind


# ------------------------------------------------------------------------------------------------ transports
class LocalTransport:
    """An in-process Dispatcher behind wire.py's strict JSON (tests and the exit-4 harness only)."""

    def __init__(self, dispatcher):
        self.d = dispatcher
        self.closed = False

    def call(self, msg, timeout=CALL_TIMEOUT):
        import wire
        if self.closed:
            raise TransportError('closed')
        try:
            req = wire.decode(wire.encode(msg))
            rep = self.d.handle(req)
            return wire.decode(wire.encode(rep))
        except wire.WireError as e:
            raise TransportError(f'wire: {e}')

    def close(self):
        """The service's reply to 'close' (its run-time guard runs there too), or None."""
        if self.closed:
            return None
        self.closed = True
        try:
            import wire
            return wire.decode(wire.encode(self.d.handle({'op': 'close', 'id': -1})))
        except Exception:                                    # noqa: BLE001 (closing)
            return None


class ProcessTransport:
    """The service process (python -I -B scene_server/measure/service.py) and its one connection."""

    def __init__(self, proc, conn, sock_dir, log_path, cmd=None):
        self.proc, self.conn, self.sock_dir, self.log_path = proc, conn, sock_dir, log_path
        self.cmd = cmd
        self.closed = False

    @classmethod
    def start(cls, python=None, assets=None, timeout=START_TIMEOUT, nice=None, log_dir=None, script=None, args=()):
        """script, args: tests only (m2_service_stub.py serves stub bodies through the same socket and wire)."""
        import wire
        python = python or default_python()
        assets = assets or os.environ.get('CHARGEN_MEASURE_ASSETS') or None   # else measure.FROZEN's <repo>/assets
        if not os.path.isfile(python):
            raise TransportError('no measure interpreter', 'the service is not available')
        sock_dir = tempfile.mkdtemp(prefix='cgm-sock-', dir=os.environ.get('CHARGEN_SESSION_BASE') or None)
        log_path = os.path.join(log_dir or sock_dir, 'measure.log')
        # review NIT i: -X pycache_prefix=<fresh empty dir> so no stale in-tree .pyc is ever read (-I ignores PYTHON*)
        pyc = tempfile.mkdtemp(prefix='pyc-', dir=sock_dir)
        cmd = [python, '-I', '-B', '-X', f'pycache_prefix={pyc}', script or SERVICE_PY, '--sock', sock_dir,
               '--parent', str(os.getpid())] + (['--assets', assets] if assets else [])
        cmd += [str(a) for a in args]
        if nice is not None:
            cmd = ['nice', '-n', str(int(nice))] + cmd
        env = {k: os.environ[k] for k in ENV_KEEP if k in os.environ}
        env.update({'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                    'NUMPY_MADVISE_HUGEPAGE': '0'})
        logf = open(log_path, 'ab')
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, env=env,
                                    start_new_session=True, cwd=sock_dir)
        except BaseException:
            shutil.rmtree(sock_dir, ignore_errors=True)
            raise
        finally:
            logf.close()
        path = os.path.join(sock_dir, 'measure.sock')
        t_end = time.monotonic() + timeout
        s = None
        while time.monotonic() < t_end:
            if proc.poll() is not None:                      # a refused start exits before the socket exists
                break
            if os.path.exists(path):
                try:
                    s = wire.connect_unix(path, timeout=2.0)
                    break
                except wire.WireError:
                    pass
            time.sleep(0.05)
        if s is None:
            cls._kill(proc)
            tail = _tail(log_path)
            shutil.rmtree(sock_dir, ignore_errors=True)
            raise TransportError(f'the service did not start: {tail}', 'the service is not available')
        uid = wire.peer_uid(s)
        if uid is None or uid != os.getuid():                # P22's form (m0_peer_test): an unknown uid is refused
            s.close()
            cls._kill(proc)
            shutil.rmtree(sock_dir, ignore_errors=True)
            raise TransportError('the service is not our uid', 'the service is not available')
        pid = wire.peer_pid(s)
        if pid is None or pid != proc.pid:                   # review NIT f: our own child
            s.close()
            cls._kill(proc)
            shutil.rmtree(sock_dir, ignore_errors=True)
            raise TransportError('the service is not our child', 'the service is not available')
        return cls(proc, wire.Conn(s), sock_dir, log_path, cmd)

    @staticmethod
    def _kill(proc, grace=5.0):
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)              # its own process group (start_new_session)
        except OSError:
            pass
        try:
            proc.wait(grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait(5)

    @property
    def pid(self):
        return self.proc.pid if self.proc is not None else None

    def call(self, msg, timeout=CALL_TIMEOUT):
        import wire
        if self.closed:
            raise TransportError('closed')
        try:
            self.conn.send(msg, timeout=timeout)
            rep, _ = self.conn.recv(timeout=timeout)
        except wire.WireError as e:
            tail = _tail(self.log_path, 300)                 # before kill() removes the socket directory and log
            self.kill()
            kind = 'the service timed out' if 'timed out' in str(e) or 'timeout' in str(e).lower() else \
                'the service stopped'
            raise TransportError(f'{type(e).__name__}: {str(e)[:300]} (log: {tail})', kind)
        except (EOFError, OSError) as e:
            tail = _tail(self.log_path, 300)
            self.kill()
            raise TransportError(f'{type(e).__name__}: {str(e)[:300]} (log: {tail})')
        return rep

    def kill(self):
        self.closed = True
        try:
            self.conn.close()
        except OSError:
            pass
        self._kill(self.proc)
        self._drop_dir()

    def _drop_dir(self):
        """Remove the socket directory (and the service log in it), unless a 'keep' file asks to keep it."""
        if self.sock_dir and os.path.isdir(self.sock_dir) and not os.path.exists(os.path.join(self.sock_dir, 'keep')):
            shutil.rmtree(self.sock_dir, ignore_errors=True)

    def close(self, timeout=10.0):
        """Stop the service; returns its reply to 'close' (its run-time guard runs there too), or None."""
        rep = None
        if not self.closed:
            try:
                rep = self.call({'op': 'close', 'id': -1}, timeout=timeout)
            except TransportError:
                pass
            self.closed = True
        try:
            self.conn.close()
        except OSError:
            pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self._kill(self.proc)
        self._drop_dir()
        return rep


def _tail(path, n=600):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            return f.read().decode('utf-8', 'replace')
    except OSError:
        return ''


# ------------------------------------------------------------------------------------------------ the client
class MeasureClient:
    """starter: () -> transport (ProcessTransport.start by default), called once, at the first measure that needs
    the service. specs: a spec table (None: registry.SPECS). details / infra_faults: the backend's, when it has them."""

    def __init__(self, starter=None, specs=None, details=None, infra_faults=None, refused=None, providers=None,
                 backend=None, timeout=CALL_TIMEOUT):
        self.starter = starter or ProcessTransport.start
        self.specs = specs
        self.details = details if details is not None else _Details()
        self.infra_faults = infra_faults if infra_faults is not None else []
        self._refused = refused
        self.providers = PROVIDERS if providers is None else providers
        self.backend = backend
        self.timeout = timeout
        self.transport = None
        self.down = None                                     # the ref of the fault that stopped the service
        self.hello = None
        self.priv_log = []                                   # PRIVILEGED (runner side): every accepted measure
        self.n = 0
        self._salt = secrets.token_bytes(32)                 # the redaction key: never leaves this process
        p = registry.spec_problems(specs)
        if p:
            raise ValueError('measure spec table: ' + '; '.join(p[:4]))

    # ---- errors
    def _R(self):
        return self._refused or _proto_refused()

    def _fault(self, name, reason, detail, infra=False):
        ref = self.details.add(f'measure:{name}', MeasureFault(f'{reason}: {detail}'), reason=reason)
        if infra:
            self.infra_faults.append({'ref': ref, 'kind': INFRA_KIND, 'attempt': 0})
        return ref

    def _defect(self, name, reason, detail):
        return self._R()(rules.defect_text(name, reason, self._fault(name, reason, detail)))

    def _go_down(self, name, reason, detail):
        self.down = self._fault(name, reason, detail, infra=True)
        e = self._R()(rules.defect_text(name, reason, self.down))
        t, self.transport = self.transport, None
        if t is not None:
            try:
                (t.kill if hasattr(t, 'kill') else t.close)()
            except Exception:                                # noqa: BLE001 (stopping a broken transport)
                pass
        return e

    # ---- service
    def _ensure(self, name):
        if self.down is not None:
            raise self._R()(rules.defect_text(name, 'the service is not available', self.down))
        if self.transport is not None:
            return
        try:
            t = self.starter()
        except TransportError as e:
            raise self._go_down(name, e.kind if e.kind in rules.REASONS else 'the service is not available', str(e))
        except Exception as e:                               # noqa: BLE001 (a start that fails is an infra fault)
            raise self._go_down(name, 'the service is not available', f'{type(e).__name__}: {e}')
        self.transport = t
        try:
            rep = t.call({'op': 'hello', 'id': 0}, timeout=self.timeout)
        except TransportError as e:
            raise self._go_down(name, 'the service is not available', f'hello: {e}')
        h = rep.get('ok') if isinstance(rep, dict) else None
        want = registry.specs_digest(self.specs)
        why = None
        if not isinstance(h, dict) or rep.get('id') != 0:
            why = 'hello: malformed'
        elif h.get('service') != SERVICE_VERSION:
            why = f'hello: service {str(h.get("service"))[:40]}'
        elif h.get('specs_digest') != want:
            why = 'hello: the service reads another spec table'
        elif h.get('pins_ok') is not True:
            why = 'hello: frozen files not intact'
        elif h.get('face_id_blocked') is not True:
            why = 'hello: face-ID block not active'
        if why:
            raise self._go_down(name, 'the service is not available', why)
        self.hello = h

    # ---- no leak (ruling 16 Nov ~10:00)
    def _token(self, v):
        return 'h:' + hmac.new(self._salt, rules._canon(v).encode(), 'sha256').hexdigest()[:32]

    def _redact(self, shot):
        """The record as the service gets it (whitelist, review MUST 2): the version, the camera group and
        rules.CLEAR_VARIES as they are; every other field (the light and ev groups, slots, shot_key, face, any key not
        listed) as a keyed token (equal values give equal tokens within this episode, so the service's S57 re-check
        still holds; the values never leave the authority). An unknown or unconfirmed version: its version only."""
        if not isinstance(shot, dict):
            return None
        hide = rules.hidden_keys(shot)
        return {k: (self._token(v) if k in hide else copy.deepcopy(v)) for k, v in shot.items()}

    # ---- images
    def _image(self, name, server, iid):
        rec = server.images.get(iid) if isinstance(iid, str) else None
        if rec is None:
            raise self._defect(name, 'a missing input', f'{iid!r}: no image record')
        kind = rec.get('kind')
        if kind == 'zoom':
            raise self._R()(f'{name}: {iid} is a zoom; measures take a render id (r1 ...) or a reference id '
                            f'(ref1 ...)')
        if kind not in ('reference', 'render'):
            raise self._defect(name, 'a missing input', f'{iid}: kind {kind!r}')
        path = rec.get('file') or rec.get('path')
        if not isinstance(path, str) or os.path.islink(path) or not os.path.isfile(path):
            raise self._defect(name, 'an input could not be read', f'{iid}: no file')
        h = hashlib.sha256()
        try:
            with open(path, 'rb') as f:
                for b in iter(lambda: f.read(1 << 20), b''):
                    h.update(b)
        except OSError as e:
            raise self._defect(name, 'an input could not be read', f'{iid}: {type(e).__name__}')
        size = rec.get('size')
        if size is not None or kind == 'render':             # review NIT d: a render's size is required (decode check)
            if not (isinstance(size, (list, tuple)) and len(size) == 2 and
                    all(isinstance(x, int) and not isinstance(x, bool) and 0 < x <= 65536 for x in size)):
                raise self._defect(name, 'a missing input', f'{iid}: size {str(size)[:40]}')
        return {'id': iid, 'kind': kind, 'tier': rec.get('tier'), 'view': rec.get('view'),
                'version': rec.get('version'), 'size': list(size) if size is not None else None,
                'shot': copy.deepcopy(rec.get('shot')), 'path': path, 'sha256': h.hexdigest()}

    # ---- the hook
    def measure(self, name, kw, server):
        """BlenderBackend.measure's body: {'kind', 'value'} or the proto Refused."""
        R = self._R()
        sp = registry.spec(name, self.specs)
        if sp is None:
            raise R(f'{name}: no such measure')
        if sp['status'] != 'built':
            raise R(registry.NOT_BUILT.format(name=name))
        images = {}
        for role, how in sp['images'].items():
            v = kw.get(role)
            ids = v if isinstance(v, list) else [v]
            if how == 'one' and isinstance(v, list):
                raise self._defect(name, 'a missing input', f'{role}: a list for one image')
            images[role] = [self._image(name, server, i) for i in ids]
        try:
            rules.pre_check(sp, images)
        except rules.AgentRefusal as e:
            raise R(str(e))
        except rules.Defect as e:
            raise self._defect(name, e.reason, e.detail)
        try:                                                 # the whitelist redaction (no-leak), before anything runs
            sent = {r: [dict(i, shot=self._redact(i['shot'])) for i in v] for r, v in images.items()}
        except rules.Defect as e:
            raise self._defect(name, e.reason, e.detail)
        except Exception as e:                               # noqa: BLE001 (a record that cannot be redacted)
            raise self._defect(name, 'a missing input', f'redaction: {type(e).__name__}')
        tokens = [x for v in sent.values() for i in v for x in rules._strings(i['shot']) if x.startswith('h:')]
        hidden = rules.secret_strings(images, tokens)
        trusted = {}
        for pname in sp['trusted']:
            fn = self.providers.get(pname)
            if fn is None:
                raise self._defect(name, 'a missing input', f'no provider {pname}')
            try:
                out = fn(server, self.backend, images, dict(kw))
            except rules.AgentRefusal as e:                  # review SHOULD 4: a provider sees full records
                try:
                    text = rules.clean_text(str(e), 600)
                except rules.Defect as d:
                    raise self._defect(name, 'a malformed result', f'provider {pname} refusal text: {d.detail}')
                if rules.leak_problems(text, hidden):
                    raise self._defect(name, 'a rule check failed', f'no-leak: provider {pname} refusal text')
                raise R(text)
            except Exception as e:                           # noqa: BLE001 (a provider's failure refuses the call)
                raise self._defect(name, 'a missing input', f'provider {pname}: {type(e).__name__}: {e}')
            nf = rules.finite_problems(out, pname)
            if nf:
                raise self._defect(name, 'a non-finite result', '; '.join(nf[:6]))
            trusted[pname] = out
        args = {k: kw[k] for k in sp['args'] if k in kw}
        self._ensure(name)
        self.n += 1
        msg = {'op': 'measure', 'id': self.n, 'name': name, 'args': args, 'images': sent, 'trusted': trusted}
        try:
            rep = self.transport.call(msg, timeout=self.timeout)
        except TransportError as e:
            raise self._go_down(name, e.kind if e.kind in rules.REASONS else 'the service stopped', str(e))
        if not isinstance(rep, dict) or rep.get('id') != self.n:
            raise self._go_down(name, 'the service stopped', f'reply out of step: {str(rep)[:200]}')
        if rep.get('fatal'):                                 # the service's run-time face-ID guard failed (S41)
            raise self._go_down(name, 'the service stopped', str(rep.get('detail'))[:2000])
        if rep.get('refused'):
            try:
                text = rules.clean_text(rep.get('error'), 600)
            except rules.Defect as e:
                raise self._defect(name, 'a malformed result', f'refusal text: {e.detail}')
            if rules.leak_problems(text, hidden):
                raise self._defect(name, 'a rule check failed', 'no-leak: the refusal text carries a hidden value')
            raise R(text)
        if rep.get('defect') or 'ok' not in rep:
            reason = rep.get('error') if rep.get('error') in rules.REASONS else 'a malformed result'
            raise self._defect(name, reason, str(rep.get('detail', rep))[:2000])
        ok = rep['ok']
        if not isinstance(ok, dict) or ok.get('kind') != sp['kind'] or 'value' not in ok:
            raise self._defect(name, 'a malformed result', 'reply shape')
        if 'log' not in ok:                                   # review SHOULD 7: compare_edit's whole-edit test lives there
            raise self._defect(name, 'a malformed result', 'reply without a log')
        value, log = ok['value'], ok['log']
        try:
            rules.check_result(sp, value, log, images)
        except rules.Defect as e:
            raise self._defect(name, e.reason, e.detail)
        lp = rules.leak_problems(value, hidden)
        if lp:
            raise self._defect(name, 'a rule check failed', 'no-leak: ' + '; '.join(lp[:4]))
        tx = getattr(server, 'tx', None)
        entry = {'tx': tx.get('label') if isinstance(tx, dict) else None, 'name': name,
                 'images': {r: [i['id'] for i in v] for r, v in images.items()},
                 'args': copy.deepcopy(args), 'kind': sp['kind'], 'value': copy.deepcopy(value),
                 'log': copy.deepcopy(log), 'seconds': ok.get('seconds')}
        try:
            size = len(json.dumps(entry, allow_nan=False, separators=(',', ':')).encode('utf-8'))
        except (TypeError, ValueError) as e:
            raise self._defect(name, 'a malformed result', f'log entry not JSON: {type(e).__name__}')
        if size > MAX_ENTRY_BYTES:
            raise self._defect(name, 'a malformed result', f'log entry {size} bytes > {MAX_ENTRY_BYTES}')
        self.priv_log.append(entry)
        return {'kind': sp['kind'], 'value': value}

    def close(self):
        """Stop the service. A failed run-time face-ID guard at close is an infra fault (review round 2, SHOULD B)."""
        t, self.transport = self.transport, None
        if t is not None:
            rep = t.close()
            if isinstance(rep, dict) and rep.get('fatal'):
                self.down = self._fault('close', 'the service stopped', str(rep.get('detail'))[:2000], infra=True)


def priv_entries(backend):
    """The runner's privileged copy of a backend's accepted measures (P24a: EpisodeResult['measure_priv_log']):
    [{tx, name, images {role: [ids]}, args, kind, value, log, seconds}], in call order; 'log' holds each body's
    ctx.log values (e.g. compare_edit's whole-edit test, S15 T3-6). [] when no measure ran. JSON-safe (finite, checked).
    Runner side only: never agent-facing."""
    m = getattr(backend, 'measures', None)
    return copy.deepcopy(m.priv_log) if m is not None else []


def pin_problems():
    """For the authority's self-test (the backend patch): the frozen files and the spec table."""
    from . import pins
    return [f'measure: {p}' for p in pins.problems() + registry.spec_problems()]


if __name__ == '__main__':
    sys.exit('the measure client is a module (BlenderBackend.measure); the service is service.py')
