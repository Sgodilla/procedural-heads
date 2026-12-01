"""The explorer's data-access layer: everything the server and the page know comes through Store. Standard library
only, read-only. A later "demo mode" is another Store behind the same five calls.

    cfg = load_config(path)
    st = Store(cfg)
    st.overview()            {title, datasets [...], episodes [summary ...]}
    st.episode(eid)          one episode's detail (task, steps, images, measures, failure, faces) or None
    st.image(eid, name)      (bytes, content type, cacheable) of a picture that episode names, or None
    st.mesh(name)            bytes of a cached mesh file ('topology' or a 64-hex face key), or None
    st.face_jobs()           what the offline exporter should build: [{key, state, sha256, sums}]

What it reads (see runner/r3a_dataset.py and runner/r3a_dataset_job.py for the formats):
  <dataset_root>/plan.json, items.jsonl                 the plan: run, quota, the staged tree, each task's item
  <dataset_root>/<run>.b<k>/records.jsonl, images/      ingested batches (runner/records.py records)
  <dataset_root>/jobs/<run>.b<k>/outcomes.jsonl         their per-attempt outcome lines
  <job folder>/job/outcomes.jsonl, <run>.b<k>/...       a fetched or local job folder, not yet ingested
  <job_roots[i]>/*/                                     folders scanned for such job folders (one level)
  <state_root>/<run>/dataset.jsonl                      the journal: batch, ingest, keep and adult lines
  <stage root>/refs/<person>/refN.png                   the reference pictures of an attempt that wrote no record
  <stage root>/blocks/<block>/<person>/state.json, pool/...   face states (the exporter only; the server never opens
                                                        them)

Rules. Nothing is written. A path is refused when any part of it is off limits (denied). Run IDs, home paths and
record hashes never leave: an episode is named by dataset index, batch number, task and attempt; free text is scrubbed
(scrub). A picture is served only when the episode itself names it. Every reader tolerates a missing file, a file
still being written (a cut last line is skipped) and unknown keys.
"""
import hashlib
import json
import os
import re
import threading
import time

from . import views as V

SCHEMA = 'chargen-explorer/1'
PORT = 6480
MAX_BYTES = 256 << 20
BATCH_RE = re.compile(r'^(?P<run>.+)\.b(?P<k>\d{1,6})$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
EID_RE = re.compile(r'^d(\d{1,3})-b(\d{1,6})-([A-Za-z0-9_]{1,96})-a(\d{1,3})(-j\d{1,3})?$')
REF_RE = re.compile(r'^ref[0-9]{1,2}$')
ID_RE = re.compile(r'^[A-Za-z0-9_]{1,64}$')
POOL_MEAN = 'r3a_pool_mean'
# never read, whatever a config says (the coordinator's hard rules)
DENY_SUB = ('/data/other_private', 'other_project', 'quarantine', '_superseded', '.runid', '/.config/', 'chargen-vastbox',
            'chargen-scan', 'chargen-secrets', 'presets_meta', 'pool_cache')
DENY_PART = re.compile(r'(?<![a-z0-9])u9(?![a-z0-9])')
PATH_RE = re.compile(r'(?<![\w.])(?:/[\w.+~-]+/|[A-Za-z]:\\)[^\s\'",;:)\]]*')   # any absolute path, whatever its root
RUN_ID_RE = re.compile(r'r3a-(?:ds250|dry)-[A-Za-z0-9][A-Za-z0-9._-]*')


def denied(path):
    """True when the path is one this app must never open or list."""
    if not isinstance(path, str) or not path:
        return True
    p = os.path.abspath(os.path.expanduser(path)).replace('\\', '/').lower() + '/'
    if any(s in p for s in DENY_SUB):
        return True
    return any(DENY_PART.search(part) for part in p.split('/'))


def scrub(text, limit=20000):
    """Free text for the page: no absolute path, no run ID."""
    if not isinstance(text, str):
        return ''
    return RUN_ID_RE.sub('[run]', PATH_RE.sub('[path]', text))[:limit]


def load_config(path):
    """The config file (JSON, SCHEMA): {title?, cache_root?, port?, datasets: [{name, dataset_root, state_root?,
    job_folders?: [..], job_roots?: [..]}]}. '~' expands. A dataset that names an off-limits path is refused."""
    with open(path, 'rb') as f:
        cfg = json.loads(f.read())
    if not isinstance(cfg, dict) or cfg.get('schema') != SCHEMA or not isinstance(cfg.get('datasets'), list):
        raise ValueError(f'not an explorer config ({SCHEMA}) with a datasets list')
    out = {'title': str(cfg.get('title') or 'Synthetic Data Explorer')[:80], 'port': int(cfg.get('port') or PORT),
           'cache_root': None, 'datasets': [], 'numbers_url': None, 'thumb_python': None}
    if isinstance(cfg.get('numbers_url'), str) and re.match(r'^http://(localhost|127\.0\.0\.1):\d{2,5}/[\w/.-]*$',
                                                           cfg['numbers_url']):
        out['numbers_url'] = cfg['numbers_url']            # a link to another local page, nothing else
    if isinstance(cfg.get('thumb_python'), str) and cfg['thumb_python']:
        tp = os.path.abspath(os.path.expanduser(cfg['thumb_python']))
        if not denied(tp):
            out['thumb_python'] = tp                        # a Python with Pillow (and numpy): thumbnails, meshes
    if cfg.get('cache_root'):
        cr = os.path.abspath(os.path.expanduser(str(cfg['cache_root'])))
        if denied(cr):
            raise ValueError('cache_root is off limits')
        out['cache_root'] = cr
    for d in cfg['datasets']:
        if not isinstance(d, dict) or not d.get('dataset_root'):
            raise ValueError('a dataset needs dataset_root')
        e = {'name': str(d.get('name') or f'Dataset {len(out["datasets"]) + 1}')[:60], 'state_root': None}
        for key in ('dataset_root', 'state_root'):
            if d.get(key):
                e[key] = os.path.abspath(os.path.expanduser(str(d[key])))
        for key in ('job_folders', 'job_roots'):
            e[key] = [os.path.abspath(os.path.expanduser(str(p))) for p in (d.get(key) or [])]
        for p in [e['dataset_root'], e['state_root']] + e['job_folders'] + e['job_roots']:
            if p is not None and denied(p):
                raise ValueError(f'dataset {e["name"]!r} names an off-limits path')
        out['datasets'].append(e)
    return out


# ------------------------------------------------------------------------------------------------------ file readers
_CACHE = {}
_LOCK = threading.Lock()


def _sig(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_size, st.st_mtime_ns)


def _cached(path, kind, parse, ttl=0.0):
    """parse(bytes) of a file, parsed again only when its size or mtime changed. None when missing or off limits.
    ttl: seconds a parsed file is trusted without looking at the disk again (staged files do not change, and a look
    costs milliseconds on a Windows drive)."""
    if denied(path):
        return None
    if ttl:
        with _LOCK:
            hit = _CACHE.get((path, kind))
            if hit and time.time() - hit[2] < ttl:
                return hit[1]
    sig = _sig(path)
    if sig is None or sig[0] > MAX_BYTES:
        return None
    with _LOCK:
        hit = _CACHE.get((path, kind))
        if hit and hit[0] == sig:
            return hit[1]
    try:
        with open(path, 'rb') as f:
            val = parse(f.read())
    except (OSError, ValueError):
        return None
    with _LOCK:
        _CACHE[(path, kind)] = (sig, val, time.time())
    return val


def _lines(raw):
    out = []
    for ln in raw.split(b'\n'):
        if ln.strip():
            try:
                row = json.loads(ln)
            except ValueError:
                continue                        # a last line still being written
            if isinstance(row, dict):
                out.append(row)
    return out


def read_json(path):
    v = _cached(path, 'json', json.loads)
    return v if isinstance(v, dict) else None


def read_jsonl(path):
    return _cached(path, 'jsonl', _lines) or []


def _listdir(path):
    if denied(path):
        return []
    try:
        return sorted(os.listdir(path))
    except OSError:
        return []


def _num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) and x == x else None


# ---------------------------------------------------------------------------------------------- reply text -> numbers
CELL_RE = re.compile(r'\[cell (\d+) (ok|failed)(?:; ([^\]]*))?\]\s*$')
KV_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)=(-?\d+(?:\.\d+)?(?:e-?\d+)?|None|True|False)(?![\w.])')
HEAD_RE = re.compile(r'^([a-z_]+) (ref\d+|r\d+)(?: vs (r\d+|ref\d+))?:')
SHAPE_ROW_RE = re.compile(r'^([a-z_]+): (-?[\d.]+) (-?[\d.]+) (-?[\d.]+) ([a-z_]+)$')
RENDERS_RE = re.compile(r'renders (\d+) of (\d+) used')
TRACE_RE = re.compile(r'<cell (\d+)> line (\d+):?\s*(.*)', re.S)
ERR_RE = re.compile(r'((?:[A-Za-z_][\w.]*\.)?[A-Z][A-Za-z]*(?:Error|Exception|Refusal|Fault)): (.*)', re.S)
GATE_K = 2.0                     # the oracle's cells act when |target - current| > 2 x se (the gate its cells print)


def _val(s):
    if s in ('None', 'True', 'False'):
        return {'None': None, 'True': True, 'False': False}[s]
    try:
        return float(s)
    except ValueError:
        return None


def parse_failure(text):
    """{cell, line, source, error, message} of a traceback reply (multi-line, or the job's one-line scrubbed form)."""
    if not isinstance(text, str) or 'Traceback' not in text and ' failed]' not in text:
        return None
    out = {'cell': None, 'line': None, 'source': None, 'error': None, 'message': None}
    body = CELL_RE.sub('', text.strip()).strip()
    m = TRACE_RE.search(body)
    if m:
        out['cell'], out['line'] = int(m.group(1)), int(m.group(2))
        body = m.group(3).strip()
    e = None
    for e in ERR_RE.finditer(body):
        pass                                     # the last 'XError: ...' is the raised one
    if e:
        out['error'], out['message'] = e.group(1).split('.')[-1], ' '.join(e.group(2).split())
        out['source'] = ' '.join(body[:e.start()].split()) or None
    else:
        out['message'] = ' '.join(body.split()) or None
    c = CELL_RE.search(text.strip())
    if c and out['cell'] is None:
        out['cell'] = int(c.group(1))
    return {k: (scrub(v, 1200) if isinstance(v, str) else v) for k, v in out.items()}


def parse_reply(text, calls=()):
    """The numbers a reply prints, for chips and plots. calls: the server calls of the same turn [{name, args}]
    (they name the region of each compare_colour line; a reply line does not).
    -> {cell, ok, renders_used, budget, notes [..], groups [{kind, a, b, region, items [[key, value]]}],
        shape [{name, target, se, current, form, delta, z, over}], failure}"""
    out = {'cell': None, 'ok': None, 'renders_used': None, 'budget': None, 'notes': [], 'groups': [], 'shape': [],
           'failure': None}
    if not isinstance(text, str):
        return out
    regions = {}
    for c in calls or ():
        a = c.get('args') or {}
        if c.get('name') == 'measure.compare_colour' and isinstance(a.get('render'), str):
            regions.setdefault(a['render'], []).append(str(a.get('region') or ''))
    seen, in_shape = {}, False
    for ln in text.splitlines():
        ln = ln.strip()
        m = CELL_RE.search(ln)
        if m and ln.startswith('[cell'):
            out['cell'], out['ok'] = int(m.group(1)), m.group(2) == 'ok'
            for part in (m.group(3) or '').split(';'):
                part = part.strip()
                r = RENDERS_RE.search(part)
                if r:
                    out['renders_used'], out['budget'] = int(r.group(1)), int(r.group(2))
                elif part:
                    out['notes'].append(scrub(part, 120))
            continue
        row = SHAPE_ROW_RE.match(ln) if in_shape else None
        if row:
            t, se, cur = float(row.group(2)), float(row.group(3)), float(row.group(4))
            d = cur - t
            out['shape'].append({'name': row.group(1), 'target': t, 'se': se, 'current': cur, 'form': row.group(5),
                                 'delta': round(d, 3), 'z': round(d / se, 2) if se > 0 else None,
                                 'over': bool(se > 0 and abs(d) > GATE_K * se)})
            continue
        h = HEAD_RE.match(ln)
        in_shape = bool(h and h.group(1) == 'compare_shape')
        if h:
            g = {'kind': h.group(1), 'a': h.group(2), 'b': h.group(3), 'region': None,
                 'items': [[k, _val(v)] for k, v in KV_RE.findall(ln)]}
            if g['kind'] == 'compare_colour' and g['b']:
                n = seen.get(g['b'], 0)
                seen[g['b']] = n + 1
                rs = regions.get(g['b']) or []
                g['region'] = rs[n] if n < len(rs) else None
            out['groups'].append(g)
        elif ln.startswith('not_measured'):
            out['notes'].append(scrub(ln, 80))
    if out['ok'] is False or 'Traceback' in text:
        out['failure'] = parse_failure(text)
    return out


def series_of(steps):
    """The tracked measures across steps, for the plot: [{name, unit, points [{step, value, label}]}]. Every value a
    reply printed is a point; a line joins each step's last value."""
    ser, ref_yaw = {}, None

    def add(name, unit, step, value, label):
        if _num(value) is not None:
            ser.setdefault(name, {'name': name, 'unit': unit, 'points': []})['points'].append(
                {'step': step, 'value': round(float(value), 4), 'label': label})

    for s in steps:
        p = s.get('parsed')
        if not p:
            continue
        for g in p['groups']:
            kv = dict(g['items'])
            if g['kind'] == 'compare_colour':
                add(f'colour ΔE2000 · {g["region"] or "region"}', 'ΔE', s['i'], kv.get('de2000'), g['b'])
            elif g['kind'] == 'camera_pose':
                if g['a'].startswith('ref'):
                    ref_yaw = kv.get('yaw_deg') if ref_yaw is None else ref_yaw
                elif _num(ref_yaw) is not None and _num(kv.get('yaw_deg')) is not None:
                    add('camera |yaw − ref|', 'deg', s['i'], abs(kv['yaw_deg'] - ref_yaw), g['a'])
        if p['shape']:
            zs = [abs(r['z']) for r in p['shape'] if r['z'] is not None]
            worst = max(p['shape'], key=lambda r: abs(r['z'] or 0.0))
            n_over = sum(1 for r in p['shape'] if r['over'])
            add('shape max |Δ| / se', '× se', s['i'], max(zs) if zs else None,
                f'{worst["name"].replace("_", " ")}; {n_over} over the gate')
    return list(ser.values())


# ------------------------------------------------------------------------------------------------------------ store
def face_key(start_sha, sums):
    """The cache key of an edited face: the start state's sha256 when nothing moved, else a sha256 over the start and
    the summed face.adjust deltas (the exporter and the server must agree on it)."""
    sums = {k: v for k, v in sorted((sums or {}).items()) if v}
    if not sums:
        return start_sha
    return hashlib.sha256(json.dumps(['explorer_face/1', start_sha, sums], separators=(',', ':'),
                                     sort_keys=True).encode()).hexdigest()


def face_sums(server_calls):
    """(sums {feature: mm}, why_not): the summed face.adjust_* deltas of an episode's server calls. why_not is a text
    when the final face cannot be rebuilt from sums alone (another face call, a restore). An undo is replayed: the
    moves it took back are left out."""
    sums = {}
    events, why = V.replay(server_calls)                 # an undo takes back the steps it names
    live = {id(c) for c in (events[-1]['live'] if events else [])}
    for c in server_calls or ():
        n, a = c.get('name') or '', c.get('args') or {}
        if c.get('turn', 0) < 0 and n == 'r3a_start_face':
            continue
        if n.startswith('face.adjust_'):
            d = _num(a.get('delta_mm'))
            if d is None:
                return None, 'a face.adjust call without a delta'
            if isinstance(c.get('turn'), int) and c['turn'] >= 0 and id(c) not in live:
                continue                                 # taken back by a later undo
            sums[n[len('face.adjust_'):]] = sums.get(n[len('face.adjust_'):], 0.0) + float(d)
        elif n.startswith('face.'):
            return None, f'the code uses {n}, which this viewer does not rebuild'
    if why:
        return None, why
    return {k: round(v, 6) for k, v in sums.items()}, None


STATUSES = ('kept', 'waiting', 'running', 'dropped', 'again', 'failed')


class Store:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cache_root = cfg.get('cache_root')
        self._ov = (0.0, None, None)             # (time, overview, {eid: internal episode})
        self._dss = []                           # the datasets of the last build (internal)
        self._lock = threading.Lock()
        self._pl = (0.0, None)                   # (time, the plain views' build)
        self._plock = threading.Lock()
        self._seen = set()                       # files known to exist (staged pictures, cached thumbnails, meshes)
        self._tp = {}                            # (source picture, size) -> its thumbnail's path
        self._rows = {}                          # gallery rows by (episode, status, record identity)
        self._checks = {}                        # colour-test file -> 'teal' | False
        self._busy = {}                          # background rebuilds in flight: 'plain', ('varies', i)
        self._demo = {}                          # dataset index -> the exporter jobs of the "one feature moved" heads
        self._var = {}                           # dataset index -> (plain build identity, the variation tallies)

    # ---- datasets
    def _dataset(self, i, d):
        root = d['dataset_root']
        plan = read_json(os.path.join(root, 'plan.json')) or {}
        run = plan.get('dataset_run_id') if isinstance(plan.get('dataset_run_id'), str) else None
        items = {}
        for it in read_jsonl(os.path.join(root, 'items.jsonl')):
            if isinstance(it.get('task_id'), str):
                items[it['task_id']] = it
        stage = plan.get('stage') if isinstance(plan.get('stage'), dict) else {}
        sroot = stage.get('root') if isinstance(stage.get('root'), str) and not denied(stage.get('root')) else None
        ds = {'i': i, 'name': d['name'], 'root': root, 'run': run, 'items': items, 'plan': plan,
              'stage': {'root': sroot, 'blocks': stage.get('blocks') if isinstance(stage.get('blocks'), dict) else {},
                        'pool_mean': stage.get('pool_mean') if isinstance(stage.get('pool_mean'), str) else None},
              'keep': {}, 'tokens': {}, 'batched': {}, 'ingested': set(), 'events': {}, 'stop': None, 'sources': [],
              'rerun': set()}
        if d.get('state_root') and run and ID_RE.match(run.replace('-', '_').replace('.', '_')):
            for ev in read_jsonl(os.path.join(d['state_root'], run, 'dataset.jsonl')):
                self._journal(ds, ev)
        # sources: ingested batches first, then job folders (named, then scanned)
        names = set()
        for name in _listdir(root) + _listdir(os.path.join(root, 'jobs')):
            m = BATCH_RE.match(name)
            if m and (run is None or m.group('run') == run) and name not in names:
                names.add(name)
                ds['sources'].append({'tag': 'ds', 'k': int(m.group('k')), 'batch_dir': os.path.join(root, name),
                                      'outcomes': os.path.join(root, 'jobs', name, 'outcomes.jsonl')})
        folders = list(d.get('job_folders') or [])
        for jr in d.get('job_roots') or []:
            for n in _listdir(jr):                   # a job folder, or a fetched batch with the job folder in out/
                jf = os.path.join(jr, n)
                if not os.path.isfile(os.path.join(jf, 'job', 'outcomes.jsonl')) and \
                        os.path.isfile(os.path.join(jf, 'out', 'job', 'outcomes.jsonl')):
                    jf = os.path.join(jf, 'out')
                folders.append(jf)
        for j, jf in enumerate(folders):
            if denied(jf) or not os.path.isfile(os.path.join(jf, 'job', 'outcomes.jsonl')):
                continue
            rep = read_json(os.path.join(jf, 'job', 'job_report.json')) or {}
            cands = [n for n in _listdir(jf) if BATCH_RE.match(n)]
            if isinstance(rep.get('run_id'), str) and BATCH_RE.match(rep['run_id']) and rep['run_id'] not in cands:
                cands.append(rep['run_id'])
            for name in cands:
                m = BATCH_RE.match(name)
                if run is None or m.group('run') == run:
                    ds['sources'].append({'tag': f'j{j}', 'k': int(m.group('k')), 'batch_dir': os.path.join(jf, name),
                                          'outcomes': os.path.join(jf, 'job', 'outcomes.jsonl')})
                    break
        return ds

    @staticmethod
    def _journal(ds, ev):
        kind = ev.get('ev')
        ds['events'][kind] = ds['events'].get(kind, 0) + 1
        if kind == 'batch' and isinstance(ev.get('tasks'), list):
            ds['batched'][ev.get('k')] = len(ev['tasks'])
        elif kind == 'ingest':
            ds['ingested'].add(ev.get('k'))
            for o in ev.get('outcomes') if isinstance(ev.get('outcomes'), list) else ():
                # [task, attempt, outcome, reason, ...]: an outcome '..._rerun' is "make this one again"
                if isinstance(o, list) and len(o) >= 3 and isinstance(o[0], str) and isinstance(o[1], int) \
                        and str(o[2]).endswith('rerun'):
                    ds['rerun'].add((o[0], o[1]))
        elif kind == 'keep' and isinstance(ev.get('task_id'), str):
            ds['keep'][ev['task_id']] = str(ev.get('result'))
            if _num(ev.get('n_tokens')) is not None:
                ds['tokens'][ev['task_id']] = ev['n_tokens']
        elif kind == 'adult' and isinstance(ev.get('results'), list):
            for r in ev['results']:
                if isinstance(r, list) and len(r) >= 2 and isinstance(r[0], str):
                    ds['keep'][r[0]] = str(r[1])
        elif kind == 'stop':
            ds['stop'] = str(ev.get('kind') or 'stop')[:40]

    def _episodes(self, ds):
        """The dataset's attempts: one internal dict per outcome end line (or per started attempt without one)."""
        eps, seen, ids = [], set(), set()
        for src in ds['sources']:
            recs = {}
            for r in read_jsonl(os.path.join(src['batch_dir'], 'records.jsonl')):
                tid = (((r.get('meta') or {}).get('runner')) or {}).get('task_id')
                if isinstance(tid, str):
                    recs[tid] = r
            started, ended = {}, {}
            for o in read_jsonl(src['outcomes']):
                key = (o.get('task_id'), o.get('attempt'))
                if not isinstance(key[0], str) or not ID_RE.match(key[0]) or not isinstance(key[1], int):
                    continue
                (started if o.get('start') is True else ended)[key] = o
            for key in list(started) + [k for k in ended if k not in started]:
                o = ended.get(key)
                rec = recs.get(key[0]) if o is not None and o.get('outcome') == 'written' else None
                dup = (src['k'], key, (o or {}).get('record_sha256'), (o or {}).get('outcome'))
                if dup in seen:
                    continue                     # the same attempt, ingested and still listed as a job folder
                seen.add(dup)
                eid = f'd{ds["i"]}-b{src["k"]}-{key[0]}-a{key[1]}'      # stable through ingest: no source in it
                if eid in ids:                   # another run of the same attempt in a second job folder
                    eid = f'{eid}-{src["tag"]}'
                ids.add(eid)
                eps.append({'eid': eid, 'ds': ds, 'src': src,
                            'task_id': key[0], 'attempt': key[1], 'out': o, 'rec': rec,
                            'item': ds['items'].get(key[0]) or {}})
        return eps

    @staticmethod
    def _summary(e):
        o, rec, item, ds = e['out'] or {}, e['rec'], e['item'], e['ds']
        spec = item.get('spec') if isinstance(item.get('spec'), dict) else {}
        task = (rec or {}).get('task') or {}
        meta = (rec or {}).get('meta') or spec.get('meta') or {}
        runner = meta.get('runner') or {}
        oracle = o.get('oracle') if isinstance(o.get('oracle'), dict) else {}
        timing = o.get('timing') if isinstance(o.get('timing'), dict) else (runner.get('timing') or {})
        cls = o.get('outcome') if e['out'] is not None else 'started'
        reason = o.get('reason') if isinstance(o.get('reason'), str) else None
        keep = ds['keep'].get(e['task_id']) if cls == 'written' else None
        stage = 'keep' if keep and keep.startswith('refused') else 'job'
        if cls == 'written':
            status = keep if keep else 'written'
        elif cls == 'refused':
            status = f'refused:{reason}' if reason else 'refused'
        else:
            status = str(cls)
        group = 'kept' if status == 'kept' else 'refused' if status.startswith('refused') else \
            status if status in ('written', 'queued', 'void', 'harness', 'started') else 'other'
        n_turns = sum(1 for t in (rec or {}).get('turns') or [] if str(t.get('role', '')).startswith('assistant'))
        ff = o.get('final_front') or runner.get('final_front') or {}
        kind = task.get('kind') or item.get('kind') or spec.get('kind')
        family = item.get('quota_key') or task.get('family') or spec.get('family')
        thumb = None
        if rec is not None and SHA_RE.match(str(ff.get('sha256'))):
            thumb = f'/img/{e["eid"]}/{ff["sha256"]}.jpg'
        elif spec.get('refs') and ds['stage']['root']:
            thumb = f'/img/{e["eid"]}/ref1.png'
        return {'id': e['eid'], 'ds': ds['i'], 'dataset': ds['name'], 'batch': e['src']['k'],
                'source': 'ingested' if e['src']['tag'] == 'ds' else 'job folder', 'task': e['task_id'],
                'attempt': e['attempt'], 'kind': kind, 'family': family, 'person': meta.get('person_id'),
                'outcome': cls, 'reason': scrub(reason, 120) if reason else None, 'keep': keep, 'status': status,
                'stage': stage,
                'group': group, 'turns': n_turns or None, 'cells': _num(oracle.get('cells')),
                'units': _num(oracle.get('units')), 'retries': _num(oracle.get('n_retries')),
                'wall_s': _num(timing.get('wall_s')), 'tokens': ds['tokens'].get(e['task_id']),
                'has_record': rec is not None, 'thumb': thumb}

    def _build(self):
        datasets, episodes, index, dss = [], [], {}, []
        for i, d in enumerate(self.cfg['datasets']):
            ds = self._dataset(i, d)
            dss.append(ds)
            eps = self._episodes(ds)
            sums = [self._summary(e) for e in eps]
            counts, reasons, kinds = {}, {}, {}
            for s in sums:
                counts[s['group']] = counts.get(s['group'], 0) + 1
                kinds.setdefault(s['kind'] or '?', {})
                kinds[s['kind'] or '?'][s['group']] = kinds[s['kind'] or '?'].get(s['group'], 0) + 1
                if s['group'] == 'refused':
                    r = s['status'].split(':', 1)[1] if ':' in s['status'] else 'refused'
                    reasons[r] = reasons.get(r, 0) + 1
            plan = ds['plan']
            planned = {}
            for it in ds['items'].values():
                planned[str(it.get('kind'))] = planned.get(str(it.get('kind')), 0) + 1
            fams = {}
            for s in sums:
                f = fams.setdefault(s['family'] or '?', {'attempts': 0, 'written': 0, 'kept': 0, 'refused': 0})
                f['attempts'] += 1
                f['written'] += s['outcome'] == 'written'
                f['kept'] += s['group'] == 'kept'
                f['refused'] += s['group'] == 'refused'
            quota = plan.get('quota') if isinstance(plan.get('quota'), dict) else {}
            datasets.append({
                'i': i, 'name': ds['name'], 'found': bool(plan), 'dry_run': plan.get('dry_run'),
                'split': plan.get('split'), 'created': plan.get('created_utc'), 'model': scrub(plan.get('model'), 40),
                'attempts': len(sums), 'counts': counts, 'by_kind': kinds, 'refused_by_reason': reasons,
                'planned': planned, 'quota': {str(k): v for k, v in quota.items() if _num(v) is not None},
                'families': fams, 'batches': len(ds['batched']) or len({s['k'] for s in ds['sources']}),
                'batches_ingested': len(ds['ingested']), 'journal': bool(ds['events']), 'stopped': ds['stop']})
            for e, s in zip(eps, sums):
                index[e['eid']] = e
                episodes.append(s)
        self._dss = dss
        return {'schema': 'chargen-explorer-overview/1', 'title': self.cfg['title'], 'generated': time.time(),
                'meshes': bool(self.cache_root and os.path.isfile(os.path.join(self.cache_root, 'topology.bin'))),
                'datasets': datasets, 'episodes': episodes}, index

    def _fresh(self, max_age=2.0):
        with self._lock:
            now = time.time()
            if self._ov[1] is None or now - self._ov[0] > max_age:
                ov, index = self._build()
                self._ov = (now, ov, index)
            return self._ov[1], self._ov[2]

    def overview(self):
        return self._fresh()[0]

    # ---- one episode
    def _images(self, e):
        """{name: path} of every picture this episode names (the only ones the server will send for it)."""
        out, rec, ds = {}, e['rec'], e['ds']
        img_dir = os.path.join(e['src']['batch_dir'], 'images')

        def add(sha):
            if isinstance(sha, str) and SHA_RE.match(sha):
                out[f'{sha}.jpg'] = os.path.join(img_dir, f'{sha}.jpg')

        if rec is not None:
            for t in rec.get('turns') or []:
                if isinstance(t.get('content'), list):
                    for it in t['content']:
                        if isinstance(it, dict) and it.get('type') == 'image':
                            add(it.get('sha256'))
                for c in t.get('calls') or []:
                    for im in ((c.get('result') or {}).get('images')) or []:
                        add(im.get('sha256'))
            add((((rec.get('meta') or {}).get('runner') or {}).get('final_front') or {}).get('sha256'))
        spec = e['item'].get('spec') or {}
        person = ((rec or {}).get('meta') or spec.get('meta') or {}).get('person_id')
        if ds['stage']['root'] and isinstance(person, str) and ID_RE.match(person):
            if rec is None:
                for r in spec.get('refs') or []:
                    rid = r.get('image_id') if isinstance(r, dict) else None
                    if isinstance(rid, str) and REF_RE.match(rid):
                        out[f'{rid}.png'] = os.path.join(ds['stage']['root'], 'refs', person, f'{rid}.png')
            for k in (1, 2, 3):                  # the person's staged photos: their own lit scene, three angles
                out[f'scene{k}.png'] = os.path.join(ds['stage']['root'], 'refs', person, f'ref{k}.png')
        return out

    def image(self, eid, name):
        e = self._fresh(60.0)[1].get(eid) if isinstance(eid, str) and EID_RE.match(eid) else None
        if e is None:
            e = self._fresh(0.0)[1].get(eid) if isinstance(eid, str) and EID_RE.match(eid) else None
        path = self._images(e).get(name) if e is not None else None
        if not path or denied(path):
            return None
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            with os.fdopen(fd, 'rb') as f:
                data = f.read(64 << 20)
        except OSError:
            return None
        if name.endswith('.jpg'):
            if not data.startswith(b'\xff\xd8'):
                return None
            return data, 'image/jpeg', True
        if not data.startswith(b'\x89PNG\r\n\x1a\n'):
            return None
        return data, 'image/png', False

    def _faces(self, e):
        """{start, target, final}: each {key, label, ready} or {why}; plus the face-state paths for the exporter
        under '_jobs' (never sent to the page)."""
        ds, item, rec = e['ds'], e['item'], e['rec']
        spec = item.get('spec') or {}
        meta = (rec or {}).get('meta') or spec.get('meta') or {}
        stage, jobs, out = ds['stage'], [], {}

        def state_path(fid, block):
            if not stage['root'] or not isinstance(fid, str) or not ID_RE.match(fid):
                return None
            if fid == POOL_MEAN:
                rel = stage['pool_mean']
            else:
                b = stage['blocks'].get(block) if isinstance(block, str) else None
                rel = os.path.join(b, fid, 'state.json') if isinstance(b, str) else None
            if not rel or os.path.isabs(rel) or '..' in rel.split('/'):
                return None
            p = os.path.join(stage['root'], rel)
            return None if denied(p) else p

        def ready(key):
            return bool(self.cache_root and os.path.isfile(os.path.join(self.cache_root, f'face_{key}.bin')))

        sf = (item.get('start') or {}).get('face') or {}
        rs = ((meta.get('runner') or {}).get('start_face')) or {}
        s_sha = rs.get('sha256') or sf.get('sha256')
        s_id = sf.get('id') or (POOL_MEAN if rs.get('kind') == 'pool_mean' else meta.get('person_id'))
        s_path = state_path(s_id, meta.get('block'))
        if isinstance(s_sha, str) and SHA_RE.match(s_sha) and s_path:
            out['start'] = {'key': s_sha, 'ready': ready(s_sha),
                            'label': 'start: the pooled start face' if s_id == POOL_MEAN else f'start: {s_id}'}
            jobs.append({'key': s_sha, 'state': s_path, 'sha256': s_sha, 'sums': {}})
        else:
            out['start'] = {'why': 'no start face state found for this episode'}
        t_sha, person = meta.get('face_state_sha256'), meta.get('person_id')
        t_path = state_path(person, meta.get('block'))
        if (item.get('kind') or (rec or {}).get('task', {}).get('kind')) != 'full':
            out['target'] = {'why': 'a small edit has no target face'}
        elif isinstance(t_sha, str) and SHA_RE.match(t_sha) and t_path:
            out['target'] = {'key': t_sha, 'ready': ready(t_sha), 'label': f'target: {person}'}
            jobs.append({'key': t_sha, 'state': t_path, 'sha256': t_sha, 'sums': {}})
        else:
            out['target'] = {'why': 'no target face state found for this episode'}
        if rec is None:
            out['final'] = {'why': 'no record: this attempt has no final face'}
        elif 'key' not in out['start']:
            out['final'] = {'why': 'no start face, so no final face'}
        else:
            sums, why = face_sums(rec.get('server_calls'))
            if sums is None:
                out['final'] = {'why': why}
            else:
                k = face_key(s_sha, sums)
                out['final'] = {'key': k, 'ready': ready(k), 'sums': sums,
                                'label': 'final: start + the summed face edits' if sums else
                                'final: the face was not edited (same as start)'}
                jobs.append({'key': k, 'state': s_path, 'sha256': s_sha, 'sums': sums})
        out['_jobs'] = jobs
        return out

    def _episode(self, eid):
        if not isinstance(eid, str) or not EID_RE.match(eid):
            return None
        e = self._fresh(20.0)[1].get(eid) or self._fresh()[1].get(eid)
        if e is None:
            return None
        s, rec, o, item = self._summary(e), e['rec'], e['out'] or {}, e['item']
        spec = item.get('spec') if isinstance(item.get('spec'), dict) else {}
        names = self._images(e)

        def url(sha):
            return f'/img/{eid}/{sha}.jpg' if f'{sha}.jpg' in names else None

        ref_ids = []
        for op in spec.get('opening') or []:
            if isinstance(op, dict) and isinstance(op.get('user'), list):
                ref_ids += [it.get('ref') for it in op['user'] if isinstance(it, dict) and it.get('type') == 'image']
        steps, images, calls_by_turn = [], [], {}
        for c in (rec or {}).get('server_calls') or []:
            calls_by_turn.setdefault(c.get('turn'), []).append({'name': c.get('name'), 'args': c.get('args')})
        setup = [{'name': scrub(str(c['name']), 60), 'args': scrub(json.dumps(c['args'], sort_keys=True), 300)}
                 for c in calls_by_turn.get(-1, []) if c['name'] != 'r3a_start_face']
        n_ref = 0
        for ti, t in enumerate((rec or {}).get('turns') or []):
            role = str(t.get('role'))
            content = t.get('content')
            text, imgs = (content if isinstance(content, str) else ''), []
            if isinstance(content, list):
                text = '\n'.join(it.get('text', '') for it in content if isinstance(it, dict) and it.get('type') == 'text')
                for it in content:
                    if isinstance(it, dict) and it.get('type') == 'image' and url(it.get('sha256')):
                        rid = ref_ids[n_ref] if n_ref < len(ref_ids) and isinstance(ref_ids[n_ref], str) else \
                            f'ref{n_ref + 1}'
                        n_ref += 1
                        imgs.append({'id': rid, 'kind': 'ref', 'size': it.get('size'), 'url': url(it['sha256']),
                                     'step': len(steps)})
            if not t.get('calls'):
                steps.append({'i': len(steps), 'turn': ti, 'role': role, 'name': None, 'text': scrub(text),
                              'images': imgs})
                images += imgs
                continue
            for c in t['calls']:
                res = c.get('result') or {}
                cimgs = [{'id': str(im.get('image_id')), 'kind': 'render', 'view': im.get('view'),
                          'tier': im.get('tier'), 'size': im.get('size'), 'url': url(im.get('sha256')),
                          'step': len(steps)} for im in res.get('images') or [] if url(im.get('sha256'))]
                tc = calls_by_turn.get(ti, [])
                st = {'i': len(steps), 'turn': ti, 'role': role, 'name': str(c.get('name')),
                      'code': scrub((c.get('args') or {}).get('code') or ''), 'text': scrub(res.get('text') or ''),
                      'ok': res.get('ok') is True, 'images': cimgs, 'note': scrub(text, 2000) or None,
                      'server_calls': [scrub(str(x['name']), 60) for x in tc],
                      'renders': sum(len((x['args'] or {}).get('views') or [1]) for x in tc if x['name'] == 'render'),
                      'parsed': parse_reply(res.get('text') or '', tc)}
                steps.append(st)
                images += cimgs
        meta = (rec or {}).get('meta') or spec.get('meta') or {}
        runner = meta.get('runner') or {}
        ff = (runner.get('final_front') or {}) if rec is not None else {}
        if url(ff.get('sha256')):
            images.append({'id': 'final front', 'kind': 'final', 'size': ff.get('size'), 'url': url(ff['sha256']),
                           'step': len(steps) - 1 if steps else 0})
        if rec is None:                          # no record: the task as planned, and why it ended
            op_text = ''
            for op in spec.get('opening') or []:
                u = op.get('user') if isinstance(op, dict) else None
                op_text = u if isinstance(u, str) else '\n'.join(
                    it.get('text', '') for it in u or [] if isinstance(it, dict) and it.get('type') == 'text')
                break
            rimgs = [{'id': n[:-4], 'kind': 'ref', 'size': None, 'url': f'/img/{eid}/{n}', 'step': 0}
                     for n in sorted(names) if n.endswith('.png') and REF_RE.match(n[:-4])]
            steps.append({'i': 0, 'turn': 0, 'role': 'user', 'name': None, 'text': scrub(op_text), 'images': rimgs})
            images += rimgs
        failure = None
        if isinstance(o.get('refusal'), str) and o['refusal']:
            failure = parse_failure(o['refusal']) or {'message': scrub(o['refusal'], 1200)}
            failure['text'] = scrub(o['refusal'], 4000)
        bad = next((st for st in steps if st.get('ok') is False), None)
        if failure is None and bad is not None:
            failure = dict(bad['parsed']['failure'] or {'message': 'the call returned an error'}, text=bad['text'])
        if failure is None and s['group'] == 'refused':
            failure = {'title': 'Dropped by the keep chain' if s['stage'] == 'keep' else 'Refused by the job',
                       'message': 'The record was written; the keep chain then dropped it under this rule.'
                       if s['stage'] == 'keep' else 'The job counted this attempt as a drop.'}
        if failure is not None:
            # soft: a cell failed inside an episode that was still written (a recovery task fails one on purpose)
            failure['soft'] = bool(s['outcome'] == 'written' and s['group'] != 'refused')
            failure['step'] = bad['i'] if bad is not None else None
            failure['reason'] = s['reason'] or s['status'].split(':', 1)[-1]
        faces = self._faces(e)
        faces.pop('_jobs')
        oracle = o.get('oracle') if isinstance(o.get('oracle'), dict) else {}
        rebuild = runner.get('rebuild') or {}
        facts = {'end': o.get('end_reason') or runner.get('end_reason'), 'oracle': oracle.get('status'),
                 'oracle_fail': oracle.get('fail_kind'), 'policy': scrub(str(oracle.get('version') or ''), 40) or None,
                 'budget': (spec.get('budget') or (runner.get('budget') or {}).get('budget')),
                 'start': (runner.get('start_face') or {}).get('kind'), 'built': runner.get('built'),
                 'rebuild': rebuild.get('status'), 'same': rebuild.get('same'), 'dry_run': runner.get('dry_run'),
                 'block': meta.get('block'), 'library_hits': o.get('library_hits'),
                 'timing': {k: _num((o.get('timing') or runner.get('timing') or {}).get(k))
                            for k in ('wall_s', 'gen_s', 'tool_s', 'elapsed_s', 'start_s')}}
        return {'schema': 'chargen-explorer-episode/1', 'summary': s, 'facts': facts, 'steps': steps,
                'images': images, 'setup': setup, 'series': series_of(steps), 'failure': failure, 'faces': faces,
                'system': scrub(((spec.get('system') or {}).get('text')) or '', 12000) or None}

    # ---- the plain-word views (explorer.views names things; this part reads the files)
    @staticmethod
    def _person_file(ds, person, block, name, parse=json.loads):
        st = ds['stage']
        b = st['blocks'].get(block) if isinstance(block, str) else None
        if not st['root'] or not isinstance(b, str) or os.path.isabs(b) or '..' in b.split('/') \
                or not isinstance(person, str) or not ID_RE.match(person):
            return None
        v = _cached(os.path.join(st['root'], b, person, name), name, parse, ttl=900.0)
        return v if isinstance(v, dict) else None

    def _has(self, path):
        """True when the file exists; remembered once seen (these files are written once and kept)."""
        if path in self._seen:
            return True
        if path and not denied(path) and os.path.isfile(path):
            self._seen.add(path)
            return True
        return False

    @staticmethod
    def _blend(raw):
        """The few facts of a face state the page states: how many base heads were blended, how far the offset went."""
        st = json.loads(raw)
        base, off = st.get('base') or {}, st.get('offset') or {}
        return {'bases': [str(x) for x in base.get('presets') or []], 'offset_mm': _num(off.get('max_abs_offset_mm')),
                'entries': st.get('n_entries'), 'patches': st.get('n_patches')}

    def _ask(self, e):
        rec, spec = e['rec'], (e['item'].get('spec') or {})
        texts = []
        for t in (rec or {}).get('turns') or []:
            if t.get('role') == 'user':
                c = t.get('content')
                texts.append(c if isinstance(c, str) else ' '.join(
                    it.get('text', '') for it in c or [] if isinstance(it, dict) and it.get('type') == 'text'))
        if not texts:
            for op in spec.get('opening') or []:
                u = op.get('user') if isinstance(op, dict) else None
                if u:
                    texts.append(u if isinstance(u, str) else ' '.join(
                        it.get('text', '') for it in u if isinstance(it, dict) and it.get('type') == 'text'))
            hist = (e['item'].get('oracle') or {}).get('instruction')
            if isinstance(hist, str) and hist:
                texts.append(hist)
        return texts[-1].strip() if texts else ''

    def _row(self, e, s, cx):
        """One example for the gallery, in plain words (keys starting with '_' stay inside the server)."""
        rec, item, ds = e['rec'], e['item'], e['ds']
        spec = item.get('spec') if isinstance(item.get('spec'), dict) else {}
        meta = (rec or {}).get('meta') or spec.get('meta') or {}
        person, envs = meta.get('person_id'), cx['envs']
        tgt = self._person_file(ds, person, meta.get('block'), 'target.json')
        calls = V.person_calls(tgt) or [c for c in ((item.get('start') or {}).get('setup')) or [] if isinstance(c, dict)]
        scene = V.scene_of(calls)
        setup = V.setup_of(scene)
        typ = V.type_of(item.get('quota_key') or s['family'], s['kind'])
        st = V.status_of(s['group'], s['status'], (e['task_id'], e['attempt']) in ds.get('rerun', ()))
        edits = V.model_edits((rec or {}).get('server_calls'), envs)
        for ed, c in zip(edits, [c for c in (rec or {}).get('server_calls') or [] if isinstance(c.get('turn'), int)
                                 and c['turn'] >= 0 and V.edit_of(str(c.get('name')), c.get('args'), envs)]):
            if ed['area'] == 'face':
                ed['mm'] = _num((c.get('args') or {}).get('delta_mm'))
        env_class = ((tgt or {}).get('env') or {}).get('class')
        world = scene.get('world') or {}
        place = env_class if world.get('kind') == 'place' and isinstance(env_class, str) else \
            'built' if world.get('kind') == 'grey' else None
        n_pic, measured, renders = 0, {}, []
        for t in (rec or {}).get('turns') or []:
            if isinstance(t.get('content'), list):
                n_pic += sum(1 for it in t['content'] if isinstance(it, dict) and it.get('type') == 'image')
            for c in t.get('calls') or []:
                res = c.get('result') or {}
                n_pic += len(res.get('images') or [])
                if not measured and 'compare_shape' in str(res.get('text')):
                    measured = {r['name']: r['target'] for r in parse_reply(res.get('text'))['shape']}
        for c in (rec or {}).get('server_calls') or []:
            if c.get('name') == 'render':
                a = c.get('args') or {}
                renders += [{'tier': a.get('tier'), 'expression': a.get('expression')}] * len(a.get('views') or [1])
        names = self._images(e)
        photo = names.get('scene1.png')
        has_photo = cx['isfile'](photo) if photo else False
        ff = (((rec or {}).get('meta') or {}).get('runner') or {}).get('final_front') or {}
        shot = f'{ff.get("sha256")}.jpg' if f'{ff.get("sha256")}.jpg' in names else None
        return {'id': e['eid'], 'task': e['task_id'], 'attempt': e['attempt'], 'batch': e['src']['k'],
                'kind': s['kind'], 'type': typ['key'], 'type_label': typ['label'], 'group': typ['group'],
                'status': st['key'], 'status_label': st['label'], 'why': st['why'],
                'person': cx['pix'].get(person), 'tone': scene['skin'].get('tone'), 'skin_set': scene['skin'].get('set'),
                'place': place, 'setup': setup['key'], 'setup_label': setup['label'],
                'light_kinds': sorted({li['kind'] for li in scene['lights'] if li.get('kind')}),
                'env': envs.ordinal(world.get('env')) if world.get('kind') == 'place' else None,
                'angles': [a['key'] for a in V.angles_of(tgt)][:len(spec.get('refs') or []) or None]
                if s['kind'] == 'full' else [],
                'ask': envs.mask(scrub(self._ask(e), 600)),
                'areas': sorted({ed['area'] for ed in edits if ed['area'] != 'undo'}),
                'features': sorted({ed['feature'] for ed in edits if ed.get('feature')}),
                'cells': s['turns'], 'pictures': n_pic, 'secs': s['wall_s'], 'tokens': s['tokens'],
                '_calls': {str(c.get('name')) for c in (rec or {}).get('server_calls') or []} | {str(c.get('name')) for c in calls},
                # calls of a family this viewer has no section for (hair, brows, iris ...): tallied as they are
                '_other': [(str(c.get('name')), c.get('args') or {}) for c in list(calls) + [
                    c for c in (rec or {}).get('server_calls') or [] if isinstance(c.get('turn'), int) and c['turn'] >= 0]
                    if (V.edit_of(str(c.get('name')), c.get('args') or {}) or {}).get('generic')],
                'fault': self._fault(photo) if has_photo else False,
                'made': rec is not None, 'spare': bool(item.get('spare')), 'replaced_by': None, 'replaces': None,
                'next_try': None,
                'shot': f'/thumb/m/{e["eid"]}/{shot}' if shot else None,
                'photo': f'/thumb/m/{e["eid"]}/scene1.png' if has_photo else None,
                '_shots': V.angles_of(tgt)[:len(spec.get('refs') or []) or None] if s['kind'] == 'full' else [],
                '_scene': scene, '_edits': edits, '_measured': measured, '_renders': renders, '_tgt': tgt,
                '_person': person, '_block': meta.get('block')}

    def _plain_build(self):
        ov, index = self._fresh()
        dss, isfile, out = self._dss, self._has, {}
        for d, ds in zip(ov['datasets'], dss):
            sums = [s for s in ov['episodes'] if s['ds'] == d['i']]
            eps = [index[s['id']] for s in sums]
            ids, people, system, out_of_scope = [], set(), '', []
            for it in ds['items'].values():
                spec = it.get('spec') if isinstance(it.get('spec'), dict) else {}
                ids += V.env_ids_in((it.get('start') or {}).get('setup'))
                a = (it.get('oracle') or {}).get('args') if isinstance(it.get('oracle'), dict) else None
                if isinstance(a, dict) and isinstance(a.get('hdri_id'), str):
                    ids.append(a['hdri_id'])
                p = (spec.get('meta') or {}).get('person_id')
                if isinstance(p, str):
                    people.add(p)
                    tg = self._person_file(ds, p, (spec.get('meta') or {}).get('block'), 'target.json')
                    ids += V.env_ids_in([{'name': c.get('tool'), 'args': c.get('args')} for c in
                                         (((tg or {}).get('env') or {}).get('record') or {}).get('calls') or []
                                         if isinstance(c, dict)])
                    if tg and not out_of_scope:
                        out_of_scope = [str(x) for x in ((tg.get('scope') or {}).get('out')) or []]
                if not system:
                    system = ((spec.get('system') or {}).get('text')) or ''
            for e in eps:
                ids += V.env_ids_in((e['rec'] or {}).get('server_calls'))
                for t in (e['rec'] or {}).get('turns') or []:          # a search reply lists places no call names
                    for c in (t.get('calls') or []) if isinstance(t, dict) else []:
                        if isinstance(c, dict):
                            ids += V.env_ids_in_text(((c.get('args') or {}).get('code')))
                            ids += V.env_ids_in_text(((c.get('result') or {}).get('text')))
                p = ((e['rec'] or {}).get('meta') or {}).get('person_id')
                if isinstance(p, str):
                    people.add(p)
            cx = {'envs': V.EnvNames(ids), 'pix': {p: k + 1 for k, p in enumerate(sorted(people))}, 'isfile': isfile,
                  'system': system, 'limits': V.limits_of(system), 'skin_sets': V.skin_sets_of(system),
                  'out_of_scope': out_of_scope, 'n_people': len(people)}
            order = {t[0]: k for k, t in enumerate(V.TYPES)}
            mark, rows = (d['i'], len(cx['envs'].ids), len(people)), []
            for e, s in zip(eps, sums):
                key = (e['eid'], s['status'], id(e['rec']), s['tokens'], mark,
                       (e['task_id'], e['attempt']) in ds.get('rerun', ()))
                r = self._rows.get(key)
                if r is None or (r['photo'] is None and r['made']) or r['fault'] is None:
                    r = self._rows[key] = self._row(e, s, cx)
                rows.append(r)
            # an example's number is its place in the plan (by kind of task, spares last), so it never changes while
            # the run goes on; a second attempt at the same task keeps the number
            place = {}
            for t, it in ds['items'].items():
                typ = V.type_of(it.get('quota_key') or it.get('kind'), it.get('kind'))['key']
                place[t] = (order.get(typ, 99), bool(it.get('spare')), str(t))
            for r in rows:
                place.setdefault(r['task'], (order.get(r['type'], 99), True, str(r['task'])))
            num = {t: k + 1 for k, t in enumerate(sorted(place, key=place.get))}
            for r in rows:
                r['n'] = num[r['task']]
            rows.sort(key=lambda r: (r['n'], r['attempt'], r['id']))
            V.link_rows(rows)
            names, expr, lenses = set(), {}, set()
            for r in rows:
                names |= r['_calls']
                for q in r['_renders']:
                    expr[q.get('expression')] = expr.get(q.get('expression'), 0) + 1
                if r['made'] and (r['_scene'].get('camera') or {}).get('lens') is not None:
                    lenses.add(r['_scene']['camera']['lens'])
            cx['absent'] = V.absent_of(names, expr, lenses)
            cx['spares'] = sum(1 for it in ds['items'].values() if it.get('spare'))
            out[d['i']] = {'d': d, 'ds': ds, 'cx': cx, 'rows': rows, 'by_id': {r['id']: r for r in rows},
                           'sig': tuple((r['id'], r['status'], r['made']) for r in rows)}
        if len(self._rows) > 4 * sum(len(b['rows']) for b in out.values()) + 64:
            self._rows.clear()
        return out

    def _plain(self, max_age=12.0):
        """The plain views of every dataset. The first call builds them; later calls answer at once with the build
        in hand and, when it is older than max_age, start one rebuild in the background (a page never waits for the
        run's files to be read again)."""
        with self._plock:
            now = time.time()
            if self._pl[1] is None:
                self._pl = (now, self._plain_build())
            elif now - self._pl[0] > max_age and not self._busy.get('plain'):
                self._busy['plain'] = True
                threading.Thread(target=self._plain_later, daemon=True).start()
            return self._pl[1]

    def _plain_later(self):
        try:
            built = self._plain_build()
            with self._plock:
                self._pl = (time.time(), built)
            for i, b in built.items():                      # keep the tallies of What varies in step
                if i in self._var and self._var[i][0] != b['sig']:
                    self._varies_build(i, b)
        except Exception:                                   # noqa: BLE001 - the next call tries again
            pass
        finally:
            self._busy['plain'] = False

    def refresh(self):
        """Build the plain views now, whatever their age (tests, and the exporter's one-shot process)."""
        with self._plock:
            self._pl = (time.time(), self._plain_build())
        return self._pl[1]

    @staticmethod
    def _public(r):
        return {k: v for k, v in r.items() if not k.startswith('_')}

    def _run(self, b):
        """The run in one small table: per task type how many are wanted, made, kept, waiting, dropped; and one mark
        per wanted example (its latest attempt), for the strip."""
        d, rows = b['d'], b['rows']
        latest = {}
        for r in rows:
            if r['task'] not in latest or r['attempt'] >= latest[r['task']]['attempt']:
                latest[r['task']] = r
        types = []
        for key, _, _, _ in V.TYPES:
            want = int(d['quota'].get(key) or 0)
            mine = [r for r in latest.values() if r['type'] == key]
            if not want and not mine:
                continue
            t = V.type_of(key)
            cnt = {k: sum(1 for r in mine if r['status'] == k) for k in STATUSES}
            good = [r for r in mine if r['status'] in ('kept', 'waiting', 'running')]
            # one mark per example in plan order, the ones that fell out included, then the ones not started
            marks = [{'s': r['status'], 'id': r['id'], 'n': r['n']} for r in sorted(mine, key=lambda r: r['n'])]
            marks += [{'s': 'todo'}] * max(0, want - len(good))
            types.append(dict(t, want=want, made=sum(1 for r in mine if r['made']), **cnt, marks=marks,
                              example=next((r['ask'] for r in mine if r['ask']), '')))
        other = [r for r in latest.values() if r['type'] not in V.TYPE_BY_KEY]
        if other:
            types.append({'key': 'other', 'label': 'Other', 'group': 'edit', 'blurb': '', 'want': 0,
                          'made': sum(1 for r in other if r['made']),
                          **{k: sum(1 for r in other if r['status'] == k) for k in STATUSES},
                          'marks': [{'s': r['status'], 'id': r['id'], 'n': r['n']} for r in other], 'example': ''})
        tot = {k: sum(t[k] for t in types) for k in ('want', 'made') + STATUSES}
        by_id = {r['id']: r for r in rows}
        drops = [{'id': r['id'], 'n': r['n'], 'type_label': r['type_label'], 'status': r['status'],
                  'status_label': r['status_label'], 'why': r['why'],
                  'retried': latest[r['task']]['id'] != r['id'], 'next_try': r['next_try'],
                  'replaced_by': r['replaced_by'] and {'id': r['replaced_by'], 'n': by_id[r['replaced_by']]['n']}}
                 for r in rows if r['status'] in ('dropped', 'again', 'failed')]
        return {'types': types, 'total': tot, 'drops': drops, 'attempts': len(rows),
                'batches': d.get('batches'), 'batches_in': d.get('batches_ingested'), 'stopped': d.get('stopped'),
                'solver': bool(str(d.get('model') or '').startswith('oracle'))}

    def gallery(self, i=0):
        """{title, datasets, rows, run, ...}: every example of dataset i in plain words, plus the run's totals."""
        pl = self._plain()
        b = pl.get(i)
        if b is None:
            return None
        return {'schema': 'chargen-explorer-gallery/2', 'title': self.cfg['title'], 'generated': time.time(),
                'numbers_url': self.cfg.get('numbers_url'), 'ds': i, 'name': b['d']['name'],
                'datasets': [{'i': x['d']['i'], 'name': x['d']['name'], 'n': len(x['rows'])} for x in pl.values()],
                'n_people': b['cx']['n_people'], 'n_places': len(b['cx']['envs'].ids),
                'n_tasks': len(b['ds']['items']), 'n_spares': b['cx']['spares'], 'absent': b['cx']['absent'],
                'groups': [{'key': k, 'label': v} for k, v in V.GROUPS],
                'types': [{'key': t[0], 'label': t[1], 'group': t[2], 'blurb': t[3]} for t in V.TYPES],
                'rows': [self._public(r) for r in b['rows']], 'run': self._run(b)}

    def _mesh_info(self, b):
        info = {'verts': None, 'tris': None, 'faces': 0, 'same_size': None}
        if not self.cache_root:
            return info
        try:
            with open(os.path.join(self.cache_root, 'topology.bin'), 'rb') as f:
                head = f.read(16)
            info['verts'], info['tris'] = int.from_bytes(head[8:12], 'little'), int.from_bytes(head[12:16], 'little')
        except OSError:
            return info
        index, keys = self._fresh(30.0)[1], set()
        for r in b['rows']:
            e = index.get(r['id'])
            keys |= {j['key'] for j in (self._faces(e)['_jobs'] if e else [])}
        try:                                     # one directory listing: every face file's size
            with os.scandir(self.cache_root) as it:
                sizes = {en.name[5:-4]: en.stat().st_size for en in it
                         if en.name.startswith('face_') and en.name.endswith('.bin')}
        except OSError:
            sizes = {}
        mine = {sizes[k] for k in keys if k in sizes}
        info['faces'] = sum(1 for k in keys if k in sizes)
        info['same_size'] = len(mine) <= 1 and (not mine or mine == {12 + 12 * info['verts']})
        return info

    def varies(self, i=0):
        """The "what varies" tallies of dataset i, over the examples made so far (see views.variation)."""
        b = self._plain().get(i)
        if b is None:
            return None
        hit = self._var.get(i)
        if hit and hit[0] == b['sig']:
            return hit[1]
        if hit and self._busy.get('plain'):
            return hit[1]                      # the background rebuild is about to replace it: do not make a page wait
        return self._varies_build(i, b)

    def _varies_build(self, i, b):
        cx, ds = b['cx'], b['ds']
        made = [r for r in b['rows'] if r['made']]
        rows = [dict(self._public(r), scene=r['_scene'], edits=r['_edits'], measured=r['_measured'],
                     renders=r['_renders'], n_pictures=r['pictures'], shots=r['_shots'], other=r['_other']) for r in made]
        bases, offs, kb = set(), [], set()
        for p, blk in sorted({(r['_person'], r['_block']) for r in made if r['_person']}):
            st = self._person_file(ds, p, blk, 'state.json', self._blend)
            if st:
                bases |= set(st['bases'])
                kb.add(len(st['bases']))
                if st['offset_mm'] is not None:
                    offs.append(round(st['offset_mm'], 2))
        names = sorted({str(c.get('name')) for r in made for c in
                        (self._fresh(30.0)[1].get(r['id'], {}).get('rec') or {}).get('server_calls') or []
                        if c.get('name') != 'r3a_start_face'})
        v = V.variation(rows, {'limits': cx['limits'], 'skin_sets': cx['skin_sets'],
                               'planned': sum(int(q) for q in b['d']['quota'].values()),
                               'envs_total': len(cx['envs'].ids), 'mesh': self._mesh_info(b),
                               'people': {'blend': sorted(kb), 'bases': len(bases), 'offset_mm': sorted(offs)},
                               'out_of_scope': cx['out_of_scope'], 'calls_seen': names})
        v['types'] = self._run(b)['types']
        for t in v['types']:
            t.pop('marks', None)
        v['face']['heads'], self._demo[i] = self._demo_heads(b, v['face']['features'])
        v['schema'], v['ds'], v['name'] = 'chargen-explorer-varies/2', i, b['d']['name']
        v['n_attempts'], v['n_people_planned'] = len(b['rows']), cx['n_people']
        self._var[i] = (b['sig'], v)
        return v

    DEMO_FEATURES = 6

    def _demo_heads(self, b, features):
        """The neutral start head with one feature moved to the two ends the code actually used, for the features
        moved most (by total distance): ({base key, features [{key, label, n, lo {mm, key}, hi {mm, key}}]}, the exporter's jobs).
        The page asks /mesh/<key> for each and shows what is built so far."""
        index, base = self._fresh(30.0)[1], None
        for r in b['rows']:
            if r['kind'] == 'full' and r['made'] and r['id'] in index:
                f = self._faces(index[r['id']])
                job = next((j for j in f['_jobs'] if j['key'] == (f.get('start') or {}).get('key') and not j['sums']), None)
                if job:
                    base = job
                    break
        if base is None:
            return None, []
        jobs, feats = [], []
        # "moved most": the largest total distance over all the moves of the run
        for f in sorted((f for f in features if f['edits']),
                        key=lambda f: (-sum(abs(x) for x in f['edits']), f['key']))[:self.DEMO_FEATURES]:
            ends = {}
            for side, mm in (('lo', min(f['edits'])), ('hi', max(f['edits']))):
                sums = {f['key']: round(float(mm), 6)}
                key = face_key(base['sha256'], sums)
                ends[side] = {'mm': mm, 'key': key}
                if key != base['key']:
                    jobs.append({'key': key, 'state': base['state'], 'sha256': base['sha256'], 'sums': sums})
            feats.append({'key': f['key'], 'label': f['label'], 'n': len(f['edits']), **ends})
        return {'base': base['key'], 'features': feats}, jobs

    def episode(self, eid):
        """One example: the technical detail (steps, numbers, pictures, faces) plus the plain-word story of it."""
        ep = self._episode(eid)
        if ep is None:
            return None
        e = self._fresh(60.0)[1].get(eid)
        b = self._plain().get(e['ds']['i']) if e else None
        row = (b or {}).get('by_id', {}).get(eid)
        if e is None or row is None:
            return ep
        cx, rec, envs = b['cx'], e['rec'], b['cx']['envs']
        by_turn = {}
        for c in (rec or {}).get('server_calls') or []:
            by_turn.setdefault(c.get('turn'), []).append(c)
        events, replay_why = V.replay((rec or {}).get('server_calls'))
        for st in ep['steps']:
            calls = by_turn.get(st['turn'], [])
            st['context'] = st['role'] == 'assistant_context'
            if st.get('name'):
                st['caption'] = V.caption(calls, st.get('code') or '', st['name'], st.get('ok', True), envs)
                st['edits'] = [x for x in (V.edit_of(str(c.get('name')), c.get('args'), envs) for c in calls) if x]
                st['said'] = V.reply_words(envs.mask(st.get('text') or ''), (st.get('parsed') or {}).get('groups'))
            before = [ev for ev in events if isinstance(st['turn'], int) and ev['turn'] <= st['turn']]
            st['net'] = V.net_of(before[-1]['live'], envs) if before else []       # what is in force after this step
            st['undone'] = V.net_of(before[-1]['undone'], envs) if before and before[-1]['turn'] == st['turn'] else []
        names = self._images(e)
        tgt = row['_tgt']
        angles = V.angles_of(tgt)
        photos = []
        for k in (1, 2, 3):
            p = names.get(f'scene{k}.png')
            if p and cx['isfile'](p):
                a = angles[k - 1] if k - 1 < len(angles) else {}
                photos.append({'k': k, 'url': f'/img/{eid}/scene{k}.png', 'thumb': f'/thumb/m/{eid}/scene{k}.png',
                               'label': V.ANGLES.get(a.get('key'), f'Photo {k}')})
        meta = ((((tgt or {}).get('env') or {}).get('record') or {}).get('why') or {}).get('hdri_meta') or {}
        start = V.scene_of([c for c in (rec or {}).get('server_calls') or [] if c.get('turn') == -1]) if rec else None
        pstate = self._person_file(e['ds'], row['_person'], row['_block'], 'state.json', self._blend) or {}
        ep['plain'] = dict(self._public(row),
                           type_blurb=V.type_of(row['type'])['blurb'],
                           n_people=cx['n_people'], photos=photos,
                           person_scene=V.scene_lines(row['_scene'], envs, row['place'], meta, cx['skin_sets']),
                           start_scene=V.scene_lines(start, envs, None, None, cx['skin_sets']) if start else [],
                           start_neutral=bool(rec and row['kind'] == 'full'),
                           edits=[{k: v for k, v in x.items() if k != 'mm'} for x in row['_edits']],
                           blend=len(pstate.get('bases') or []) or None, offset_mm=pstate.get('offset_mm'),
                           limits=cx['limits'])
        ep['plain']['replay_why'] = replay_why
        b = self._plain()[e['ds']['i']]
        ref = lambda i: {'id': i, 'n': b['by_id'][i]['n'], 'status_label': b['by_id'][i]['status_label']} \
            if i in b['by_id'] else None
        f = ep.get('failure')
        ep['plain']['fell'] = {
            'step': V.failure_words(f, (ep.get('summary') or {}).get('cells')) if f and not f.get('soft') else '',
            'replaced_by': ref(row['replaced_by']), 'replaces': ref(row['replaces']), 'next_try': ref(row['next_try'])}
        if rec and row['kind'] == 'full' and row['_tgt']:
            live = events[-1]['live'] if events else []
            built = V.scene_of([c for c in rec.get('server_calls') or [] if c.get('turn') == -1] + live)
            shapes = [st['parsed']['shape'] for st in ep['steps'] if (st.get('parsed') or {}).get('shape')]
            ep['plain']['match'] = V.match_of(row['_scene'], built, live, envs, shapes[-1] if shapes else None)
        system = ((e['item'].get('spec') or {}).get('system') or {}).get('text') or cx['system']
        ep['raw'] = V.training_text(system, (rec or {}).get('turns'), lambda t: scrub(t, 200000)) if rec else None
        # lengths in words, which a reader can picture (the trainer counts tokens, pieces of words)
        ep['plain']['words'] = len(ep['raw'].split()) if ep['raw'] else None
        ep['plain']['words_standing'] = len(str(system or '').split()) if ep['raw'] else None
        return envs.mask_obj(ep)

    # ---- thumbnails (written by explorer.thumbs, read here)
    THUMB_W = {'s': 160, 'm': 400}

    def _thumb_path(self, src, size):
        key = (src, size)
        if key in self._tp:
            return self._tp[key]
        sig = _sig(src)
        if not self.cache_root or sig is None or size not in self.THUMB_W:
            return None
        h = hashlib.sha256(f'thumb/1|{src}|{sig[0]}|{sig[1]}|{self.THUMB_W[size]}'.encode()).hexdigest()[:40]
        self._tp[key] = os.path.join(self.cache_root, 'thumbs', f'{size}_{h}.jpg')
        return self._tp[key]

    def thumb(self, eid, name, size):
        """(bytes, content type, cacheable) of a small copy of a picture the episode names; the picture itself (not
        cacheable) while the small copy has not been made yet. None when the episode does not name it."""
        if size not in self.THUMB_W:
            return None
        e = self._fresh(60.0)[1].get(eid) if isinstance(eid, str) and EID_RE.match(eid) else None
        if e is None and isinstance(eid, str) and EID_RE.match(eid):
            e = self._fresh()[1].get(eid)
        src = self._images(e).get(name) if e is not None else None
        if not src or denied(src):
            return None
        dst = self._thumb_path(src, size)
        if dst:
            try:
                with open(dst, 'rb') as f:
                    data = f.read(8 << 20)
                if data.startswith(b'\xff\xd8'):
                    return data, 'image/jpeg', True
            except OSError:
                pass
        got = self.image(eid, name)
        return (got[0], got[1], False) if got else None

    def thumb_jobs(self):
        """Every small copy not made yet: [{src, dst, w}] (the offline thumbnailer's work list)."""
        out, seen = [], set()
        if not self.cache_root:
            return out
        try:
            have = set(os.listdir(os.path.join(self.cache_root, 'thumbs')))
        except OSError:
            have = set()
        for e in self._fresh(5.0)[1].values():
            for name, src in self._images(e).items():
                if src in seen or (name.startswith('scene') and not self._has(src)):
                    continue
                seen.add(src)
                for size, w in self.THUMB_W.items():
                    dst = self._thumb_path(src, size)
                    # the front scene photo also gets the colour test for rendering faults (see thumbs.colour_check)
                    check = dst[:-4] + '.check.json' if dst and size == 'm' and name == 'scene1.png' else None
                    if dst and (os.path.basename(dst) not in have or (check and os.path.basename(check) not in have)):
                        out.append(dict({'src': src, 'dst': dst, 'w': w}, **({'check': check} if check else {})))
        return out

    FAULT_MIN_PX, FAULT_MIN_SHARE = 4, 0.0001

    def _fault(self, src):
        """'teal' when the colour test found green or teal on the face of this scene photo, False when it found
        none, None while the test has not run. One read per file, remembered."""
        dst = self._thumb_path(src, 'm') if src else None
        if not dst:
            return None
        path = dst[:-4] + '.check.json'
        if path in self._checks:
            return self._checks[path]
        try:
            with open(path) as f:
                c = json.load(f)
            teal, face = int(c['teal_px']), int(c['face_px'])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        out = 'teal' if teal >= self.FAULT_MIN_PX and face > 0 and teal / face >= self.FAULT_MIN_SHARE else False
        self._checks[path] = out
        return out

    def faces_missing(self):
        """How many face meshes the 3D view could show but the cache does not hold yet."""
        if not self.cache_root:
            return 0
        try:
            have = set(os.listdir(self.cache_root))
        except OSError:
            have = set()
        return len({j['key'] for j in self.face_jobs() if f'face_{j["key"]}.bin' not in have})

    # ---- meshes (written by explorer.meshes, read here)
    def mesh(self, name):
        if not self.cache_root or not isinstance(name, str):
            return None
        fn = 'topology.bin' if name == 'topology' else f'face_{name}.bin' if SHA_RE.match(name) else None
        if fn is None:
            return None
        try:
            with open(os.path.join(self.cache_root, fn), 'rb') as f:
                return f.read(64 << 20)
        except OSError:
            return None

    def face_jobs(self):
        """Every face the 3D panel could ask for, once per key: [{key, state (path), sha256 (the state's), sums}]."""
        out, seen = [], set()
        for e in self._fresh(0.0)[1].values():
            for j in self._faces(e)['_jobs']:
                if j['key'] not in seen:
                    seen.add(j['key'])
                    out.append(j)
        for i in range(len(self.cfg['datasets'])):              # fills self._demo
            try:
                self.varies(i)
            except Exception:                                   # noqa: BLE001 - the episode faces still export
                pass
        for jobs in list(self._demo.values()):                  # the "one feature moved" heads of What varies
            for j in jobs:
                if j['key'] not in seen:
                    seen.add(j['key'])
                    out.append(j)
        return out
