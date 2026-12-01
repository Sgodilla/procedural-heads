"""L2a's test fixture (package L2a): a small R3a dataset root and SFT build on D:, written fresh for each
test, and the deciders L2a calls, real where main has them and fakes with R2i-a's and R2g-a's approved signatures
where it does not yet.

Real: the LFM3 tokenizer and chat template (plans.ME), plans.render_calls, r2.loss_labels' render_text and loss_spans,
chat.image_tokens, the exporter's training_view, CLAUDE and has_stamp, photoreal/split_guard on a copy of the tree's
ledger, codeact_episode's WALL_BASIS and image limit, r2_inputs.MODEL_MD5 and the model folder.
Fakes (tests only; each mirrors the approved signature): loss_labels_r3a (a copy of loss_labels with the system text
as an argument, as R2i-a's fork), masked_loss_problems_r3a (silent unless a test plants a problem: L2a's own
invariant must catch mask faults by itself), record_tokens (system_text_for + the fake's ids), train_line (R2i-a's:
json.dumps(view) + newline), keep_problems (rules a and b as R2i-a writes them), export_file r3a (training_view, the
file-level refusals for a Claude model, world, tag and run log, and the R3aAdults submitted drop), select_kept (kept
items in items' order; outcomes for exactly the items), prompt_key / fam_key / r1_hits (R2g-a's definitions),
r3a_gate.Gate (a sha-pinned table of submitted ids), records.check_record (the r3a rules without the S5 meta
allowlist, which P24c widens for meta.block), the processor child (chat.image_tokens of the decoded size), git blobs
(the tree's bytes, the oracle stand-in and the fixture's system text) and the code-file list.

Fixture: profile TEST (2 full episodes + 4 small tasks, TEST_MIX, block r3a_trn) or the dry profile (block r3a_dev,
the three dry markers). People dev30000-dev30005 (dev30627-... dry). Images are random-pixel JPEG q90 64x48; nothing
in a fixture is real person data (the person ids are block ids the real ledger admits; nothing else of a person).
Each run (process) has its own unique folders, removed at exit, so two runs at once never share a folder or see each
other's: synthetic files go under TEST_ROOT, this run's folder in $L2A_TEST_TMP (default /var/tmp/l2a_test,
ext4: every stat on D: costs about 20 ms), and Fx.check points L2a's data root (D_DATA) at it for the call; the
guards' and the processor's temp folders go under tmp_root(), this run's /var/tmp/l2a_run* folder; Fx(on_d=True)
writes everything under d_root(), this run's folder in /data/chargen_data/agent_tmp/l2a/test_tmp, and runs with the
real D_DATA (test_sft_checks_r3a's OnD tests). The one copy of real data, the tree's block ledger (plus one synthetic
claim use), always goes to a D: folder (d_folder, in d_root(): realpath and st_dev asserted, skipped without D:,
deleted by cleanup), per COMMON_RULES addendum 1.
Hooks: Fx.write(hooks) calls hooks[stage](st, obj) at 'records', 'rows', 'runlines', 'runlog', 'plan', 'outcomes',
'outcome_lines', 'people', 'gate', 'kept', 'train', 'images', 'manifest', 'inputs' and 'written', so a semantic fault is planted
before the derived files are made and a file fault after.
"""
import atexit
import copy
import hashlib
import importlib
import importlib.util
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile

os.environ['CHARGEN_LAPTOP'] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
R2 = os.path.dirname(HERE)
# the real-D: fixtures (L2a's own D: check) and the real-ledger copies; $L2A_D_TEST_ROOT may move it inside another
# agent_tmp/<package>/ folder (a reviewer's), never elsewhere: d_folder still asserts the realpath and st_dev on use
D_TEST_ROOT = os.path.realpath(os.environ.get('L2A_D_TEST_ROOT') or '/data/chargen_data/agent_tmp/l2a/test_tmp')
if not re.fullmatch(r'/data/chargen_data/agent_tmp/[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9._-]+)*', D_TEST_ROOT):
    raise RuntimeError('L2A_D_TEST_ROOT must lie in a /data/chargen_data/agent_tmp/<package>/ folder')
TEST_TMP = os.path.realpath(os.environ.get('L2A_TEST_TMP') or '/var/tmp/l2a_test')
if not (TEST_TMP.startswith('/var/tmp/l2a_') or TEST_TMP.startswith(D_TEST_ROOT)):
    raise RuntimeError('L2A_TEST_TMP must be a /var/tmp/l2a_* folder or lie under ' + D_TEST_ROOT)
_RUNS = {}                       # this run's own roots: {'fx' | 'tmp' | 'd': folder}


def run_root(key, parent):
    """This run's own new folder under parent (made on first use, removed at exit): no other run writes or looks
    there, so two suites at once cannot trip each other."""
    d = _RUNS.get(key)
    if d is None:
        os.makedirs(parent, exist_ok=True)
        d = _RUNS[key] = tempfile.mkdtemp(prefix=f'l2a_run{os.getpid()}_', dir=parent)
        atexit.register(shutil.rmtree, d, True)
    return d


def tmp_root():
    """This run's /var/tmp/l2a_run* folder: the guards' and the processor's temp folders (the processor child wants
    its HF folders under /var/tmp/l2a_*)."""
    return run_root('tmp', '/var/tmp')


def call_leaving(fn):
    """(fn(), the entries fn left in this run's tmp_root()): the stray check looks only there, so another run's
    /var/tmp/l2a_* folders never count."""
    root = tmp_root()
    before = set(os.listdir(root))
    out = fn()
    return out, set(os.listdir(root)) - before


TEST_ROOT = run_root('fx', TEST_TMP)    # synthetic fixtures (a harness may point it elsewhere after import)


def load_l2a():
    """r2 loaded as a package by path, and r2.sft_checks_r3a (the mutant harness may have put a mutant there)."""
    if 'r2' not in sys.modules:
        spec = importlib.util.spec_from_file_location('r2', os.path.join(R2, '__init__.py'),
                                                      submodule_search_locations=[R2])
        mod = importlib.util.module_from_spec(spec)
        sys.modules['r2'] = mod
        spec.loader.exec_module(mod)
    return importlib.import_module('r2.sft_checks_r3a')


M = load_l2a()
INP = M.INP
PL = importlib.import_module('r2.plans')
L = importlib.import_module('r2.loss_labels')
EX = INP.load('r2_exporter', 'dataengine/exporter.py')
CHAT = M._load_path('chat', os.path.join(M.ROOT, 'r1_codeact', 'chat.py'))
SG = M._load_path('l2a_split_guard', os.path.join(M.ROOT, 'photoreal', 'split_guard.py'))
TOK = PL.ME.tok()
WALL_BASIS = M.source_constant(M.EPISODE_REL, 'WALL_BASIS')
IMAGE_LIMIT = M.source_constant(M.EPISODE_REL, 'CAPS')['image_limit']

COMMIT = '0' * 40
RUN, DRY_RUN = 'r3a-ds250-l2atest', 'r3a-dry-l2atest'
TAG = 'chargen R3a test-fixture tag'
ORACLE_BYTES = b'# oracle_r2 stand-in for the L2a tests\n'
ORACLE_MODEL = 'oracle_r2:' + hashlib.sha256(ORACLE_BYTES).hexdigest()[:8]
SYSTEM_TEXT = ('You edit one character with Python calls on the chargen library. Look before you change, change one '
               'thing at a time, and call submit() when the edit is done.\n')
TEST_MIX = (('face_delta', None, None, 2, 1, 3), ('skin_edit', None, None, 2, 1, 3))   # n, spares, n_test all differ
TEST = M.Profile('test', 'r3a', 'r3a_trn', 'train', 2, 4, TEST_MIX, 6, M.TOKEN_BOUND)
# production at the fixture's size: Fx.check swaps it in as M.PRODUCTION (so is_production() is true and every
# production-only rule runs) and points M.PROD_LEDGER at the fixture's ledger copy, for the call only
PROD_LIKE = M.PRODUCTION._replace(n_full=2, n_small=4, min_lines=6)
DRY_FX = M.DRY._replace(min_lines=6)               # the dry profile at the fixture's 6 lines (M.DRY needs 10)
EVAL_BLOCK, TEST_BLOCK = 'dev30200-dev30259', 'dev30300-dev30329'
TRN_BLOCK, DEV_BLOCK = 'dev30000-dev30199', 'dev30625-dev30649'   # R3a's dev block (dev30600-dev30624 is stopped)
LIBRARY = 'identity_v21_r3a'
FULL_FAMILY = 'full_episode'
SEED = 7                                           # plan.json's seed: every record and run-log row carries it
CLAIM_RUN = '0123456789ab'                         # a fixture claim run ID (its sha256 is added to the ledger copy)
SIZE = [64, 48]
R1_WORDS = frozenset(('age', 'ages', 'aged', 'young', 'younger', 'middle', 'old', 'older', 'elderly', 'preset',
                      'presets'))
R1_SPLIT = re.compile(r'[^A-Za-z]+')


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode('utf-8')).hexdigest()


def canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def jpeg(seed, size=None, quality=90, fmt='JPEG'):
    from PIL import Image
    w, h = size or SIZE
    rnd = random.Random(seed)
    im = Image.frombytes('RGB', (w, h), bytes(rnd.getrandbits(8) for _ in range(w * h * 3)))
    buf = io.BytesIO()
    if fmt == 'JPEG':
        im.save(buf, 'JPEG', quality=quality)
    else:
        im.save(buf, fmt)
    return buf.getvalue()


def on_d_or_raise(d):
    """d itself when its realpath lies under /data/ and its st_dev is D:'s (the /data mount, not the root file
    system's); otherwise d is removed and RuntimeError raised."""
    real = os.path.realpath(d)
    if not real.startswith('/data/') or os.stat(real).st_dev != os.stat('/data').st_dev or \
            os.stat(real).st_dev == os.stat('/').st_dev:
        shutil.rmtree(d, ignore_errors=True)
        raise RuntimeError(f'{d} is not on D:')
    return d


def d_root():
    """This run's own folder under D_TEST_ROOT (run_root), on D: (on_d_or_raise); without D: the test is skipped
    (never a fallback to /tmp or /var/tmp)."""
    import unittest
    if not (os.path.ismount('/data') and os.path.isdir('/data/chargen_data')):
        raise unittest.SkipTest('needs the data drive: /data is not a mount point holding chargen_data/ (the ledger copy is made only there)')
    d = run_root('d', D_TEST_ROOT)
    try:
        return on_d_or_raise(d)
    except RuntimeError:
        _RUNS.pop('d', None)
        raise


def d_folder(name):
    """A new folder in d_root() for a copy of real data (COMMON_RULES addendum 1), checked on D: again; without
    D: the test is skipped. cleanup() deletes it."""
    return on_d_or_raise(new_dir(name, d_root()))


def new_dir(name, top=None):
    top = top or TEST_ROOT
    os.makedirs(top, exist_ok=True)
    base = os.path.join(top, name)
    k = 0
    while os.path.lexists(base if k == 0 else f'{base}_{k}'):
        k += 1
    d = base if k == 0 else f'{base}_{k}'
    os.makedirs(d)
    return d


# ------------------------------------------------------------------------------------------------ fake deciders
def train_messages_r3a(view, system_text):
    """A test copy of R2i-a's fork: loss_labels.train_messages with the system text as an argument."""
    out = [({'role': 'system', 'content': system_text}, False)]
    for t in view['turns']:
        role = t.get('role')
        if role == 'user':
            out.append(({'role': 'user', 'content': t['content']}, False))
            continue
        if role not in ('assistant', 'assistant_context'):
            raise ValueError(f'a turn with role {role!r}')
        if t.get('content') or t.get('thought') or not t.get('calls'):
            raise ValueError('a solver turn holds tool calls only')
        out.append(({'role': 'assistant', 'content': PL.render_calls([{'name': c['name'], 'args': c['args']}
                                                                     for c in t['calls']])}, role == 'assistant'))
        for j, c in enumerate(t['calls']):
            res = c['result']
            content = res['text'] if not res['images'] else \
                [{'type': 'text', 'text': res['text']}] + [{'type': 'image', 'size': im['size']} for im in res['images']]
            out.append(({'role': 'tool', 'tool_call_id': f'c{j}', 'content': content}, False))
    return out


_MEMO = {}


def fake_loss_labels(view, system_text):
    """A test copy of R2i-a's loss_labels_r3a (memoized per turns and system text: the chat template is compiled on
    every render, about 0.5 s on the loaded laptop). Each call returns new lists."""
    key = (canon(view.get('turns')), system_text)
    if key not in _MEMO:
        _MEMO[key] = _loss_labels(view, system_text)
    ids, labels, info = _MEMO[key]
    return list(ids), list(labels), dict(info)


def _loss_labels(view, system_text):
    tagged = train_messages_r3a(view, system_text)
    msgs = [m for m, _ in tagged]
    text = L.render_text(msgs)
    spans = L.loss_spans(text, tagged)
    enc = TOK.encode(text, add_special_tokens=False)
    img = PL.ME.image_token_id()
    sizes = [x['size'] for m in msgs if isinstance(m.get('content'), list) for x in m['content']
             if x.get('type') == 'image']
    ids, labels, k, j = [], [], 0, 0
    for tid, (a, b) in zip(enc.ids, enc.offsets):
        while j < len(spans) and spans[j][1] <= a:
            j += 1
        inside = j < len(spans) and spans[j][0] <= a and b <= spans[j][1] and b > a
        if j < len(spans) and (a < spans[j][0] < b or a < spans[j][1] < b):
            raise RuntimeError('a token straddles the edge of a loss span')
        if tid == img:
            n = PL.ME.image_tokens(*sizes[k])
            k += 1
            ids += [img] * n
            labels += [-100] * n
            continue
        ids.append(tid)
        labels.append(tid if inside else -100)
    if k != len(sizes):
        raise RuntimeError('image count')
    return ids, labels, {'text': text, 'spans': spans, 'n_images': k}


def fake_train_line(view):
    return json.dumps(view, allow_nan=False) + '\n'


def fake_r1_hits(text):
    return [t for t in R1_SPLIT.split(text or '') if t.casefold() in R1_WORDS]


def fake_prompt_key(row):
    return canon([[h['cell'] for h in row['history']], row['instruction']])


def fake_fam_key(family, recovery, variant=None):
    return '/'.join(x for x in (family, recovery, variant) if x)


def fake_select_kept(items, outcomes):
    ids = [M.row_id(x) for x in items]
    if len(set(ids)) != len(ids) or not isinstance(outcomes, dict) or set(outcomes) != set(ids):
        raise ValueError('outcomes is {item id: outcome} for exactly the items given')
    kept = [x for x, i in zip(items, ids) if outcomes[i] == 'kept']
    return kept, {'kept': {'full': sum(1 for x in kept if 'spec' in x), 'small': sum(1 for x in kept if 'spec' not in x)}}


def fake_keep_problems(rec):
    out = []
    n = 0
    for t in rec.get('turns') or []:
        if t.get('role') != 'assistant':
            continue
        n += 1
        if not t.get('calls') or any(not (c.get('result') or {}).get('ok') is True for c in t['calls']):
            out.append(('a', 'failed_turn: a loss turn holds a cell that did not commit'))
            break
    if not n and not out:
        out.append(('a', 'failed_turn: no loss turn'))
    r = (rec.get('meta') or {}).get('runner') or {}
    if any(r.get(k) is not True for k in ('submitted', 'same', 'rebuild_ok')):
        out.append(('b', 'the submit did not rebuild'))
    return out


class GateRefused(Exception):
    pass


class FakeGate:
    def __init__(self, table_path, table_sha256, report_path, report_sha256):
        with open(table_path, 'rb') as f:
            t = f.read()
        with open(report_path, 'rb') as f:
            r = f.read()
        if sha(t) != table_sha256 or sha(r) != report_sha256:
            raise GateRefused('a gate pin does not match')
        self.rows = {x['person_id']: x['image_sha256'] for x in json.loads(t)}      # a list of rows, as r3a_gate's

    def check(self, kind, subject):
        if kind != 'submitted' or subject.get('population') != 'r3a_submitted' or \
                self.rows.get(subject.get('person_id')) != (subject.get('image_sha256') or [None])[0]:
            raise GateRefused('the submitted character has no PASS row')


def fake_check_record(pins):
    def check(rec, mode):
        if tuple(rec) != ('provenance', 'task', 'turns', 'server_calls', 'undo_evidence', 'meta'):
            return 'record keys'
        if tuple(rec['provenance']) != M.PROVENANCE_FIELDS:
            return 'provenance keys'
        if any(e.get('kind', 'measured') != 'instructed' for e in rec['undo_evidence']):
            return 'undo evidence of a kind r3a refuses'
        meta = rec['meta']
        if meta.get('run') != 'r3a' or not str(meta.get('library', '')).startswith('identity_v21'):
            return 'meta.run and meta.library'
        if rec['provenance']['licence_tag'] != pins['LICENCE_TAG_R3A'] or rec['provenance']['world'] != 'real':
            return 'licence or world'
        return None
    return check


class Fakes:
    """Per-fixture state of the fakes a test may plant into."""

    def __init__(self, fx):
        self.fx = fx
        self.mask_flag = None          # a text: masked_loss_problems reports a problem on a view that holds it
        self.proc_override = {}        # sha -> count the fake processor returns
        self.blob_override = {}        # rel -> bytes (or None)

    def masked_loss_problems(self, view, system_text, ids, labels):
        if self.mask_flag and self.mask_flag in canon(view):
            return ['planted: a mask problem']
        return []

    def system_text_for(self, rec):
        s = rec['task']['system']
        with open(self.fx.system_path, 'rb') as f:
            b = f.read()
        if s.get('file') != M.SYSTEM_FILE or sha(b) != s.get('sha256'):
            raise ValueError('the system text does not match the record')
        return b.decode('utf-8')

    def record_tokens(self, rec):
        return len(fake_loss_labels(rec, self.system_text_for(rec))[0])

    def processor_counts(self, items):
        from PIL import Image
        counts = {}
        for s, p in items.items():
            with open(p, 'rb') as f:
                with Image.open(io.BytesIO(f.read())) as im:
                    counts[s] = CHAT.image_tokens(*im.size)
        counts.update({k: v for k, v in self.proc_override.items() if k in counts})
        return {'counts': counts, 'versions': {'fake': True}, 'model_pins': {}}

    def blob(self, commit, rel):
        if rel in self.blob_override:
            return self.blob_override[rel]
        if rel == M.ORACLE_REL:
            return ORACLE_BYTES
        if rel == M.SYSTEM_REL:
            with open(self.fx.system_path, 'rb') as f:
                return f.read()
        try:
            with open(os.path.join(M.ROOT, rel), 'rb') as f:
                return f.read()
        except OSError:
            return None

    def export(self, sft_path, run_log_path, adult_path, adult_sha256, submitted):
        """export_file(mode 'r3a') as the tests need it (module doc)."""
        with open(sft_path, 'rb') as f:
            data = f.read()
        with open(adult_path, 'rb') as f:
            if sha(f.read()) != adult_sha256:
                return [], {'refused': 'the people table does not match its pin', 'mode': 'r3a'}
        with open(run_log_path, 'rb') as f:
            log = {json.loads(x)['run_id']: json.loads(x) for x in f.read().splitlines() if x.strip()}
        lines = data[:-1].split(b'\n')
        recs = [json.loads(b) for b in lines]
        pins = self.fx.pins
        for i, rec in enumerate(recs, 1):
            pv = rec['provenance']
            row = log.get(pv['run_id'])
            if EX.CLAUDE.search(pv['model']) or pv['model'] != pins['ORACLE_MODEL_R3A']:
                return [], {'refused': f'record {i}: the model is not the oracle pin', 'mode': 'r3a'}
            if pv['world'] != 'real' or pv['licence_tag'] != pins['LICENCE_TAG_R3A'] or EX.has_stamp(rec):
                return [], {'refused': f'record {i}: world, tag or stamp', 'mode': 'r3a'}
            if not row or row.get('mode') != 'r3a':
                return [], {'refused': f'record {i}: no r3a run-log row', 'mode': 'r3a'}
            if row.get('model') != pv['model'] or row.get('seed') != pv['seed']:    # as the real exporter
                return [], {'refused': f'record {i}: provenance does not match the run log (model or seed)',
                            'mode': 'r3a'}
        out, rep = [], {'mode': 'r3a', 'records': 0, 'adult_dropped': 0, 'r26_dropped': 0, 'matches': [],
                        'line_sha256': [], 'dropped_fields': []}
        adults = EX.AdultTable(adult_path, adult_sha256)
        for b, rec in zip(lines, recs):
            rep['records'] += 1
            ok, why = EX.check_adults(rec, adults)             # the real G14 rule (main's exporter)
            why = None if ok else why
            if why is None:
                why = submitted(sha(b), json.loads(json.dumps(rec)))
            if why is not None:
                rep['adult_dropped'] += 1
                rep['matches'].append(('adult', why))
                continue
            out.append(EX.training_view(rec)[0])
            rep['line_sha256'].append(sha(b))
        return out, rep


# ------------------------------------------------------------------------------------------------ the fixture
class St:
    """The fixture's state, stage by stage (hooks mutate it)."""


class Fx:
    def __init__(self, name='fx', dry=False, on_d=False, prod=False, run=None):
        self.dry = dry
        self.prod = prod                                 # production-like: PROD_LIKE, no inputs ledger override
        self.top = d_root() if on_d else TEST_ROOT       # the data root L2a's D: check sees (patched unless on_d)
        self.on_d = on_d
        self.base = new_dir(name, self.top)
        self.d_base = None                                # the D: folder of the ledger copy (write())
        self.root = os.path.join(self.base, 'ds')
        self.run = run or (DRY_RUN if dry else RUN)
        self.block = DEV_BLOCK if dry else TRN_BLOCK
        self.k0 = 30627 if dry else 30000      # dry: the dev block's pass_only list starts there (18e)
        self.split = 'dev' if dry else 'train'
        self.system_text = SYSTEM_TEXT
        self.system_path = os.path.join(self.base, 'system', M.SYSTEM_FILE)
        self.fakes = Fakes(self)
        self.profile = DRY_FX if dry else PROD_LIKE if prod else TEST
        self.ledger_path = None

    # ---- the base content
    def pid(self, i):
        return f'dev{self.k0 + i}'

    def base_state(self):
        st = St()
        st.system_text = self.system_text
        st.images = {}
        st.records, st.rows_full, st.rows_small = [], [], []
        st.target_rows = []
        sys_sha = sha(st.system_text)

        def img(seed, size=None):
            b = jpeg(seed, size)
            st.images[sha(b)] = b
            return sha(b)

        def meta(i, tid, face, k):
            return {'person_id': self.pid(i), 'library': LIBRARY, 'run': 'r3a', 'k': k, 'face_state_sha256': face,
                    'recipe_sha256': sha(f'recipe {i}'), 'block': self.block,
                    'runner': {'task_id': tid, 'end_reason': 'submitted', 'submitted': True, 'same': True,
                               'rebuild_ok': True, 'timing': {'wall_s': 12.5, 'wall_basis': WALL_BASIS},
                               'writer_mode': 'r3a', 'library_view': 'r3a', 'groom_builder': 'stable_v1',
                               'dry_run': True if self.dry else False,
                               'final_front': {'sha256': sha(f'front {tid}'), 'size': [768, 1024]}}}

        def task(kind, family):
            return {'form': 'code', 'kind': kind, 'family': family, 'recovery': None, 'env': {'class': 'studio'},
                    'system': {'file': M.SYSTEM_FILE, 'sha256': sys_sha}}

        def act(code, seed, images=1):
            return {'role': 'assistant', 'calls': [{'name': 'python', 'args': {'code': code},
                                                    'result': {'text': 'ok: the edit applied',
                                                               'images': [{'image_id': f'view_{seed}_{j}', 'size': SIZE,
                                                                           'sha256': img(seed * 10 + j)}
                                                                          for j in range(images)], 'ok': True}}]}

        submit = {'role': 'assistant', 'calls': [{'name': 'submit', 'args': {},
                                                  'result': {'text': 'submitted', 'images': [], 'ok': True}}]}
        for i in range(2):                                      # full episodes: people 0, 1
            tid = f'r3a_{self.split}_full_{i:03d}'
            r1, r2 = img(1000 + i * 2), img(1001 + i * 2)
            face = sha(f'face {i}')
            text = f'Build this person (studio light). Episode {i}.'
            rec = {'provenance': {'model': ORACLE_MODEL, 'run_id': f'{self.run}.b1', 'seed': SEED, 'world': 'real',
                                  'licence_tag': TAG},
                   'task': task('full', FULL_FAMILY),
                   'turns': [{'role': 'user', 'content': [{'type': 'text', 'text': text},
                                                          {'type': 'image', 'size': SIZE, 'sha256': r1},
                                                          {'type': 'image', 'size': SIZE, 'sha256': r2}]},
                             act(f'set_shape(nose_width={i + 1})', 20 + i), copy.deepcopy(submit)],
                   'server_calls': [{'turn': -1, 'name': 'r3a_start_face',
                                     'args': {'face': {'library': 'identity_v21', 'id': 'r3a_pool_mean:identity_v21',
                                                       'sha256': sha('pool mean')}}}],
                   'undo_evidence': [], 'meta': meta(i, tid, face, i)}
            st.records.append(rec)
            st.rows_full.append({'spec': {'task_id': tid, 'meta': {'person_id': self.pid(i)},
                                          'opening': [{'user': [{'type': 'text', 'text': text}]}]},
                                 'task': {'family': FULL_FAMILY, 'recovery': None}, 'oracle': {}, 'runner': {},
                                 'start': {}, 'split': self.split, 'index': i, 'spare': False})
            st.target_rows.append({'person_id': self.pid(i), 'face': {'library': 'identity_v21',
                                                                      'face_id': self.pid(i),
                                                                      'face_state_sha256': face},
                                   'refs': [{'ref': 'ref1', 'image_sha256': r1}, {'ref': 'ref2', 'image_sha256': r2}]})
        st.rows_full.append({'spec': {'task_id': f'r3a_{self.split}_full_002', 'meta': {'person_id': self.pid(9)},
                                      'opening': [{'user': [{'type': 'text', 'text': 'A spare episode.'}]}]},
                             'task': {'family': FULL_FAMILY, 'recovery': None}, 'oracle': {}, 'runner': {},
                             'start': {}, 'split': self.split, 'index': 2, 'spare': True})
        p = 2
        for fam, _rc, _v, n, spares, _nt in TEST_MIX:          # small tasks: people 2..5
            for idx in range(n + spares):
                tid = f'r3a_{self.split}_{fam}_{idx:03d}'
                pid_i = p if idx < n else 10 + p
                history = [{'cell': 'look()'}] if (fam == 'skin_edit' and idx == 0) else []
                instr = f'Make the {fam.replace("_", " ")} change number {idx} on this face.'
                row = {'id': tid, 'split': self.split, 'family': fam, 'recovery': None, 'variant': None,
                       'index': idx, 'spare': idx >= n, 'person_id': self.pid(pid_i), 'history': history,
                       'instruction': instr}
                st.rows_small.append(row)
                if idx >= n:
                    continue
                face = sha(f'face {pid_i}')
                turns = []
                if history:
                    turns += [{'role': 'user', 'content': PL.RECOVERY_OPENING},
                              {'role': 'assistant_context', 'calls': [{'name': 'python', 'args': {'code': 'look()'},
                                                                       'result': {'text': 'a face', 'images': [],
                                                                                  'ok': True}}]}]
                turns += [{'role': 'user', 'content': instr}, act(f'edit_{fam}({idx})', 40 + p), copy.deepcopy(submit)]
                rec = {'provenance': {'model': ORACLE_MODEL, 'run_id': f'{self.run}.b2', 'seed': SEED,
                                      'world': 'real', 'licence_tag': TAG},
                       'task': task('small', fam), 'turns': turns,
                       'server_calls': [{'turn': -1, 'name': 'r3a_start_face',
                                         'args': {'face': {'library': 'identity_v21', 'id': self.pid(pid_i),
                                                           'sha256': face}}}],
                       'undo_evidence': [], 'meta': meta(pid_i, tid, face, pid_i)}
                st.records.append(rec)
                p += 1
        st.outcomes = {M.row_id(r): ('not_run' if r['spare'] else 'kept') for r in st.rows_full + st.rows_small}
        st.test_small = [{'id': f'r3a_test_{fam}_{k:03d}', 'split': 'test', 'family': fam, 'recovery': None,
                          'variant': None, 'index': k, 'spare': False, 'person_id': f'dev{30400 + 10 * j + k}',
                          'history': [], 'instruction': f'A test {fam.replace("_", " ")} edit number {k}.'}
                         for j, (fam, _rc, _v, _n, _sp, n_test) in enumerate(TEST_MIX)
                         for k in range(n_test)]          # TEST_MIX's n_test per key, people of an r3a_test block
        st.test_full = [{'spec': {'task_id': 'r3a_test_full_000', 'meta': {'person_id': 'dev30300'},
                                  'opening': [{'user': [{'type': 'text', 'text': 'A test episode.'}]}]},
                         'task': {'family': FULL_FAMILY, 'recovery': None}, 'oracle': {}, 'runner': {}, 'start': {},
                         'split': 'test', 'index': 0, 'spare': False}]
        st.eval_table = {'block': EVAL_BLOCK,             # two rows each, so a rule on the first row only shows
                         'rows': [{'person_id': f'dev{30200 + k}', 'refs': [{'image_sha256': sha(f'eval ref {k}')}]}
                                  for k in range(2)]}
        st.target_block = self.block                     # the plan's train target table's block
        st.test_table = {'block': TEST_BLOCK,
                         'rows': [{'person_id': f'dev{30300 + k}', 'refs': [{'image_sha256': sha(f'test ref {k}')}]}
                                  for k in range(2)]}
        st.pins = {'PREREG_R3A_SHA256': sha('prereg r3a (test)'), 'LICENCE_TAG_R3A': TAG,
                   'SYSTEM_PINS_R3A': {M.SYSTEM_FILE: sys_sha}, 'ORACLE_MODEL_R3A': ORACLE_MODEL,
                   'K_TABLE_R3A_SHA256': None}
        return st

    # ---- writing
    def dump(self, path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if isinstance(data, str):
            data = data.encode('utf-8')
        with open(path, 'xb') as f:
            f.write(data)
        return {'path': path, 'sha256': sha(data)}

    def write(self, hooks=None):
        """(build_dir, inputs_path); self.st holds the state, self.pins the pins."""
        hooks = hooks or {}

        def hook(stage, obj=None):
            if stage in hooks:
                hooks[stage](self.st, obj)

        self.st = st = self.base_state()
        hook('records')
        hook('rows')
        self.pins = st.pins
        self.system_text = st.system_text
        root = self.root
        self.dump(self.system_path, st.system_text)
        # inputs pinned by plan.json and the inputs file
        small = self.dump(os.path.join(self.base, 'lists', 'small_rows.jsonl'),
                          ''.join(json.dumps(r) + '\n' for r in st.rows_small))
        full = self.dump(os.path.join(self.base, 'lists', 'full_list.jsonl'),
                         ''.join(json.dumps(r) + '\n' for r in st.rows_full))
        tsmall = self.dump(os.path.join(self.base, 'lists', 'test_small.jsonl'),
                           ''.join(json.dumps(r) + '\n' for r in st.test_small))
        tfull = self.dump(os.path.join(self.base, 'lists', 'test_full.jsonl'),
                          ''.join(json.dumps(r) + '\n' for r in st.test_full))
        target = self.dump(os.path.join(root, 'targets', 'train_targets.json'),
                           json.dumps({'block': st.target_block, 'rows': st.target_rows}))
        evalt = self.dump(os.path.join(self.base, 'tables', 'eval_targets.json'), json.dumps(st.eval_table))
        testt = self.dump(os.path.join(self.base, 'tables', 'test_targets.json'), json.dumps(st.test_table))
        st.people_rows = [{'person_id': r['meta']['person_id'], 'verdict': EX.ADULT_PASS} for r in st.records]
        hook('people', st.people_rows)
        people = self.dump(os.path.join(root, 'people', 'people_g14_table.json'), json.dumps(st.people_rows))
        with open(os.environ.get('CHARGEN_LEDGER') or os.path.join(M.ROOT, M.LEDGER_REL), 'rb') as f:
            led = json.loads(f.read())                 # the tree's block ledger (real block data): its copy is on D:
        led['uses'].append({'block': 'dev30200-dev30259', 'test': 'L2a fixture claim', 'milestone': 'R3a', 'note': '',
                            'date': '2026-11-17T00:00:00+00:00', 'run_sha256': sha(CLAIM_RUN), 'closed': None,
                            'use_n': 50, 'cell_keys': None, 'kind': 'r3a_eval'})
        self.d_base = self.base if self.on_d else d_folder(os.path.basename(self.base))
        ledger = self.dump(os.path.join(self.d_base, 'ledger', 'block_ledger.json'), json.dumps(led, indent=1))
        self.ledger_path = st.ledger_path = ledger['path']
        # the runs' records.jsonl (byte-equal lines) and the run log
        st.sft_lines = [json.dumps(r).encode('utf-8') for r in st.records]
        st.runlines = {}
        for b, r in zip(st.sft_lines, st.records):
            st.runlines.setdefault(r['provenance']['run_id'], []).append(b)
        hook('runlines')
        for rid, lines in st.runlines.items():
            self.dump(os.path.join(root, rid, 'records.jsonl'), b''.join(x + b'\n' for x in lines))
        run_log_path = os.path.join(root, 'run_log.jsonl')
        rows = [{'run_id': rid, 'model': ORACLE_MODEL, 'seed': SEED, 'world': 'real', 'out_root': root, 'mode': 'r3a'}
                for rid in sorted({r['provenance']['run_id'] for r in st.records})]
        hook('runlog', rows)
        run_log = self.dump(run_log_path, ''.join(json.dumps(x) + '\n' for x in rows))
        # plan.json, the outcome log, the gate, the kept manifest
        plan_tasks = [{'task_id': M.row_id(r), 'kind': M.row_task(r)[0], 'index': r['index'], 'spare': r['spare']}
                      for r in st.rows_full + st.rows_small if r['split'] == self.split]
        gate14 = self.dump(os.path.join(root, 'people', 'people_g14_report.json'), json.dumps({'go': True}))
        plan = {'version': 'r3a_dataset v1', 'dataset_run_id': self.run, 'arm': 250, 'split': self.split,
                'dry_run': self.dry, 'root': root, 'model': ORACLE_MODEL, 'seed': SEED, 'mode': 'r3a',
                'licence_tag': TAG, 'pins': {k: {'value': v, 'provisional': False} for k, v in st.pins.items()},
                'provisional': [], 'task_lists': {'full': full, 'small': small},
                'people_g14': {'table': people, 'report': gate14}, 'target_table': target,
                'mix_sha256': sha(canon([list(r) for r in TEST_MIX])), 'tasks': plan_tasks,
                'ledger': {'source': dict(ledger), 'keep': dict(ledger)}}     # P26b: the ledger sha at plan time
        if self.dry:
            plan['not_for_training'] = 'dry run: not for training'
        hook('plan', plan)
        plan_pin = self.dump(os.path.join(root, M.PLAN_REL), json.dumps(plan, indent=1, sort_keys=True))
        hook('outcomes', st.outcomes)
        log_lines = [{'task_id': t['task_id'], 'quota_key': None, 'index': t['index'], 'spare': t['spare'],
                      'attempts': [{'k': 1, 'class': 'written', 'reason': None}], 'outcome': st.outcomes[t['task_id']]}
                     for t in plan_tasks]
        hook('outcome_lines', log_lines)
        outcome = self.dump(os.path.join(root, 'outcome_log.jsonl'), ''.join(canon(x) + '\n' for x in log_lines))
        line_sha = [sha(b) for b in st.sft_lines]
        gate_rows = [{'person_id': f'submitted:{self.run}:{n}',
                      'image_sha256': r['meta']['runner']['final_front']['sha256']} for n, r in enumerate(st.records)]
        hook('gate', gate_rows)
        table = self.dump(os.path.join(root, 'keep', 'pass_0001', 'table.json'), json.dumps(gate_rows))
        report = self.dump(os.path.join(root, 'keep', 'pass_0001', 'report.json'), json.dumps({'go': True}))
        kept = {'version': 'r3a_dataset v1', 'dataset_run_id': self.run, 'plan_sha256': plan_pin['sha256'],
                'dry_run': self.dry, 'outcome_log_sha256': outcome['sha256'], 'split': self.split,
                'records': [{'record_sha256': s, 'task_id': r['meta']['runner']['task_id'], 'quota_key': None,
                             'n_tokens': self.fakes.record_tokens(r),
                             'front_sha256': r['meta']['runner']['final_front']['sha256']}
                            for r, s in zip(st.records, line_sha)],
                'offered': dict({s: self.fakes.record_tokens(r) for r, s in zip(st.records, line_sha)},
                                **{sha('an offered record that was not kept'): 1234}),
                'admitted': [{'n': n, 'task_id': r['meta']['runner']['task_id'], 'record_sha256': s,
                              'image_sha256': r['meta']['runner']['final_front']['sha256'],
                              'table_path': table['path'], 'table_sha256': table['sha256'],
                              'report_path': report['path'], 'report_sha256': report['sha256']}
                             for n, (r, s) in enumerate(zip(st.records, line_sha))]}
        kept['counts'] = {'kept': len(kept['records']), 'offered': len(kept['offered'])}
        if self.dry:
            kept['not_for_training'] = 'dry run: not for training'
        hook('kept', kept)
        kept_pin = self.dump(os.path.join(root, 'kept_manifest.json'), json.dumps(kept, indent=1, sort_keys=True))
        # the build: sft, train (the fake export), images, manifest
        self.build_dir = bd = os.path.join(root, 'sft', 'b1')
        sft = self.dump(os.path.join(bd, M.SFT_NAME), b''.join(b + b'\n' for b in st.sft_lines))
        # the train lines as a writer that saw no fault would write them (a planted fault is a tampered or buggy
        # build, so the fixture never asks the export whether to keep a line)
        views = [EX.training_view(r)[0] for r in st.records]
        st.train_lines = [fake_train_line(v).encode('ascii') for v in views]
        hook('train', st.train_lines)
        train = self.dump(os.path.join(bd, M.TRAIN_NAME), b''.join(st.train_lines))
        shown = set()
        for v in views:
            shown.update(s for s, _ in M.image_items(v))
        hook('images', shown)
        for s in sorted(shown):
            self.dump(os.path.join(bd, M.IMAGES_DIR, f'{s}.jpg'), st.images[s])
        os.makedirs(os.path.join(bd, M.IMAGES_DIR), exist_ok=True)
        lines = []
        for r, s, v in zip(st.records, line_sha, views):
            ids, labels, info = fake_loss_labels(v, st.system_text)
            lines.append({'record_sha256': s, 'task_id': r['meta']['runner']['task_id'], 'kind': r['task']['kind'],
                          'family': r['task']['family'], 'n_tokens': self.fakes.record_tokens(r),
                          'n_loss_tokens': sum(1 for x in labels if x != -100), 'n_images': info['n_images']})
        with open(os.path.join(M.ROOT, M.REL_SELF), 'rb') as f:
            self_sha = sha(f.read())
        mfst = {'mode': self.profile.mode, 'commit': COMMIT, 'pins': dict(copy.deepcopy(st.pins),
                                                                         ADULT_TABLE_SHA256=people['sha256']),
               'pins_provisional': False, 'model_md5': dict(INP.MODEL_MD5), 'code_sha256': {M.REL_SELF: self_sha},
               'files': {'sft': {'name': M.SFT_NAME, 'sha256': sft['sha256'], 'lines': len(st.sft_lines)},
                         'train': {'name': M.TRAIN_NAME, 'sha256': sha(b''.join(st.train_lines)),
                                   'lines': len(st.train_lines)},
                         'images': {'set_sha256': M.image_set_sha256(shown), 'count': len(shown)}},
               'lines': lines, 'max_n_tokens': max([x['n_tokens'] for x in lines] or [0]),
               'inputs': {'kept_manifest_sha256': kept_pin['sha256'], 'run_log_sha256': run_log['sha256'],
                          'people_table_sha256': people['sha256']}}
        assert mfst['files']['train']['sha256'] == train['sha256'] or 'train' in hooks
        if self.dry:
            mfst['not_for_training'] = True
            mfst['pins_provisional'] = True
        hook('manifest', mfst)
        self.dump(os.path.join(bd, M.MANIFEST_NAME), json.dumps(mfst, indent=1, sort_keys=True))
        inputs = {'test_small_tasks': tsmall, 'test_full_tasks': tfull, 'eval_target_table': evalt,
                  'test_target_table': testt, 'r3a_mix_sha256': sha(canon([list(r) for r in TEST_MIX]))}
        if not self.prod:
            inputs['ledger'] = {'path': ledger['path']}     # production reads M.PROD_LEDGER (the copy, in check)
        hook('inputs', inputs)
        self.inputs_path = self.dump(os.path.join(self.base, 'inputs.json'), json.dumps(inputs))['path']
        hook('written', self)
        return bd, self.inputs_path

    # ---- the deciders
    def deciders(self, **over):
        F = self.fakes
        pins = getattr(self, 'pins', None) or self.base_state().pins
        kw = dict(loss_labels=fake_loss_labels, masked_loss_problems=F.masked_loss_problems,
                  record_tokens=F.record_tokens, train_line=fake_train_line, keep_problems=fake_keep_problems,
                  export=F.export, select_kept=fake_select_kept, prompt_key=fake_prompt_key, fam_key=fake_fam_key,
                  R3A_MIX=TEST_MIX, mix_sha256=lambda: sha(canon([list(r) for r in TEST_MIX])), r1_hits=fake_r1_hits,
                  stratum_of=lambda rec: (rec['task']['kind'], rec['task']['family']), render_calls=PL.render_calls,
                  tok=TOK, image_tokens=CHAT.image_tokens, check_record=fake_check_record(pins), gate=FakeGate,
                  split_guard=SG, pins=pins, pin_problems=lambda: [], pins_source='tree', claude_re=EX.CLAUDE,
                  has_stamp=EX.has_stamp, processor_counts=F.processor_counts, blob=F.blob,
                  model_md5=dict(INP.MODEL_MD5), model_dir=INP.model_dir(), system_path=self.system_path,
                  ledger_path=self.ledger_path or os.path.join(M.ROOT, M.LEDGER_REL), wall_basis=WALL_BASIS,
                  image_limit=IMAGE_LIMIT, code_files=lambda: [M.REL_SELF], inputs_mode='dev', full_test_n=1)
        kw.update(over)
        return M.Deciders(**kw)

    def check(self, profile=None, **over):
        """The report of L2a on the written build. Off D:, L2a's data root (D_DATA) is the test folder for the call
        (P26b's tests replace the same check); an on_d fixture runs with the real D_DATA."""
        prof = profile or self.profile
        old = M.D_DATA, M.PRODUCTION, M.PROD_LEDGER
        if not self.on_d:
            M.D_DATA = self.top
        if prof is PROD_LIKE:
            M.PRODUCTION, M.PROD_LEDGER = PROD_LIKE, self.ledger_path
        try:
            return M.Run(self.build_dir, COMMIT, prof, self.deciders(**over), self.inputs_path).run()
        finally:
            M.D_DATA, M.PRODUCTION, M.PROD_LEDGER = old


def statuses(rep):
    return {n: c['status'] for n, c in rep['checks'].items()}


def failed(rep):
    return {n for n, c in rep['checks'].items() if c['status'] == 'failed'}


def cleanup(fx):
    """Remove one fixture's folders (exact paths: its base under its top folder, and its D: folder)."""
    if fx is None:
        return
    d = getattr(fx, 'd_base', None)
    if d and d != fx.base and os.path.dirname(d) == _RUNS.get('d'):
        shutil.rmtree(d, ignore_errors=True)
    if os.path.dirname(fx.base) == fx.top:
        shutil.rmtree(fx.base, ignore_errors=True)
