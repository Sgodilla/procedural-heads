"""E7's episode machinery and SFT example driver, copied for R2 (package TS3), and the TS3 dry build.

From e7/run_e7.py: the Sim2 world with a small task's fixtures (E7World), the server with its record of accepted calls
(E7Server), both harnesses, one episode (Episode), the small tasks' checks (check_task) and the stub model. From
e7/sft_data.py: drive (every script item as an assistant turn, fault items masked), the exporter record (record,
structured_turns, undo_evidence), the full and small examples and the overlap report. Class names and
seed salts are E7's strings, unchanged unless a header says adapted, so a diff against e7/ shows only what the headers
name; r2's own draws differ from E7's by their seeds and ids. Headers as in families.py; sft_data's R (its run_e7) is
this module, which holds the run_e7 copies or imports them from plans.py.

The dry build (build_dry, r2's own code): 8 small tasks (the first of each family and recovery kind, DRY_KINDS) and 2
full episodes (studio light, the second with the undo fault), drawn with r2's seeds, run in the code form (R2 trains
CodeAct only) through the real harness, the inputs' prototype server and Sim2, checked (check_task, the exporter's
check_undos and training_view, loss_labels) and written with the exporter's not_for_training stamp. Plan v2: dry-run
output is never training data; ruling C7: R2's training data comes from the real server, never from Sim2.

    nice -n 19 ~/venvs/chargen-model/bin/python -I -B design/primitives/r2/drive.py --laptop --out DIR
"""
import importlib
import os
import sys

if __name__ == '__main__' and not __package__:       # run as a script (python -I keeps r2/ off sys.path): load r2/ as
    import importlib.util as _ilu                     # a package by path, then run r2.drive.main()
    _d = os.path.dirname(os.path.abspath(__file__))
    _s = _ilu.spec_from_file_location('r2', os.path.join(_d, '__init__.py'), submodule_search_locations=[_d])
    _m = _ilu.module_from_spec(_s)
    sys.modules['r2'] = _m
    _s.loader.exec_module(_m)
    if '--laptop' in sys.argv:
        os.environ['CHARGEN_LAPTOP'] = '1'            # S66: a laptop entry point, set before sandbox is imported
    sys.exit(importlib.import_module('r2.drive').main())

import argparse  # noqa: E402
import ast  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402

from . import r2_inputs as INP  # noqa: E402
from . import families as MT  # noqa: E402
from .families import GEN_SEEDS  # noqa: E402
from .plans import (BUDGET, FORMS, RECOVERY_OPENING, SYSTEM, Lit, Script, count_images, full_script,  # noqa: E402
                    full_task_content, history_xml_calls, light_text, local_tokens, parse_calls, parse_value, parses,
                    prompt_key, prompt_messages, render_calls, small_plan, strip_end)
from .loss_labels import loss_labels, train_messages  # noqa: E402

INP.activate()
import make_example as ME  # noqa: E402  (the inputs' Sim2, API, template renderer)
import catalogue  # noqa: E402
import chargen  # noqa: E402
import dsl  # noqa: E402
import textguard  # noqa: E402
from kernel import Kernel  # noqa: E402
from server import Server, LANG, fmt as sfmt  # noqa: E402

RW = INP.load('r2_reward_v2', 'serverlib/reward_v2.py')
EX = INP.load('r2_exporter', 'dataengine/exporter.py')
R = sys.modules[__name__]        # sft_data's R (its run_e7): the run_e7 copies live in this module or come from plans
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: PROTO (verbatim)
PROTO = INP.PROTO
INP.e7_guard('r2.drive')


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: STORED (verbatim)
STORED = list(MT.STORED)                  # the task files' placeholder style ids (not in catalogue.HAIR_STYLES)
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: WALL_CAP_S (verbatim)
WALL_CAP_S = 1800.0                       # api.json harness.agent_container.limits "30 min per episode" (registered)
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: CELL_TIMEOUT_S (verbatim)
CELL_TIMEOUT_S = 120.0                    # api.json limits "120 s wall time per cell" (registered)
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: TURN_CAP_FULL (verbatim)
TURN_CAP_FULL = 20                        # registered, both forms; the oracle continues in 2-5 / 4-9 turns
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: TURN_CAP_SMALL (verbatim)
TURN_CAP_SMALL = 8                        # registered, both forms; the oracle needs 2 (code) or 2-4 (XML)
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: MAX_NEW_TOKENS (verbatim)
MAX_NEW_TOKENS = 2048                     # registered per turn; the oracle's longest turn is about 150 tokens
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: MAX_MODEL_LEN (verbatim)
MAX_MODEL_LEN = 40960                     # vllm serve --max-model-len (e7_box_remote.sh)
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: IMAGE_LIMIT (verbatim)
IMAGE_LIMIT = 512                         # vllm serve --limit-mm-per-prompt image (ruling M2: 32,000 / 64 = 500)
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: COUNT_TOKENS (verbatim)
COUNT_TOKENS = False                      # --count-tokens: local template counts (laptop dry runs; the box has usage)
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: FIXTURE_KIND (verbatim)
FIXTURE_KIND = {'measure.compare_shape': 'shape', 'measure.hair': 'hair'}


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: sha (verbatim)
def sha(s):
    return hashlib.sha256(s.encode('utf-8') if isinstance(s, str) else s).hexdigest()


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: seed_of (verbatim)
def seed_of(*parts):
    return int(sha('|'.join(str(p) for p in parts))[:8], 16) & 0x7fffffff


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: _safe (verbatim)
def _safe(text):
    return textguard.safe(text, 4000, 80)


# ------------------------------------------------------------------------------------------------ the E7 world
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: E7World (verbatim)
class E7World(ME.Sim2):
    """Sim2 plus a small task's fixtures (a fixture measure returns the task's value verbatim, as make_tasks.py
    states: "a compare_shape result as the v2 server returns it"), the task files' placeholder style ids (small tasks
    only: added to find()'s pool and to the hair_style catalogue, which is otherwise Sim2's) and the reference yaws of
    a full episode."""

    def __init__(self, seed, age='young', light='studio', fixtures=None, extra_styles=(), yaw=(15, 15)):
        self.extra_styles = [s for s in extra_styles if s not in catalogue.HAIR_STYLES]
        self.styles = list(catalogue.HAIR_STYLES) + self.extra_styles
        super().__init__(seed=seed, age=age, light=light,
                         look=ME.Sim2.draw_look(seed, catalogue.HAIR_STYLES))
        self.fixtures = copy.deepcopy(fixtures or {})
        self.yaw = tuple(yaw)
        self.measure_log = []              # PRIVILEGED: every measure the server accepted, for undo evidence (S59)

    def refs(self):
        light = light_text(self.light)
        views = {'ref1': 'front', 'ref2': f'left34 (yaw {self.yaw[0]})', 'ref3': f'right34 (yaw {self.yaw[1]})'}
        return [{'image_id': i, 'view': f'{v}, {light}', 'size': [384, 512]} for i, v in views.items()]

    def catalogue(self, kind):
        """None (Sim2's catalogue: base lists, defaults, skills, find ids) except a small task's hair styles: those
        plus the task files' placeholder ids."""
        if kind == 'hair_style' and self.extra_styles:
            return sorted(set(catalogue.build(LANG)['hair_style']) | set(self.extra_styles))
        return None

    def find(self, kind, query):
        return ME.sim2_find(kind, query, self.styles)

    def measure(self, name, kw, server):
        if name in self.fixtures:
            r = {'kind': FIXTURE_KIND.get(name, name.split('.', 1)[1]), 'value': copy.deepcopy(self.fixtures[name])}
        else:
            r = super().measure(name, kw, server)
        self.measure_log.append({'tx': server.tx['label'] if server.tx else None, 'name': name,
                                 'kw': copy.deepcopy(kw), 'value': copy.deepcopy(r.get('value'))})
        return r


# ------------------------------------------------------------------------------------------------ AW13: the task build
# Sim2 models identity_v21 only (make_example.py's AW13 block; R2_RULINGS 2026-11-14, AW13 rulings Q2-Q4, 15 Nov
# 15:00, and rulings 1 and 3 of 15 Nov 18:13): every r2 function that builds an E7World or a Sim2 (task_world,
# episode_world, dry_world and full_example; test_sim2_v22 scans r2/ for any other call site) checks its task first,
# before any world is built (sim2_task_check). The check fails closed:
#   own keys    the task's keys and its target's must be keys that today's task builders and pools write
#               (SIM2_TASK_KEYS, SIM2_TARGET_KEYS), or 'library' or 'version'; any other key is refused, so a new key
#               (a person, a face library, a schema version) is refused until it is added here;
#   any depth   every dict inside the task, in lists too, is scanned: a key whose words (sim2_key_words: split at
#               non-letters and at camelCase) name a library or version (SIM2_VERSION_WORDS) or a person, face,
#               identity, subject, head or state record (SIM2_RECORD_WORDS) is refused;
#   except      a key that is exactly 'library' or 'version' (SIM2_LIBRARY_KEYS: R2g names a task's library under
#               'library'; 'version' where it names the face library), which must hold exactly identity_v21.
# A task that names no library is Sim2's own draw. Each judgement is the inputs' make_example.sim2_check_library
# (Sim2VersionError, a ValueError). Inputs whose make_example predates it (E7's v3.3.1 inputs: the equivalence test
# only) refuse every task that needs a judgement (RuntimeError); E7's own tasks need none.
# SIM2_TASK_KEYS: every key of a small task (families.small_tasks; relabel's id and source_seed; dry_tasks), of a full
# episode's spec (families.full_episodes, E7's shape, which r1_codeact's R2Source reads; its dry_draw writes id,
# target, fault, fault_cell and budget) and of a dry spec (full_pool, dry_specs); SIM2_TARGET_KEYS: every key of a
# full episode's target (full_episodes; dry_draw). Measured on 1e8c022 over six seeds' draws.
SIM2_TASK_KEYS = frozenset(('age', 'budget', 'cells', 'check', 'family', 'fault', 'fault_cell', 'fixtures', 'history',
                            'history_tokens', 'history_xml', 'id', 'instruction', 'kind', 'oracle', 'params', 'refs',
                            'score', 'seed', 'source_seed', 'start', 'target', 'teaches', 'template', 'yaw'))
SIM2_TARGET_KEYS = frozenset(('age', 'seed', 'source'))
SIM2_LIBRARY_KEYS = ('library', 'version')
SIM2_VERSION_WORDS = frozenset(('lib', 'libs', 'library', 'libraries', 'version', 'versions'))
SIM2_RECORD_WORDS = frozenset(('person', 'persons', 'people', 'face', 'faces', 'identity', 'identities', 'subject',
                               'subjects', 'head', 'heads', 'state', 'states', 'rest'))
SIM2_KEY_WORD = re.compile(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+')


def sim2_key_words(k):
    """The words of a key (of str(k) when k is not a str), lower case: split at every non-letter and at each
    camelCase boundary ('libraryVersion': library, version; 'faceID': face, id; 'person1': person)."""
    return {w.lower() for w in SIM2_KEY_WORD.findall(str(k))}


def sim2_task_check(task, what):
    """AW13: refuse task (a small task, a full episode's spec or a dry spec) before what builds its world (the block
    above) if it or its target is not a dict, has an own key outside SIM2_TASK_KEYS or SIM2_TARGET_KEYS, holds at any
    depth a key whose words name a library, version or record, or holds a 'library' or 'version' other than exactly
    identity_v21. Returns None otherwise."""
    check = getattr(ME, 'sim2_check_library', None)

    def judge(version, why=None):
        if check is None:
            raise RuntimeError(f"{what}: the inputs' make_example has no sim2_check_library (it predates AW13), so a "
                               'task that needs a judgement (a library or version, a record or an unknown key) is '
                               f'refused: {why or repr(version)}')
        check(version, what, why)

    def scan(x, at):
        if isinstance(x, dict):
            for k, v in x.items():
                words = sim2_key_words(k)
                if k in SIM2_LIBRARY_KEYS:
                    judge(v)
                elif words & SIM2_VERSION_WORDS:
                    judge(None, f"the key {k!r} at {at} names a library or version: only a key that is exactly "
                          "'library' or 'version' may, holding identity_v21")
                elif words & SIM2_RECORD_WORDS:
                    judge(None, f'a person, face or state record (the key {k!r} at {at}): Sim2 has no loader for '
                          'library faces')
                scan(v, f'{at}[{k!r}]')
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                scan(v, f'{at}[{i}]')

    parts = [('task', task, SIM2_TASK_KEYS, 'SIM2_TASK_KEYS', 'task')]
    if isinstance(task, dict) and 'target' in task:
        parts.append(('target', task['target'], SIM2_TARGET_KEYS, 'SIM2_TARGET_KEYS', "task['target']"))
    for name, d, allowed, label, at in parts:
        if not isinstance(d, dict):
            judge(None, f'the {name} is not a dict (a {type(d).__name__})')
        for k, v in d.items():
            if k in SIM2_LIBRARY_KEYS:
                judge(v)
            elif not (isinstance(k, str) and k in allowed):
                judge(None, f'the {name} key {k!r} is not one that the task builders write ({label}): an unknown '
                      'key is refused, fail closed')
            elif not (name == 'task' and k == 'target'):        # the target is checked as its own part
                scan(v, f'{at}[{k!r}]')


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: task_world (adapted: AW13: sim2_task_check refuses the task first: a library or version other than identity_v21, a record or an unknown key)
def task_world(task):
    sim2_task_check(task, 'r2 drive.task_world')
    sf = [c['args'] for c in task.get('start', []) if c['name'] == 'face.start_from']
    return E7World(seed=seed_of('e7small', task['id']), age='young', fixtures=task.get('fixtures'),
                   extra_styles=STORED)


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: episode_world (adapted: AW13: sim2_task_check refuses the spec and its target first: a library or version other than identity_v21, a record or an unknown key)
def episode_world(spec, light='studio'):
    sim2_task_check(spec, 'r2 drive.episode_world')
    t = spec['target']
    r = random.Random(f"e7full|{t['seed']}|yaw")
    return E7World(seed=t['seed'], age=t['age'], light=light, yaw=(r.randint(12, 18), r.randint(12, 18)))


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: E7Server (verbatim)
class E7Server(Server):
    """The prototype server plus a record of every call it ACCEPTED, taken at its handle() boundary (the kernel's
    calls arrive there through the socket): primitives, measures, renders and the doc.* state calls, with the open
    cell's label. proto/server.py's call log (srv.log) leaves the doc.* calls out (doc.undo is counted in the cell's
    status but never logged), so exporter.check_undos, which reads undo turns from rec['server_calls'] (S73), saw no
    undo at all: a WP1 request. server_calls are written from this record."""

    def __init__(self, sim, budget=12, publish=True):
        self.accepted = []
        super().__init__(sim, budget=budget, publish=publish)

    def handle(self, name, kw, client=None, basis=None):
        label = self.tx['label'] if self.tx else None
        kwc = copy.deepcopy(kw) if isinstance(kw, dict) else {}
        r = super().handle(name, kw, client=client, basis=basis)
        if isinstance(r, dict) and 'error' not in r and isinstance(name, str) and (
                name in LANG.prims or name in LANG.meas or name in LANG.state or name == 'render'):
            self.accepted.append({'tx': label, 'name': name, 'kwargs': kwc})
        return r


# ------------------------------------------------------------------------------------------------ harnesses
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: _res (verbatim)
def _res(text, ok, images=(), value=None):
    return {'text': text, 'images': list(images), 'ok': ok, '_value': value}


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: fmt_value (verbatim)
def fmt_value(v):
    if isinstance(v, dict):
        return ' '.join(f'{k}={sfmt(x)}' for k, x in v.items()) or '{}'
    return sfmt(v)


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: _API_INDEX (verbatim)
_API_INDEX = {}


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: docs_text (verbatim)
def docs_text(name):
    """docs(name) of the XML form: the call's api.json entry (signature with ranges, doc); "skills" lists the skills."""
    if not _API_INDEX:
        for sec in ('primitives', 'measures', 'state', 'meta_tools_xml_fallback'):
            for p in ME.API.get(sec, []):
                if isinstance(p, dict) and p.get('name'):
                    _API_INDEX.setdefault(p['name'], p)
    root = os.path.join(PROTO, 'chargen', 'skills')
    skills = {}
    for fn in sorted(os.listdir(root)):
        if fn.endswith('.py') and not fn.startswith('_'):
            src = open(os.path.join(root, fn), encoding='utf-8').read()
            for n in ast.parse(src).body:
                if isinstance(n, ast.FunctionDef) and not n.name.startswith('_'):
                    skills[n.name] = (n, ast.get_source_segment(src, n))
    if name == 'skills':
        return '\n'.join(f'skill.{k}({", ".join(a.arg for a in n.args.args + n.args.kwonlyargs)})'
                         for k, (n, _) in skills.items())
    if isinstance(name, str) and name.split('skill.', 1)[-1] in skills and (name.startswith('skill.') or
                                                                          name not in _API_INDEX):
        return _safe(skills[name.split('skill.', 1)[-1]][1])
    p = _API_INDEX.get(name if isinstance(name, str) else '')
    if p is None:
        return f'docs: no call {str(name)[:64]!r}'
    sig = []
    for a in p.get('args', []):
        rng = a.get('range')
        r = f'{rng[0]}..{rng[1]}' if isinstance(rng, list) and len(rng) == 2 and all(
            isinstance(x, (int, float)) for x in rng) else ('|'.join(map(str, rng)) if isinstance(rng, list) else '')
        sig.append(a['name'] + (f'={r}' if r else '') + ('' if a.get('default') is None else f' (default {a["default"]})'))
    return _safe(f'{name}({", ".join(sig)}): {p.get("doc", "")}' + (f'\nreturns: {p["returns"]}' if p.get('returns')
                                                                      else ''))


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: CodeHarness (verbatim)
class CodeHarness:
    form = 'code'

    def __init__(self, srv, timeout=CELL_TIMEOUT_S):
        self.srv = srv
        self.kernel = Kernel(srv, timeout=timeout)

    def next_label(self):
        return f'cell {self.kernel.n + 1}'

    def cell(self, code):
        r = self.kernel.run(code)
        return _res(r['text'], bool(r['ok']), r['images'])


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: XmlHarness (verbatim)
class XmlHarness:
    """The tool-call fallback with v2 semantics (SPEC D1, S8): one assistant turn is one transaction (a refused call
    stops the turn and rolls it back; what it made is stale); render results are image ids r<n>, measure results are
    result ids m<n>; face.fit_measured(result="m<n>") expands to that compare_shape result's 26 values, stamped with
    its version, so a stale result is refused. Nothing the model writes is executed.
    Amendment of 12 Nov (S3, equal information): a rolled-back turn's result says what the server says (the refusal,
    its nearest names, "its N character call(s) were undone", the status line), like the code form's failed cell; it
    no longer lists the ids that became stale (the code form never named its stale variables; both cheat sheets state
    the rule). harness_errors: an exception inside this harness (never a model's mistake: those are refusals) is
    recorded here and score.py fails the run; the model is told the turn changed nothing."""
    form = 'xml'

    def __init__(self, srv):
        self.srv = srv
        self.client = chargen._connect(srv)
        import chargen.skills as SK
        self.skills = SK
        self.results = {}
        self.n_meas = 0
        self.n_turn = 0
        self.harness_errors = []

    def next_label(self):
        return f'turn {self.n_turn + 1}'

    def turn(self, calls):
        s = self.srv
        self.n_turn += 1
        if s.closed:
            return [_res('the episode is over (submitted)', False) for _ in calls], False
        src = json.dumps([[c['name'], c['args']] for c in calls], sort_keys=True, default=repr)
        chargen._rpc._connect(self.client)        # in-process skills call through this harness's connection
        s.begin(f'turn {self.n_turn}', client=self.client.token, source=src)
        outs, ok, made = [], True, []
        for c in calls:
            if not ok:
                outs.append(_res('not run: an earlier call in this turn was refused', None))
                continue
            try:
                r = self._call(c['name'], c['args'], made)
            except Exception as e:                     # a harness bug: recorded (score.py fails the run); nothing
                self.harness_errors.append({'turn': self.n_turn, 'call': str(c['name'])[:64],   # escapes the turn
                                            'error': f'{type(e).__name__}: {str(e)[:300]}'})
                r = _res(f'error: {str(c["name"])[:64]}: harness error ({type(e).__name__}); the turn changed nothing',
                         False)
            outs.append(r)
            ok = bool(r['ok'])
        end = s.end(ok)
        tail = list(end['notes']) + [end['status']]
        ran = [i for i, o in enumerate(outs) if o['ok'] is not None]
        k = ran[-1] if ran else len(outs) - 1
        if outs:
            outs[k]['text'] = _safe('\n'.join([outs[k]['text']] + tail))
        return outs, ok

    def _call(self, name, args, made):
        s, tok = self.srv, self.client.token
        if not isinstance(name, str) or not isinstance(args, dict):
            return _res('error: a call is a name with named values', False)
        if name == 'render':
            r = s.handle('render', args, client=tok)
            if 'error' in r:
                return _res('error: ' + r['error'], False)
            ids = [d['image_id'] for d in r['ok']]
            made += ids
            text = '; '.join(f"{d['image_id']} {d['view']}" for d in r['ok']) + f"; tier {r['ok'][0].get('tier')}"
            return _res(text, True, [s._pub(s.images[i]) for i in ids if i in s.images], {'kind': 'images', 'ids': ids})
        if name == 'zoom':
            r = s.handle('zoom', args, client=tok)
            if 'error' in r:
                return _res('error: ' + r['error'], False)
            d = r['ok']
            made.append(d['image_id'])
            return _res(f"{d['image_id']} {d['view']}", True, [s._pub(s.images[d['image_id']])],
                        {'kind': 'images', 'ids': [d['image_id']]})
        if name == 'find':
            r = s.handle('find', args, client=tok)
            if 'error' in r:
                return _res('error: ' + r['error'], False)
            return _res('\n'.join(f'{i}: {d}' for i, d in r['ok']) or '(nothing found)', True, (),
                        {'kind': 'value', 'value': r['ok']})
        if name == 'docs':
            return _res(docs_text(args.get('name')), True)
        if name.startswith('skill.'):
            fn = getattr(self.skills, name[6:], None) if name[6:] in getattr(self.skills, '__all__', ()) else None
            if fn is None:
                return _res(f'error: no skill {name[6:64]}', False)
            try:
                for k, v in args.items():
                    s._pixel_rule(name, k, v)
                fn(**args)
                return _res('ok', True)
            except BaseException as e:                  # nothing escapes the transaction
                return _res(f'error: {textguard.clip(str(e), 600)}', False)
        basis = None
        if name == 'face.fit_measured' and 'result' in args:
            if set(args) != {'result'}:
                return _res('error: face.fit_measured(result=<id>) takes no other argument', False)
            rid = args['result']
            rec = self.results.get(rid) if isinstance(rid, str) else None
            if rec is None:
                return _res(f'error: face.fit_measured: no measure result {str(rid)[:32]!r} (results are m1, m2, ...)',
                            False)
            if rec['name'] != 'measure.compare_shape' or not isinstance((rec['value'] or {}).get('fit_args'), dict):
                return _res(f'error: face.fit_measured: {rid} is a {rec["name"]} result, not a compare_shape result',
                            False)
            args = dict(rec['value']['fit_args'])
            if rec['version'] is not None:
                basis = {k: [rec['version']] for k in args}
        r = s.handle(name, args, client=tok, basis=basis)
        if 'error' in r:
            return _res('error: ' + r['error'], False)
        v = r['ok']
        if name in LANG.meas:
            self.n_meas += 1
            mid = f'm{self.n_meas}'
            self.results[mid] = {'name': name, 'value': v.get('value'), 'version': r.get('basis')}
            made.append(mid)
            return _res(f"{mid} = {v.get('text')}", True, (), {'kind': 'result', 'id': mid, 'value': v.get('value')})
        head = v['text'] if isinstance(v, dict) and 'text' in v else ('ok' if v is None else fmt_value(v))
        return _res(head, True, (), {'kind': 'value', 'value': v})


# ------------------------------------------------------------------------------------------------ one episode
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: episode_prompt (verbatim)
def episode_prompt(ep):
    """The same list read from a live episode's messages (everything after the system message), images left out."""
    out = []
    for m in ep.messages[1:]:
        c = m['content']
        text = c if isinstance(c, str) else ''.join(x.get('text', '') for x in c if x.get('type') == 'text')
        out.append([m['role'], text])
    return out


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: Episode (verbatim)
class Episode:
    """One rollout: the server (Sim2 world), the form's harness, the chat messages and the records."""

    def __init__(self, form, world, kind, task_id, budget=BUDGET):
        self.form, self.kind, self.task_id, self.world = form, kind, task_id, world
        self.srv = E7Server(world, budget=budget)
        self.h = CodeHarness(self.srv) if form == 'code' else XmlHarness(self.srv)
        self.messages = [{'role': 'system', 'content': SYSTEM[form]}]
        self.turn_log, self.cells, self.requests, self.labels = [], [], [], {}
        self.n_model_turns, self.stop, self.last_outs = 0, None, []
        self.submitted, self.rebuild_ok, self.same, self.submit_text, self.export_text = False, None, None, None, None
        self.t0, self.wall_s, self.tokens = None, 0.0, None
        self.history_tokens = self.final_tokens = None
        self.history_mismatch = []
        self.guard = None

    @property
    def harness_errors(self):
        return list(getattr(self.h, 'harness_errors', []))

    def close(self):
        try:
            self.srv.close()
        except Exception:
            pass

    def user(self, content):
        self.messages.append({'role': 'user', 'content': content})

    def setup(self, calls):
        """The task's start calls: one silent transaction (not shown to the model)."""
        if not calls:
            return
        tok = self.h.client.token if self.form == 'xml' else self.srv.attach('setup')
        self.srv.begin('setup', client=tok)
        for c in calls:
            r = self.srv.handle(c['name'], dict(c['args']), client=tok)
            if 'error' in r:
                self.srv.end(False)
                raise RuntimeError(f'setup call refused: {c["name"]}: {r["error"]}')
        self.srv.end(True)

    def _submit(self):
        if self.srv.closed:
            return _res('the episode is over (submitted)', False)
        try:
            text, same, msg = self.srv.submit()
            self.rebuild_ok, self.same, self.export_text = True, bool(same), text
        except Exception as e:
            self.rebuild_ok, self.same, msg = False, False, f'submit: the rebuild failed ({type(e).__name__})'
        self.submitted, self.submit_text = True, msg
        return _res(_safe(msg), bool(self.same))

    def act(self, raw, role='assistant', results=None, keep_live=False):
        """Run one assistant turn (raw text: what the model wrote). role 'assistant' = a model turn (scored);
        'assistant_context' = history shown to the model (a fault cell or the prefix); 'probe' = not shown.
        results: verbatim tool-result texts to show instead of the harness's (a task's history); keep_live: the
        record's 'live_texts' keeps what the harness printed."""
        k = len(self.turn_log)
        raw = strip_end(raw)
        calls, problems, attempted = parse_calls(raw)
        rec = {'role': role, 'content': raw, 'calls': [], 'problems': problems, 'committed': None,
               'label': self.h.next_label()}
        outs = []
        if problems or not calls:
            if attempted:
                outs.append(({'name': '(markup)', 'args': {}},
                             _res('error: the tool call markup could not be read: ' + '; '.join(problems)[:600], False)))
                if not problems:                     # e.g. '<function=' with no <tool_call> around it
                    problems = ['tool-call markup without a readable call']
                    rec['problems'] = problems
            rec['committed'] = False
        elif self.form == 'code':
            for c in calls:
                if c['name'] == 'submit':
                    outs.append((c, self._submit()))
                    break
                if c['name'] != 'python' or set(c['args']) != {'code'}:
                    r = _res(f'error: the tools are python(code) and submit(); got {c["name"][:40]} with '
                             f'{", ".join(sorted(c["args"]))[:80] or "no arguments"}', False)
                    rec.setdefault('cells', []).append({'parse': False, 'run': False, 'why': 'not a python(code) call',
                                                        'not_python': True})
                else:
                    self.labels[self.h.next_label()] = k
                    ok_parse = parses(c['args']['code'])
                    r = self.h.cell(c['args']['code'])
                    rec.setdefault('cells', []).append({'parse': ok_parse, 'run': bool(ok_parse and r['ok']),
                                                        'why': '' if r['ok'] else 'cell failed'})
                outs.append((c, r))
            rec['committed'] = all(x['run'] for x in rec.get('cells', [])) if rec.get('cells') else None
        else:
            j = next((i for i, c in enumerate(calls) if c['name'] == 'submit'), len(calls))
            pre = [{'name': c['name'], 'args': {a: parse_value(v) for a, v in c['args'].items()}} for c in calls[:j]]
            if pre:
                self.labels[self.h.next_label()] = k
                res, ok = self.h.turn(pre)
                outs += list(zip(pre, res))
                rec['committed'] = ok
                rec['cells'] = [{'parse': True, 'run': bool(ok), 'why': '' if ok else 'turn rolled back'}]
            if j < len(calls):
                outs.append((calls[j], self._submit()))
        if keep_live:
            rec['live_texts'] = [r['text'] for _, r in outs]
        if results is not None:
            for (c, r), t in zip(outs, results):
                r['text'] = t
        self.last_outs = [r for _, r in outs]
        if role != 'probe':
            self.messages.append({'role': 'assistant', 'content': raw})
            for j, (c, r) in enumerate(outs):
                content = r['text'] if not r['images'] else \
                    [{'type': 'text', 'text': r['text']}] + [{'type': 'image', 'size': list(im['size'])}
                                                             for im in r['images']]
                self.messages.append({'role': 'tool', 'tool_call_id': f'call_{k}_{j}', 'content': content})
        rec['calls'] = [{'name': c['name'], 'args': c['args'],
                         'result': {'text': r['text'], 'images': [{'image_id': im.get('image_id'), 'size': im['size'],
                                                                    'view': im.get('view'), 'tier': im.get('tier')}
                                                                   for im in r['images']], 'ok': r['ok']}}
                        for c, r in outs]
        rec['attempted'] = attempted
        if problems and attempted:
            rec.setdefault('cells', []).append({'parse': False, 'run': False, 'why': '; '.join(problems)[:300],
                                                'markup_error': True})
        self.turn_log.append(rec)
        if role == 'assistant':
            self.n_model_turns += 1
            for cell in rec.get('cells', []):
                self.cells.append(dict(cell, turn=k))
            if not attempted:
                self.cells.append({'turn': k, 'parse': False, 'run': False, 'why': 'no tool call', 'no_markup': True})
        return rec

    def history(self, task):
        """A recovery task's history: run for real, shown verbatim (the task's text). A stale_result history (the
        amendment of 12 Nov, S3) is the live harness's own text: the code cell's whole result and the XML turn's last
        result must equal what the harness printed, and the XML "-> id" annotations the ids it made (a mismatch is
        recorded in history_mismatch: make_tasks.py's self-check fails on it)."""
        live = task.get('kind') == 'stale_result'
        if self.form == 'code':
            for hcell in task['history']:
                rec = self.act(render_calls([{'name': 'python', 'args': {'code': hcell['cell']}}]), 'assistant_context',
                               results=[hcell['result']], keep_live=live)
                if live and rec['live_texts'] != [hcell['result']]:
                    self.history_mismatch.append({'shown': hcell['result'], 'live': rec['live_texts']})
        else:
            for hx in task['history_xml']:
                calls, shown_ids = history_xml_calls(hx)
                rec = self.act(render_calls(calls), 'assistant_context', results=shown_ids[:-1] + [hx['result']],
                               keep_live=live)
                if live:
                    got = rec['live_texts']
                    ids_ok = all(s == 'ok' and g.split('\n')[0] == 'ok' or g.startswith(s + ' ')
                                 for s, g in zip(shown_ids[:-1], got))
                    if len(got) != len(calls) or got[-1] != hx['result'] or not ids_ok:
                        self.history_mismatch.append({'shown': shown_ids[:-1] + [hx['result']], 'live': got})

    def run(self, model, script, sample_seed, max_turns, request_tag):
        """Model turns until submit, a turn without a tool call, the turn cap, the token cap or the wall cap. Before
        each request the prompt is counted with the local template (equal to vLLM's count: --preflight checks it):
        over reward_v2.TOKENS_CAP, over IMAGE_LIMIT images or past --max-model-len with MAX_NEW_TOKENS is a token-cap
        stop made here, so a model's long episode never reaches vLLM's 400 (which only a harness fault can cause)."""
        if COUNT_TOKENS:
            self.history_tokens = local_tokens(self.messages)
        self.t0 = time.monotonic()
        while not self.srv.closed:
            if self.n_model_turns >= max_turns:
                self.stop = 'turn cap'
                break
            if time.monotonic() - self.t0 > WALL_CAP_S:
                self.stop = 'wall cap'
                break
            n_prompt, n_img = local_tokens(self.messages), count_images(self.messages)
            if n_prompt > RW.TOKENS_CAP or n_img > IMAGE_LIMIT or n_prompt + MAX_NEW_TOKENS > MAX_MODEL_LEN:
                self.tokens = max(self.tokens or 0, n_prompt)
                self.stop = 'token cap'
                self.guard = {'prompt_tokens': n_prompt, 'images': n_img}
                break
            rseed = seed_of(sample_seed, self.n_model_turns)
            try:
                raw, meta = model.generate(self, script, rseed, f'{request_tag}-t{self.n_model_turns}')
            except RequestRefused as e:
                self.stop = f'request refused: {str(e)[:200]}'
                break
            if meta:
                self.requests.append(meta)
                u = meta.get('usage') or {}
                if u.get('prompt_tokens') is not None:
                    self.tokens = int(u.get('prompt_tokens', 0)) + int(u.get('completion_tokens', 0))
            rec = self.act(raw, 'assistant')
            if script is not None and model.scripted:
                script.bind(self)
            if not rec['attempted']:
                self.stop = 'no tool call'
                break
            if self.tokens is not None and self.tokens > RW.TOKENS_CAP:
                self.stop = 'token cap'
                break
        if self.srv.closed and self.stop is None:
            self.stop = 'submitted'
        self.wall_s = time.monotonic() - self.t0
        if COUNT_TOKENS:
            self.final_tokens = local_tokens(self.messages, add_generation_prompt=False)
            if self.tokens is None:                    # a stub: the whole transcript stands for the last request
                self.tokens = self.final_tokens

    def server_calls(self):
        """S73: the calls the server accepted as {turn, name, args} (turn = the record's turn index; -1 = setup);
        E7Server's record, which has the doc.* calls the server's own log leaves out."""
        return [{'turn': int(self.labels.get(e['tx'], -1)), 'name': e['name'], 'args': copy.deepcopy(e['kwargs'])}
                for e in self.srv.accepted]

    def model_renders(self):
        model_turns = {i for i, t in enumerate(self.turn_log) if t['role'] == 'assistant'}
        return [e['kwargs'] for e in self.srv.log if e['name'] == 'render' and self.labels.get(e['tx']) in model_turns]

    def transcript(self):
        out = []
        for m in self.messages:
            if m['role'] == 'system':
                out.append({'role': 'system', 'content': {'form': self.form, 'sha256': sha(m['content'])}})
            else:
                out.append(m)
        return out


# ------------------------------------------------------------------------------------------------ checks
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: _match (verbatim)
def _match(got, want, tol):
    if isinstance(want, str) or isinstance(got, str):
        return got == want
    try:
        return abs(float(got) - float(want)) <= (tol if tol is not None else 0.0)
    except (TypeError, ValueError):
        return False


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: fixture_value (verbatim)
def fixture_value(task, path):
    name, key = path.rsplit('.', 1)
    return task['fixtures'][name][key]


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: history_bad_tokens (verbatim)
def history_bad_tokens(task):
    """The history's refused piece (stale_result): the misspelt call name both forms' histories use (the task's
    params['typo'], amendment S3; make_tasks.py keeps it from being part of any valid name)."""
    return [task['params']['typo']]


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: check_task (verbatim)
def check_task(task, ep):
    """Every check of a small task on the final character document (make_tasks.py: an exact predicate, no judge).
    Interpretations (flagged for the coordinator): a face.adjust_* delta is the SUM of that feature's deltas in the
    document (make_tasks.py F1: "relative edits, exact sums"; the document keeps each adjust call as its own face op,
    so an edit that was not undone still counts); other slots: any entry of that call (pure slots: one per selector);
    renders_tier = every render the model made is at that tier and there is at least one; no_refused_call_reused = no
    model call was refused as "no longer current" and no model turn repeats the history's refused piece (its misspelt
    call name)."""
    prog = ep.srv.doc.program(dsl.CHAR_NS)
    by = {}
    for n, kw in prog:
        by.setdefault(n, []).append(kw)
    rows = []
    for c in task['check']:
        if 'slot' in c:
            want = c['equals'] if 'equals' in c else fixture_value(task, c['equals_fixture']) - c.get('minus', 0.0)
            got = [kw.get(c['field']) for kw in by.get(c['slot'], [])]
            if c['slot'].startswith('face.adjust_') and c['field'] == 'delta_mm' and got:
                got = [round(sum(float(g) for g in got if isinstance(g, (int, float))), 6)]
            ok = any(_match(g, want, c.get('tol')) for g in got)
            rows.append({'check': c, 'ok': ok, 'got': got[:3], 'want': want})
        elif 'no_other_slots_in' in c:
            extra = sorted({n for n, _ in prog if n.split('.')[0] == c['no_other_slots_in'] and n not in c['except']})
            rows.append({'check': c, 'ok': not extra, 'got': extra})
        elif 'budget_used_max' in c:
            rows.append({'check': c, 'ok': ep.srv.used <= c['budget_used_max'], 'got': ep.srv.used})
        elif 'renders_tier' in c:
            tiers = [r.get('tier') for r in ep.model_renders()]
            rows.append({'check': c, 'ok': bool(tiers) and all(t == c['renders_tier'] for t in tiers), 'got': tiers})
        elif 'no_refused_call_reused' in c:
            texts = [x['result']['text'] for t in ep.turn_log if t['role'] == 'assistant' for x in t['calls']]
            stale = sum('no longer current' in x for x in texts)
            bad = [b for b in history_bad_tokens(task)
                   if any(b in t['content'] for t in ep.turn_log if t['role'] == 'assistant')]
            rows.append({'check': c, 'ok': stale == 0 and not bad, 'got': {'stale_refusals': stale, 'repeated': bad}})
        else:
            rows.append({'check': c, 'ok': False, 'got': 'unknown check'})
    return all(r['ok'] for r in rows), rows


# ------------------------------------------------------------------------------------------------ models
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: StubModel (verbatim)
class StubModel:
    """Laptop stand-ins: 'stub:oracle' emits the scripted solver's turns; 'stub:noisy' corrupts some of them (a
    misspelt call name or a cut-off turn) at rate p; 'stub:garbage' writes no tool call. No network."""
    scripted = True

    def __init__(self, kind='oracle', p=0.25):
        self.kind, self.p = kind, p
        self.name = f'stub:{kind}'

    def generate(self, ep, script, seed, request_id):
        meta = {'request_id': request_id, 'seed': seed, 'model': self.name}
        if self.kind == 'garbage' or script is None or script.done():
            return 'I will now build the head.', meta
        raw = script.emit(ep)
        if self.kind == 'noisy':
            r = random.Random(seed)
            x = r.random()
            if x < self.p / 2:
                raw = raw.replace('<function=', '<function=x', 1)
            elif x < self.p:
                raw = raw[:max(10, len(raw) // 2)]
        return raw, meta


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: RequestRefused (verbatim)
class RequestRefused(Exception):
    """The vLLM server answered 400 (e.g. the prompt is longer than --max-model-len): the episode stops there."""


# ------------------------------------------------------------------------------------------------ one example
# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: drive (verbatim)
def drive(ep, script):
    """Every item of the script, as the episode's assistant turns: fault items masked (assistant_context)."""
    while not script.done() and not ep.srv.closed:
        role = 'assistant_context' if script.peek_fault() else 'assistant'
        rec = ep.act(script.emit(ep), role)
        script.bind(ep)
        if role == 'assistant' and rec['committed'] is False:
            return f'an unmasked turn did not commit: {rec["calls"][-1]["result"]["text"][:200] if rec["calls"] else ""}'
    if not ep.submitted or not ep.same:
        return f'submit: {ep.submit_text}'
    return None


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: structured_turns (verbatim)
def structured_turns(ep):
    """(turns, index): the episode's turns as exporter turns (user turns included) and the map from the runner's turn
    index (assistant turns only) to the index in turns. Args are parsed back to values; each turn's markup must equal
    render_calls of its parsed calls, byte for byte (so the trainer's chat template reproduces the text the runner
    showed)."""
    turns, ti, index = [], 0, {}
    for m in ep.messages[1:]:                 # tool messages: their results live in the calls
        if m['role'] == 'user':
            turns.append({'role': 'user', 'content': copy.deepcopy(m['content'])})
        elif m['role'] == 'assistant':
            rec = ep.turn_log[ti]
            ti += 1
            calls = []
            for c in rec['calls']:
                if c['name'] == '(markup)':
                    raise RuntimeError('a scripted turn with unreadable markup')
                args = c['args'] if c['name'] == 'python' else {k: R.parse_value(v) for k, v in c['args'].items()}
                calls.append({'name': c['name'], 'args': args, 'result': c['result']})
            want = R.render_calls([{'name': c['name'], 'args': c['args']} for c in calls])
            text = ''
            if want != rec['content']:
                # R3b: one line of plain text before the markup (the answer to a request, or a part of one,
                # that no tool covers); the turn's text is then exactly note + newline + markup
                text = rec['content'][:-len(want)] if rec['content'].endswith(want) else ''
                if not (text.endswith('\n') and text.strip() and '<' not in text and '\n' not in text[:-1]):
                    raise RuntimeError('parsed calls do not render back to the turn text')
                text = text[:-1]
            index[ti - 1] = len(turns)
            turns.append({'role': rec['role'], 'content': text, 'calls': calls})
    return turns, index


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: undo_evidence (verbatim)
def undo_evidence(ep, fspec):
    """S59: the server's values next to each undo turn (target, before, after, repeat sd), from the world's measure
    log: target = the reference's measure; before = the last render measure before the fault turns; after = the
    measure in the fault (flipped) turns."""
    if not fspec or fspec.get('kind') != 'undo' or not fspec.get('placed'):
        return []
    key, sd = fspec['key'], fspec['repeat_sd']
    turn_of = {lab: k for lab, k in ep.labels.items()}
    rows = [(turn_of.get(m['tx'], -1), m) for m in ep.world.measure_log if m['name'] == 'measure.hair']
    fault_turns = [k for k, t in enumerate(ep.turn_log) if t['role'] == 'assistant_context']
    undo_turns = sorted({c['turn'] for c in ep.server_calls() if c['name'] == 'doc.undo'})
    out = []
    for u in undo_turns:
        f0 = min([k for k in fault_turns if k < u], default=None)
        if f0 is None:
            continue
        ref = [m for k, m in rows if k < u and str(m['kw'].get('image', '')).startswith('ref')]
        before = [m for k, m in rows if k < f0 and not str(m['kw'].get('image', '')).startswith('ref')]
        after = [m for k, m in rows if f0 <= k < u and not str(m['kw'].get('image', '')).startswith('ref')]
        if ref and before and after:
            out.append({'turn': u, 'measure': 'measure.hair', 'key': key, 'target': ref[-1]['value'][key],
                        'before': before[-1]['value'][key], 'after': after[-1]['value'][key], 'repeat_sd': sd})
    return out


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: record (verbatim)
def record(ep, form, kind, meta, task_extra=None, fspec=None):
    """One exporter record. server_calls and undo_evidence name turns by their index in the record's turns (user
    turns included; -1 = the task's silent setup)."""
    turns, index = structured_turns(ep)
    calls = [dict(c, turn=index.get(c['turn'], -1)) for c in ep.server_calls()]
    evidence = [dict(e, turn=index[e['turn']]) for e in undo_evidence(ep, fspec)]
    return {'provenance': {'model': MODEL, 'run_id': RUN_ID, 'seed': RUN_SEED},
            'task': dict({'form': form, 'kind': kind, 'system': {'file': f'system_{form}.txt',
                                                               'sha256': sha(R.SYSTEM[form])}}, **(task_extra or {})),
            'turns': turns, 'server_calls': calls, 'undo_evidence': evidence, 'meta': meta}


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: full_example (adapted: r2's fault-seed salt and episode ids; AW13: sim2_task_check refuses the spec first, before its world is built: a library or version other than identity_v21, a record or an unknown key)
def full_example(i, form, spec, fault, envrec):
    sim2_task_check(spec, 'r2 drive.full_example')
    world = R.E7World(seed=spec['seed'], age=spec['age'], light=envrec['class'],
                      yaw=(spec['yaw'][0], spec['yaw'][1]))
    script, info = R.full_script(form, {'budget': R.BUDGET}, world, fault, seed=R.seed_of('r2-fault', i))
    ep = R.Episode(form, world, 'full', f'r2_full_{i:04d}')
    try:
        ep.user(R.full_task_content({'budget': R.BUDGET}, world))
        why = drive(ep, script)
        if why:
            return None, info, why
        meta = {'seed': spec['seed'], 'age': spec['age'], 'yaw': spec['yaw'], 'env': envrec,
                'fault': info['fault'], 'oracle_cut': info['cut'], 'renders_used': ep.srv.used,
                'face_error_mm_privileged': world.face_error(ep.srv.doc)}
        env = {'class': envrec['class']}
        if isinstance(envrec['hdri_id'], str):          # exporter.check_hdris reads hdri_id values in the task
            env['hdri_id'] = envrec['hdri_id']
        rec = record(ep, form, 'full', meta, {'family': 'full_episode', 'env': env}, info['fault'])
        return rec, info, None
    finally:
        ep.close()


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: small_example (verbatim)
def small_example(task, form):
    ep = R.Episode(form, R.task_world(task), 'small', task['id'])
    try:
        ep.setup(task.get('start', []))
        if task.get('history'):
            ep.user(R.RECOVERY_OPENING)
            ep.history(task)
        ep.user(task['instruction'])
        script = R.Script.from_plan(form, R.small_plan(task))
        why = drive(ep, script)
        if why:
            return None, why
        ok, rows = R.check_task(task, ep)
        rec = record(ep, form, 'small', {'task': task['id'], 'check_ok': ok, 'family': task['family'],
                                         'recovery': task.get('kind'), 'source_seed': task['source_seed']},
                     {'family': task['family'], 'recovery': task.get('kind')})
        return rec, None
    finally:
        ep.close()


# ------------------------------------------------------------------------------------------------ pools
# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: family_of (verbatim)
def family_of(t):
    return t['family'] + ('/' + t['kind'] if t.get('kind') else '')


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: text_of (verbatim)
def text_of(content):
    """A message's text: the string, or the text parts of a content list (images left out)."""
    return content if isinstance(content, str) else ''.join(x.get('text', '') for x in content
                                                            if x.get('type') == 'text')


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: view_prompt (verbatim)
def view_prompt(view, form):
    """What a training view (or record) shows before its first solver turn, as run_e7.prompt_messages writes it:
    [[role, text]] after the system message (tool results' text parts only)."""
    out = []
    for m, loss in train_messages(view, form)[1:]:
        if loss:
            break
        out.append([m['role'], text_of(m['content'])])
    return out


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: solver_answer (verbatim)
def solver_answer(view):
    """The solver's own turns of a view or record (role 'assistant'), as markup: what the loss is on."""
    return json.dumps([R.render_calls([{'name': c['name'], 'args': c['args']} for c in t['calls']])
                       for t in view['turns'] if t.get('role') == 'assistant'], ensure_ascii=False)


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: near_key (verbatim)
def near_key(t):
    """Same template + same stated values (the coordinator's near-duplicate). A varied task (make_tasks.py: fit,
    hair, read, stale) states them in 'template' and 'params'; the other four families' instruction and history are
    their fixed template filled with their drawn values, so for them the key is the prompt itself."""
    if 'template' in t:
        return json.dumps([family_of(t), t['template'], t['params']], sort_keys=True)
    return json.dumps([family_of(t), R.prompt_messages(t, 'code'), R.prompt_messages(t, 'xml')], sort_keys=True)


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: test_answers (adapted: the test set's seed is an argument (sft_data fixed E7's TEST_SEED))
def test_answers(tasks, source_seed):
    """{form: {task id: solver answer}}: the scripted oracle's turns on each test task (small_example: the same
    driver as the SFT examples), to count how many test answers an SFT example holds word for word."""
    out = {f: {} for f in R.FORMS}
    for t in tasks:
        for f in R.FORMS:
            rec, why = small_example(dict(t, source_seed=source_seed), f)
            if why:
                raise RuntimeError(f'the oracle fails test task {t["id"]} in {f}: {why}')
            out[f][t['id']] = solver_answer(rec)
    return out


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: overlap_report (verbatim)
def overlap_report(data, pool_by_id, tasks, answers, test_full_texts):
    """The registered M4 check on the WRITTEN training views, per form and size (data:
    {(form, size): (records, training views)}): the number of test tasks whose visible prompt an SFT example shows
    ('prompt_seen', must be 0: main() stops on any), of near-duplicates (near_key of the records' source tasks), of
    test tasks whose oracle answer an SFT example holds word for word ('answer_seen', the review's transfer measure;
    for the four families whose answer follows from the prompt alone it needs that prompt), and both together. Full
    episodes: SFT examples whose first user message (age, light, yaws, budget; the images are grey stand-ins)
    equals a test episode's (reported only: the target differs, so the results and the answers do)."""
    tnear = {near_key(t): t for t in tasks}
    fam = {t['id']: family_of(t) for t in tasks}
    rep = {}
    for (form, size), (records, views) in sorted(data.items()):
        small = [v for v in views if v.get('task', {}).get('kind') == 'small']
        prompts = {json.dumps(view_prompt(v, form), ensure_ascii=False) for v in small}
        seen_p = {t['id'] for t in tasks if R.prompt_key(t, form) in prompts}
        sft_answers = {solver_answer(v) for v in small}
        seen_a = {tid for tid, a in answers[form].items() if a in sft_answers}
        near = set()
        for r in records:
            if r['task'].get('kind') != 'small':
                continue
            src = pool_by_id[r['meta']['task']]
            if near_key(src) in tnear:
                near.add(tnear[near_key(src)]['id'])
        by = {}
        for name, ids in (('prompt_seen', seen_p), ('near_duplicate', near), ('answer_seen', seen_a),
                          ('prompt_and_answer_seen', seen_p & seen_a)):
            for tid in ids:
                by.setdefault(fam[tid], {}).setdefault(name, 0)
                by[fam[tid]][name] += 1
        firsts = [v['turns'][0]['content'] for v in views if v.get('task', {}).get('kind') == 'full']
        first_text = [text_of(c) for c in firsts]
        rep[f'{form}_{size}'] = {'small_examples': len(small), 'prompt_seen': len(seen_p),
                                 'near_duplicate': len(near), 'answer_seen': len(seen_a),
                                 'prompt_and_answer_seen': len(seen_p & seen_a), 'by_family': by,
                                 'full_examples': len(firsts),
                                 'full_first_message_equal_to_a_test_episode': sum(1 for x in first_text
                                                                                    if x in test_full_texts)}
    return rep


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: full_pool (adapted: r2 salts; the run seed and the seeds to leave out are arguments (E7's episode file is not read))
def full_pool(n, run_seed, exclude=()):
    test_seeds = set(exclude)          # r2: the caller names the target seeds to leave out
    rng = random.Random(f'r2|{run_seed}|targets')
    out, seen = [], set()
    while len(out) < n:
        seed = rng.randrange(1, 2 ** 31 - 1)
        if seed in GEN_SEEDS or seed in test_seeds or seed in seen:
            continue
        seen.add(seed)
        r = random.Random(f'r2|{seed}|yaw')
        rng.randrange(2)                   # an unused draw: keeps the stream of the spec draws unchanged
        out.append({'seed': seed, 'age': rng.choice(['young', 'middle', 'old']),
                    'yaw': [r.randint(12, 18), r.randint(12, 18)], 'fault_cell': rng.randint(2, 4)})
    return out


# ------------------------------------------------------------------------------------------------ r2's dry build
MODEL = 'r2-scripted-solver'
DRY_SEED = 20261190              # r2's dry-build draws (TS3): not one of E7's seeds, not a test person's
DRY_FULL_SEED = 20261191
RUN_SEED = DRY_SEED
RUN_ID = f'r2-dry-{RUN_SEED}'
CODE_FILES = ('__init__.py', 'r2_inputs.py', 'families.py', 'plans.py', 'loss_labels.py', 'drive.py')
DRY_KINDS = ('face_delta', 'fit_from_result', 'hair_relative', 'partial_update', 'read_state', 'recovery/undo_replace',
             'recovery/stale_result', 'recovery/fix_traceback')
STUDIO = {'class': 'studio', 'source': None, 'hdri_id': None, 'env_version': None, 'redraws': 0}
STAMP = (EX.STAMP_TEXT + ': an r2 dry run (TS3) of the scripted solver on Sim2; plan v2: dry-run output is never '
         'training data')


def code_shas():
    """{r2 file: sha256} of r2's own files, in every dry record and in the build summary."""
    out = {}
    for f in CODE_FILES:
        with open(os.path.join(INP.HERE, f), 'rb') as fh:
            out[f] = hashlib.sha256(fh.read()).hexdigest()
    return out


def plan_literals(plan):
    """[(call, argument, source, value)] of every Lit in a plan (the formatter checks each source; TS9 ties them to
    their call and argument)."""
    out = []

    def walk(call, arg, v):
        if isinstance(v, Lit):
            out.append((call, arg, v.source, v.v))
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(call, arg, x)
        elif hasattr(v, 'a') and hasattr(v, 'b'):
            walk(call, arg, v.a)
            walk(call, arg, v.b)
    for step in plan:
        for c in step:
            for k, v in c.kw.items():
                walk(c.name, k, v)
    return out


def dry_tasks(seed=DRY_SEED):
    """The dry build's 8 small tasks: the first task of each family and recovery kind (DRY_KINDS) that small_tasks
    draws with r2's seed, with r2 ids (families.relabel)."""
    MT.check_seed(seed)
    first = {}
    for t in MT.relabel(MT.small_tasks(random.Random(seed)), 'r2dry', seed):
        first.setdefault(family_of(t), t)
    missing = [k for k in DRY_KINDS if k not in first]
    if missing:
        raise RuntimeError(f'seed {seed} draws no task of {missing}')
    return [first[k] for k in DRY_KINDS]


def dry_world(spec, envrec=STUDIO):
    """A full episode's world, as full_example builds it. AW13: sim2_task_check refuses the spec first."""
    sim2_task_check(spec, 'r2 drive.dry_world')
    return E7World(seed=spec['seed'], age=spec['age'], light=envrec['class'],
                   yaw=(spec['yaw'][0], spec['yaw'][1]))


def dry_specs(seed=DRY_FULL_SEED, forms=('code',), tries=20):
    """The dry build's 2 full episodes from the pool full_pool draws with r2's seed: the first target without a fault;
    then the first later target on which the undo fault (at its fault_cell) is placed in every form, at most tries
    targets (cell_formatter._undo_ok places it only where |current - target| is at least 2 margins and the wrong value
    lies in the API range, so some targets cannot take it). Returns ([(spec, fault)] x 2, the targets tried)."""
    MT.check_seed(seed)
    pool = full_pool(1 + tries, seed)
    for k, spec in enumerate(pool[1:], 1):
        fault = ('undo', spec['fault_cell'])
        if all((full_script(f, {'budget': BUDGET}, dry_world(spec), fault, seed=seed_of('r2-fault', 1))[1]['fault']
                or {}).get('placed') for f in forms):
            return [(pool[0], None), (spec, fault)], k
    raise RuntimeError(f'no target of the seed {seed} pool takes the undo fault in {tries} tries')


def check_out(out):
    """out as an absolute path, when the dry build may write there: a new or empty folder, outside every chargen tree
    and E7 folder, outside /data/chargen_data except agent_tmp/ts/, and under $R2_TEST_ROOT when a test set it."""
    out = os.path.abspath(out)
    root = os.environ.get('R2_TEST_ROOT')
    if root and not INP._under(out, root):
        raise RuntimeError(f'{out} is outside the test folder {root}')
    if INP.tree_of(os.path.join(out, 'x')) is not None or INP.e7_reason(out):
        raise RuntimeError(f'{out}: the dry build never writes inside a chargen tree or an E7 folder')
    if INP._under(out, '/data/chargen_data') and not INP._under(out, '/data/chargen_data/agent_tmp/ts'):
        raise RuntimeError(f'{out}: under /data/chargen_data only agent_tmp/ts/ takes dry output')
    if os.path.exists(out) and (not os.path.isdir(out) or os.listdir(out)):
        raise RuntimeError(f'{out} exists and is not an empty folder')
    return out


EXPECTED_REFUSALS = {'recovery/undo_replace': 'an undo with no measure evidence'}


def _checked(rec, form, family):
    """(problems, notes) of one dry record: exporter.check_undos, the stamp (the exporter's STAMP_TEXT in the record's
    top-level not_for_training key, the one r2 key of that name; exporter.has_stamp would also count any nested key of
    that name), loss on the solver turns only. A recovery/undo_replace record undoes on an instruction, with no measure
    that got worse, so check_undos refuses it, as it refused every such E7 record (sft_data's docstring): a note, not a
    problem (EXPECTED_REFUSALS)."""
    bad, notes = [], []
    ok, why = EX.check_undos(rec)
    if not ok:
        (notes if EXPECTED_REFUSALS.get(family, '\0') in why else bad).append(f'check_undos: {why}')
    stamp = rec.get('not_for_training', '')
    if not (isinstance(stamp, str) and EX.STAMP_TEXT in stamp):
        bad.append('the record has no not_for_training stamp')
    view, _ = EX.training_view(rec)
    ids, labels, info = loss_labels(view, form)
    solver = sum(1 for t in view['turns'] if t.get('role') == 'assistant')
    if len(info['spans']) != solver or not any(x != -100 for x in labels):
        bad.append(f'{len(info["spans"])} loss spans for {solver} solver turns')
    return bad, notes


def build_dry(out, forms=('code',)):
    """The TS3 dry build (see the module docstring) into out (check_out): out/records.jsonl (one stamped record per
    episode) and out/summary.json (counts, failures, the small plans' literals, the full episodes' fault specs, the
    inputs, the guard at the end, r2's code shas). Session folders go to $CHARGEN_SESSION_BASE, else to a new temp
    folder removed afterwards (never next to out, which may be on D:). Refuses E7's v3.3.1 inputs: r2_inputs.activate()
    refuses E7's api.json in every mode except a temp copy under TEST_PIN_E7_V331, and that equivalence case is refused
    here. Returns the summary."""
    st = INP.activate()
    if st['e7_equivalence']:
        raise RuntimeError("E7's v3.3.1 inputs serve the equivalence test only: no r2 build runs on them")
    out = check_out(out)
    INP.e7_guard('build_dry start')
    tasks = dry_tasks()
    own = not os.environ.get('CHARGEN_SESSION_BASE')
    base = tempfile.mkdtemp(prefix='r2s-') if own else os.environ['CHARGEN_SESSION_BASE']
    root = os.environ.get('R2_TEST_ROOT')
    if root and not INP._under(base, root):
        raise RuntimeError(f'the session base {base} is outside the test folder {root}')
    os.makedirs(out, exist_ok=True)
    shas, inputs = code_shas(), INP.summary()
    rows, fails, notes, lits, faults, turns = [], [], [], [], [], {'assistant': 0, 'assistant_context': 0}
    if own:
        os.environ['CHARGEN_SESSION_BASE'] = base
    try:
        specs, undo_tries = dry_specs(forms=forms)            # its oracle probes run sessions too
        for form in forms:
            for t in tasks:
                plan = small_plan(t)
                lits += [list(x) for x in plan_literals(plan)]
                rec, why = small_example(t, form)
                if rec is None:
                    fails.append([t['id'], form, f'drive: {why}'])
                    continue
                if not rec['meta']['check_ok']:
                    fails.append([t['id'], form, 'check_task fails'])
                rows.append((rec, form, family_of(t), t['id']))
            for i, (spec, fault) in enumerate(specs):
                rec, info, why = full_example(i, form, spec, fault, STUDIO)
                faults.append({'episode': i, 'form': form, 'fault': info['fault'], 'oracle_cut': info['cut']})
                if rec is None:
                    fails.append([f'r2_full_{i:04d}', form, f'drive: {why}'])
                    continue
                rows.append((rec, form, 'full_episode', f'r2_full_{i:04d}'))
        with open(os.path.join(out, 'records.jsonl'), 'w', encoding='utf-8') as f:
            for rec, form, family, rid in rows:
                rec = dict(rec, not_for_training=STAMP,
                           r2={'dry_run': True, 'world': 'sim2', 'form': form, 'inputs': inputs, 'code_sha256': shas})
                bad, note = _checked(rec, form, family)
                fails += [[rid, form, b] for b in bad]
                notes += [[rid, form, b] for b in note]
                for t in rec['turns']:
                    if t.get('role') in turns:
                        turns[t['role']] += 1
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    finally:
        if own:
            os.environ.pop('CHARGEN_SESSION_BASE', None)
            shutil.rmtree(base, ignore_errors=True)
    summary = {'what': 'r2 dry build (TS3)', 'not_for_training': STAMP, 'forms': list(forms),
               'seeds': {'small': DRY_SEED, 'full': DRY_FULL_SEED}, 'small_tasks': [t['id'] for t in tasks],
               'full_episodes': [s['seed'] for s, _ in specs], 'undo_targets_tried': undo_tries,
               'records': len(rows), 'turns': turns, 'failures': fails, 'exporter_notes': notes, 'literals': lits,
               'faults': faults, 'inputs': inputs, 'code_sha256': shas, 'guard': INP.e7_guard('build_dry end')}
    with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, sort_keys=True, default=str)
        f.write('\n')
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description='r2 dry build (TS3): 8 small tasks and 2 full episodes on Sim2; never '
                                             'training data')
    ap.add_argument('--out', required=True, help='a new or empty folder (check_out)')
    ap.add_argument('--forms', default='code', help='code (default; R2 trains CodeAct only) or code,xml')
    ap.add_argument('--laptop', action='store_true', help='a laptop entry point: CHARGEN_LAPTOP=1 (S66)')
    args = ap.parse_args(argv)
    s = build_dry(args.out, tuple(args.forms.split(',')))
    print(json.dumps({k: s[k] for k in ('records', 'turns', 'failures', 'exporter_notes')}, indent=1))
    return 1 if s['failures'] else 0
