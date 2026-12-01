"""E7's prompts, tool-call markup and scripted solver, copied for R2 (package TS3) from e7/run_e7.py:
the system texts (cheat sheet and JSON tools), what a small task shows before its first turn (prompt_messages), the chat
template's tool-call markup and its parser, the small tasks' scripted solver (small_plan) and its XML twin (xml_turns),
the fault placement of both forms, Script, the full-episode oracle (oracle_plan, full_script) and the local token
count. Cells are written by the inputs' dataengine/cell_formatter.py (loaded by path as r2_cell_formatter). R2 trains
the code form only (CodeAct); the XML twin stays as a harness switch and so that r2/tests/test_fork_equiv.py compares
both forms' prompts and plans with E7's, byte for byte.

Headers as in families.py. The copies' run_e7 globals come from here, from families (MT, as run_e7 names make_tasks)
or, for oracle_plan's probe Episode only, from r2/drive.py at call time (drive imports this module).
"""
import ast
import json
import random
import re

from . import r2_inputs as INP
from . import families as MT

INP.activate()
import make_example as ME  # noqa: E402  (the inputs' make_example: cheat sheets, JSON tools, template renderer)
from server import fmt as sfmt  # noqa: E402

CF = INP.load('r2_cell_formatter', 'dataengine/cell_formatter.py')
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: Call,Ref,Expr,Lit (verbatim)
Call, Ref, Expr, Lit = CF.Call, CF.Ref, CF.Expr, CF.Lit

# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: FORMS (verbatim)
FORMS = ('code', 'xml')
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: BUDGET (verbatim)
BUDGET = MT.BUDGET                        # 24 render units, the tier-1 budget (make_tasks.py)
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: RECOVERY_OPENING (verbatim)
RECOVERY_OPENING = 'Edit the character in this session.'     # environment text before a recovery task's history
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: FULL_TASK (verbatim)
FULL_TASK = ('Build the person in the reference photos as a photoreal head, then submit. The person: age '
             '{age}. References: ref1 front ({light}), ref2 three-quarter left, yaw {y2} deg ({light}), ref3 '
             'three-quarter right, yaw {y3} deg ({light}); files /task/ref1.png, /task/ref2.png, /task/ref3.png. '
             'Budget: {budget} renders.')


# ------------------------------------------------------------------------------------------------ prompts
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: tool_to_json (verbatim)
def tool_to_json(tool):
    fn = tool['function'] if 'function' in tool else tool
    return '{' + ', '.join(json.dumps(k, ensure_ascii=False) + ': ' + json.dumps(v, ensure_ascii=False)
                           for k, v in fn.items() if k != 'defer_loading') + '}'


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: system_text (verbatim)
def system_text(form):
    """The cheat sheet and the JSON tools, as the chat template writes `tools` into the system turn."""
    sheet, tools = (ME.CHEAT, ME.TOOLS_REPL) if form == 'code' else (ME.CHEAT_XML, ME.TOOLS_XML)
    return sheet + '\n\n<tools>\n' + '\n'.join(tool_to_json(t) for t in tools) + '\n</tools>'


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: SYSTEM (verbatim)
SYSTEM = {f: system_text(f) for f in FORMS}


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: light_text (verbatim)
def light_text(light):
    """A reference's light as the task text names it: "studio", or an env_draw class as words ("park nature light")."""
    return 'studio' if light == 'studio' else str(light).replace('_', ' ') + ' light'


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: full_task_content (verbatim)
def full_task_content(spec, world):
    light = light_text(world.light)
    text = FULL_TASK.format(age=world.age, light=light, y2=world.yaw[0], y3=world.yaw[1],
                            budget=spec.get('budget', BUDGET))
    return [{'type': 'text', 'text': text}] + [{'type': 'image', 'size': [384, 512]} for _ in range(3)]


# ------------------------------------------------------------------------------------------------ tool-call markup
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: CALL_RE (verbatim)
CALL_RE = re.compile(r'<tool_call>\s*<function=([^>\n]*)>\n?(.*?)</function>\s*</tool_call>', re.S)
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: PARAM_RE (verbatim)
PARAM_RE = re.compile(r'<parameter=([^>\n]*)>\n(.*?)\n</parameter>\n?', re.S)


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: render_calls (verbatim)
def render_calls(calls):
    """Calls as the chat template's render_tool_calls writes them (the SFT target text; --self-test compares)."""
    out = []
    for c in calls:
        s = '<tool_call>\n<function=' + c['name'] + '>\n'
        for k, v in c['args'].items():
            s += '<parameter=' + k + '>\n' + ME.rv(v) + '\n</parameter>\n'
        out.append(s + '</function>\n</tool_call>')
    return '\n\n'.join(out)


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: strip_end (verbatim)
def strip_end(raw):
    raw = raw if isinstance(raw, str) else ''
    i = raw.find('<|im_end|>')
    return raw[:i] if i >= 0 else raw


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: parse_calls (verbatim)
def parse_calls(raw):
    """(calls, problems, attempted): calls [{'name', 'args': {name: raw text}}]; problems: why the markup does not
    read; attempted: the turn has any tool-call markup at all."""
    calls, problems = [], []
    for m in CALL_RE.finditer(raw):
        name, body = m.group(1).strip(), m.group(2)
        args = {}
        for pm in PARAM_RE.finditer(body):
            k = pm.group(1).strip()
            if k in args:
                problems.append(f'{name}: parameter {k} given twice')
            args[k] = pm.group(2)
        if PARAM_RE.sub('', body).strip():
            problems.append(f'{name}: text inside the call that is not a parameter')
        calls.append({'name': name, 'args': args})
    n_open, n_close = raw.count('<tool_call>'), raw.count('</tool_call>')
    if n_open != len(calls) or n_close != len(calls):
        problems.append(f'{n_open} <tool_call> and {n_close} </tool_call> tags, {len(calls)} calls read')
    return calls, problems, bool(n_open or n_close or '<function=' in raw)


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: parse_value (verbatim)
def parse_value(s):
    """An XML parameter value: JSON when it reads as JSON (numbers, true / false / null, lists, quoted strings),
    else the text itself (a bare name)."""
    try:
        return json.loads(s.strip())
    except (ValueError, AttributeError):
        return s


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: parses (verbatim)
def parses(code):
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


# ------------------------------------------------------------------------------------------------ small-task prompts
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: history_xml_calls (verbatim)
def history_xml_calls(hx):
    """(calls, shown): one XML history turn of a task file ('a(x=1); b(y=2) -> r1; ...'): its calls, and the result
    each call shows before the last (its "-> id" annotation, else "ok")."""
    calls, shown = [], []
    for part in hx['calls'].split('; '):
        m = re.match(r'^(.*?)\s*->\s*([rm]\d+)\s*$', part.strip())
        src, ann = (m.group(1), m.group(2)) if m else (part.strip(), None)
        node = ast.parse(src, mode='eval').body
        calls.append({'name': ast.unparse(node.func),
                      'args': {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}})
        shown.append(ann or 'ok')
    return calls, shown


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: prompt_messages (verbatim)
def prompt_messages(task, form):
    """What a small task shows the model before its first turn, the system text aside, from the task file alone:
    [[role, text]] (the recovery opening, each history turn's markup and its tool results, the instruction). Images
    are left out (grey stand-ins whose sizes follow from the calls in the text). test_e7.py checks it equals the
    episode's messages; sft_data.py keeps no SFT example whose prompt equals a test task's."""
    out = []
    if task.get('history'):
        out.append(['user', RECOVERY_OPENING])
        if form == 'code':
            for h in task['history']:
                out.append(['assistant', render_calls([{'name': 'python', 'args': {'code': h['cell']}}])])
                out.append(['tool', h['result']])
        else:
            for hx in task['history_xml']:
                calls, shown = history_xml_calls(hx)
                out.append(['assistant', render_calls(calls)])
                out += [['tool', t] for t in shown[:-1] + [hx['result']]]
    out.append(['user', task['instruction']])
    return out


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: prompt_key (verbatim)
def prompt_key(task, form):
    return json.dumps(prompt_messages(task, form), ensure_ascii=False)


# ------------------------------------------------------------------------------------------------ scripted solver
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: Given (verbatim)
class Given:
    """A number the task states (its instruction or history): environment text, not an oracle choice."""

    def __init__(self, v, where):
        self.v, self.where = v, where

    def code(self):
        return repr(self.v)


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: shown (verbatim)
def shown(x):
    """A number as a tool result prints it (server.fmt, 4 significant digits): what the XML form can copy."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return x
    return float(sfmt(float(x)))


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: delta_calls (verbatim)
def delta_calls(slot, v):
    """A face delta as one call. The server bounds the SUMMED edit of a feature since the start or fit (eye_width
    +-2.46, eye_height +-1.8 mm, ...); make_tasks.py (fix of 12 Nov) keeps every task's deltas inside that bound
    (splitting a delta into several calls would not get past it)."""
    return [Call(slot, {'delta_mm': Given(v, 'task')})]


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: small_plan (verbatim)
def small_plan(task):
    """The scripted solver of one small task: one step (code: one cell; XML: split by xml_turns), then submit. The
    families varied by the amendment of 12 Nov (M4: fit_from_result, hair_relative, read_state, recovery/
    stale_result) read the values their instruction or history states from the task's 'params' (make_tasks.py)."""
    fam, chk, p = task['family'], task['check'], task.get('params') or {}
    slots = [c for c in chk if 'slot' in c]
    if fam == 'face_delta' or (fam == 'recovery' and task.get('kind') == 'fix_traceback'):
        return [[x for c in slots for x in delta_calls(c['slot'], c['equals'])]]
    if fam == 'fit_from_result':
        return [[Call('render', {'views': [f'match:{x}' for x in p['refs']], 'tier': p['tier']}, assign='r'),
                 Call('measure.compare_shape', {'refs': list(p['refs']), 'renders': Ref('r')}, assign='s'),
                 Call('face.fit_measured', splat=Ref('s', 'fit_args'))]]
    if fam == 'hair_relative':
        return [[Call('hair.grow_style', {'style': p['style']}),
                 Call('render', {'views': ['front'], 'tier': p['tier']}, assign='r'),
                 Call('measure.hair', {'image': Ref('r', 0)}, assign='h'),
                 Call('hair.cut_below', {'below_chin_mm': Expr('-', Ref('h', 'below_chin_mm'), Given(p['n'], 'task'))})]]
    if fam == 'partial_update':
        c = slots[0]
        return [[Call(c['slot'], {c['field']: Given(c['equals'], 'task')})]]
    if fam == 'read_state':
        kw = {f: Ref('c', f) for f in p['copy']}
        kw.update({f: Given(v, 'task') for f, v in p['set'].items()})
        return [[Call('doc.get', {'call': f"{p['source']}.set_colour"}, assign='c'),
                 Call(f"{p['target']}.set_colour", kw)]]
    if fam == 'recovery' and task.get('kind') == 'undo_replace':
        c = slots[0]
        return [[Call('doc.undo', {'cells': Lit(1, 'api default: doc.undo.cells')})] + delta_calls(c['slot'],
                                                                                                c['equals'])]
    if fam == 'recovery' and task.get('kind') == 'stale_result':
        return [delta_calls(f"face.adjust_{p['feature']}", p['delta']) + [
            Call('render', {'views': [p['view']], 'tier': p['tier']}, assign='r'),
            Call('measure.hair', {'image': Ref('r', 0)}, assign='h'),
            Call('hair.cut_below', {'below_chin_mm': Expr('-', Ref('h', 'below_chin_mm'), Given(p['n'], 'task'))})]]
    raise ValueError(f'no solver for {fam} {task.get("kind")}')


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: _reads (verbatim)
def _reads(c):
    return {r.var for v in list(c.kw.values()) + [c.splat] for r in CF._refs(v)}


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: xml_turns (verbatim)
def xml_turns(plan):
    """The XML twin of a plan: each step's calls in order, a new turn wherever a call reads a result made earlier in
    the same turn (ids and values are known only after the turn runs)."""
    turns = []
    for i, step in enumerate(plan):
        cur, assigned = [], set()
        for c in step:
            if _reads(c) & assigned:
                turns.append({'step': i, 'calls': cur})
                cur, assigned = [], set()
            cur.append(c)
            if c.assign:
                assigned.add(c.assign)
        if cur:
            turns.append({'step': i, 'calls': cur})
    return turns


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: ResultId (verbatim)
class ResultId(Ref):
    """The XML form's id of a measure result (fit_measured(result="m<n>")): a Ref with no path."""


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: misspell_call (verbatim)
def misspell_call(c):
    """The call with its first argument name misspelt (cell_formatter._misspell); fit_measured's result= (the XML
    form of a splat) becomes results=."""
    if c.splat is not None:
        return Call(c.name, {'results': ResultId(c.splat.var)}, c.assign)
    k = next(iter(c.kw))
    return Call(c.name, {(CF._misspell(k) if j == k else j): v for j, v in c.kw.items()}, c.assign)


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: NearestChoice (verbatim)
class NearestChoice(random.Random):
    """cell_formatter.inject_fault's rng: picks the candidate step nearest the episode's pre-registered fault_cell
    (ties: the earlier); every other choice is the seeded draw."""

    def __init__(self, target, seed):
        super().__init__(seed)
        self.target = target

    def choice(self, seq):
        seq = list(seq)
        if seq and isinstance(seq[0], int) and not isinstance(seq[0], bool):
            return min(seq, key=lambda i: (abs(i - self.target), i))
        if seq and isinstance(seq[0], tuple) and isinstance(seq[0][0], int):
            return min(seq, key=lambda c: (abs(c[0] - self.target), c[0]))
        return super().choice(seq)


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: code_fault_steps (verbatim)
def code_fault_steps(plan, kind):
    """The plan steps where cell_formatter.inject_fault can place a typo_key or stale fault (its own candidate rule,
    read from its helpers)."""
    if kind == 'typo_key':
        before = [{c.assign for s in plan[:i] for c in s if c.assign} for i in range(len(plan))]
        return sorted({i for i, s in enumerate(plan) if any(r.var in before[i] for r in CF._key_refs(s))})
    if kind == 'stale':
        return sorted({i for i, s in enumerate(plan[:-1]) if any(c.is_act() for c in s) and
                       [r for r in CF._key_refs(plan[i + 1]) if r.var in CF._made_in(s)]})
    return []


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: _xml_typo_candidates (verbatim)
def _xml_typo_candidates(turns):
    firsts = [t for t in range(len(turns)) if turns[t]['step'] >= 1 and turns[t - 1]['step'] != turns[t]['step']]
    cands = []
    for t in firsts:
        earlier = {c.assign for x in turns[:t] for c in x['calls'] if c.assign}
        if any(r.var in earlier and r.path and isinstance(r.path[-1], str)
               for c in turns[t]['calls'] for v in list(c.kw.values()) + [c.splat] for r in CF._refs(v)) and \
                any(c.kw or c.splat is not None for c in turns[t]['calls']):
            cands.append(t)
    return cands


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: _xml_stale_candidates (verbatim)
def _xml_stale_candidates(turns):
    cands = []
    for t in range(len(turns) - 1):
        ids = {c.assign for c in turns[t]['calls'] if c.assign and (c.name == 'render' or c.name.startswith('measure.'))}
        act = any(c.is_act() for c in turns[t]['calls'])
        reader = [c for c in turns[t + 1]['calls'] if any(
            r.var in ids and (not r.path or isinstance(r.path[-1], int) or c.splat is r)
            for v in list(c.kw.values()) + [c.splat] for r in CF._refs(v))]
        if act and reader:
            cands.append((t, reader[0]))
    return cands


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: xml_fault_steps (verbatim)
def xml_fault_steps(plan, kind):
    """The plan steps where inject_fault_xml can place a typo_key or stale fault."""
    turns = xml_turns(plan)
    if kind == 'typo_key':
        return sorted({turns[t]['step'] for t in _xml_typo_candidates(turns)})
    if kind == 'stale':
        return sorted({turns[t]['step'] for t, _ in _xml_stale_candidates(turns)})
    return []


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: common_fault_step (verbatim)
def common_fault_step(plan, kind, fault_cell):
    """Amendment of 12 Nov (S5): the step both forms place a typo_key or stale fault at = the step nearest the
    episode's fault_cell (ties: the earlier) among the steps where BOTH forms can place it; None when there is no
    common step (then each form keeps its own nearest candidate, and the record says so)."""
    common = sorted(set(code_fault_steps(plan, kind)) & set(xml_fault_steps(plan, kind)))
    return min(common, key=lambda i: (abs(i - fault_cell), i)) if common else None


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: inject_fault_xml (verbatim)
def inject_fault_xml(plan, kind, fault_cell, evidence, seed):
    """The XML twin of cell_formatter.inject_fault on xml_turns(plan). Returns (items, spec); items are turns
    {'step', 'calls', 'fault'}. A Python KeyError cannot occur in the XML form, so:
      typo_key  the first turn of a step that reads an earlier step's result, with its first call's first argument
                name misspelt -> refused, nothing changes -> the right turn (fault turns [t]);
      stale     a turn with an act call whose NEXT turn names an id (image or result) made in it, plus that next
                turn's first call with a misspelt argument name -> the turn is rolled back, its ids are stale -> the
                next turn is refused ("no longer current") -> both turns again (fault turns [t, t+1]); copied numbers
                carry no stamp, so only id reads qualify;
      undo      as the code form (cell_formatter's choice and placement rule): the step with the flipped value,
                then doc.undo(cells=1), then the clean step (fault turns = the flipped step's turns).
    The candidate whose step is nearest the episode's fault_cell is taken (ties: the earlier)."""
    turns = xml_turns(plan)
    clean = [dict(t, fault=False) for t in turns]

    def nearest(cands):
        return min(cands, key=lambda t: (abs(turns[t]['step'] - fault_cell), t))
    if kind == 'typo_key':
        cands = _xml_typo_candidates(turns)
        if cands:
            t = nearest(cands)
            calls = list(turns[t]['calls'])
            j = next(j for j, c in enumerate(calls) if c.kw or c.splat is not None)
            calls[j] = misspell_call(calls[j])
            return (clean[:t] + [{'step': turns[t]['step'], 'calls': calls, 'fault': True}] + clean[t:],
                    {'kind': 'typo_key', 'turn': t, 'step': turns[t]['step'], 'fault_cells': [t], 'placed': True})
    if kind == 'stale':
        cands = _xml_stale_candidates(turns)
        if cands:
            t, c = min(cands, key=lambda x: (abs(turns[x[0]]['step'] - fault_cell), x[0]))
            faulty = {'step': turns[t]['step'], 'calls': list(turns[t]['calls']) + [misspell_call(c)], 'fault': True}
            refused = dict(clean[t + 1], fault=True)
            return (clean[:t] + [faulty, refused, clean[t]] + clean[t + 1:],
                    {'kind': 'stale', 'turn': t, 'step': turns[t]['step'], 'fault_cells': [t, t + 1], 'placed': True})
    if kind == 'undo':
        _, spec = CF.inject_fault(plan, 'undo', NearestChoice(fault_cell, seed), evidence)
        if spec.get('placed', True) and 'step' in spec:
            i = spec['step']
            ev = next(e for e in evidence[i] if e.call == spec['call'] and e.arg == spec['arg'])
            hit = next(c for c in plan[i] if c.name == ev.call and ev.arg in c.kw)
            wrong = CF._wrong_value(ev.call, hit.kw[ev.arg], ev)
            flipped = [Call(c.name, {k: (wrong if (c is hit and k == ev.arg) else v) for k, v in c.kw.items()},
                            c.assign, c.splat, c.show) for c in plan[i]]
            ft = [dict(x, step=i, fault=True) for x in xml_turns([flipped])]
            pre = [x for x in clean if x['step'] < i]
            post = [x for x in clean if x['step'] >= i]
            undo = {'step': i, 'calls': [Call('doc.undo', {'cells': Lit(1, 'api default: doc.undo.cells')})],
                    'fault': False}
            return (pre + ft + [undo] + post,
                    dict(spec, turn=len(pre), fault_cells=list(range(len(pre), len(pre) + len(ft))), placed=True))
        return clean, dict(spec, placed=False)
    return clean, ({'kind': kind, 'placed': False} if kind else None)


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: Script (verbatim)
class Script:
    """A scripted solver's turns for one episode in one form: code cells, or XML turns whose Refs are resolved
    against what the episode's earlier turns returned (ids, and numbers as the results print them), then submit.
    Items: {'code'} | {'calls'} | {'submit'}, each with 'fault' (loss-masked in SFT)."""

    def __init__(self, form, items):
        self.form, self.items, self.i, self.env, self.cur = form, items, 0, {}, None

    @classmethod
    def from_plan(cls, form, plan, items_code=None, items_xml=None):
        if form == 'code':
            items = items_code if items_code is not None else [{'code': CF.format_cell(s), 'fault': False}
                                                              for s in plan]
        else:
            items = items_xml if items_xml is not None else [dict(t, fault=False) for t in xml_turns(plan)]
        return cls(form, list(items) + [{'submit': True, 'fault': False}])

    def done(self):
        return self.i >= len(self.items)

    def peek_fault(self):
        return bool(self.items[self.i].get('fault')) if not self.done() else False

    def emit(self, ep):
        it = self.items[self.i]
        self.i += 1
        self.cur = it
        if it.get('submit'):
            return render_calls([{'name': 'submit', 'args': {}}])
        if self.form == 'code':
            return render_calls([{'name': 'python', 'args': {'code': it['code']}}])
        pred = self._predict(it['calls'], ep)
        return render_calls([self.xml_call(c, pred) for c in it['calls']])

    def _predict(self, calls, ep):
        """Ids the turn's own renders and measures will get (a stale fault's extra call names them)."""
        env, nr, nm = dict(self.env), ep.srv.n_render, ep.h.n_meas
        for c in calls:
            if c.assign and c.name == 'render':
                n = len(c.kw.get('views', ['front']))
                env[c.assign] = {'kind': 'images', 'ids': [f'r{nr + j + 1}' for j in range(n)]}
                nr += n
            elif c.assign and c.name.startswith('measure.'):
                nm += 1
                env[c.assign] = {'kind': 'result', 'id': f'm{nm}', 'value': {}}
        return env

    def bind(self, ep):
        if self.form != 'xml' or not self.cur or 'calls' not in self.cur:
            return
        for c, res in zip(self.cur['calls'], ep.last_outs):
            if c.assign and res.get('_value') is not None and res.get('ok'):
                self.env[c.assign] = res['_value']

    def resolve(self, v, env):
        if isinstance(v, (Given, Lit)):
            return v.v
        if isinstance(v, ResultId):
            return env[v.var]['id']
        if isinstance(v, Ref):
            b = env[v.var]
            if b['kind'] == 'images':
                x = b['ids']
            elif b['kind'] == 'result':
                x = b['value']
            else:
                x = b['value']
            for p in v.path:
                x = x[p]
            return shown(x)
        if isinstance(v, Expr):
            a, b = self.resolve(v.a, env), self.resolve(v.b, env)
            if isinstance(a, str) or isinstance(b, str):
                return str(a) + str(b) if v.op == '+' else None
            val = {'+': a + b, '-': a - b, '*': a * b, '/': (a / b if b else None)}[v.op]
            return shown(val)
        if isinstance(v, (list, tuple)):
            return [self.resolve(x, env) for x in v]
        return v

    def xml_call(self, c, env):
        """A plan call with its values resolved; a value whose result is missing (a stub's earlier turn failed) is
        written as "undefined", which the server refuses, as it would a model's mistake."""
        args = {}
        for k, v in c.kw.items():
            try:
                args[k] = self.resolve(v, env)
            except (KeyError, IndexError, TypeError):
                args[k] = 'undefined'
        if c.splat is not None:                       # S8: fit_measured(result="m<n>"), expanded by the harness
            args['result'] = (env.get(c.splat.var) or {}).get('id', 'undefined')
        return {'name': c.name, 'args': args}


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: oracle_plan (adapted: imports Episode from r2/drive.py at call time)
def oracle_plan(world, age, budget=BUDGET):
    """The v3 oracle plan of a full episode (e7 episodes 'oracle' text): S0 start_from + compare_shape on two P2
    matched views; S1 fit_measured(**s["fit_args"]) (no per-feature check after a fit), the reference's hair measure
    and the find() ranking by its length and curl classes; S2 the top style in the reference's colour, a P1 check;
    S3 the colour corrected by the measured difference, a cut to the reference's length when the render's ends are
    more than 2 repeat sds below it, a P1 check. Decisions on S3 read a privileged probe run of S0-S2 on a fork of the
    world (same seeds, so the episode reads the same numbers). Returns (plan, env, evidence) for inject_fault."""
    S0 = [Call('face.start_from', {}),
          Call('render', {'views': ['match:ref1', 'match:ref3'], 'tier': 'P2'}, assign='r0', show=True),
          Call('measure.compare_shape', {'refs': ['ref1', 'ref3'], 'renders': Ref('r0')}, assign='s')]
    S1 = [Call('face.fit_measured', splat=Ref('s', 'fit_args')),
          Call('measure.hair', {'image': 'ref1'}, assign='ht'),
          Call('find', {'kind': 'hair_style', 'query': Expr('+', Ref('ht', 'length_class'),
                                                            Expr('+', ' ', Ref('ht', 'curl_class')))}, assign='f')]
    S2 = [Call('hair.grow_style', {'style': Ref('f', 0, 0)}),
          Call('hair.set_colour', {'melanin': Ref('ht', 'melanin'), 'redness': Ref('ht', 'redness')}),
          Call('render', {'views': ['match:ref1'], 'tier': 'P1'}, assign='r2', show=True),
          Call('measure.hair', {'image': Ref('r2', 0)}, assign='h')]
    from .drive import Episode     # r2: drive imports this module, so the probe's Episode is imported at call time
    probe = Episode('xml', world.fork(), 'probe', 'probe', budget=budget)
    try:
        sc = Script.from_plan('xml', [S0, S1, S2])
        while not sc.done() and not sc.items[sc.i].get('submit'):
            probe.act(sc.emit(probe), role='probe')
            sc.bind(probe)
            if not probe.turn_log[-1]['committed']:
                raise RuntimeError('the oracle probe was refused: ' + probe.turn_log[-1]['calls'][-1]['result']['text'])
        ht, h = sc.env['ht']['value'], sc.env['h']['value']
    finally:
        probe.close()
    sd = world.repeat_sd('measure.hair', 'below_chin_mm', 'P1')
    cut = h['below_chin_mm'] - ht['below_chin_mm'] > 2 * sd
    S3 = [Call('hair.set_colour', {'melanin': Expr('+', Ref('ht', 'melanin'), Expr('-', Ref('ht', 'melanin'),
                                                                               Ref('h', 'melanin'))),
                                   'redness': Expr('+', Ref('ht', 'redness'), Expr('-', Ref('ht', 'redness'),
                                                                               Ref('h', 'redness')))})]
    if cut:
        S3.append(Call('hair.cut_below', {'below_chin_mm': Ref('ht', 'below_chin_mm')}))
    S3 += [Call('render', {'views': ['match:ref1'], 'tier': 'P1'}, assign='r3', show=True),
           Call('measure.hair', {'image': Ref('r3', 0)}, assign='h3')]
    env = {f'{v}["{k}"]': float(d[k]) for v, d in (('ht', ht), ('h', h)) for k in ('below_chin_mm', 'melanin')}
    evid = []
    if cut:
        evid.append(CF.Evidence('hair.cut_below', 'below_chin_mm', S3[-1], 'below_chin_mm', Ref('ht', 'below_chin_mm'),
                                Ref('h', 'below_chin_mm'), env, sd))
    evid.append(CF.Evidence('hair.set_colour', 'melanin', S3[-1], 'melanin', Ref('ht', 'melanin'), Ref('h', 'melanin'),
                            env, world.repeat_sd('measure.hair', 'melanin', 'P1')))
    return [S0, S1, S2, S3], {'ht': ht, 'h': h, 'cut': cut, 'env': env}, {3: evid}


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: full_script (verbatim)
def full_script(form, spec, world, fault=None, seed=0):
    """(script, info): the oracle's turns of one full episode in one form, with the fault (kind, fault_cell) injected
    as pre-registered; info: the fault spec, the plan's privileged numbers and the prefix length (the turns up to the
    last fault turn, or fault_cell clean turns when the fault cannot be placed)."""
    plan, probe, evidence = oracle_plan(world, world.age, spec.get('budget', BUDGET))
    kind, fc = (fault or (None, None))
    target, common = fc, None
    if kind in ('typo_key', 'stale'):                  # S5: both forms place it at the same plan step
        common = common_fault_step(plan, kind, fc)
        target = fc if common is None else common
    if form == 'code':
        if kind:
            cells, fspec = CF.inject_fault(plan, kind, NearestChoice(target, seed), evidence)
            fspec = dict(fspec or {'kind': kind}, placed=bool(fspec) and fspec.get('placed', True))
        else:
            cells, fspec = [CF.format_cell(s) for s in plan], None
        fcells = set((fspec or {}).get('fault_cells', [])) if (fspec or {}).get('placed') else set()
        items = [{'code': c, 'fault': j in fcells} for j, c in enumerate(cells)]
        sc = Script('code', items + [{'submit': True, 'fault': False}])
    else:
        items, fspec = inject_fault_xml(plan, kind, target, evidence, seed) if kind else \
            ([dict(t, fault=False) for t in xml_turns(plan)], None)
        sc = Script('xml', list(items) + [{'submit': True, 'fault': False}])
    if fspec is not None:
        fspec = dict(fspec, fault_cell=fc, common_step=common)
    if fspec and fspec.get('placed'):
        prefix = max(fspec['fault_cells']) + 1
    else:
        steps = [it.get('step', j) for j, it in enumerate(sc.items[:-1])]
        prefix = sum(1 for s in steps if s < min(fc or 0, 3))
    info = {'fault': fspec, 'prefix': prefix, 'cut': probe['cut'], 'plan_steps': len(plan),
            'oracle_numbers': probe['env'], 'n_items': len(sc.items)}
    return sc, info


# ------------------------------------------------------------------------------------------------ tokens
# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: count_images (verbatim)
def count_images(messages):
    return sum(1 for m in messages if isinstance(m.get('content'), list) for x in m['content'] if x.get('type') == 'image')


# r2-copy: e7/run_e7.py sha256 530512a9aa40a5fe2d96a2b131f4eb2b2b04372f3dd3555ff6a33a4d5a482c17 :: local_tokens (verbatim)
def local_tokens(messages, add_generation_prompt=True):
    """Tokens of the messages as the chat template renders them (images at their smart_resize counts)."""
    text = ME.render([dict(m, content=[dict(x) if x.get('type') != 'image' else {'type': 'image'} for x in m['content']])
                      if isinstance(m.get('content'), list) else m for m in messages], None)
    if add_generation_prompt:
        text += '<|im_start|>assistant\n<think></think>'
    sizes = [x['size'] for m in messages if isinstance(m.get('content'), list) for x in m['content']
             if x.get('type') == 'image']
    n = ME.ntok(text)
    return n - len(sizes) + sum(ME.image_tokens(w, h) for w, h in sizes)


INP.e7_guard('r2.plans')
