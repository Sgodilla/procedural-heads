"""oracle_r2's port to the step API (package R2h-a): a STAND-IN for stream G's runner/episode.py step API
(r1_codeact/session_protocol.py: begin / next_request / act_model / finish) until it lands, over any cell runner.

    ep = StepEpisode(runner, task_content)       # runner.run(code) -> {'text', 'images', 'ok'}; runner.submit() -> same
    rec, info = run_oracle(OraclePolicy(task_content), ep)

The messages are e7's shapes, as r2/drive.py Episode.act builds them: system = plans.SYSTEM['code']; the user turn is
the task content (text, or a list of a text item and image items with 'size'); each model turn appends the assistant
raw text, then one tool message per call outcome, whose content is the text, or [text item, image items with 'size']
when the cell showed images. The record's token count is plans.local_tokens over the final messages.
Stops, in e7's order: the turn cap before a request; after a turn: submitted, then no tool call.

What a record may be kept for (fix round 1, review MUST 1 and SHOULD 7):
  submit_ok      the submit's own result (a guard refusal or failed rebuild is ok False); the policy is told, and a
                 refused submit is 'oracle_failed'.
  kept_if_frozen status 'done' and submit_ok and c13_ok (and validity(rec) when a validity check is passed in: the
                 hook for reward_v2.validity once stream G / P25 give the record its rebuild fields).
  kept           kept_if_frozen, and only in frozen mode with tables that are not stand-ins. Any other record is
                 stamped not_for_training at the source.
"""
import copy
import time

from .plans import SYSTEM, parse_calls, strip_end, parses, local_tokens
from . import oracle_r2 as O

MAX_TOKENS = 4096


class StepEpisode:
    def __init__(self, runner, task_content, system=None, turn_cap=O.TURN_CAP_FULL, max_tokens=MAX_TOKENS):
        self.runner, self.turn_cap, self.max_tokens = runner, int(turn_cap), int(max_tokens)
        self.messages = [{'role': 'system', 'content': SYSTEM['code'] if system is None else system},
                         {'role': 'user', 'content': copy.deepcopy(task_content)}]
        self.turns, self.cells, self.stop, self.submitted, self.submit_ok = [], [], None, False, None
        self.n_model_turns, self.t0, self.wall_s, self.begun = 0, None, 0.0, False

    @property
    def done(self):
        return self.stop is not None

    def begin(self):
        if self.begun:
            raise RuntimeError('begin() twice')
        self.begun, self.t0 = True, time.time()

    def next_request(self):
        if not self.begun:
            raise RuntimeError('next_request() before begin()')
        if self.done:
            return None
        if self.n_model_turns >= self.turn_cap:
            self.stop = 'turn cap'
            return None
        return {'messages': copy.deepcopy(self.messages), 'max_tokens': self.max_tokens, 'stop': ['<|im_end|>'],
                'n_prompt_tokens': None}

    def act_model(self, raw, usage=None):
        if self.done:
            raise RuntimeError('act_model() after the episode stopped')
        k = len(self.turns)
        raw = strip_end(raw)
        calls, problems, attempted = parse_calls(raw)
        rec = {'attempted': attempted, 'committed': None, 'calls': [], 'cells': [], 'problems': problems}
        outs = []
        if problems:
            outs.append(({'name': '(markup)', 'args': {}},
                         {'text': 'error: the tool call markup could not be read: ' + '; '.join(problems)[:600],
                          'images': [], 'ok': False}))
        else:
            for c in calls:
                if c['name'] == 'submit':
                    r = self.runner.submit()
                    self.submitted, self.submit_ok = True, bool(r['ok'])
                    outs.append((c, r))
                    break
                if c['name'] != 'python' or set(c['args']) != {'code'}:
                    r = {'text': f'error: the tools are python(code) and submit(); got {c["name"][:40]}', 'images': [],
                         'ok': False}
                    rec['cells'].append({'parse': False, 'run': False, 'why': 'not a python(code) call'})
                else:
                    ok_parse = parses(c['args']['code'])
                    r = self.runner.run(c['args']['code'])
                    rec['cells'].append({'parse': ok_parse, 'run': bool(ok_parse and r['ok']),
                                         'why': '' if r['ok'] else 'cell failed'})
                outs.append((c, r))
        rec['committed'] = all(x['run'] for x in rec['cells']) if rec['cells'] else None
        self.messages.append({'role': 'assistant', 'content': raw})
        for j, (c, r) in enumerate(outs):
            content = r['text'] if not r['images'] else \
                [{'type': 'text', 'text': r['text']}] + [{'type': 'image', 'size': list(im['size'])}
                                                         for im in r['images']]
            self.messages.append({'role': 'tool', 'tool_call_id': f'call_{k}_{j}', 'content': content})
        rec['calls'] = [{'name': c['name'], 'args': c['args'], 'result': {'text': r['text'], 'ok': r['ok'],
                                                                          'images': [list(im['size'])
                                                                                     for im in r['images']]}}
                        for c, r in outs]
        self.turns.append(rec)
        self.n_model_turns += 1
        self.cells += [dict(x, turn=k) for x in rec['cells']]
        if self.submitted:
            self.stop = 'submitted'
        elif not attempted:
            self.stop = 'no tool call'
        return rec

    def finish(self):
        self.wall_s = time.time() - self.t0 if self.t0 else 0.0
        if self.stop is None:
            self.stop = 'not stopped'
        tok = O.c13(self.messages)
        return {'stop': self.stop, 'submitted': self.submitted, 'submit_ok': self.submit_ok, 'turns': len(self.turns),
                'cells': list(self.cells), 'cells_failed': sum(1 for c in self.cells if not c['run']),
                'wall_s': round(self.wall_s, 2), 'messages': self.messages, **tok}


def last_result(rec):
    """{'ok', 'text'} of a turn's last tool result (what the oracle reads next)."""
    if not rec['calls']:
        return {'ok': False, 'text': ''}
    r = rec['calls'][-1]['result']
    return {'ok': bool(r['ok']) and rec['committed'] is not False, 'text': r['text']}


def stamp(rec, info, validity=None, counter=None, stratum=None, export=None):
    """The keep decision (module note). counter: a C13Counter (wired in when given, with the record recounted as
    exported: export(rec) -> messages, default the record's own messages)."""
    ok = info['status'] == 'done' and bool(rec['submitted']) and rec.get('submit_ok') is True and bool(rec['c13_ok'])
    rec['validity'] = None
    if validity is not None:
        v = validity(rec)
        rec['validity'] = v
        ok = ok and v is True
    if counter is not None and ok:
        keep, n = counter.add_record(stratum, export(rec) if export else rec['messages'])
        rec['n_tokens_exported'] = n
        ok = ok and keep
    rec['kept_if_frozen'] = ok
    trusted = bool(info.get('frozen')) and not info.get('tables_standin', True)
    rec['kept'] = ok and trusted
    if not trusted:
        rec['not_for_training'] = True
    rec['n_retries'] = info.get('n_retries', 0)
    return rec


def run_oracle(policy, ep, validity=None, counter=None, stratum=None, export=None):
    """Drive one episode with the oracle as the model. Returns (record, policy.info())."""
    if counter is not None and stratum in counter.latched:
        raise RuntimeError(f'C13: stratum {stratum!r} is stopped')
    ep.begin()
    last = None
    while not ep.done:
        req = ep.next_request()
        if req is None:
            break
        raw = policy.next_turn(last)
        if raw is None:
            break
        last = last_result(ep.act_model(raw))
    policy.close(last, ep.stop)
    rec = ep.finish()
    info = policy.info()
    rec['oracle_status'] = info['status']
    rec['oracle'] = info['oracle']
    return stamp(rec, info, validity, counter, stratum, export), info


def run_small(task, ep, frozen=None):
    """One R3a small task: the solver's cells, then submit. 'done' needs every cell run and the submit accepted.
    Outside frozen mode the record is stamped not_for_training at the source."""
    frozen = O.frozen_mode() if frozen is None else bool(frozen)
    cells, info = O.small_cells(task)
    ep.begin()
    for code in cells:
        if ep.next_request() is None:
            break
        ep.act_model(O.render_calls([{'name': 'python', 'args': {'code': code}}]))
    if not ep.done and ep.next_request() is not None:
        ep.act_model(O.render_calls([{'name': 'submit', 'args': {}}]))
    rec = ep.finish()
    rec['undo_kind'] = info['undo_kind']
    rec['oracle_status'] = 'done' if (rec['cells_failed'] == 0 and rec['submitted'] and rec['submit_ok'] is True
                                      and len(rec['cells']) == len(cells)) else 'oracle_failed'
    rec['kept_if_frozen'] = rec['oracle_status'] == 'done' and rec['c13_ok']
    rec['kept'] = rec['kept_if_frozen'] and frozen
    if not frozen:
        rec['not_for_training'] = True
    return rec
