"""The rollout pump: the CodeAct turn loop shared by RL and evaluation (R3 launcher package L1b).

Moved here from trl_codeact.CodeActRollout (TS13): the window loop (_run_window), the sampling parameters
(_sampling), sampling_record and the Expander. RL (trl_codeact.CodeActRollout) drives it now; R3's evaluation driver
drives it later with a plain vLLM engine and merged weights, so evaluation and RL share one turn loop, one set of
stops, one sampler and one record. The module imports no TRL, vLLM or torch (cuda_memory_peak imports torch when the
box calls it).

What the pump owns, per turn of the attempts in one window (r1.max_open episodes open at once):
  - the engine requests: each active episode's prompt (codeact_episode.CodeActEpisode.prompt), temperature-only
    sampling with every field explicit and one seed per turn (sampling_params; check 2 reads sampling_record);
  - a pre-check of each request against the engine's image limit (one limit for engine and episode, IMAGE_LIMIT;
    ruling Q2, 15 Nov 15:16): a request the engine would refuse is never sent, and fails only its own attempt;
  - per-attempt failure isolation: when a batched generate raises anyway, each of its requests is sent again
    alone. A request that fails alone fails only its attempt (error 'request: ...'; the trainer then gives it N2's
    placeholder and drops its group), provided a fixed one-token canary prompt is served right after it. If the
    canary fails too, or every request of a call of two or more fails alone (R2_RULINGS Q4: "two or more requests
    that all fail alone"; some failing alone and some served is the mixed case, each failure isolated), the engine
    failed: EngineFailure, a crash, never a planned stop (the window's open sessions are closed before it propagates);
  - the attempt's own time (must 1; rulings 15 Nov 04:46 ruling 1 and 15:16 Q3 (a)-(e)): the full wall time of every
    generation call it took part in (a failed call and its own retry included) plus its own tool steps, each timed
    inside the worker that runs it. Time queued for a worker, waiting on other attempts or windows, the session's
    start and the scoring are excluded (codeact_episode.WALL_BASIS). The wall cap, validity's wall clause and the
    record read it; the real time is recorded beside it (elapsed_s), with the failed calls charged (count, seconds);
  - a prefix-cache reset after every weight swap (an RL weight sync, an evaluation checkpoint load), so no update or
    arm reuses another's KV (risk 5). It raises when the engine reports it could not reset.

BOX_PRE_RUN lists the box pre-run item this module owns: image_limit_probe, which checks the engine's image limit,
its per-image token counts at the real render sizes and its peak memory, before step 1.
"""
import concurrent.futures as cf
import time
import traceback

import chat as C
import codeact_episode as CE

# One image limit for engine and episode: E7's registered cap (e7_design.json amendment M2,
# 12 Nov: 32,000 tokens / 64 tokens for the smallest image = 500, rounded up). It feeds trl_codeact.VLLM_EXTRA, the
# dry harness and the stub engine; a trainer whose episode cap differs from it or from its engine's limit refuses to
# start. A lower cap is a change to E7's registered value, made here for both, never a silent lowering.
IMAGE_LIMIT = CE.CAPS['image_limit']
# The engine's image limit per prompt as it was built ({'image': n}): stamped on the engine object by trl_codeact's
# patched LLM constructor (the kwargs it passed to vLLM) and by the laptop stub (stubs.StubLLM).
LIMIT_ATTR = 'r1_limit_mm_per_prompt'
WALL_BASIS = CE.WALL_BASIS

# temperature-only sampling: the values every request must carry (top_k: 0 and -1 both mean off in vLLM)
SAMPLING_OFF = {'top_p': 1.0, 'min_p': 0.0, 'repetition_penalty': 1.0, 'presence_penalty': 0.0,
                'frequency_penalty': 0.0}
TOP_K_OFF = (0, -1)
CANARY_SEED = 20261115          # the canary's fixed seed (its one token is never recorded or trained on)

# api.json render_tiers (W x H): P0 and P1 384 x 512, P2 768 x 1024. MIN_IMAGE is E7's probe size: smart_resize lifts
# 64 x 64 to 256 x 256, 64 tokens, the smallest image LFM3 sees.
RENDER_TIERS = {'P1': (384, 512), 'P2': (768, 1024)}
MIN_IMAGE = (64, 64)

# The box pre-run item this module owns. The launcher runs it on the box after the trainer (and its colocated engine)
# is built and before step 1, and keeps the returned record with the run. A failure stops the run for the
# coordinator's ruling.
BOX_PRE_RUN = (
    {'id': 'image_limit_probe',
     'ruling': 'Q2 (15 Nov 2026, 15:16); L1b\'s two-probe wording, approved with the coordinator\'s additions '
               '(after 15:20)',
     'run': 'rollout_pump.image_limit_probe(trainer.vllm_generation.llm, vllm.SamplingParams, the tokenizer, '
            '<|im_end|>, text_messages, renders, memory_peak=rollout_pump.cuda_memory_peak) on the colocated engine '
            'as the run builds it (its 0.25 memory share)',
     'inputs': ['text_messages: the longest real prompt text, rollout_pump.text_only of a real full episode at the '
                'turn cap (the system prompt with the api text, the task, a full history)',
                'renders: one real render per tier, P1 384 x 512 and P2 768 x 1024 (each sent as distinct JPEG q90 '
                'copies, the episode\'s codec)'],
     'what': ['(a) limit: E7\'s 512/513 probe with minimum-size images (64 tokens each): 512 served, with the local '
              'token count in all and per image; 513 refused by the image limit (the 513-image prompt fits '
              'max_model_len, so length cannot be the reason)',
              '(b) real size, per render tier separately: as many renders as fit tokens_cap beside the longest real '
              'prompt text, max_tokens = max_new_tokens. Served, with the served prompt tokens equal to the local '
              'count, and every image\'s served token run equal to its local smart_resize count (a codec or resize '
              'gap, D9, shows per image, not only in the total). The peak memory is recorded: this is the engine\'s '
              'memory test at its share',
              'the record keeps the computed image ceiling per render tier (about 160 at P1 and 40 at P2 with text) '
              'and says that the 512 limit is a backstop binding only on minimum-size images, and that the token cap '
              'is what binds in practice'],
     'on_failure': 'the run stops for the coordinator\'s ruling; no silent lowering (a lower cap changes E7\'s '
                   'registered value, for engine and episode both)'},
)


class PlannedStop(Exception):
    """A stop the run plans for, not a crash (must 2; rulings 15 Nov 04:46 ruling 2 and 15:16 Q5): raised after the
    round's records are written and before its update. L1a's job wrapper catches it, writes the stop record (kind
    'planned') and ends the run with the records kept. Not a RuntimeError, so a crash handler never takes it.
    round, groups and dropped default to None, None and () (L1b review NIT 7, L1a 16 Nov): a subclass that sets none
    of them (a later planned stop such as D11's "D: lost") still reads cleanly in L1a's wrapper."""
    kind = 'planned'
    round = None
    groups = None
    dropped = ()


class EngineFailure(RuntimeError):
    """The engine failed, not one request: the canary failed after a lone request failed, every request of a call
    of two or more failed alone (when some are served alone, each one that failed alone is isolated with its own
    canary: the mixed case), or the engine returned the wrong number of outputs. A crash, never a planned stop."""


# ------------------------------------------------------------------------------------------------ sampling
def sampling_params(SP, temperature, max_tokens, stop_id, seed):
    """One request's SamplingParams with every field explicit (E7's registered SAMPLING; 8 Nov set temperature and
    top_p): no engine default or generation_config value (LFM3's has repetition_penalty 1.1, top_k 50, temperature
    0.1) can slip in."""
    return SP(temperature=temperature, top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0,
              presence_penalty=0.0, frequency_penalty=0.0, logprobs=0, max_tokens=max_tokens,
              stop_token_ids=[stop_id], seed=seed, skip_special_tokens=False)


def sampling_record(sp):
    """The effective sampling fields of one request (vLLM SamplingParams or the stub), for Recorder 2 and check 2."""
    keys = ('temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty', 'presence_penalty', 'frequency_penalty',
            'seed', 'max_tokens', 'logprobs')
    d = {k: getattr(sp, k, None) for k in keys}
    d['stop_token_ids'] = list(getattr(sp, 'stop_token_ids', None) or [])
    return d


def sampling_problems(d, temperature):
    out = []
    if d.get('temperature') is None or float(d['temperature']) != float(temperature):
        out.append(f"temperature {d.get('temperature')} != {temperature}")
    for k, v in SAMPLING_OFF.items():
        if d.get(k) is None or float(d[k]) != v:
            out.append(f'{k} {d.get(k)} != {v}')
    if d.get('top_k') not in TOP_K_OFF:
        out.append(f"top_k {d.get('top_k')} is not off")
    if d.get('seed') is None:
        out.append('no seed')
    return out


# ------------------------------------------------------------------------------------------------ image tokens
class Expander:
    """One image token -> the processor's run of image tokens for that image (grid t*h*w / merge^2 copies), checked
    against the full processor once per image size (r1/trl_head.Expander). The laptop's stub processor
    (stubs.StubProcessor) has the same API and counts with smart_resize, so this code path is the box's."""

    def __init__(self, proc):
        self.proc = proc
        tok = proc.tokenizer
        self.IMG, self.VSTART, self.VEND = (tok.convert_tokens_to_ids(x) for x in
                                            ('<|image|>', '<|vision_start|>', '<|vision_end|>'))
        self.merge = proc.image_processor.merge_size
        self.checked = set()

    def n_tokens(self, images):
        if not images:
            return []
        g = self.proc.image_processor(images=images, return_tensors='pt')['image_grid_thw']
        n = [int(x) // self.merge ** 2 for x in g.prod(-1)]
        for im, k in zip(images, n):
            if im.size not in self.checked:
                enc = self.proc(text='<|vision_start|><|image|><|vision_end|>', images=[im], add_special_tokens=False)
                run = enc['input_ids'][0]
                run = list(run.tolist() if hasattr(run, 'tolist') else run)
                inner = run[run.index(self.VSTART) + 1:run.index(self.VEND)]
                if inner != [self.IMG] * k:
                    raise ValueError(f'processor expansion of a {im.size} image differs from {k} image tokens')
                self.checked.add(im.size)
        return n

    def __call__(self, ids, images):
        n = self.n_tokens(images)
        new, pm, k = [], {}, 0
        for i, t in enumerate(ids):
            if t == self.IMG:
                new += [self.IMG] * n[k]
                k += 1
            else:
                pm[i] = len(new)
                new.append(t)
        if k != len(images):
            raise ValueError(f'{k} image tokens for {len(images)} images')
        return new, pm


def stamp_image_limit(engine, limit_mm_per_prompt):
    """Record the image limit an engine was built with on the engine (LIMIT_ATTR); returns the engine."""
    setattr(engine, LIMIT_ATTR, dict(limit_mm_per_prompt or {}))
    return engine


def engine_image_limit(engine):
    """The engine's image limit per prompt as it was built (LIMIT_ATTR), or None when unknown (a trainer then refuses
    to start). vLLM's per-modality form {'image': {'count': n, ...}} is read too."""
    d = getattr(engine, LIMIT_ATTR, None)
    if not isinstance(d, dict):
        return None
    v = d.get('image')
    if isinstance(v, dict):
        v = v.get('count')
    return None if v is None else int(v)


def _parallel(fn, items, workers=None):
    """Run fn(item) in threads; returns the exceptions (formatted) by index."""
    errs = {}
    if not items:
        return errs
    with cf.ThreadPoolExecutor(workers or len(items)) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for f in cf.as_completed(futs):
            try:
                f.result()
            except Exception:
                errs[futs[f]] = traceback.format_exc()[-3000:]
    return errs


def _last_line(err):
    lines = [x.strip() for x in str(err or '').splitlines() if x.strip()]
    return lines[-1][:300] if lines else ''


# ------------------------------------------------------------------------------------------------ the pump
class RolloutPump:
    """The turn loop over an episode source and an engine.

    settings (`r1`): max_new_tokens, max_model_len, tokens_cap, image_limit, wall_cap_s, temperature, max_open
    (episodes open at once; None = all), workers (thread pool for start / step / close). source: tasks(),
    start(att) -> (session, extras), max_turns(task), score(att, session, ep), close(session), image_source().
    engine: generate(prompts, sampling_params=, use_tqdm=) and reset_prefix_cache() (vLLM's LLM, TRL's colocated
    engine, or stubs.StubLLM); sampling_cls: its SamplingParams. clock: the time source for the attempts' own time and
    real time (time.monotonic; tests pass a fake). The caller makes the attempts ({'attempt_id', 'task', 'try_idx',
    'seed', ...}: RL's GRPO rows, evaluation's schedule) and keeps the states (new_state)."""

    def __init__(self, tok, expander, source, settings, engine, sampling_cls, stop_id, log=None, clock=None):
        self.tok = tok if isinstance(tok, C.Tok) else C.Tok(tok)
        self.expander, self.source, self.r1 = expander, source, settings
        self.engine, self.SP, self.stop_id = engine, sampling_cls, stop_id
        self.log = log or (lambda *a: None)
        self.clock = clock or time.monotonic
        self.engine_image_limit = engine_image_limit(engine)
        self.active = None           # the attempt states of the generation call in flight ([None]: the canary)
        self.resets = []             # prefix-cache resets: {'reason', 'result'}
        self.canaries = []           # canary calls: {'after', 'served', 'seconds'}
        # the pump refuses an unknown or different engine limit itself (L1b review SHOULD 4, L1a 16 Nov), so any
        # driver (RL's trainer, an evaluation driver that builds vLLM's LLM directly) gets Q2's pre-check or no pump
        probs = self.limit_problems()
        if probs:
            raise ValueError('rollout pump image limit (Q2): ' + '; '.join(probs))

    def limit_problems(self):
        """One image limit: the episode cap must be the registered IMAGE_LIMIT and the engine's limit."""
        out = []
        lim = getattr(self.r1, 'image_limit', None)
        if lim != IMAGE_LIMIT:
            out.append(f'the episode image limit {lim} is not the registered {IMAGE_LIMIT} '
                       '(codeact_episode.CAPS; a lower cap is a ruled change for engine and episode both)')
        if self.engine_image_limit is None:
            out.append(f'the engine\'s image limit is unknown (no {LIMIT_ATTR}: build it through '
                       'trl_codeact.patch_vllm_engine_args or stamp_image_limit)')
        elif lim != self.engine_image_limit:
            out.append(f'the episode image limit {lim} differs from the engine\'s {self.engine_image_limit}')
        return out

    # ------------------------------------------------------------ attempts
    def new_state(self, slot, att):
        """The state of one attempt. t0 starts its real time (elapsed_s), never its own time."""
        return {'slot': slot, 'att': att, 'session': None, 'extras': {}, 'ep': None, 'error': None,
                't0': self.clock(), 't_end': None, 'score': {}, 'score_s': 0.0, 'gen_failed_calls': 0,
                'gen_failed_s': 0.0}

    def sampling(self, s):
        return sampling_params(self.SP, self.r1.temperature, s['ep'].max_tokens(), self.stop_id,
                               s['att']['seed'] + len(s['ep'].turns))

    def run(self, states, tag=''):
        width = self.r1.max_open or len(states)
        for w0 in range(0, len(states), width):
            self.run_window(states[w0:w0 + width], tag)
        return states

    def run_window(self, window, tag=''):
        r1, src = self.r1, self.source

        def start(s):
            session, extras = src.start(s['att'])
            s['session'], s['extras'] = session, extras or {}
            s['ep'] = CE.CodeActEpisode(self.tok, session, max_turns=src.max_turns(s['att']['task']),
                                        image_source=src.image_source(), n_tokens=self.expander.n_tokens,
                                        max_new_tokens=r1.max_new_tokens, max_len=r1.max_model_len,
                                        tokens_cap=r1.tokens_cap, image_limit=r1.image_limit,
                                        wall_cap_s=r1.wall_cap_s, clock=self.clock)
        for i, e in _parallel(start, window, r1.workers).items():
            window[i]['error'] = 'start: ' + e
        try:
            self._turns(window, tag)
        except BaseException:
            # a crash (EngineFailure, an interrupt): every open session is closed before it propagates, so no session
            # (an r2 drive and its servers) outlives the round; nothing is scored
            for s in window:
                if s['session'] is not None and s['t_end'] is None:
                    try:
                        src.close(s['session'])
                    except Exception:
                        pass
                    s['t_end'] = self.clock()
            raise

        def close(s):
            ts = self.clock()
            try:
                if s['ep'] is not None and not s['error']:
                    s['score'] = src.score(s['att'], s['session'], s['ep'])
                else:
                    s['score'] = {'scalar': None, 'success': False, 'gate': {'passed': False, 'why': 'episode error'}}
            finally:
                if s['session'] is not None:
                    src.close(s['session'])
                s['t_end'] = self.clock()
                s['score_s'] = s['t_end'] - ts
        for i, e in _parallel(close, window, r1.workers).items():
            window[i]['error'] = (window[i]['error'] or '') + ' close: ' + e
            window[i]['score'] = {'scalar': None, 'success': False, 'gate': {'passed': False, 'why': 'close error'}}
        take = getattr(src, 'take_harness', None)      # a source's harness fault stops the run (P25 review MUST 1):
        fault = take() if take is not None else None    # _parallel swallowed it above; every session is closed now
        if fault is not None:
            raise fault

    def _turns(self, window, tag=''):
        """The window's model turns until no episode is active: one co-batched generation call per turn (isolated per
        attempt, generate), then each attempt's tool step in the worker pool (CodeActEpisode.step times it)."""
        r1 = self.r1
        while True:
            act = [s for s in window if s['ep'] is not None and not s['error'] and not s['ep'].done]
            if not act:
                break
            reqs = [s['ep'].prompt() for s in act]
            sps = [self.sampling(s) for s in act]
            local = [s['ep'].expanded_len() for s in act]
            res = self.generate(act, reqs, sps)
            got = sorted(res)

            def step(j):
                s, (o, gen_s) = act[j], res[j]
                c = o.outputs[0]
                ids = list(c.token_ids)
                lps = [lp[t].logprob for t, lp in zip(ids, c.logprobs)] if c.logprobs else [float('nan')] * len(ids)
                s['ep'].step(ids, lps, c.finish_reason, gen_s, sampling=sampling_record(sps[j]))
                s['ep'].turns[-1].update(n_prompt_expanded=len(o.prompt_token_ids or []) or None,
                                         n_prompt_expanded_local=local[j], stop_reason=c.stop_reason)
            for k, e in _parallel(step, got, r1.workers).items():
                act[got[k]]['error'] = 'step: ' + e
            self.log(f'{tag} turn done: {len(act)} active, gen {max([g for _, g in res.values()] or [0.0])}s, '
                     f'max ctx {max(s["ep"].expanded_len() for s in act)}')

    # ------------------------------------------------------------ one turn's generation, isolated per attempt
    def request_problem(self, req):
        """The pre-check: why the engine would refuse this request for its image count, or None."""
        n = len(((req.get('multi_modal_data') or {}).get('image')) or [])
        lim = self.engine_image_limit
        if lim is not None and n > lim:
            return f'{n} images, over the engine image limit {lim} (pre-check: never sent)'
        return None

    def _call(self, states, reqs, sps):
        """One engine call: (outputs or None, seconds, the formatted exception or None). The engine's own exception is
        returned for isolation; a wrong number of outputs raises EngineFailure."""
        self.active = list(states)
        t = self.clock()
        try:
            outs, err = self.engine.generate(reqs, sampling_params=sps, use_tqdm=False), None
        except Exception:
            outs, err = None, traceback.format_exc()[-3000:]
        finally:
            self.active = None
        dt = round(self.clock() - t, 3)
        if err is None and (outs is None or len(outs) != len(reqs)):
            raise EngineFailure(f'the engine returned {None if outs is None else len(outs)} outputs for '
                                f'{len(reqs)} requests')
        return outs, dt, err

    def canary(self, after):
        """A fixed one-token prompt (BOS), max_tokens 1, temperature-only fields: (served, the formatted exception)."""
        req = {'prompt_token_ids': [self.tok.bos_id]}
        sp = sampling_params(self.SP, self.r1.temperature, 1, self.stop_id, CANARY_SEED)
        outs, dt, err = self._call([None], [req], [sp])
        self.canaries.append({'after': after, 'served': err is None, 'seconds': dt})
        self.log(f'canary after {after}: ' + ('served' if err is None else 'FAILED ' + _last_line(err)))
        return err is None, err

    @staticmethod
    def _charge_failed(s, seconds):
        s['gen_failed_calls'] += 1
        s['gen_failed_s'] += seconds

    def _fail_alone(self, s, err, spent):
        """A request that failed alone: the canary tells the attempt's failure from the engine's."""
        aid = s['att']['attempt_id']
        ok, cerr = self.canary(aid)
        if not ok:
            raise EngineFailure(f'{aid}: its request failed alone ({_last_line(err)}) and the canary failed too '
                                f'({_last_line(cerr)}): an engine failure')
        s['ep'].add_gen_time(spent)
        s['error'] = f'request: {err}\n(failed alone; the canary was served)'
        self.log(f'{aid}: its request failed alone, the attempt fails (the canary was served): {_last_line(err)}')

    def generate(self, act, reqs, sps):
        """One turn's generation for the active attempts: {j: (output, seconds)}, seconds being the wall time of every
        call attempt j took part in this turn, each charged in full (must 1). An attempt whose request fails
        the pre-check, or fails alone while the canary is served, gets s['error'] = 'request: ...' and no output."""
        out, ok = {}, []
        for j, s in enumerate(act):
            why = self.request_problem(reqs[j])
            if why:
                s['error'] = 'request: ' + why
                self.log(f"{s['att']['attempt_id']}: {why}")
            else:
                ok.append(j)
        if not ok:
            return out
        outs, dt, err = self._call([act[j] for j in ok], [reqs[j] for j in ok], [sps[j] for j in ok])
        if err is None:
            for j, o in zip(ok, outs):
                out[j] = (o, dt)
            return out
        for j in ok:                      # the failed call, charged in full to every attempt in it
            self._charge_failed(act[j], dt)
        if len(ok) == 1:
            self._fail_alone(act[ok[0]], err, dt)
            return out
        self.log(f'a generation call of {len(ok)} requests failed ({_last_line(err)}): each is sent again alone')
        alone = {}
        for j in ok:
            o1, dt1, err1 = self._call([act[j]], [reqs[j]], [sps[j]])
            if err1 is None:
                out[j] = (o1[0], round(dt + dt1, 3))
            else:
                self._charge_failed(act[j], dt1)
                alone[j] = (err1, round(dt + dt1, 3))
        if len(alone) == len(ok):
            raise EngineFailure(f'{len(ok)} requests failed together and each failed alone: an engine failure '
                                f'({_last_line(err)})')
        for j, (err1, spent) in alone.items():
            self._fail_alone(act[j], err1, spent)
        return out

    # ------------------------------------------------------------ weights
    def reset_prefix_cache(self, reason):
        """After every weight swap (risk 5): no update or arm reuses another's KV. vLLM returns False when it could
        not reset (blocks still in use): that raises. None (an engine whose reset returns nothing) counts as done."""
        res = self.engine.reset_prefix_cache()
        rec = {'reason': reason, 'result': res}
        self.resets.append(rec)
        self.log(f'prefix cache reset after {reason}: {res}')
        if res is False:
            raise RuntimeError(f'the engine did not reset its prefix cache after {reason}')
        return rec

    def swap_weights(self, load, reason):
        """Evaluation: load() puts another checkpoint's weights into the engine; then the prefix cache is reset."""
        load()
        return self.reset_prefix_cache(reason)

    # ------------------------------------------------------------ the record
    def times(self, s):
        """An attempt's time fields (must 1): wall_s = its own time (CodeActEpisode.wall_s: validity's wall input and
        the capped value); elapsed_s = real time from its state's creation to its close; gen_s and tool_s (the parts
        of wall_s); tool_cpu_s (this process's CPU time in its tool steps' threads, beside tool_s: L1b review SHOULD 3,
        a measurement only); score_s; the failed generation calls charged to it (count and seconds, inside gen_s);
        wall_basis."""
        ep = s.get('ep')
        end = s['t_end'] if s.get('t_end') is not None else self.clock()
        return {'wall_s': round(ep.wall_s, 3) if ep is not None else 0.0, 'elapsed_s': round(end - s['t0'], 3),
                'gen_s': round(ep.gen_s, 3) if ep is not None else 0.0,
                'tool_s': round(ep.tool_s, 3) if ep is not None else 0.0,
                'tool_cpu_s': round(ep.tool_cpu_s, 3) if ep is not None else 0.0,
                'score_s': round(s.get('score_s') or 0.0, 3), 'gen_failed_calls': int(s.get('gen_failed_calls') or 0),
                'gen_failed_s': round(s.get('gen_failed_s') or 0.0, 3), 'wall_basis': WALL_BASIS}


# ------------------------------------------------------------------------------------------------ pre-run probe
def text_only(messages):
    """The messages without their image items (the text of a real transcript, for the probe's longest prompt)."""
    out = []
    for m in messages:
        c = m.get('content')
        if isinstance(c, list):
            m = dict(m, content=[x for x in c if not (isinstance(x, dict) and x.get('type') == 'image')])
        elif isinstance(c, dict) and c.get('type') == 'image':
            m = dict(m, content='')
        out.append(m)
    return out


def _variants(im, n):
    """n distinct copies of a PIL image through the episode's codec (codeact_episode.to_jpeg: JPEG q90, decoded from
    the bytes): copy i differs in its top-left pixel, so no engine-side image cache can merge them."""
    base = im.convert('RGB')
    out = []
    for i in range(n):
        x = base.copy()
        x.putpixel((0, 0), (i % 256, (i // 256) % 256, 255 - i % 256))
        out.append(CE.to_jpeg(x)[2])
    return out


def probe_request(tok, text_messages, images):
    """One engine request: text_messages (from the system message on) plus a user message holding the images.
    Returns (request, local expanded prompt length, local tokens per image by smart_resize)."""
    msgs = list(text_messages) + [{'role': 'user', 'content': [{'type': 'image', 'size': list(im.size)}
                                                               for im in images]}]
    ctx = {i for i, m in enumerate(msgs) if m.get('role') == 'assistant'}
    ids, _ = C.encode_pieces(tok, C.pieces(msgs, generation_prompt=True, context_roles=ctx))
    per = [C.image_tokens(*im.size) for im in images]
    req = {'prompt_token_ids': ids}
    if images:
        req['multi_modal_data'] = {'image': list(images)}
    return req, len(ids) + sum(k - 1 for k in per), per


def served_runs(ids, img_id, vstart_id, vend_id):
    """Each image's run of image tokens in a served (expanded) prompt, between its vision start and vision end."""
    runs, k, inside = [], 0, False
    for t in ids:
        if t == vstart_id:
            inside, k = True, 0
        elif t == vend_id and inside:
            runs.append(k)
            inside = False
        elif inside and t == img_id:
            k += 1
    return runs


# vLLM's refusal of a prompt over limit_mm_per_prompt (vllm/multimodal: "At most {limit} {modality}(s) may be provided
# in one prompt."). Probe (a) counts the 513-image request as refused only when the error names this limit.
LIMIT_REFUSAL = 'At most {limit} image'


def limit_refusal_named(err, limit):
    """True when an engine error text is the image-limit refusal for this limit."""
    return LIMIT_REFUSAL.format(limit=int(limit)) in str(err)


def image_limit_probe(engine, sampling_cls, tok, stop_id, text_messages, renders, limit=IMAGE_LIMIT,
                      tokens_cap=CE.CAPS['tokens_cap'], max_model_len=CE.CAPS['max_model_len'],
                      max_new_tokens=CE.CAPS['max_new_tokens'], temperature=1.0, memory_peak=None):
    """BOX_PRE_RUN 'image_limit_probe'. engine: the colocated engine (or a stub); text_messages: the longest real prompt
    text (text_only of a real full episode at the turn cap); renders: {'P1': a 384 x 512 render, 'P2': a 768 x 1024
    render} (PIL), each sent as distinct copies through the episode's codec; memory_peak(): the peak memory since its
    last call (cuda_memory_peak on the box), or None. Served counts are read from the engine's expanded prompt ids
    (RequestOutput.prompt_token_ids, which the turn loop's n_prompt_expanded check reads too). Returns the pre-run
    record; record['passed'] False stops the run for the coordinator's ruling."""
    from PIL import Image
    tok = tok if isinstance(tok, C.Tok) else C.Tok(tok)
    ids_of = (tok.image_id, tok.token_id('<|vision_start|>'), tok.token_id('<|vision_end|>'))
    peak = memory_peak or (lambda: None)

    def send(req, max_tokens):
        sp = sampling_params(sampling_cls, temperature, max_tokens, stop_id, CANARY_SEED)
        peak()                                                   # the peak since here
        try:
            o, err = engine.generate([req], sampling_params=[sp], use_tqdm=False)[0], None
        except Exception as e:                                   # the probe records the engine's refusal
            o, err = None, f'{type(e).__name__}: {str(e)[:300]}'
        return o, err, peak()

    def served_check(o, local, per):
        ids = list(o.prompt_token_ids or [])
        runs = served_runs(ids, *ids_of)
        bad = [{'image': i, 'served': a, 'local': b} for i, (a, b) in enumerate(zip(runs, per)) if a != b]
        if len(runs) != len(per):
            bad.append({'images_served': len(runs), 'images_sent': len(per)})
        return {'served': True, 'served_prompt_tokens': len(ids), 'local_prompt_tokens': local,
                'n_per_image_mismatches': len(bad), 'per_image_mismatches': bad[:10],
                'ok': len(ids) == local and not bad}

    rec = {'what': 'image-limit pre-run probe (rollout_pump.BOX_PRE_RUN image_limit_probe)', 'limit': limit,
           'engine_limit_stamped': engine_image_limit(engine), 'tokens_cap': tokens_cap,
           'max_model_len': max_model_len, 'max_new_tokens': max_new_tokens,
           'basis': 'one user message of images after the text messages; local counts by chat.image_tokens '
                    '(smart_resize); served counts from the engine\'s expanded prompt ids'}
    # (a) the limit, with minimum-size images
    small = _variants(Image.new('RGB', MIN_IMAGE, (128, 128, 128)), limit + 1)
    sysmsg = [{'role': 'system', 'content': 'image limit probe'}]
    a = {'image_size': list(MIN_IMAGE), 'tokens_per_image_local': C.image_tokens(*MIN_IMAGE)}
    req, local, per = probe_request(tok, sysmsg, small[:limit])
    o, err, mem = send(req, 1)
    a['at_limit'] = dict(served_check(o, local, per) if o is not None else {'served': False, 'why': err,
                                                                           'local_prompt_tokens': local},
                         images=limit, memory_peak=mem)
    req, local, per = probe_request(tok, sysmsg, small)
    o, err, mem = send(req, 1)
    # refused BY THE IMAGE LIMIT only: an OOM or another refusal at 513 is not the limit (L1b review SHOULD 5)
    named = err is not None and limit_refusal_named(err, limit)
    a['over_limit'] = {'images': limit + 1, 'refused': o is None and named, 'raised': o is None,
                       'error_names_limit': named, 'why': err, 'local_prompt_tokens': local,
                       'fits_max_model_len': local + 1 <= max_model_len}
    a['passed'] = bool(a['at_limit'].get('ok') and a['over_limit']['refused'] and
                       a['over_limit']['fits_max_model_len'])
    rec['limit_probe'] = a
    # (b) real size, per render tier: as many distinct renders as fit tokens_cap beside the text
    _, text_local, _ = probe_request(tok, text_messages, [])
    rec['text_prompt_tokens'] = text_local
    tiers, ceiling = {}, {}
    for tier, (w, h) in RENDER_TIERS.items():
        src = (renders or {}).get(tier)
        if src is None or tuple(src.size) != (w, h):
            raise ValueError(f'the {tier} render must be a {w} x {h} image (got {None if src is None else src.size})')
        k = C.image_tokens(w, h)
        n = max(0, (tokens_cap - text_local) // (k + 2))         # vision start, k image tokens, vision end
        while n > 0 and probe_request(tok, text_messages, [src] * n)[1] > tokens_cap:
            n -= 1
        ceiling[tier] = n
        t = {'size': [w, h], 'tokens_per_image_local': k, 'images': n}
        if n == 0:
            t.update(served=False, passed=False, why='the text alone leaves no room for one image under tokens_cap')
            tiers[tier] = t
            continue
        req, local, per = probe_request(tok, text_messages, _variants(src, n))
        t['fits'] = local <= tokens_cap and local + max_new_tokens <= max_model_len
        o, err, mem = send(req, max_new_tokens)
        t.update(served_check(o, local, per) if o is not None else {'served': False, 'why': err,
                                                                     'local_prompt_tokens': local})
        t['memory_peak'] = mem
        t['passed'] = bool(t.get('ok') and t['fits'])
        tiers[tier] = t
    rec['tiers'] = tiers
    min_k = C.image_tokens(*MIN_IMAGE)
    ceiling['minimum_size'] = max(0, (tokens_cap - text_local) // (min_k + 2))
    rec['ceiling'] = ceiling
    rec['note'] = (f'The {limit}-image limit is a backstop: it binds only on minimum-size images ({min_k} tokens '
                   f'each), and even there the token cap comes first ({ceiling["minimum_size"]} minimum-size images '
                   f'fill tokens_cap beside this text; {tokens_cap // (min_k + 2)} with no text). The token cap '
                   f'({tokens_cap}) is what binds in practice: beside this text ({text_local} tokens), '
                   f'{ceiling.get("P1")} P1 renders or {ceiling.get("P2")} P2 renders fit.')
    rec['passed'] = bool(a['passed'] and all(t.get('passed') for t in tiers.values()))
    rec['on_failure'] = BOX_PRE_RUN[0]['on_failure']
    return rec


def cuda_memory_peak():
    """memory_peak for the box: torch's peak allocated bytes on the current CUDA device since the last call (then
    reset) and the device's used memory; None without CUDA."""
    import torch
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    d = {'torch_max_allocated_gb': round(torch.cuda.max_memory_allocated() / 1e9, 3),
         'device_used_gb': round((total - free) / 1e9, 3), 'device': torch.cuda.get_device_name()}
    torch.cuda.reset_peak_memory_stats()
    return d
