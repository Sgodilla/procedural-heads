"""The R1 CodeAct episode: one attempt of a CodeAct session, kept as token ids (R1 port, TS13).

r1/agent_env.Episode was the ICT head episode: its own tools, prompt and parser, conversation kept as ids.
This is the same idea on the CodeAct episode that E7 measured and R2 trains on. The episode itself (the server, the
kernel, the cells, submit) is the drive's session: design/primitives/r2/drive.py from TS3, a fork of e7/run_e7.py's
Episode, or later runner/episode.py through a turn-level hook (stream G). This module never imports e7/.

The session protocol (the e7 Episode API that TS3's fork keeps):
  session.messages      [system, ...]: the chat messages the model sees, as e7 Episode.messages holds them (tool
                        content: text, or [{'type': 'text'}, {'type': 'image', 'size': [w, h]}, ...])
  session.act(raw, 'assistant') -> turn record {'attempted', 'committed', 'calls': [{name, args, result}], 'cells'};
                        appends the assistant message and one tool message per call outcome to session.messages
  session.srv.closed    True once the episode was submitted (or session.submitted)
  session.server_calls() (optional) S73 call log; session.close()
Everything in session.messages before the first model turn is the prompt: the system text, the task, and for
recovery tasks and full episodes the history (assistant markup labelled 'context', its tool results).

Ids. The prompt is the template's text of those messages plus the generation prompt (chat.pieces), tokenized once.
Each model turn appends the sampled ids as they came from the engine (never re-tokenized), then the template text
that follows them: the end of the assistant turn, the tool messages the session appended, and the next generation
prompt. So every turn's prompt is a prefix of the final ids, and decode(ids) equals the template's rendering of
session.messages (tests/test_episode.py).

Stops (as e7 Episode.run): submitted; a turn without any tool-call markup ('no tool call'); the turn cap; the token
cap (the next prompt, images expanded, over tokens_cap, over image_limit images, or past max_len with max_new_tokens
left for the reply); the wall cap, on the attempt's own time (must 1: wall_s, WALL_BASIS). No auto-submit: an episode
that never submits is scored as such by the reward.
"""
import hashlib
import io
import math
import time

import chat as C

# e7_design.json amendment of 12 Nov (registered caps, recorded in every record). R1's PREREG fixes its own.
CAPS = {'turn_cap_small': 8, 'turn_cap_full': 20, 'max_new_tokens': 2048, 'tokens_cap': 32000,
        'max_model_len': 40960, 'image_limit': 512, 'wall_cap_s': 1800.0}
PROMPT_VERSION = 'r1_codeact_v1'
# Must 1 (R3 launcher; rulings 15 Nov 2026: 04:46 ruling 1, 15:16 Q3): what every record's 'wall_s' and
# 'wall_s_episode' mean (N3). The wall cap and validity's wall clause read the same value.
WALL_BASIS = ("own time (must 1): the attempt's own tool-step time plus the full wall time of each generation call it "
              "took part in, failed calls included; time queued for a worker or waiting on other attempts, setup and "
              "scoring are excluded; elapsed_s is the real time")


def sha256(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------ images
def grey_standin(w, h):
    """The Sim2 stand-in for a (w, h) image: uniform RGB 128, the pixels E7's runner and SFT trainer used
    (run_e7.png_data_uri / train_e7.grey_image). Stored as PNG bytes (lossless): the model sees exactly 128."""
    from PIL import Image
    im = Image.new('RGB', (int(w), int(h)), (128, 128, 128))
    buf = io.BytesIO()
    im.save(buf, 'PNG')
    b = buf.getvalue()
    out = Image.open(io.BytesIO(b))
    out.load()
    return b, sha256(b), out.convert('RGB'), 'png'


def to_jpeg(src, max_side=None, quality=90):
    """A real image (path or PIL) -> (JPEG bytes, sha256, the PIL image decoded from those bytes, 'jpg'): the model
    sees exactly the bytes Recorder 2 stores (r1/agent_env.to_jpeg; no resize unless max_side is given)."""
    from PIL import Image
    im = Image.open(src) if isinstance(src, str) else src
    im = im.convert('RGB')
    if max_side and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=quality)
    b = buf.getvalue()
    out = Image.open(io.BytesIO(b))
    out.load()
    return b, sha256(b), out, 'jpg'


class ImageSource:
    """Message image item -> (bytes, sha256, PIL, ext). Sim2 items carry only a size: grey stand-ins (cached per
    size). Items with a 'path' (a real server's render or reference) are read and JPEG-encoded."""

    def __init__(self, max_side=None):
        self.max_side, self._grey = max_side, {}

    def __call__(self, item):
        if item.get('path'):
            return to_jpeg(item['path'], self.max_side)
        size = item.get('size')
        if not size or len(size) != 2:
            raise ValueError(f'an image item without a path or size: {str(item)[:80]}')
        key = (int(size[0]), int(size[1]))
        if key not in self._grey:
            self._grey[key] = grey_standin(*key)
        return self._grey[key]


def image_items(messages):
    out = []
    for m in messages:
        c = m.get('content')
        if isinstance(c, list):
            out += [x for x in c if isinstance(x, dict) and x.get('type') == 'image']
        elif isinstance(c, dict) and c.get('type') == 'image':
            out.append(c)
    return out


def default_n_tokens(images):
    return [C.image_tokens(*im.size) for im in images]


# ------------------------------------------------------------------------------------------------ the episode
class CodeActEpisode:
    """One attempt: the session (drive) plus the token-exact record. images: (bytes, sha256, PIL, ext) in order."""

    def __init__(self, tok, session, max_turns, image_source=None, n_tokens=None, max_new_tokens=None,
                 max_len=None, tokens_cap=None, image_limit=None, wall_cap_s=None, clock=None):
        self.tok = tok if isinstance(tok, C.Tok) else C.Tok(tok)
        self.session, self.max_turns = session, int(max_turns)
        self.image_source = image_source or ImageSource()
        self.n_tokens = n_tokens or default_n_tokens
        self.max_new = int(max_new_tokens or CAPS['max_new_tokens'])
        self.max_len = int(max_len or CAPS['max_model_len'])
        self.tokens_cap = int(tokens_cap or CAPS['tokens_cap'])
        self.image_limit = int(image_limit or CAPS['image_limit'])
        self.wall_cap_s = float(wall_cap_s or CAPS['wall_cap_s'])
        # must 1: the wall time is the attempt's own time (gen_s + tool_s, plus a step in progress; wall_s); t0 and
        # t_end keep e7 Episode.run's real span (from after setup and prefix to the end), recorded as elapsed_s
        self.clock = clock or time.monotonic
        self.gen_s, self.tool_s, self._step_t0 = 0.0, 0.0, None
        # L1b review SHOULD 3 (L1a): this process's CPU time in each step's thread (time.thread_time), beside
        # tool_seconds, to measure how much of a step's own time is in-process Python (and so how much GIL waiting
        # on other attempts' steps can inflate it). A measurement only: nothing caps or scores on it. CPU in other
        # processes (r2's servers, Blender) is not in it.
        self.cpu_clock = time.thread_time
        self.tool_cpu_s, self._step_c0 = 0.0, None
        self.t0, self.t_end = self.clock(), None
        msgs = session.messages
        self.system_sha256 = sha256(str(msgs[0].get('content') or '').encode('utf-8'))
        ctx = {i for i, m in enumerate(msgs) if m.get('role') == 'assistant'}
        ps = C.pieces(msgs, generation_prompt=True, context_roles=ctx)
        self.ids, self.kinds = C.encode_pieces(self.tok, ps)
        self.sampled = [False] * len(self.ids)
        self.logprobs = [float('nan')] * len(self.ids)
        self.images = [self.image_source(it) for it in image_items(msgs)]
        self._img_tok = {}
        self.n_msgs = len(msgs)
        self.prompt_text = C.text(ps)
        self.n_prompt_ids = len(self.ids)
        self.turns, self.done, self.end_reason, self.guard = [], False, None, None
        self._gen_prefix_ids = self.tok.encode(C.GEN_PREFIX)[0]
        n_img = self.ids.count(self.tok.image_id)
        if n_img != len(self.images):
            raise RuntimeError(f'{n_img} image tokens in the prompt for {len(self.images)} image items')
        if self.session_closed():
            self.done, self.end_reason = True, 'submitted'
        elif self.max_turns <= 0:
            self.done, self.end_reason = True, 'turn cap'
        else:
            self._check_caps(next_prompt=True)
        self._mark_end()

    # -------------------------------------------------------------- helpers
    def session_closed(self):
        srv = getattr(self.session, 'srv', None)
        return bool(getattr(srv, 'closed', False) or getattr(self.session, 'submitted', False))

    def _mark_end(self):
        if self.done and self.t_end is None:
            self.t_end = self.clock()

    @property
    def wall_s(self):
        """The attempt's wall time = its own time (must 1; rulings 15 Nov 2026, 04:46 ruling 1 and 15:16 Q3;
        WALL_BASIS): its own tool-step time (each step() whole, timed inside the worker that runs it) plus the wall time
        of each generation call it took part in (charged in full: a failed call and its retry included, add_gen_time),
        plus the step in progress. Time queued for a worker or waiting on other attempts (a co-batched round, a later
        max_open window), the session's setup and the scoring are excluded. The wall cap (wall_cap_s, E7's 1,800 s),
        validity's wall clause (r2_source) and the records' 'wall_s' and 'wall_s_episode' read it; the real time is
        elapsed_s."""
        run = self.clock() - self._step_t0 if self._step_t0 is not None else 0.0
        return self.gen_s + self.tool_s + run

    @property
    def elapsed_s(self):
        """Real seconds from the episode's build (after the session's setup and prefix) to its end, or to now while it
        runs (e7 Episode.wall_s's clock): recorded as 'elapsed_s_episode', never capped."""
        return (self.t_end if self.t_end is not None else self.clock()) - self.t0

    def add_gen_time(self, seconds):
        """Charge a generation call's wall time to this attempt outside step(): a call that failed (must 1)."""
        self.gen_s += float(seconds)

    @property
    def usage_tokens(self):
        """e7 Episode.tokens: the last request's usage (prompt + completion, images expanded), or the prompt count of a
        token-cap stop before a request when that is larger; 0 before the first request. The context only grows, so
        the last turn's usage is the largest."""
        return max([t.get('tokens_used') or 0 for t in self.turns] + [(self.guard or {}).get('prompt_tokens') or 0])

    def expanded_len(self, n_ids=None, n_images=None):
        """Prompt length with every image expanded (the count vLLM and TRL see)."""
        n_ids = len(self.ids) if n_ids is None else n_ids
        ims = self.images[:n_images] if n_images is not None else self.images
        extra = 0
        for im in ims:
            key = im[1]
            if key not in self._img_tok:
                self._img_tok[key] = int(self.n_tokens([im[2]])[0])
            extra += self._img_tok[key] - 1
        return n_ids + extra

    def _check_caps(self, next_prompt):
        """E7's token cap before a request: the next prompt (with the generation prompt) over tokens_cap, over
        image_limit images, or past max_len with max_new_tokens for the reply."""
        n_prompt = self.expanded_len() + (0 if next_prompt else len(self._gen_prefix_ids))
        if n_prompt > self.tokens_cap or len(self.images) > self.image_limit or n_prompt + self.max_new > self.max_len:
            self.done, self.end_reason = True, 'token cap'
            self.guard = {'prompt_tokens': n_prompt, 'images': len(self.images)}
            return True
        return False

    def prompt(self):
        """The engine input of the next turn: the ids so far (one image token per image) and the images."""
        p = {'prompt_token_ids': list(self.ids)}
        if self.images:
            p['multi_modal_data'] = {'image': [im for _, _, im, _ in self.images]}
        return p

    def max_tokens(self):
        """E7's max_tokens: MAX_NEW_TOKENS. The cap check before each request (_check_caps) keeps prompt +
        max_new_tokens <= max_len, so the min() only matters if a caller skips it (8 Nov kept 8 tokens spare)."""
        return max(1, min(self.max_new, self.max_len - self.expanded_len()))

    @property
    def n_model_turns(self):
        return len(self.turns)

    @property
    def submitted(self):
        return bool(getattr(self.session, 'submitted', False))

    # -------------------------------------------------------------- one model turn
    def step(self, gen_ids, gen_logprobs, finish_reason, gen_seconds=None, sampling=None):
        """Append the sampled ids, let the session run the turn, append the template text that follows. Returns
        True while the episode runs. gen_seconds: the wall time of the generation call(s) this turn's reply took
        (charged to the attempt's own time); the step's own time is timed here, raise or not (must 1)."""
        if self.done:
            raise RuntimeError('step() on a finished episode')
        t0 = self.clock()
        self._step_t0 = t0
        self._step_c0 = self.cpu_clock()
        self.gen_s += float(gen_seconds or 0.0)
        try:
            return self._step(gen_ids, gen_logprobs, finish_reason, gen_seconds, sampling, t0)
        finally:
            if self._step_t0 is not None:         # the step raised: its time so far is still the attempt's own
                self.tool_s += round(self.clock() - t0, 3)
                self.tool_cpu_s += round(self.cpu_clock() - self._step_c0, 3)
                self._step_t0 = None

    def _step(self, gen_ids, gen_logprobs, finish_reason, gen_seconds, sampling, t0):
        gen_ids = [int(t) for t in gen_ids]
        lps = [float('nan') if x is None else float(x) for x in gen_logprobs]
        if len(lps) != len(gen_ids):
            raise ValueError(f'{len(lps)} logprobs for {len(gen_ids)} sampled tokens')
        ended_eos = bool(gen_ids) and gen_ids[-1] == self.tok.eos_id
        raw = self.tok.decode(gen_ids[:-1] if ended_eos else gen_ids)
        g0 = len(self.ids)
        self.ids += gen_ids
        self.kinds += C.label_generated(self.tok, gen_ids)
        self.sampled += [True] * len(gen_ids)
        self.logprobs += lps
        turn = {'turn': len(self.turns), 'gen_start': g0, 'gen_end': len(self.ids), 'n_gen': len(gen_ids),
                'finish_reason': finish_reason, 'ended_eos': ended_eos, 'gen_seconds': gen_seconds,
                'n_images_before': len(self.images), 'sampling': sampling}
        n0 = len(self.session.messages)
        rec = self.session.act(raw, 'assistant')
        new = self.session.messages[n0:]
        turn['attempted'] = bool(rec.get('attempted'))
        turn['committed'] = rec.get('committed')
        turn['cells'] = rec.get('cells') or []
        turn['calls'] = [{'name': c.get('name'), 'args': c.get('args'), 'ok': (c.get('result') or {}).get('ok'),
                          'n_images': len((c.get('result') or {}).get('images') or [])} for c in rec.get('calls') or []]
        if not new or new[0].get('role') != 'assistant':
            raise RuntimeError('the session did not record the model turn as an assistant message')
        # the drive keeps the text up to <|im_end|>; it must be what was decoded (else the ids and the drive's
        # transcript differ: recorded, the ids stay the sampled ones)
        turn['text_mismatch'] = new[0].get('content') != raw
        tail = new[1:]
        ps = [('template', ('\n' if ended_eos else C.IM_END + '\n'))]
        for m in tail:
            ps += C.message_pieces(m)
        n_turn_images = 0
        for it in image_items(tail):
            self.images.append(self.image_source(it))
            n_turn_images += 1
        # e7 Episode.run's order: no tool call; the reply's usage (prompt + completion) over the token cap (even
        # after a submit, as e7 labels it); submitted; then before the next request the turn cap, the wall cap and
        # the next prompt's token cap (_check_caps)
        turn['tokens_used'] = self.expanded_len(n_ids=len(self.ids), n_images=len(self.images) - n_turn_images)
        if not turn['attempted']:
            self.done, self.end_reason = True, 'no tool call'
        elif turn['tokens_used'] > self.tokens_cap:
            self.done, self.end_reason = True, 'token cap'
            self.guard = {'usage_tokens': turn['tokens_used'], 'images': len(self.images) - n_turn_images}
        elif self.session_closed():
            self.done, self.end_reason = True, 'submitted'
        elif len(self.turns) + 1 >= self.max_turns:
            self.done, self.end_reason = True, 'turn cap'
        elif self.wall_s > self.wall_cap_s:                # must 1: own time, the step so far included
            self.done, self.end_reason = True, 'wall cap'
        ids, kinds = C.encode_pieces(self.tok, ps)
        self.ids += ids
        self.kinds += kinds
        self.sampled += [False] * len(ids)
        self.logprobs += [float('nan')] * len(ids)
        if not self.done and not self._check_caps(next_prompt=False):
            ids, kinds = C.encode_pieces(self.tok, [('template', C.GEN_PREFIX)])
            self.ids += ids
            self.kinds += kinds
            self.sampled += [False] * len(ids)
            self.logprobs += [float('nan')] * len(ids)
        n_img_tok = self.ids.count(self.tok.image_id)
        if n_img_tok != len(self.images):
            raise RuntimeError(f'{n_img_tok} image tokens for {len(self.images)} images after turn {turn["turn"]}')
        turn['n_images_added'] = n_turn_images
        turn['tool_seconds'] = round(self.clock() - t0, 3)
        turn['tool_cpu_s'] = round(self.cpu_clock() - self._step_c0, 3)
        self.tool_s += turn['tool_seconds']
        self.tool_cpu_s += turn['tool_cpu_s']
        self._step_t0 = None
        self.turns.append(turn)
        self.n_msgs = len(self.session.messages)
        self._mark_end()
        return not self.done

    # -------------------------------------------------------------- the record
    def record(self):
        """Everything Recorder 2 keeps for this attempt (the final ids contain every turn's prompt as a prefix)."""
        calls = []
        if hasattr(self.session, 'server_calls'):
            try:
                calls = self.session.server_calls()
            except Exception as e:               # the record must not be lost over the S73 log
                calls = [{'error': repr(e)[:200]}]
        return {'prompt_version': PROMPT_VERSION, 'form': 'code', 'system_sha256': self.system_sha256,
                'ids': self.ids, 'kinds': self.kinds, 'sampled': self.sampled, 'logprobs': self.logprobs,
                'image_sha256': [h for _, h, _, _ in self.images], 'image_ext': [e for _, _, _, e in self.images],
                'image_sizes': [list(im.size) for _, _, im, _ in self.images], 'turns': self.turns,
                'end_reason': self.end_reason, 'agent_finished': self.submitted, 'submitted': self.submitted,
                'rebuild_same': getattr(self.session, 'same', None), 'n_tokens': len(self.ids),
                'tokens': self.usage_tokens,
                'n_sampled': int(sum(self.sampled)), 'n_prompt_ids': self.n_prompt_ids,
                'n_expanded': self.expanded_len(), 'server_calls': calls, 'guard': self.guard,
                'caps': {'max_turns': self.max_turns, 'max_new_tokens': self.max_new, 'max_model_len': self.max_len,
                         'tokens_cap': self.tokens_cap, 'image_limit': self.image_limit, 'wall_cap_s': self.wall_cap_s},
                'kind_names': C.KIND_NAMES, 'wall_s_episode': round(self.wall_s, 3),
                'elapsed_s_episode': round(self.elapsed_s, 3), 'wall_basis': WALL_BASIS}


def finite(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))
