"""LFM3 chat format of the CodeAct conversation, as (kind, text) pieces (R1 port, TS13).

The CodeAct episode (E7's code form, forked for R2 by TS3 as design/primitives/r2/drive.py) shows the model chat
messages: system = the cheat sheet plus the JSON tools as the template writes `tools`; user = the task text with its
reference images; assistant = the tool-call markup of a turn; tool = one message per call result (text, then images).
SFT renders those messages with LFM3's chat_template.jinja (enable_thinking False). The RL episode keeps the
conversation as token ids, so the text the trainer and the recorders see is exactly the text the model was sampled
on; it needs the same text as the template, piece by piece, with a token kind for every piece.

pieces(messages, generation_prompt) gives that text for the message shapes the CodeAct episode uses, and refuses
every shape whose template rendering it does not reproduce (consecutive tool messages with one tool_call_id, which
the template merges; tool text that already holds "<tool_response>"; a non-text, non-image content item; an
assistant turn holding "</think>"). tests/test_chat.py checks it against chat_template.jinja itself.

Plain Python. The tokenizer is passed in: Tok wraps a transformers tokenizer (the trainer's processing_class) or a
tokenizers.Tokenizer (laptop tests), with the three calls the episode needs. No model file is executed.
"""
import math

BOS = '<|startoftext|>'
IM_START, IM_END = '<|im_start|>', '<|im_end|>'
IMG = '<|vision_start|><|image|><|vision_end|>'
IMAGE_TOKEN = '<|image|>'
GEN_PREFIX = IM_START + 'assistant\n<think></think>'      # the generation prompt, enable_thinking False (SFT)
T_TOOL_CALL, T_TOOL_CALL_END = '<tool_call>', '</tool_call>'
T_PARAM, T_PARAM_END = '<parameter=', '</parameter>'

# Per-token kinds (Recorder 2). r1/agent_env.KIND plus 'context': assistant markup shown as history (a recovery
# task's history, a full episode's prefix or fault cells), which the model reads but did not write.
KIND = {'template': 0, 'system': 1, 'user_text': 2, 'image': 3, 'think': 4, 'answer': 5, 'tool_call': 6,
        'tool_response': 7, 'code': 8, 'context': 9}
KIND_NAMES = {v: k for k, v in KIND.items()}
# notes/mi_telemetry_plan.md Recorder 2 label names
PLAN_LABEL = {'template': 'template', 'system': 'task', 'user_text': 'task', 'image': 'image', 'think': 'thinking',
              'answer': 'answer', 'tool_call': 'tool-call', 'code': 'code', 'tool_response': 'tool-result',
              'context': 'history'}


class ShapeError(ValueError):
    """A message shape whose template rendering pieces() does not reproduce."""


def _items(content):
    if content is None:
        return []
    if isinstance(content, str):
        return [{'type': 'text', 'text': content}]
    if isinstance(content, dict):
        return [content]
    return list(content)


def _content_pieces(content, kind, sep):
    """A message's content as pieces: text items -> kind, image items -> 'image' (one IMG), joined with sep."""
    out = []
    for j, it in enumerate(_items(content)):
        if j and sep:
            out.append(('template' if kind == 'tool_response' else kind, sep))
        if isinstance(it, str):
            out.append((kind, it))
        elif isinstance(it, dict) and it.get('type') == 'image':
            out.append(('image', IMG))
        elif isinstance(it, dict) and it.get('type') == 'text':
            out.append((kind, str(it.get('text') or '')))
        else:
            raise ShapeError(f'content item {str(it)[:80]!r}: only text and image items are rendered here')
    return out


def message_pieces(m, role_kind=None):
    """Pieces of one non-system message as the template renders it (after the system turn). role_kind overrides the
    kind of an assistant message's content ('context' for shown history)."""
    role = m.get('role')
    if role == 'user':
        return ([('template', IM_START + 'user\n')] + _content_pieces(m.get('content'), 'user_text', '') +
                [('template', IM_END + '\n')])
    if role == 'assistant':
        c = m.get('content')
        if not isinstance(c, str):
            raise ShapeError('an assistant message holds text (its tool-call markup)')
        if '</think>' in c or m.get('tool_calls') or any(k in m for k in ('thinking', 'reasoning', 'reasoning_content')):
            raise ShapeError('an assistant message with thinking or structured tool_calls')
        return [('template', GEN_PREFIX), (role_kind or 'answer', c), ('template', IM_END + '\n')]
    if role == 'tool':
        c = m.get('content')
        if isinstance(c, str) and '<tool_response>' in c:
            raise ShapeError('tool text holding <tool_response> (the template renders it raw)')
        if m.get('additional_tools'):
            raise ShapeError('a tool message with additional_tools')
        return ([('template', IM_START + 'tool\n<tool_response>\n')] + _content_pieces(c, 'tool_response', '\n') +
                [('template', '\n</tool_response>' + IM_END + '\n')])
    raise ShapeError(f'a message with role {role!r}')


def system_pieces(m):
    if m.get('role') != 'system':
        raise ShapeError('the conversation starts with the system message')
    c = m.get('content')
    if not c:
        return [('template', BOS)]
    if not isinstance(c, str):
        raise ShapeError('the system message is text')
    return [('template', BOS + IM_START + 'system\n'), ('system', c), ('template', IM_END + '\n')]


def check_shape(messages):
    """Refuse consecutive tool messages that share a tool_call_id: the template merges them into one response."""
    for a, b in zip(messages, messages[1:]):
        if a.get('role') == 'tool' and b.get('role') == 'tool' and a.get('tool_call_id') and \
                a.get('tool_call_id') == b.get('tool_call_id'):
            raise ShapeError('two consecutive tool messages share a tool_call_id (the template merges them)')


def pieces(messages, generation_prompt=True, context_roles=()):
    """The whole conversation as pieces: BOS, the system turn, each message, then the generation prompt.
    context_roles: indices of assistant messages to label 'context' (history the model did not write)."""
    check_shape(messages)
    out = system_pieces(messages[0])
    for i, m in enumerate(messages[1:], 1):
        out += message_pieces(m, 'context' if i in context_roles else None)
    if generation_prompt:
        out.append(('template', GEN_PREFIX))
    return out


def text(ps):
    return ''.join(t for _, t in ps)


# ------------------------------------------------------------------------------------------------ tokenizer adapter
class Tok:
    """encode(text) -> (ids, offsets); decode(ids); token_id(token). Wraps a transformers tokenizer (has
    convert_tokens_to_ids) or a tokenizers.Tokenizer (has token_to_id). Special tokens are never added."""

    def __init__(self, tok):
        self.raw = tok
        self.hf = hasattr(tok, 'convert_tokens_to_ids')
        self.eos_id = self.token_id(IM_END)
        self.image_id = self.token_id(IMAGE_TOKEN)
        self.bos_id = self.token_id(BOS)

    def token_id(self, s):
        t = self.raw.convert_tokens_to_ids(s) if self.hf else self.raw.token_to_id(s)
        if t is None or (self.hf and t == getattr(self.raw, 'unk_token_id', None) and s != getattr(self.raw, 'unk_token', None)):
            raise KeyError(f'{s!r} is not one token')
        return int(t)

    def encode(self, s):
        if self.hf:
            enc = self.raw(s, add_special_tokens=False, return_offsets_mapping=True)
            return [int(x) for x in enc['input_ids']], [tuple(o) for o in enc['offset_mapping']]
        enc = self.raw.encode(s, add_special_tokens=False)
        return list(enc.ids), [tuple(o) for o in enc.offsets]

    def decode(self, ids):
        if self.hf:
            return self.raw.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return self.raw.decode(list(ids), skip_special_tokens=False)


def encode_pieces(tok, ps):
    """Tokenize the pieces' joined text in one call (so the ids equal the whole text's tokenization) and give every
    token the kind of the piece its first character falls in. Returns (ids, kinds)."""
    s = text(ps)
    ids, offs = tok.encode(s)
    bounds, pos = [], 0
    for k, p in ps:
        bounds.append((pos, pos + len(p), KIND[k]))
        pos += len(p)
    kinds, j = [], 0
    for a, b in offs:
        while j < len(bounds) - 1 and a >= bounds[j][1]:
            j += 1
        kinds.append(bounds[j][2])
    return ids, kinds


# ------------------------------------------------------------------------------------------------ images
def smart_resize(height, width, factor=32, min_pixels=65536, max_pixels=16777216):
    """LFM3-VL's image_processing_lfm3_vl.smart_resize re-implemented (read, not run), as make_example.py does
    (make_example.smart_resize). The trainer counts with the processor itself (Expander.n_tokens)."""
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def image_tokens(w, h):
    """Image tokens of a (w, h) image: (H/32)(W/32) after smart_resize (make_example.image_tokens)."""
    hb, wb = smart_resize(h, w)
    return (hb // 32) * (wb // 32)


# ------------------------------------------------------------------------------------------------ sampled-token kinds
def label_generated(tok, gen_ids):
    """Kinds of one turn's sampled tokens (r1/agent_env.label_generated for the CodeAct turn): 'answer' until
    <tool_call>, then 'tool_call'; inside a tool call the value of a `code` parameter is 'code' (the tags stay
    tool_call); the turn's closing <|im_end|> is 'template'."""
    t_tc, t_par, t_par_end = tok.token_id(T_TOOL_CALL), tok.token_id(T_PARAM), tok.token_id(T_PARAM_END)
    kinds, state, pname, in_code = [], 'answer', None, False
    for t in gen_ids:
        if t == tok.eos_id:
            kinds.append(KIND['template'])
            continue
        if state == 'answer' and t == t_tc:
            state = 'tool_call'
        k = state
        if state == 'tool_call':
            if in_code and t == t_par_end:
                in_code = False
            elif in_code:
                k = 'code'
            if pname is not None:                    # reading the parameter name after '<parameter='
                pname += tok.decode([t])
                if '>' in pname:
                    in_code, pname = pname.split('>')[0].strip() == 'code', None
            elif t == t_par:
                pname = ''
        kinds.append(KIND[k])
    return kinds
