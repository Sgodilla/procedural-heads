"""R3a's loss mask (package R2i-a): r2/loss_labels.py's reviewed functions with the system text as a
parameter. Finding F1: loss_labels.train_messages always puts plans.SYSTEM[form], R2's cheat sheet, in the system
turn; R3a trains under R2g-a's system_r3a_code.txt, pinned by sha (r3a_pins.SYSTEM_PINS_R3A, task.system).

This is the ONE mask entry point that takes the pinned system text. R2i-a's writer (r2/sft_r3a.py),
L2a, L2b and P26b's C13 recount call it and never re-implement the mask or the count. The signatures below are stable:
    train_messages_r3a(view, system_text)                  -> [(message, loss)]
    loss_labels_r3a(view, system_text)                     -> (ids, labels, info)
    masked_loss_problems_r3a(view, system_text, ids, labels) -> [problem]   ([] = the mask holds)
    example_tokens_r3a(view, system_text)                  -> int
    record_tokens(rec)                                     -> int   (THE C13 count; L2b's max_length 16,000 is on it)
    system_text_for(rec)                                   -> str   (the record's own system text, sha-checked)
view: a record or its training view (exporter.training_view: provenance, task, turns). Only the system text and the
turns are rendered. The mask (the coordinator's decision 3 of 12 Nov, unchanged from E7 and R2): loss only on each
role 'assistant' turn's tool-call markup and the <|im_end|> that ends it; none on the system turn, user turns, tool
results and images, role 'assistant_context' turns, the '<|im_start|>assistant\\n<think></think>' prefix, or the
newline after <|im_end|>. TRL's assistant_only_loss / completion_only_loss stay off.

Lineage: train_messages_r3a, loss_labels_r3a and example_tokens_r3a are r2/loss_labels.py's train_messages,
loss_labels and example_tokens (themselves verbatim copies of e7/sft_data.py, sha256 792e0883...) with one change
each: the system text is the argument system_text instead of R.SYSTEM[form] (form is always 'code' in R3a, and
render_calls never read it). render_text, loss_spans, GEN_PREFIX and TURN_END are loss_labels' own, imported unchanged.
masked_loss_problems_r3a is e7/test_e7.py's masked_loss_problems (sha256 ecd10826...; written independently of the
mask, which it checks), with the same change; it is a library function here so that L2a can import it from a module
that is not a test. r2/tests/test_sft_r3a.py checks the fork: with system_text = plans.SYSTEM['code'], its ids, labels
and counts equal loss_labels(view, 'code') on every fixture. No e7 module is imported or read (G28; ENTRY_POINTS).
"""
import hashlib
import os
import re

from . import r2_inputs as INP
from . import plans as R
from . import loss_labels as L

GEN_PREFIX, TURN_END, render_text, loss_spans = L.GEN_PREFIX, L.TURN_END, L.render_text, L.loss_spans
IGNORE = -100
SYSTEM_DIR = os.path.dirname(os.path.abspath(__file__))     # R2g-a's system_r3a_code.txt sits in r2/
SYSTEM_FILE = 'system_r3a_code.txt'
_PLAIN = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}')
_SHA = re.compile(r'[0-9a-f]{64}')


# fork of r2/loss_labels.py :: train_messages (adapted: the system text is the argument system_text, not R.SYSTEM[form])
def train_messages_r3a(view, system_text):
    """[(message, loss)]: the chat messages of one record or training view (exporter.training_view) as the trainer
    renders them, each with True only for a solver turn (role 'assistant'). The system message is system_text (R3a's
    pinned text). An assistant message's content is its markup (R.render_calls = the template's render_tool_calls,
    byte for byte); then one tool message per call (the result text, then its images)."""
    if not isinstance(system_text, str) or not system_text:
        raise ValueError('no system text (R3a trains under its pinned system text)')
    out = [({'role': 'system', 'content': system_text}, False)]
    for t in view['turns']:
        role = t.get('role')
        if role == 'user':
            out.append(({'role': 'user', 'content': t['content']}, False))
            continue
        if role not in ('assistant', 'assistant_context'):
            raise ValueError(f'a turn with role {role!r}')
        note = t.get('content') or ''     # R3b: one line of plain text before the markup (drive.structured_turns)
        if t.get('thought') or not t.get('calls') or not isinstance(note, str) or '\n' in note or '<' in note:
            raise ValueError('a solver turn holds tool calls (and at most one line of plain text before them)')
        out.append(({'role': 'assistant', 'content': (note + '\n' if note else '') + R.render_calls(
            [{'name': c['name'], 'args': c['args']} for c in t['calls']])}, role == 'assistant'))
        for j, c in enumerate(t['calls']):
            res = c['result']
            content = res['text'] if not res['images'] else \
                [{'type': 'text', 'text': res['text']}] + [{'type': 'image', 'size': im['size']} for im in res['images']]
            out.append(({'role': 'tool', 'tool_call_id': f'c{j}', 'content': content}, False))
    return out


# fork of r2/loss_labels.py :: loss_labels (adapted: train_messages_r3a(view, system_text) for train_messages(view, form))
def loss_labels_r3a(view, system_text):
    """(input_ids, labels, info) of one record or training view: the template's tokens with every image expanded to
    its smart_resize count (as vLLM and the processor count it), and labels = the token id inside a loss span, else
    -100. info: text, spans, n_images. Raises if a token straddles a span edge (the edges sit on special tokens)."""
    tagged = train_messages_r3a(view, system_text)
    msgs = [m for m, _ in tagged]
    text = render_text(msgs)
    spans = loss_spans(text, tagged)
    enc = R.ME.tok().encode(text, add_special_tokens=False)
    img = R.ME.image_token_id()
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
            if inside:
                raise RuntimeError('an image inside a loss span')
            n = R.ME.image_tokens(*sizes[k])
            k += 1
            ids += [img] * n
            labels += [-100] * n
            continue
        ids.append(tid)
        labels.append(tid if inside else -100)
    if k != len(sizes):
        raise RuntimeError(f'{len(sizes)} images in the messages, {k} <|image|> tokens in the text')
    return ids, labels, {'text': text, 'spans': spans, 'n_images': k}


# fork of r2/loss_labels.py :: example_tokens (adapted: train_messages_r3a(rec, system_text))
def example_tokens_r3a(rec, system_text):
    """Tokens of one record as the trainer renders it (local template; images at their smart_resize counts)."""
    return R.local_tokens([m for m, _ in train_messages_r3a(rec, system_text)], add_generation_prompt=False)


def system_text_for(rec):
    """The record's own system text: the file task.system.file in SYSTEM_DIR (R2g-a's r2/system_r3a_code.txt), read
    as bytes, whose sha256 must equal task.system.sha256 (UTF-8, no newline added or removed). Raises ValueError on a
    record without a plain file name and a sha256, and on a file that is missing or differs (fail closed: a count is
    never made under another text). Whether that sha is PREREG_R3a's pin is the exporter's check (check_fields)."""
    sysd = (rec.get('task') or {}).get('system') if isinstance(rec, dict) else None
    if not (isinstance(sysd, dict) and isinstance(sysd.get('file'), str) and _PLAIN.fullmatch(sysd['file'])
            and isinstance(sysd.get('sha256'), str) and _SHA.fullmatch(sysd['sha256'])):
        raise ValueError('the record has no task.system {file, sha256}')
    path = os.path.join(SYSTEM_DIR, sysd['file'])
    try:
        with open(path, 'rb') as f:
            data = f.read()
    except OSError as e:
        raise ValueError(f'the system text {sysd["file"]} cannot be read ({type(e).__name__})') from None
    if hashlib.sha256(data).hexdigest() != sysd['sha256']:
        raise ValueError(f'the system text {sysd["file"]} does not match the record\'s task.system.sha256')
    return data.decode('utf-8')


def record_tokens(rec):
    """THE C13 count of one R3a record or training view: LFM3 tokens of the chat template over its own
    system text (system_text_for) and its turns, images at their smart_resize counts, no generation prompt. It equals
    len(loss_labels_r3a(rec, system_text_for(rec))[0]). R2i-a's writer, L2a, L2b (max_length 16,000 on the same ids)
    and P26b's recount for KeepRun.offer all call this one function."""
    return example_tokens_r3a(rec, system_text_for(rec))


# ------------------------------------------------------------------------------------------------ the independent check
# fork of e7/test_e7.py :: markup, view_messages, masked_loss_problems (adapted: the system text is an argument; the
# messages come from train_messages_r3a; a library function, not a test)
def markup(turn):
    note = turn.get('content') or ''
    return (note + '\n' if note else '') + R.render_calls([{'name': c['name'], 'args': c['args']}
                                                           for c in turn['calls']])


def view_messages(view):
    """[(role, kind)] per chat message of a training view, built here from the view (not by the mask): kind is
    'solver' for a role 'assistant' turn, 'context' for role 'assistant_context', else the role."""
    out = [('system', 'system')]
    for t in view['turns']:
        if t['role'] == 'user':
            out.append(('user', 'user'))
            continue
        out.append(('assistant', 'solver' if t['role'] == 'assistant' else 'context'))
        out += [('tool', 'tool')] * len(t['calls'])
    return out


def masked_loss_problems_r3a(view, system_text, ids, labels):
    """[problem]: every token of (ids, labels) whose loss breaks the mask rule (module doc). [] = the mask holds.
    The rendered text is cut into one chunk per message at each <|im_start|>; a solver turn's chunk must read
    '<|im_start|>assistant\\n<think></think>' + its markup + '<|im_end|>\\n', and only its markup and that <|im_end|>
    may carry loss. Also: the decoded loss tokens equal the solver turns' markup + <|im_end|>, in order, with as many
    tokens as each part has on its own; every image's ids are its smart_resize count of image tokens, without loss."""
    probs = []
    tok = R.ME.tok()
    msgs = [m for m, _ in train_messages_r3a(view, system_text)]
    kinds = view_messages(view)
    if [m['role'] for m in msgs] != [r for r, _ in kinds]:
        return ['the trainer\'s messages differ from the view\'s turns']
    if msgs[0]['content'] != system_text:
        return ['the system message is not the pinned system text']
    text = render_text(msgs)
    starts = []
    k = text.find('<|im_start|>')
    while k >= 0:
        starts.append(k)
        k = text.find('<|im_start|>', k + 1)
    if len(starts) != len(msgs):
        return [f'{len(starts)} <|im_start|> in the text for {len(msgs)} messages']
    bounds = [(0, starts[0], 'bos', None)]
    solver_turns = [t for t in view['turns'] if t['role'] == 'assistant']
    si = 0
    for i, (a, b) in enumerate(zip(starts, starts[1:] + [len(text)])):
        role, kind = kinds[i]
        head = f'<|im_start|>{role}\n'
        if not text.startswith(head, a):
            probs.append(f'message {i} does not start with {head!r}')
        region = None
        if kind == 'solver':
            want = '<|im_start|>assistant\n<think></think>' + markup(solver_turns[si]) + '<|im_end|>\n'
            si += 1
            if text[a:b] != want:
                probs.append(f'solver message {i} is not prefix + markup + <|im_end|>')
            region = (a + len('<|im_start|>assistant\n<think></think>'), b - 1)
        bounds.append((a, b, kind, region))
    enc = tok.encode(text, add_special_tokens=False)
    img = R.ME.image_token_id()
    sizes = [x['size'] for m in msgs if isinstance(m.get('content'), list) for x in m['content']
             if x.get('type') == 'image']
    pos, n_img, chunk = 0, 0, 0
    for tid, (a, b) in zip(enc.ids, enc.offsets):
        while chunk + 1 < len(bounds) and bounds[chunk + 1][0] <= a:
            chunk += 1
        kind, region = bounds[chunk][2], bounds[chunk][3]
        in_loss = region is not None and region[0] <= a and b <= region[1] and b > a
        if tid == img:
            if n_img >= len(sizes):
                return probs + [f'more image tokens than the {len(sizes)} images']
            n = R.ME.image_tokens(*sizes[n_img])
            n_img += 1
            seg_ids, seg_lab = ids[pos:pos + n], labels[pos:pos + n]
            if seg_ids != [img] * n:
                probs.append(f'image {n_img}: ids are not {n} image tokens')
            if any(x != IGNORE for x in seg_lab):
                probs.append(f'loss on image {n_img} ({kind} message)')
            pos += n
            continue
        if pos >= len(ids) or ids[pos] != tid:
            return probs + [f'token {pos}: ids differ from the template\'s tokens']
        lab = labels[pos]
        if in_loss and lab != tid:
            probs.append(f'no loss on solver token {pos} {text[a:b]!r}')
        if not in_loss and lab != IGNORE:
            if kind == 'solver':
                piece = 'think prefix' if a < region[0] else 'newline after <|im_end|>'
                probs.append(f'loss on token {pos} of a solver message ({piece}) {text[a:b]!r}')
            else:
                probs.append(f'loss on token {pos} of a {kind} message {text[a:b]!r}')
        pos += 1
    if pos != len(ids):
        probs.append(f'{len(ids) - pos} ids after the template\'s last token')
    if len(labels) != len(ids):
        probs.append(f'{len(labels)} labels for {len(ids)} ids')
    if n_img != len(sizes):
        probs.append(f'{len(sizes)} images, {n_img} image tokens')
    want_text = ''.join(markup(t) + '<|im_end|>' for t in solver_turns)
    got = [i for i, x in zip(ids, labels) if x != IGNORE]
    if tok.decode(got, skip_special_tokens=False) != want_text:
        probs.append('the decoded loss tokens are not the solver turns\' markup + <|im_end|>')
    n_want = sum(len(tok.encode(markup(t) + '<|im_end|>', add_special_tokens=False).ids) for t in solver_turns)
    if len(got) != n_want:
        probs.append(f'{len(got)} loss tokens, the solver turns have {n_want}')
    if not solver_turns:
        probs.append('no solver turn: nothing carries loss')
    return probs


INP.e7_guard('r2.loss_labels_r3a')
