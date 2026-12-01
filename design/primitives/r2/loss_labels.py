"""E7's loss mask, copied for R2 (package TS3) from e7/sft_data.py: the chat messages of a record or
training view with loss only on the solver's own turns (role 'assistant': its tool-call markup and the <|im_end|> that
ends the turn), the chat template's text, the loss spans and the per-token labels (images expanded to their
smart_resize counts). R2's SFT builder (plan R2i) uses this reviewed copy, with a loss-mask test on every file it
writes; TS3 runs it on every record of the dry build.

Headers as in families.py. sft_data's R (its run_e7) is r2/plans.py here: SYSTEM, render_calls, ME (the inputs'
make_example) and local_tokens.
"""
from . import r2_inputs as INP
from . import plans as R


# ------------------------------------------------------------------------------------------------ loss mask
# The coordinator's decision 3: the trainer trains ONLY on the solver's own action tokens. Per solver turn
# (role 'assistant') that is its tool-call markup (the mechanical formatter's cell or the XML twin, as the template's
# render_tool_calls writes it) and the <|im_end|> that ends the turn, i.e. exactly what the model generates after the
# generation prompt. Everything else carries no loss (label -100): the system message (cheat sheet and tool docs,
# Claude-written), every user turn (task text, the recovery opening), every tool result (text and images), every
# role 'assistant_context' turn (fault cells, recovery histories), the '<|im_start|>assistant\n<think></think>' that
# opens each assistant turn (at inference it is the generation prompt, enable_thinking False) and the '\n' after
# <|im_end|>. The trainer uses these labels as given: TRL's assistant_only_loss / completion_only_loss stay OFF (the
# template's {% generation %} block covers every assistant-role message, so it would put loss on assistant_context
# turns and on the <think></think> prefix). Test: e7/test_e7.py (fails if any masked token carries loss).
# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: GEN_PREFIX (verbatim)
GEN_PREFIX = '<|im_start|>assistant\n<think></think>'
# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: TURN_END (verbatim)
TURN_END = '<|im_end|>'


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: train_messages (verbatim)
def train_messages(view, form):
    """[(message, loss)]: the chat messages of one record or training view (exporter.training_view) as the trainer
    renders them, each with True only for a solver turn (role 'assistant'). An assistant message's content is its
    markup (R.render_calls = the template's render_tool_calls, byte for byte); then one tool message per call (the
    result text, then its images)."""
    out = [({'role': 'system', 'content': R.SYSTEM[form]}, False)]
    for t in view['turns']:
        role = t.get('role')
        if role == 'user':
            out.append(({'role': 'user', 'content': t['content']}, False))
            continue
        if role not in ('assistant', 'assistant_context'):
            raise ValueError(f'a turn with role {role!r}')
        if t.get('content') or t.get('thought') or not t.get('calls'):
            raise ValueError('a solver turn holds tool calls only (no content, no thought)')
        out.append(({'role': 'assistant', 'content': R.render_calls([{'name': c['name'], 'args': c['args']}
                                                                    for c in t['calls']])}, role == 'assistant'))
        for j, c in enumerate(t['calls']):
            res = c['result']
            content = res['text'] if not res['images'] else \
                [{'type': 'text', 'text': res['text']}] + [{'type': 'image', 'size': im['size']} for im in res['images']]
            out.append(({'role': 'tool', 'tool_call_id': f'c{j}', 'content': content}, False))
    return out


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: render_text (verbatim)
def render_text(messages):
    """The chat template's text of the messages (each image as one <|image|>), as run_e7.local_tokens renders it."""
    return R.ME.render([dict(m, content=[dict(x) if x.get('type') != 'image' else {'type': 'image'}
                                         for x in m['content']]) if isinstance(m.get('content'), list) else m
                        for m in messages], None)


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: loss_spans (verbatim)
def loss_spans(text, tagged):
    """Character spans [a, b) of the loss-bearing text: each solver turn's markup plus <|im_end|>. Every assistant
    message is found in order as GEN_PREFIX + markup + TURN_END (an assistant_context one only moves the cursor)."""
    spans, pos = [], 0
    for m, loss in tagged:
        if m['role'] != 'assistant':
            continue
        seg = GEN_PREFIX + m['content'] + TURN_END
        k = text.find(seg, pos)
        if k < 0:
            raise RuntimeError('an assistant turn is not where the chat template put it')
        if loss:
            spans.append((k + len(GEN_PREFIX), k + len(seg)))
        pos = k + len(seg)
    return spans


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: loss_labels (verbatim)
def loss_labels(view, form):
    """(input_ids, labels, info) of one record or training view: the template's tokens with every image expanded to
    its smart_resize count (as vLLM and the processor count it), and labels = the token id inside a loss span, else
    -100. info: text, spans, n_images. Raises if a token straddles a span edge (the edges sit on special tokens)."""
    tagged = train_messages(view, form)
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


# r2-copy: e7/sft_data.py sha256 792e088331d18b92e5261b45d0cb8343f13d354a789ef656f2238eec4e7fc68e :: example_tokens (verbatim)
def example_tokens(rec, form):
    """Tokens of one record as the trainer renders it (local template; images at their smart_resize counts)."""
    return R.local_tokens([m for m, _ in train_messages(rec, form)], add_generation_prompt=False)


INP.e7_guard('r2.loss_labels')
