"""train1: shared data code (laptop export check + box trainer/eval). Plain and small on purpose.
Message building = r2/loss_labels_r3a.train_messages_r3a; text = r1_codeact/chat.py pieces (the LFM3 template,
enable_thinking False); loss only on each role 'assistant' turn's tool-call markup + <|im_end|>."""
import io, json, os, re
import chat as C

HERE = os.path.dirname(os.path.abspath(__file__))
IGNORE = -100
CALL_RE = re.compile(r'<tool_call>\s*<function=([^>\n]*)>\n?(.*?)</function>\s*</tool_call>', re.S)
PARAM_RE = re.compile(r'<parameter=([^>\n]*)>\n(.*?)\n</parameter>\n?', re.S)


def rv(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def render_calls(calls):
    out = []
    for c in calls:
        s = '<tool_call>\n<function=' + c['name'] + '>\n'
        for k, v in c['args'].items():
            s += '<parameter=' + k + '>\n' + rv(v) + '\n</parameter>\n'
        out.append(s + '</function>\n</tool_call>')
    return '\n\n'.join(out)


def parse_calls(raw):
    i = raw.find('<|im_end|>')
    raw = raw[:i] if i >= 0 else raw
    calls = []
    for m in CALL_RE.finditer(raw):
        calls.append({'name': m.group(1).strip(), 'args': {pm.group(1).strip(): pm.group(2) for pm in PARAM_RE.finditer(m.group(2))}})
    return calls


def messages(rec, system_text):
    """[(message, loss, turn_index)]; image items keep their sha256 and size."""
    out = [({'role': 'system', 'content': system_text}, False, None)]
    for ti, t in enumerate(rec['turns']):
        role = t['role']
        if role == 'user':
            out.append(({'role': 'user', 'content': t['content']}, False, ti))
            continue
        assert role in ('assistant', 'assistant_context'), role
        # R3b: a turn may hold ONE line of plain text before its calls (the "cannot be done" rows); the message text
        # is then text + '\n' + markup (= r2/loss_labels_r3a.train_messages_r3a). A slipped cell of a full build
        # comes out of export_r3b.py with role 'assistant_context', so it gets no loss here.
        note = t.get('content') or ''
        assert isinstance(note, str) and '\n' not in note and '<' not in note and not t.get('thought') and t.get('calls')
        out.append(({'role': 'assistant', 'content': (note + '\n' if note else '') + render_calls(t['calls'])},
                    role == 'assistant', ti))
        for j, c in enumerate(t['calls']):
            res = c['result']
            content = res['text'] if not res['images'] else \
                [{'type': 'text', 'text': res['text']}] + [{'type': 'image', 'size': im['size'], 'sha256': im['sha256']}
                                                           for im in res['images']]
            out.append(({'role': 'tool', 'tool_call_id': f'c{j}', 'content': content}, False, ti))
    return out


def images_of(msgs):
    return [x for m in msgs if isinstance(m.get('content'), list) for x in m['content']
            if isinstance(x, dict) and x.get('type') == 'image']


def encode(tok, msgs, loss_flags, generation_prompt):
    """ids (images expanded), labels, image list. tok: chat.Tok. Loss spans: assistant content + <|im_end|>."""
    ps = C.pieces(msgs, generation_prompt=generation_prompt)
    text = C.text(ps)
    # character spans of loss: walk the pieces; an assistant message is (GEN_PREFIX, content, IM_END+'\n')
    spans, pos, mi = [], 0, 0
    flags = [f for m, f in zip(msgs, loss_flags) if m['role'] == 'assistant']
    k = 0
    for i, (kind, s) in enumerate(ps):
        if kind == 'answer':
            if flags[k]:
                spans.append((pos, pos + len(s) + len(C.IM_END)))
            k += 1
        pos += len(s)
    assert k == len(flags)
    ids0, offs = tok.encode(text)
    imgs = images_of(msgs)
    ids, labels, n_img, j = [], [], 0, 0
    for tid, (a, b) in zip(ids0, offs):
        while j < len(spans) and spans[j][1] <= a:
            j += 1
        inside = j < len(spans) and spans[j][0] <= a and b <= spans[j][1] and b > a
        if j < len(spans) and (a < spans[j][0] < b or a < spans[j][1] < b):
            raise RuntimeError('a token straddles the edge of a loss span')
        if tid == tok.image_id:
            assert not inside
            w, h = imgs[n_img]['size']
            n = C.image_tokens(w, h)
            n_img += 1
            ids += [tid] * n
            labels += [IGNORE] * n
            continue
        ids.append(tid)
        labels.append(tid if inside else IGNORE)
    assert n_img == len(imgs), (n_img, len(imgs))
    return ids, labels, imgs, text


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_image(data_dir, sha):
    from PIL import Image
    with open(os.path.join(data_dir, 'images', sha + '.jpg'), 'rb') as f:
        return Image.open(io.BytesIO(f.read())).convert('RGB')


def model_inputs(proc, tok, data_dir, msgs, loss_flags, generation_prompt, check=False):
    import torch
    ids, labels, imgs, text = encode(tok, msgs, loss_flags, generation_prompt)
    kw = {'input_ids': torch.tensor([ids], dtype=torch.long)}
    if imgs:
        ims = [load_image(data_dir, x['sha256']) for x in imgs]
        ip = proc.image_processor(images=ims, return_tensors='pt')
        kw['pixel_values'], kw['image_grid_thw'] = ip['pixel_values'], ip['image_grid_thw']
        if check:      # the processor's own expansion must give the same ids
            full = proc(text=[text], images=ims, return_tensors='pt')
            assert full['input_ids'][0].tolist() == ids, 'processor ids differ from ours'
    return kw, ids, labels
