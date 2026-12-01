"""train1 live: a tiny generation server on the box (127.0.0.1 only; reached through an ssh tunnel).
POST /gen {messages, images: {sha256: base64}, max_new_tokens} -> {text, n_new, n_prompt, seconds}. Greedy; the same
template text and image path as training (common.py / chat.py).
  python serve.py --model MODEL --adapter DIR --port 8765 --cache DIR"""
import argparse, base64, hashlib, json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM, chat as C

p = argparse.ArgumentParser()
p.add_argument('--model', required=True); p.add_argument('--adapter', default=''); p.add_argument('--port', type=int, default=8765)
p.add_argument('--cache', required=True)
a = p.parse_args()
os.makedirs(os.path.join(a.cache, 'images'), exist_ok=True)
from transformers import AutoProcessor, AutoModelForImageTextToText
proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
tok = C.Tok(proc.tokenizer)
dev = torch.device('cuda')
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, trust_remote_code=True).to(dev)
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
print('READY', a.adapter or 'base', flush=True)


def generate(req):
    for sha, b64 in (req.get('images') or {}).items():
        data = base64.b64decode(b64)
        assert hashlib.sha256(data).hexdigest() == sha, 'image bytes do not hash to their name'
        path = os.path.join(a.cache, 'images', sha + '.jpg')
        if not os.path.exists(path):
            with open(path + '.tmp', 'wb') as f:
                f.write(data)
            os.replace(path + '.tmp', path)
    msgs = req['messages']
    kw, ids, _ = CM.model_inputs(proc, tok, a.cache, msgs, [False] * len(msgs), True)
    kw = {k: v.to(dev) for k, v in kw.items()}
    if 'pixel_values' in kw:
        kw['pixel_values'] = kw['pixel_values'].to(torch.bfloat16)
    kw['attention_mask'] = torch.ones_like(kw['input_ids'])
    t = time.time()
    with torch.no_grad():
        g = model.generate(**kw, max_new_tokens=int(req.get('max_new_tokens') or 2048), do_sample=False,
                           eos_token_id=tok.eos_id, pad_token_id=tok.eos_id)
    new = g[0, len(ids):].tolist()
    return {'text': tok.decode(new), 'n_new': len(new), 'n_prompt': len(ids), 'seconds': round(time.time() - t, 2)}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            out = generate(req)
            code = 200
        except Exception as e:                      # noqa: BLE001
            out, code = {'error': f'{type(e).__name__}: {e}'[:500]}, 500
        body = json.dumps(out).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        print(time.strftime('%H:%M:%S'), code, {k: v for k, v in out.items() if k != 'text'}, flush=True)

    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')

    def log_message(self, *x):
        pass


HTTPServer(('127.0.0.1', a.port), H).serve_forever()
