"""train1 TEST stand-in for serve.py (never the real model): answers POST /gen on 127.0.0.1 with the SCRIPTED cells of
the task whose first user text the request holds (from a replay.json of make_live_ra.py --replay and its cases.json).
  stub_server.py --port P --batch BATCH_DIR"""
import argparse, json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as CM
p = argparse.ArgumentParser(); p.add_argument('--port', type=int, required=True); p.add_argument('--batch', required=True)
a = p.parse_args()
replay = json.load(open(os.path.join(a.batch, 'replay.json')))
cases = json.load(open(os.path.join(a.batch, 'cases.json')))
rows = {r['id']: r for r in CM.load_jsonl(os.path.join(cases[0]['export'], 'val.jsonl'))}
BY = {}
for c in cases:
    key = tuple(x['sha256'] for x in rows[c['task_id']]['turns'][0]['content'] if x.get('type') == 'image')
    BY[key] = replay[c['task_id']]['cells']
print('READY stand-in', len(BY), 'tasks', flush=True)


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        ms = req['messages']
        u = next(m for m in ms if m['role'] == 'user')['content']
        key = tuple(x['sha256'] for x in u if isinstance(x, dict) and x.get('type') == 'image')
        n = sum(1 for m in ms if m['role'] == 'assistant')
        cells = BY.get(key)
        out = {'error': 'unknown task'} if cells is None else {'text': cells[min(n, len(cells) - 1)] + '<|im_end|>', 'n_new': 50, 'n_prompt': 5000 + 600 * n, 'seconds': 0.2, 'stand_in': True}
        body = json.dumps(out).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body)))
        self.end_headers(); self.wfile.write(body)
        print(time.strftime('%H:%M:%S'), 'turn', n + 1, 'known' if cells else 'UNKNOWN', flush=True)

    def do_GET(self):
        self.send_response(200); self.send_header('Content-Length', '2'); self.end_headers(); self.wfile.write(b'ok')

    def log_message(self, *x):
        pass


HTTPServer(('127.0.0.1', a.port), H).serve_forever()
