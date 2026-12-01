"""train1 live: the laptop-side relay. The episode job runs with no network (unshare -n), so its policy writes each
request as a file in SPOOL; this relay (outside the namespace) posts it to the box server through the ssh tunnel and
writes the reply file. usage: relay.py SPOOL [URL]"""
import base64, json, os, sys, time, urllib.request
spool = sys.argv[1]
url = sys.argv[2] if len(sys.argv) > 2 else 'http://127.0.0.1:8765/gen'
print('relay on', spool, '->', url, flush=True)
while True:
    if os.path.exists(os.path.join(spool, 'STOP')):
        break
    try:
        names = os.listdir(spool)
    except OSError as e:            # v1: ENOMEM from listdir on D: under memory pressure killed the relay
        print(time.strftime('%H:%M:%S'), 'listdir failed, retrying:', e, flush=True); time.sleep(2); continue
    todo = sorted(f for f in names if f.startswith('req_') and f.endswith('.json'))
    for f in todo:
        rp = os.path.join(spool, f.replace('req_', 'resp_'))
        if os.path.exists(rp):
            continue
        req = json.load(open(os.path.join(spool, f)))
        req['images'] = {s: base64.b64encode(open(os.path.join(spool, 'images', s), 'rb').read()).decode() for s in req.pop('image_shas')}
        t = time.time()
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(req).encode(), {'Content-Type': 'application/json'}), timeout=900)
            out = json.loads(r.read())
        except Exception as e:                      # noqa: BLE001
            body = getattr(e, 'read', lambda: b'')()
            out = {'error': f'{type(e).__name__}: {e} {body[:300]!r}'}
        out['relay_s'] = round(time.time() - t, 2)
        with open(rp + '.tmp', 'w') as o:
            json.dump(out, o)
        os.replace(rp + '.tmp', rp)
        print(time.strftime('%H:%M:%S'), f, {k: v for k, v in out.items() if k != 'text'}, flush=True)
    time.sleep(0.2)
