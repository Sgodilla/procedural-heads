"""train1 test stand-in for relay.py + the model server: answers every request in SPOOL with the LAST scripted cell of
that task (its hand-in), so a replayed episode always ends. No model, no network.  usage: stub_relay.py SPOOL REPLAY.json"""
import json, os, sys, time
spool, replay = sys.argv[1], json.load(open(sys.argv[2]))
print('stub relay on', spool, flush=True)
while not os.path.exists(os.path.join(spool, 'STOP')):
    for f in sorted(x for x in os.listdir(spool) if x.startswith('req_') and x.endswith('.json')):
        rp = os.path.join(spool, f.replace('req_', 'resp_'))
        if os.path.exists(rp):
            continue
        tid = next((t for t in replay if f.startswith('req_' + t + '_')), None)
        out = {'text': replay[tid]['cells'][-1] + '<|im_end|>', 'n_new': 1, 'n_prompt': 0, 'seconds': 0.0, 'relay_s': 0.0, 'stub': True} if tid else {'error': 'unknown task'}
        with open(rp + '.tmp', 'w') as o:
            json.dump(out, o)
        os.replace(rp + '.tmp', rp)
        print(time.strftime('%H:%M:%S'), f, 'answered with the hand-in cell', flush=True)
    time.sleep(0.5)
