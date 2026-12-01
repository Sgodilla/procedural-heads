"""train1 Round A: which people of a replayed candidate batch ran through on the laptop (hand-in and final step ok).
The laptop has 21 GiB; a build with heavy hair needs about 8 GiB and its final step about 7 GiB more, and my memory watchdog
(3 GiB free, never lowered) then stops it. Such people cannot be live-built here whatever the model does, so the fixed
people of the checkpoints are the first N of the candidate order whose scripted build ran through.
  python3 -I pick_fit.py CAND_BATCH_DIR CAND_OUT_DIR N  ->  prints the person ids, comma-separated; the reasons go to stderr"""
import json, os, sys
batch, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
ok = []
for c in json.load(open(os.path.join(batch, 'cases.json'))):
    p = os.path.join(out, 'episodes', c['task_id'] + '.json')
    e = json.load(open(p)) if os.path.exists(p) else {}
    fin = e.get('final') if isinstance(e.get('final'), dict) else {}
    good = bool(e.get('submitted')) and fin.get('status') == 'ok'
    print(c['person_id'], 'fits' if good else 'left out: ' + str(e.get('exception') or e.get('error') or e.get('end_reason') or 'did not run')[:110], file=sys.stderr)
    if good:
        ok.append(c['person_id'])
print(','.join(ok[:n]))
sys.exit(0 if len(ok) >= n else 1)
