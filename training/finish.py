"""train1 Round A: the laptop's last word on a run. Merges state "done" into run_laptop.json (the sync loop puts it into
run.json on its next pull) and reports sets that were not built as deferred: one event and one field, so the page shows
them as missing on purpose and never as a silent gap.
  python3 -I finish.py RUN_DIR "one sentence" [DEFERRED_SET ...]"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telemetry as TL
D, doing, deferred = sys.argv[1], sys.argv[2], sys.argv[3:]
p = os.path.join(D, 'run_laptop.json')
r = TL.read_json(p, {}) or {}
r.update(state='done', doing=doing, ended_at=TL.now())
if deferred:
    r['deferred_sets'] = {s: 'deferred: this block was not built in time; it is not evaluated in this run' for s in deferred}
    with open(os.path.join(D, 'events_laptop.jsonl'), 'a') as f:
        f.write(json.dumps({'t': TL.now(), 'level': 'warn', 'note': 'Final evaluation: ' + ', '.join(deferred) + (' is' if len(deferred) == 1 else ' are')
                            + ' deferred (not built in time); the final results cover the development and evaluation blocks only.'}) + '\n')
TL.write_json(p, r)
print('state done;', 'deferred: ' + ', '.join(deferred) if deferred else 'no set deferred')
