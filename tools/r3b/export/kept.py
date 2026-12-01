"""Read-only: the kept records of the data run (journal 'adult' rows with result 'kept')."""
import json, hashlib, os
J = os.path.expanduser('~/.local/state/chargen/prod_21nov_ds_prod3/r3a-ds250-prod3/dataset.jsonl')
R = '/data/chargen_data/agent_tmp/coordinator/prod_21nov/ds_prod3'

def kept_records(J=J, R=R):
    kept, rec, runs = {}, {}, {}
    for l in open(J):
        d = json.loads(l)
        if d['ev'] == 'batch':
            runs[d['k']] = d['run_id']
        elif d['ev'] == 'ingest':
            for o in d['outcomes']:
                if o[2] == 'written':
                    rec[o[0]] = (runs[d['k']], o[4])
        elif d['ev'] == 'adult':
            for tid, res, n in d['results']:
                if res == 'kept':
                    kept[tid] = n
                else:
                    kept.pop(tid, None)
    lines = {}
    for run in sorted(set(r for r, _ in rec.values())):
        with open(os.path.join(R, run, 'records.jsonl'), 'rb') as f:
            for ln in f:
                lines[hashlib.sha256(ln).hexdigest()] = (run, ln)
                lines[hashlib.sha256(ln.rstrip(b'\n')).hexdigest()] = (run, ln)
    out = []
    for tid in kept:
        run, sha = rec[tid]
        r_run, ln = lines[sha]
        assert r_run == run
        r = json.loads(ln)
        assert r['meta']['runner']['task_id'] == tid, tid
        out.append((tid, run, r))
    return out


def written_records():
    """{task_id: (run_id, record, kept)} of every written record (kept = passed the adult check). For reports only:
    a record that is not kept is never training data and its images are not shown."""
    kept, rec, runs = set(), {}, {}
    for l in open(J):
        d = json.loads(l)
        if d['ev'] == 'batch':
            runs[d['k']] = d['run_id']
        elif d['ev'] == 'ingest':
            for o in d['outcomes']:
                if o[2] == 'written':
                    rec[o[0]] = (runs[d['k']], o[4])
        elif d['ev'] == 'adult':
            for tid, res, n in d['results']:
                (kept.add if res == 'kept' else kept.discard)(tid)
    lines = {}
    for run in sorted(set(r for r, _ in rec.values())):
        with open(os.path.join(R, run, 'records.jsonl'), 'rb') as f:
            for ln in f:
                lines[hashlib.sha256(ln).hexdigest()] = ln
                lines[hashlib.sha256(ln.rstrip(b'\n')).hexdigest()] = ln
    return {tid: (run, json.loads(lines[sha]), tid in kept) for tid, (run, sha) in rec.items() if sha in lines}
