"""train1 Round A: label scan of export sets. Every text the model can read (user and assistant text, calls, tool replies)
and the system text are searched for: person words (placemask.LABEL_WORD), person ids, truth words, file paths. Place ids are counted and must be
offered, unflagged places. Exit 1 on any hit.   python3 -I label_scan.py SET_DIR...   (a set dir holds val.jsonl or train.jsonl)"""
import collections, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import placemask as PM
PAT = {'person word': PM.LABEL_WORD, 'person id': re.compile(r'\b(dev|trn|tst|ev)\d{5}\b'),
       'truth word': re.compile(r'seen_face|true head|truth|oracle|scripted|target\.json|f_true|rt_face', re.I),
       'file path': re.compile(r'/mnt/|/home/|[A-Z]:\\\\|\.npz|\.blend')}


def texts(r):
    for t in r['turns']:
        c = t.get('content')
        if isinstance(c, str):
            yield t['role'], c
        elif isinstance(c, list):
            for x in c:
                if x.get('type') == 'text':
                    yield t['role'], x.get('text', '')
        for call in t.get('calls') or []:
            yield 'call', json.dumps(call.get('args') or call.get('arguments') or {})
            yield 'result', str((call.get('result') or {}).get('text') or '')


bad = 0
for d in sys.argv[1:]:
    for name in ('train.jsonl', 'val.jsonl'):
        f = os.path.join(d, name)
        if not os.path.exists(f):
            continue
        hits, ex, places, n = collections.Counter(), {}, collections.Counter(), 0
        for line in open(f):
            r = json.loads(line); n += 1
            for role, tx in texts(r):
                for k, p in PAT.items():
                    m = p.search(tx)
                    if m:
                        hits[f'{k} in {role}'] += 1
                        ex.setdefault(f'{k} in {role}', (r['id'], tx[max(0, m.start() - 50):m.end() + 50].replace('\n', ' ')))
                for w in re.findall(r'[a-z0-9_]{6,}', tx):
                    if w in PM.HDRI:
                        places['flagged' if w in PM.FLAGGED else 'offered, unflagged'] += 1
        sysx = open(os.path.join(d, 'system_r3a_code.txt')).read()
        for k, p in PAT.items():
            if p.search(sysx):
                hits[f'{k} in the system text'] += 1
        bad += sum(hits.values()) + places['flagged']
        print(f'{f}: {n} rows | hits {dict(hits) or "none"} | place ids {dict(places)}')
        for k, v in ex.items():
            print('   e.g.', k, v[0], '...' + v[1][:160])
print('LABEL SCAN:', 'clean' if not bad else f'{bad} hit(s)')
sys.exit(1 if bad else 0)
