"""train1: what may go to the training machine. Run on everything before it is sent; exit 1 = nothing is sent.
  python3 -I upload_guard.py PATH...     PATH: a .tar (every member is checked), a folder (walked), or one file
Refused anywhere: a file named seen_face_gap.json (per-person truth figures) and any .npz (true-head tables, masks).
A data tar may hold ONLY: <set>/train.jsonl, <set>/val.jsonl, <set>/system_r3a_code.txt, <set>/images/<sha256>.jpg.
A plain file may only be a turn list (ck_turns.json, turns_<set>.json). A folder is the code folder: no pictures, no data."""
import os, re, sys, tarfile
MEMBER = re.compile(r'^(\./)?[a-z0-9_]+/(train\.jsonl|val\.jsonl|system_r3a_code\.txt|images/[0-9a-f]{64}\.jpg)$')
PLAIN = re.compile(r'^(ck_turns|turns_[a-z0-9_]+)\.json$')
CODE_OK = ('.py', '.sh', '.pyc', '.txt')


def never(name):
    b = os.path.basename(name.rstrip('/'))
    return b == 'seen_face_gap.json' or b.lower().endswith('.npz') or 'seen_face_gap' in b


def check(path):
    bad = []
    if os.path.isdir(path):
        for root, _d, files in os.walk(path):
            for f in files:
                p = os.path.join(root, f)
                if never(f) or not f.endswith(CODE_OK):
                    bad.append(p)
    elif path.endswith('.tar'):
        with tarfile.open(path) as t:
            for m in t:
                if never(m.name):
                    bad.append(f'{path}: {m.name}')
                elif m.isdir():
                    continue
                elif not m.isfile() or not MEMBER.match(m.name):
                    bad.append(f'{path}: {m.name} (not on the list of what a data tar may hold)')
    else:
        if never(path) or not PLAIN.match(os.path.basename(path)):
            bad.append(path)
    return bad


def main():
    bad = [b for p in sys.argv[1:] for b in check(p)]
    for p in sys.argv[1:]:
        if not os.path.exists(p):
            bad.append(p + ' (missing)')
    if bad:
        print('UPLOAD REFUSED:', len(bad), 'file(s) may not go to the machine:')
        for b in bad[:20]:
            print('  ', b)
        sys.exit(1)
    print('upload guard ok:', len(sys.argv) - 1, 'path(s)')


if __name__ == '__main__':
    main()
