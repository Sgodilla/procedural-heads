"""Box bundle guard: the explicit allowlist that every file sent to a rented box passes (chargen P8).
Claude-written tooling code. Standard library only (Python 3.12 or later): the laptop's interpreters and a box's
python3 both run it.

Rulings (R2_RULINGS_2026-11-14.md):
  - 15:24 (h): a new M1 box script excludes DiffLocks by construction.
  - P2 Q32: serverlib/data/ ships and its shas are checked on the box.
  - The P2 review's 9(a)-(c): h3_shadow_assignments.json and the list files are trusted side only; no reserved HDRI
    and no HDRI-derived file goes to a box.
  - O31: this helper is shared by m1_bundle_guard_test and P17's m3_bundle_guard_test.
  - P6 Q36 and Q37: the bundle is an explicit allowlist; MetaHuman files go only to the put targets of server and
    render boxes.
  - The H3 code review's item 4: any bundler is an explicit allowlist.
  - The coordinator's rulings of 16 Nov on P8's Q1-Q7.

A PLAN is the list of files as they will lie in the box's work folder, one dict per file:
    {'box': 'code/scene_server/backend.py', 'sha256': <64 hex>, 'src': <the laptop file read>, 'via': <the archive
     that carries it, or None>}
'box' is relative to the work folder and '/'-separated. check_plan(plan, rules, role, pins) returns
{'ok', 'files', 'role', 'refused': [{'file', 'why': [...]}]}. It is ok only when every file passes every check:
  1. the role is one of ROLES, and the rules pass allowlist_problems();
  2. the path is well formed: relative; no '.', '..' or empty part; no part that starts with '-'; only SAFE_CHARS;
  3. no DENY entry matches it (the deny list wins over every rule);
  4. exactly ONE rule matches it. None: it is not on the allowlist. Two or more: the allowlist is ambiguous;
  5. the role is one of that rule's roles. A MetaHuman ('mh') file also needs:
     - a role in MH_ROLES;
     - a path under 'mh/', or (a placed file) exactly its rule's code/ path when the rule names its source folders;
     - a laptop source (src, and via if given) that resolves under MH_LOCAL_ROOTS (D:), and under the rule's own
       source folders (src_roots) when it names them;
  6. its sha256 is 64 lower-case hex and equals the rule's pin:
     - a fixed sha256;
     - or pins[rule.pin][box], the commit's blob ('git') or a part's pin-set ('pinset:<part>').
     A missing pin is a refusal;
  7. the rule's content check, if it has one, passes on the file's bytes: content[box] when the caller gives the
     archived bytes (the M1 box script always does), else the bytes of src;
  8. no other file in the plan has the same path;
  9. every laptop path it names (src and via, except a 'git:' blob) passes source_problem(): no DENY name or part in
     any part of the path, absolute or resolved, and nothing under TS14's PRIVATE_DIRS or a PRIVATE_NAMES folder (TS14's
     own path helper; no file is read); a regular file has one link (a hard link can reach a private file: NIT 5).
     TS14's LICENSED_ROOTS are TS14's to refuse: the caller passes the (src, box) pairs to licence_verdict() as well
     as the archives.
An empty plan is refused.
Nothing here prints a path under 'mh/' in plain. Such a path shows as 'mh/#' and the first 16 hex of its sha256
(label()).
MetaHuman file names stay on D: and on the box.
licence_verdict() runs TS14's guard (design/primitives/serverlib/licence_guard.py, imported from this tree) on the
files actually sent (the archives and any loose file) and on the laptop sources they are built from, as (src, box)
pairs. Any refusal, list problem or exception is a refusal.
check_tree() is the box-side check. The regular files under the bundle folders of the work folder must be exactly
the files of SHA256SUMS, with the same sha256s. A link, a special file, an extra file or a missing file refuses.
"""
import fnmatch
import hashlib
import os
import re
import stat
import sys
import unicodedata
from typing import Callable, NamedTuple, Optional

VERSION = 'bundle_guard_v1'
ROLES = ('server', 'render', 'judge')                 # the box roles a put targets
MH_ROLES = frozenset(('server', 'render'))            # P6 Q37: MetaHuman files go to these boxes only
CLASSES = ('code', 'mh', 'data', 'vendor')            # mh: MetaHuman or MetaHuman-derived (D: and boxes only)
MH_PREFIX = 'mh/'
MH_LOCAL_ROOTS = ('/data/chargen_data',)             # MetaHuman data is read from D: only (never ext4, never git)
SAFE_CHARS = re.compile(r'[A-Za-z0-9._+=@,-]+')       # one path part; anything else is refused (fail closed)
HEX64 = re.compile(r'[0-9a-f]{64}')
CHUNK = 1 << 20

# Denied everywhere, whatever a rule allows (fail closed). Kinds: 'name:' globs the last part, 'part:' globs any
# part, 'path:' is a whole-path pattern (rule syntax). Matched case-insensitively after Unicode NFKC, with format
# characters removed.
DENY = (
    ('name:h3_shadow_assignments.json', 'trusted side only (P2 review 9(a); P2 Q18)'),
    ('name:h3_reserve_list.json', 'the H3 list is trusted side only (P2 review 9(a); P8 Q1)'),
    ('path:code/design/primitives/serverlib/data/*list*', 'a list file of serverlib/data is trusted side only '
                                                          '(P2 review 9(a); P8 Q1)'),
    ('path:code/design/primitives/serverlib/tools/**', 'serverlib/tools/ stays on the laptop (P8 Q1)'),
    ('name:hdri_stats_frozen*', 'the frozen HDRI stats stay on the laptop (P8 Q1)'),
    ('part:hdri_frozen', 'HDRI-derived files are reserved-or-drawable data; none ships (P2 review 9(b), 9(c))'),
    ('name:*.exr', 'an HDRI image (P2 review 9(c); P3 fetches drawable images on the box by name and md5)'),
    ('name:*.hdr', 'an HDRI image (P2 review 9(c); P3 fetches drawable images on the box by name and md5)'),
    ('name:lash_roots.npz', 'removed under rule (c\'): the catalogue carries the lash_rule record (19:46)'),
    ('name:*cavity*', 'not a tier-1 map (P6 Q24)'),
    ('name:scalp.ply', 'raw MPI data (C19 (b1))'),
    ('name:smplx_base.ply', 'raw MPI data (C19 (b1))'),
    ('name:*difflocks*', 'DiffLocks (C19 (b1); ruling (h))'),
    ('name:*smpl*', 'MPI (C19 (b1))'),
    ('name:*famos*', 'MPI (C19 (b1))'),
    ('part:difflocks*', 'a DiffLocks folder (C19 (b1))'),
    ('part:nersemble_data', 'a private folder'),
    ('name:m1_box.py', 'A1\'s retired script (ruling (h)); it never runs again'),
    ('name:*.pem', 'a key'),
    ('name:*.env', 'an environment file'),
    ('name:id_rsa*', 'a key'),
    ('name:id_ed25519*', 'a key'),
    ('part:.ssh', 'a key folder'),
)


class Rule(NamedTuple):
    """One allowlist rule. pattern: a box path pattern, '/'-separated; each part is a glob of one part ('*' never
    crosses '/'); a last part '**' stands for one or more parts. unless: patterns this rule does not cover (another
    rule does). pin: 64 hex, or a key of the pins dict ('git', 'pinset:<part>'). check: (bytes, box) -> problem or
    None. src_roots: the only folders its files may be read from (an mh rule placed at an exact code/ path needs
    them)."""
    name: str
    cls: str
    pattern: str
    pin: str
    roles: frozenset
    unless: tuple = ()
    check: Optional[Callable] = None
    src_roots: tuple = ()


class GuardError(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------ paths
def _norm(s):
    s = unicodedata.normalize('NFKC', str(s))
    return ''.join(c for c in s if unicodedata.category(c) != 'Cf').casefold()


def path_problem(box):
    """Why a box path is not well formed, or None."""
    if not isinstance(box, str) or not box:
        return 'the box path is not a non-empty str'
    if box.startswith('/') or '\\' in box:
        return 'the box path is absolute or holds a backslash'
    for p in box.split('/'):
        if p in ('', '.', '..'):
            return "the box path has an empty, '.' or '..' part"
        if p.startswith('-'):
            return "a part of the box path starts with '-'"
        if not SAFE_CHARS.fullmatch(p):
            return 'a part of the box path holds a character outside [A-Za-z0-9._+=@,-]'
    return None


def label(box):
    """The box path as printed: a path under mh/ shows only its hash (MetaHuman names stay on D: and the box)."""
    if not isinstance(box, str):
        return '<not a str>'
    if box.startswith(MH_PREFIX):
        return MH_PREFIX + '#' + hashlib.sha256(box.encode('utf-8', 'surrogatepass')).hexdigest()[:16]
    return box


def pattern_problem(pattern):
    if not isinstance(pattern, str) or not pattern or pattern.startswith('/') or '\\' in pattern:
        return 'a pattern is not a relative, non-empty str'
    parts = pattern.split('/')
    if any(p == '' for p in parts):
        return 'a pattern has an empty part'
    if '**' in parts[:-1] or any('**' in p and p != '**' for p in parts):
        return "'**' may only be a whole last part"
    if parts == ['**']:
        return "a bare '**' would allow everything"
    return None


def match(pattern, box, fold=False):
    """True when box matches pattern: part by part, fnmatch on one part, a last '**' takes one or more parts."""
    pp, bp = pattern.split('/'), box.split('/')
    if fold:
        pp, bp = [_norm(x) for x in pp], [_norm(x) for x in bp]
    if pp[-1] == '**':
        head = pp[:-1]
        if len(bp) <= len(head):
            return False
        return all(fnmatch.fnmatchcase(b, p) for b, p in zip(bp[:len(head)], head))
    if len(pp) != len(bp):
        return False
    return all(fnmatch.fnmatchcase(b, p) for b, p in zip(bp, pp))


def denied(box, deny=None):
    """The reasons the deny list refuses box (empty: none)."""
    out = []
    parts = box.split('/')
    for spec, why in (DENY if deny is None else deny):
        kind, _, pat = spec.partition(':')
        pn = _norm(pat)
        if kind == 'name':
            hit = fnmatch.fnmatchcase(_norm(parts[-1]), pn)
        elif kind == 'part':
            hit = any(fnmatch.fnmatchcase(_norm(p), pn) for p in parts)
        elif kind == 'path':
            hit = match(pat, box, fold=True)
        else:
            raise GuardError(f'deny entry of unknown kind {spec!r}')
        if hit:
            out.append(f'denied: {why}')
    return out


def rule_covers(rule, box):
    return match(rule.pattern, box) and not any(match(u, box) for u in rule.unless)


def matching_rules(rules, box):
    return [r for r in rules if rule_covers(r, box)]


def placed(rule):
    """An mh rule for one MetaHuman file placed at an exact code/ path (where the loaders read it), with the folders it
    is read from: no glob character in its pattern."""
    return (rule.cls == 'mh' and rule.pattern.startswith('code/') and bool(rule.src_roots)
            and not any(c in rule.pattern for c in '*?[') and not rule.unless)


def allowlist_problems(rules):
    """The allowlist's own faults: a bad class, role, pattern or pin; a repeated name; an mh rule that a judge could
    receive, or outside mh/; a code rule outside code/."""
    out, names = [], set()
    if not rules:
        return ['the allowlist is empty']
    for r in rules:
        if not isinstance(r, Rule):
            out.append(f'a rule is not a Rule: {type(r).__name__}')
            continue
        if r.name in names:
            out.append(f'rule {r.name}: the name is used twice')
        names.add(r.name)
        if r.cls not in CLASSES:
            out.append(f'rule {r.name}: unknown class {r.cls!r}')
        if not isinstance(r.roles, frozenset) or not r.roles or not r.roles <= set(ROLES):
            out.append(f'rule {r.name}: roles must be a non-empty frozenset of {ROLES}')
        for p in (r.pattern,) + tuple(r.unless):
            why = pattern_problem(p)
            if why:
                out.append(f'rule {r.name}: {why}')
        if not (HEX64.fullmatch(str(r.pin)) or r.pin == 'git' or str(r.pin).startswith('pinset:')):
            out.append(f'rule {r.name}: the pin is not 64 hex, git or pinset:<part>')
        if r.cls == 'mh':
            if not isinstance(r.roles, frozenset) or not r.roles <= MH_ROLES:
                out.append(f'rule {r.name}: an mh rule may name only the roles {sorted(MH_ROLES)} (P6 Q37)')
            if not (r.pattern.startswith(MH_PREFIX) or placed(r)):
                out.append(f'rule {r.name}: an mh rule lies under {MH_PREFIX}, or is one exact code/ path with its '
                           f'source folders (a placed file)')
        elif r.pattern.startswith(MH_PREFIX):
            out.append(f'rule {r.name}: only an mh rule lies under {MH_PREFIX}')
        if r.src_roots and (r.cls != 'mh' or not isinstance(r.src_roots, tuple)
                            or not all(isinstance(x, str) and os.path.isabs(x) for x in r.src_roots)):
            out.append(f'rule {r.name}: src_roots are absolute folders of an mh rule')
        if r.cls == 'code' and not r.pattern.startswith('code/'):
            out.append(f'rule {r.name}: a code rule lies under code/')
        if r.check is not None and not callable(r.check):
            out.append(f'rule {r.name}: its check is not callable')
    return out


# ------------------------------------------------------------------------------------------------------------ hashing
def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(CHUNK), b''):
            h.update(b)
    return h.hexdigest()


def under_roots(path, roots=None):
    """True when path (resolved, links followed) lies under one of roots (resolved too)."""
    if not isinstance(path, str) or not path:
        return False
    rp = os.path.realpath(path)
    for r in (MH_LOCAL_ROOTS if roots is None else roots):
        rr = os.path.realpath(r)
        if rp == rr or rp.startswith(rr.rstrip('/') + '/'):
            return True
    return False


def source_problem(src, lg=None, deny=None):
    """Why the laptop file src may not be read for a box, or None. Checked on its absolute and on its resolved path:
      - a DENY 'name:' or 'part:' pattern matches any part of the path (case-folded, as the box path is);
      - it lies under one of TS14's PRIVATE_DIRS or in a folder named in PRIVATE_NAMES (TS14's own helper).
    Then, once both forms pass, the resolved file is stat'ed (never read): a regular file with more than one link is
    refused, as a hard link can reach a private file whatever its path says (NIT 5). A missing file is the
    caller's to refuse. No file is read or listed. TS14's LICENSED_ROOTS are TS14's to refuse (licence_verdict on the
    (src, box) pairs)."""
    if not isinstance(src, str) or not src or not os.path.isabs(src):
        return 'the source is not an absolute path'
    try:
        g = licence_module(lg)
        private = g._private_reason
    except Exception as x:                                # no helper: nothing may be read (fail closed)
        return f'TS14\'s private-path helper could not run ({type(x).__name__})'
    for real in (False, True):                           # the resolved form only once the written one passes, so a
        form = os.path.realpath(src) if real else os.path.abspath(src)     # private path is never even stat'ed
        parts = [_norm(p) for p in form.split('/') if p]
        for spec, why in (DENY if deny is None else deny):
            kind, _, pat = spec.partition(':')
            if kind in ('name', 'part') and any(fnmatch.fnmatchcase(p, _norm(pat)) for p in parts):
                return f'its source path is denied: {why}'
        try:
            r = private(form, walk=False)
        except Exception as x:
            return f'TS14\'s private-path helper could not run ({type(x).__name__})'
        if r:
            return f'its source is {r}'
    try:
        st = os.stat(form)                               # the resolved form: the last one checked above
    except FileNotFoundError:
        return None
    except OSError as x:
        return f'its source cannot be stat\'ed ({type(x).__name__})'
    if stat.S_ISREG(st.st_mode) and st.st_nlink != 1:
        return f'its source is a regular file with {st.st_nlink} links (a hard link may reach a private file)'
    return None


# ------------------------------------------------------------------------------------------------------------ the plan
def check_plan(plan, rules, role, pins, mh_roots=None, deny=None, content=None, lg=None):
    """The verdict on a plan (see the module text). Every file is checked; every reason is kept. content: {box path:
    the bytes as archived} for the files whose rule has a content check (None: the bytes of src)."""
    refused = []
    if role not in ROLES:
        return {'ok': False, 'files': 0, 'role': str(role)[:40],
                'refused': [{'file': '*', 'why': [f'unknown box role (roles: {ROLES}); every file is refused']}]}
    probs = allowlist_problems(rules)
    if probs:
        return {'ok': False, 'files': 0, 'role': role,
                'refused': [{'file': '*', 'why': ['allowlist: ' + p for p in probs]}]}
    if not isinstance(plan, (list, tuple)) or not plan:
        return {'ok': False, 'files': 0, 'role': role, 'refused': [{'file': '*', 'why': ['the plan is empty']}]}
    if not isinstance(pins, dict):
        return {'ok': False, 'files': 0, 'role': role, 'refused': [{'file': '*', 'why': ['no pins']}]}
    seen = {}
    for i, e in enumerate(plan):
        box = e.get('box') if isinstance(e, dict) else None
        why = []
        bad = path_problem(box)
        if bad:
            refused.append({'file': f'#{i}', 'why': [bad]})
            continue
        if box in seen:
            why.append(f'the same box path as file #{seen[box]}')
        seen.setdefault(box, i)
        why += denied(box, deny)
        for k in ('src', 'via'):
            v = e.get(k)
            if isinstance(v, str) and not v.startswith('git:'):
                bad = source_problem(v, lg, deny)
                if bad:
                    why.append(f'its {k}: {bad}')
        rs = matching_rules(rules, box)
        if not rs:
            why.append('not on the allowlist')
        elif len(rs) > 1:
            why.append('matches more than one rule: ' + ', '.join(r.name for r in rs) + ' (an ambiguous allowlist)')
        else:
            r = rs[0]
            if role not in r.roles:
                why.append(f'rule {r.name} does not go to a {role} box (it goes to {sorted(r.roles)})')
            if r.cls == 'mh':
                if role not in MH_ROLES:
                    why.append(f'a MetaHuman file goes only to {sorted(MH_ROLES)} boxes, not to a {role} box (P6 Q37)')
                if not (box.startswith(MH_PREFIX) or (placed(r) and box == r.pattern)):
                    why.append(f'a MetaHuman file lies under {MH_PREFIX} on the box (or at its placed rule\'s path)')
                for k in ('src', 'via'):
                    v = e.get(k)
                    if (k == 'src' or v is not None) and not under_roots(v, mh_roots):
                        why.append(f'its {k} is not on D: (MetaHuman data stays on D: and boxes)')
            if r.src_roots and not under_roots(e.get('src'), r.src_roots):
                why.append(f'rule {r.name}: its src is not under the rule\'s source folders')
            sha = e.get('sha256')
            if not isinstance(sha, str) or not HEX64.fullmatch(sha):
                why.append('no valid sha256')
            else:
                want = r.pin if HEX64.fullmatch(r.pin) else (pins.get(r.pin) or {}).get(box)
                if want is None:
                    why.append(f'rule {r.name}: no pin for this file ({r.pin})')
                elif sha != want:
                    why.append(f'rule {r.name}: sha256 {sha[:16]} is not the pinned {want[:16]}')
            if r.check is not None:
                try:
                    if content is not None:
                        data = content.get(box)
                        if not isinstance(data, bytes):
                            raise LookupError('no archived bytes')
                    else:
                        with open(e.get('src'), 'rb') as f:
                            data = f.read()
                    bad = r.check(data, box)
                except Exception as x:                       # a check that cannot run refuses
                    bad = f'its content check failed ({type(x).__name__})'
                if bad:
                    why.append(f'rule {r.name}: {bad}')
        if why:
            refused.append({'file': label(box), 'why': why})
    return {'ok': not refused, 'files': len(plan), 'role': role, 'refused': refused}


def require_plan(plan, rules, role, pins, **kw):
    v = check_plan(plan, rules, role, pins, **kw)
    if not v['ok']:
        raise GuardError(verdict_text(v))
    return v


def verdict_text(v, limit=40):
    """The verdict as text. A refusal keeps its summary line and, once each with its file count, every reason that
    says where a file 'goes only to' (a role refusal, P6 Q37); only the per-file row list is cut at LIMIT (L1a patch
    4 v2: a judge refusal of 47 or more rows had lost its 'goes only to' line)."""
    if v['ok']:
        return f"bundle guard: CLEAN, {v['files']} files to a {v['role']} box"
    rows = [f"bundle guard: REFUSED, {len(v['refused'])} refused of {v['files']} files to a {v['role']} box"]
    only = {}
    for r in v['refused']:
        for w in r['why']:
            if 'goes only to' in w:
                only[w] = only.get(w, 0) + 1
    rows += [f"  {w} ({n} file{'' if n == 1 else 's'})" for w, n in sorted(only.items())]
    for r in v['refused'][:limit]:
        rows.append(f"  {r['file']}: " + '; '.join(r['why']))
    if len(v['refused']) > limit:
        rows.append(f"  ... and {len(v['refused']) - limit} more")
    return '\n'.join(rows)


# ------------------------------------------------------------------------------------------------------------ TS14
def licence_module(lg=None):
    """TS14's guard of this tree (design/primitives/serverlib/licence_guard.py), or the module the caller gives."""
    if lg is not None:
        return lg
    here = os.path.dirname(os.path.abspath(__file__))
    p = os.path.join(os.path.dirname(here), 'design', 'primitives', 'serverlib')
    if p not in sys.path:
        sys.path.insert(0, p)
    import licence_guard
    if os.path.realpath(os.path.dirname(licence_guard.__file__)) != os.path.realpath(p):
        raise GuardError('licence_guard was not loaded from this tree')
    return licence_guard


def licence_verdict(items, lg=None):
    """TS14's verdict on what is sent: items are (laptop file, box path) pairs. (ok, text). Fail closed: no items, a
    refusal, a list problem or any exception is not ok. TS14 prints no plain archive member name."""
    if not items:
        return False, 'licence guard: nothing to check (an empty upload is refused)'
    try:
        g = licence_module(lg)
        v = g.check_bundle(g.manifest_from_paths([(str(a), str(b)) for a, b in items]))
    except Exception as x:
        return False, f'licence guard: could not run ({type(x).__name__}); nothing may be sent'
    if v.get('ok') is not True:
        lst = v.get('list') or {}
        rows = [f"licence guard: REFUSED, {len(v.get('refused') or [])} refused of {v.get('files')} files"]
        if lst.get('error') is not None:
            rows.append(f"  list refused: {lst['error']}")
        for r in (v.get('refused') or [])[:40]:
            rows.append(f"  {label(str(r.get('path')))}: " + '; '.join(str(w) for w in r.get('why') or []))
        return False, '\n'.join(rows)
    return True, f"licence guard: CLEAN, {v.get('files')} files"


# ------------------------------------------------------------------------------------------------------------ sums
def read_sums(text):
    """{box path: sha256} of 'sha256  path' lines (sha256sum's text form). A malformed, repeated or ill-formed path
    line raises GuardError."""
    out = {}
    if not isinstance(text, str):
        raise GuardError('SHA256SUMS is not text')
    for n, ln in enumerate(text.split('\n'), 1):
        if ln == '':
            continue
        m = re.fullmatch(r'([0-9a-f]{64})  (.+)', ln)
        if not m:
            raise GuardError(f'SHA256SUMS line {n} is not "sha256  path"')
        p = m.group(2)
        bad = path_problem(p)
        if bad:
            raise GuardError(f'SHA256SUMS line {n}: {bad}')
        if p in out:
            raise GuardError(f'SHA256SUMS line {n}: {label(p)} is listed twice')
        out[p] = m.group(1)
    if not out:
        raise GuardError('SHA256SUMS lists no file')
    return out


def sums_text(entries):
    """SHA256SUMS text of {box path: sha256}, sorted by path."""
    return ''.join(f'{entries[p]}  {p}\n' for p in sorted(entries))


def check_tree(root, sums, tops):
    """The box-side check of the work folder root: every regular file under root/<top> for top in tops must be listed
    in sums ({box path: sha256}) with the same sha256, every listed file must be there, and every listed path must lie
    under one of tops. A link, a special file or a folder that cannot be read is a problem. Returns the problems
    (empty: clean); links are never followed."""
    probs, found = [], set()
    tops = tuple(tops)
    if not tops or any(path_problem(t) or '/' in t for t in tops):
        return ['the bundle folders are not plain names']
    for p in sums:
        if p.split('/', 1)[0] not in tops:
            probs.append(f'{label(p)}: listed outside the bundle folders')
    for t in tops:
        top = os.path.join(root, t)
        try:
            st = os.lstat(top)
        except OSError:
            if any(p.split('/', 1)[0] == t for p in sums):
                probs.append(f'{t}/: missing')
            continue
        if not stat.S_ISDIR(st.st_mode):
            probs.append(f'{t}: not a folder')
            continue
        stack = [top]
        while stack:
            d = stack.pop()
            try:
                names = sorted(os.listdir(d))
            except OSError as x:
                probs.append(f'{label(os.path.relpath(d, root))}: cannot be listed ({type(x).__name__})')
                continue
            for n in names:
                full = os.path.join(d, n)
                rel = os.path.relpath(full, root).replace(os.sep, '/')
                st = os.lstat(full)
                if stat.S_ISDIR(st.st_mode):
                    stack.append(full)
                elif stat.S_ISREG(st.st_mode):
                    found.add(rel)
                    want = sums.get(rel)
                    if want is None:
                        probs.append(f'{label(rel)}: not in SHA256SUMS (an extra file)')
                    elif sha_file(full) != want:
                        probs.append(f'{label(rel)}: sha256 differs from SHA256SUMS')
                else:
                    probs.append(f'{label(rel)}: a link or special file')
    for p in sorted(set(sums) - found):
        if p.split('/', 1)[0] in tops:
            probs.append(f'{label(p)}: missing')
    return probs
