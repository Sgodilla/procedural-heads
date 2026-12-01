"""Part keys and UNKNOWN states: how the scene worker follows the document (BUILD_PLAN 1.3, rules C1-C4). chargen
scene_server M0, 12 Nov 2026. Standard library only: imported by the episode process (Python 3.12) and by the worker
(Blender's Python 3.13).

C1  The authority derives a part spec per part from the document: the resolved slot values, the seeds and the keys of
    the upstream parts. The spec's sha256 (canonical JSON) is the part's key. The worker builds a part from its spec
    only; it never sees the call history.
C2  Lazy: primitives change the document (and the authority's numpy face) only. Before a render or a digest the
    authority sends the specs whose keys changed (materialize).
C3  Write-ahead invalidation: the worker marks a part UNKNOWN before it touches it and stores the new key only after
    the build succeeded. A failed build leaves the part UNKNOWN, so the next materialize rebuilds it from scratch.
C4  Fixed order, clear before apply: face, eyes, hair, brows, beard, lashes, top, skin chain, env, camera.

ABSENT: a part the document does not have (never added, or removed) has the fixed key
ABSENT, distinct from None. Downstream specs carry it in 'up', so a removed part and a never-had part give the same
downstream keys, byte for byte. None stays what it was: an upstream part that is not built (refused).
"""
import hashlib
import json

PARTS = ('face', 'eyes', 'hair', 'brows', 'beard', 'lashes', 'top', 'skin', 'env', 'camera')
DEPENDS = {                      # C4 table: the upstream parts whose keys enter a part's spec
    'face': (),
    'eyes': ('face',),
    'hair': ('face',),
    'brows': ('face',),
    'beard': ('face', 'hair'),
    'lashes': ('face',),         # + makeup.mascara slots (M3)
    'top': ('face',),
    'skin': ('face', 'hair', 'brows', 'beard', 'top'),   # + skin and makeup slots; 'face': the albedo pick,
    #                                                      bust_match and the redness landmarks read the head's geometry
    'env': ('face',),            # C4 lists none, but the rig is placed around head.frame's centre (C5.12: the EnvPrims
    #                              target is recomputed per face key), so a face change re-places the lights
    'camera': ('face',),         # resolved from head.frame at resolution time, then held (S56)
}
M0_PARTS = ('face', 'env', 'camera')    # what the M0 worker builds; every other part is refused at call time
EMPTY, UNKNOWN, OK = 'EMPTY', 'UNKNOWN', 'OK'
ABSENT = 'ABSENT'      # the key of a part the document does not have: never a sha256, so never a built part's key


def canon_json(obj):
    """Canonical JSON text of a spec: sorted keys, no spaces, no NaN/Infinity (ValueError), UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False)


def spec_key(spec):
    """sha256 hex of a part spec's canonical JSON (the 'key' field itself, if present, is left out)."""
    body = {k: v for k, v in spec.items() if k != 'key'}
    return hashlib.sha256(canon_json(body).encode('utf-8')).hexdigest()


def with_keys(specs, absent=()):
    """specs: {part: spec without upstream keys}; absent: the parts the document does not have. Returns
    [(part, spec)] in PARTS order, each spec given its upstream parts' keys ('up': {part: key}) and its own 'key'. An
    absent upstream part gives ABSENT; an upstream part that is neither sent nor absent gives None (the worker treats
    that as 'not built' and refuses). Unknown parts, and a part both sent and absent, raise ValueError."""
    bad = sorted((set(specs) | set(absent)) - set(PARTS))
    if bad:
        raise ValueError(f'unknown parts {bad}')
    both = sorted(set(specs) & set(absent))
    if both:
        raise ValueError(f'parts both sent and absent: {both}')
    keys, out = {p: ABSENT for p in absent}, []
    for p in PARTS:
        if p not in specs:
            continue
        s = dict(specs[p], part=p, up={u: keys.get(u) for u in DEPENDS[p]})
        s['key'] = spec_key(s)
        keys[p] = s['key']
        out.append((p, s))
    return out


class PartCache:
    """The worker's record of what it holds: per part a status (EMPTY, UNKNOWN, OK) and the key of the spec it was
    built from. needs() is True unless the part is OK at exactly that key."""

    def __init__(self):
        self.state = {p: (EMPTY, None) for p in PARTS}
        self.builds = {p: 0 for p in PARTS}
        self.failures = {p: 0 for p in PARTS}

    def status(self, part):
        return self.state[part][0]

    def key(self, part):
        st, k = self.state[part]
        return k if st == OK else None

    def upkey(self, part):
        """The key a downstream spec must carry for this part as held: its key when OK, ABSENT when the worker holds
        none of it (EMPTY: never built, or dropped), None when UNKNOWN (a downstream build is refused)."""
        st, k = self.state[part]
        return k if st == OK else (ABSENT if st == EMPTY else None)

    def drop(self, part):
        """The part was removed from the scene (its objects and the state it left are gone): EMPTY again, exactly as
        a part that was never built (Q9: removed equals never-had)."""
        self.state[part] = (EMPTY, None)

    def needs(self, part, key):
        st, k = self.state[part]
        return not (st == OK and k == key)

    def begin(self, part):
        """Write-ahead: the part is UNKNOWN from now until commit()."""
        self.state[part] = (UNKNOWN, None)

    def commit(self, part, key):
        self.state[part] = (OK, key)
        self.builds[part] += 1

    def fail(self, part):
        self.state[part] = (UNKNOWN, None)
        self.failures[part] += 1

    def invalidate_from(self, part):
        """Mark a part and every part downstream of it UNKNOWN (a dependency changed under them)."""
        hit = {part}
        for p in PARTS:
            if p == part or any(u in hit for u in DEPENDS[p]):
                hit.add(p)
                if self.state[p][0] != EMPTY:
                    self.state[p] = (UNKNOWN, None)
        return sorted(hit, key=PARTS.index)

    def report(self):
        return {p: {'status': s, 'key': k, 'builds': self.builds[p], 'failures': self.failures[p]}
                for p, (s, k) in self.state.items()}

    def downstream(self, part):
        """The parts whose specs carry `part`'s key, directly or through another part (PARTS order)."""
        hit, out = {part}, []
        for p in PARTS:
            if p != part and any(u in hit for u in DEPENDS[p]):
                hit.add(p)
                out.append(p)
        return out

    def materialize(self, specs, build):
        """Bring the cache to `specs` ([(part, spec)] in PARTS order, from with_keys): for each part whose key differs,
        mark UNKNOWN, call build(part, spec), then commit the key. An exception in build leaves that part UNKNOWN and
        is raised again (the parts after it are not touched). Returns the parts built. A held part downstream of a
        rebuilt one that `specs` does not send is marked UNKNOWN before the build (review S4: it was built on the old
        upstream; a render refuses it, and the next materialize that sends it rebuilds it)."""
        built = []
        seen = set()
        sent = {p for p, _ in specs}
        for p, s in specs:
            if p in seen:
                raise ValueError(f'part {p} twice')
            seen.add(p)
            if p not in PARTS:
                raise ValueError(f'unknown part {p}')
            if s.get('key') != spec_key(s):
                raise ValueError(f'part {p}: the key does not match the spec')
            if not self.needs(p, s['key']):
                continue
            self.begin(p)
            for q in self.downstream(p):
                if q not in sent and self.state[q][0] != EMPTY:
                    self.state[q] = (UNKNOWN, None)
            try:
                build(p, s)
            except BaseException:
                self.fail(p)
                raise
            self.commit(p, s['key'])
            built.append(p)
        return built
