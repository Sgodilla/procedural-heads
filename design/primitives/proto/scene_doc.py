"""The character document, the live scene and the canonical file of the prototype scene server (SPEC D2; graphics
review 1 problem 1, training review 1 problem 3, rules review 1 P5/P11).

Two views of one character, kept by two independent pieces of code:

  Document  the compact program that submit exports. The face in the api.json v2 document order: start_from,
            fit_measured, one mix per region (absolute against the base), then EVERY delta (face.adjust_*) in call
            order (nothing merged, so no exported call is out of its range). The other parts: one slot per parameter.
            On the real server's path (a document made with sums=True: a backend-backed server or its replay; R2
            ruling 2 of 15 Nov 2026) the deltas are written instead as each feature's SUMMED delta since the start or
            fit, one generator-only face.set_delta(feature, total_mm) per feature in FACE_ADJUST order, a zero sum
            included (SPEC S2, Y-11: the apply-time clamp keeps every sum within +-R, to an ulp, so the replay server
            applies each total as written and never clamps). Sim2 and the test worlds keep the v3.3 form above.
  Scene     the live state as a renderer would hold it, built call by call: per face region the weights as exact
            coefficients (base, preset share, summed controls), per hair / beard / makeup op the resolved value of
            every concrete region. It is what the reward's rebuild must equal.

submit replays the exported file in a fresh server and compares BOTH: the replayed document with the live document,
and the replayed scene with the live scene. A lossy or misordered export (a merged out-of-range call, a remove moved
after a set, a mix dropped) changes the scene even when it keeps the document, so it is caught.

Rules (api.json v2 "pure_slots" and the primitive docs; each one is a test in proto/tests/):
  - face.start_from takes no arguments (one start pool); with the start the face already has it changes nothing
    (re-running a first cell keeps the edits); the first start resets the fit, the mixes and the deltas;
  - face.fit_measured is absolute and idempotent: it replaces any earlier fit and clears the deltas; mixes stay;
  - face.mix_region: one slot per region, against the base (start or fit); share 0 removes it; reset_region removes it;
  - face deltas are relative and sum; the summed delta of each feature since the start (or fit) stays inside the
    per-call range, clamped when applied on both servers (SPEC Y-11; no absolute pool p1-p99 box is built: R2 ruling
    (b) of 15 Nov 2026); deltas apply on top of the mixes, so their order against mixes does not matter; on the real
    server's path the file writes each feature's sum once (face.set_delta: a trusted replay sets the sum; the agent
    endpoint refuses it);
  - remove is a state: hair / brows / beard / top .remove() clears the part and marks it removed; a later set call of
    that part clears the mark; the file emits the mark alone;
  - hair.grow_* replaces the groom and clears every strand op; colour, scalp shade, part tone, fibre radius and the
    hairline calls stay (api.json v2 hair.grow_style); beard.grow_style replaces the beard;
  - a region selector 'all' is emitted first and clears the region slots of the same call, so a later 'all' write wins
    for every region, in the scene and in the file (hair.thin excepted: its 'all' is a layer of its own);
  - selectors left out take their default (set_length(length_mm=...) is region="all"), so one region has one slot;
  - makeup.remove(product) deletes that product's slots (no makeup is the default); expr.reset clears the expression;
  - env.add_light keeps its light's name (S70): the call's own, or the server's light<n> from a counter that never
    goes back and skips the names in use; a name in use is refused (env.add_light always adds), and remove_light finds
    a light by that name.
  - one world slot: env.set_hdri and env.set_grey_world fill the same slot, so a
    document holds at most one of them; a call of one drops the other's slot (the later call wins; the server's reply
    notes the replace). A call of the same row merges into its slot as every slot does.
The canonical file is parsed back with ast as literal calls only (never exec): parse_program().
"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # design/primitives
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import dsl  # noqa: E402

LANG = dsl.Lang(skills_md=None)
CHAR_NS = list(dsl.CHAR_NS)
SHOT_NS = list(dsl.SHOT_NS)
HAIR_ORDER = list(dsl.HAIR_ORDER)
SELECTOR_ARGS = ('region', 'part', 'product')
REMOVABLE = ('hair', 'brows', 'beard', 'top')
REMOVE_KEEPS = {'hair': 'hair.set_colour'}           # R3b: what <part>.remove() keeps (the brows take the hair colour)
GROW = ('hair.grow_style', 'hair.grow_coily', 'hair.grow_twists', 'hair.grow_braids')
WORLD = ('env.set_hdri', 'env.set_grey_world')       # P3 Q7: one world slot (each call drops the other's slot)
EXPR_NAMED = ('expr.set', 'expr.set_preset')         # expressions: one dial under two names (a server that
#                                                      builds 'expr' adds expr.set: exprlib.basis.register)
# what a new groom keeps (api.json v2 hair.grow_style: "colour, scalp shade, part tone, fibre radius and the hairline
# calls stay"; the hairline calls are the ones hairline_for makes plus the edge and baby hairs). Every other hair slot
# is a strand op and is cleared.
GROW_KEEPS = {'hair.set_colour', 'hair.set_scalp_shade', 'hair.set_part_tone', 'hair.set_fibre_radius',
              'hair.move_hairline', 'hair.set_hairline_edge', 'hair.thin', 'hair.add_baby_hairs'}
FACE_REGIONS = tuple(LANG.prims['face.mix_region']['region']['range'])
FACE_ADJUST = tuple(n for n in LANG.prims if n.startswith('face.adjust_'))
FIT = 'face.fit_measured'
SET_DELTA = 'face.set_delta'           # generator-only: the real server's export / replay form of a summed delta
SET_SHAPE = 'face.set_shape'           # the fitter round: the full identity shape (405 frozen weight-space numbers)
SHAPE_N = 405                          # e2lib.WeightSpace: 15 groups x 27 free zero-sum directions
SHAPE_DECIMALS = 4                     # the file's form: every weight rounded once, when the call is applied
RELATIVE_FACE = set(FACE_ADJUST)


def strand_ops(slots):
    """Hair slots a groom carries (cleared by a new groom; refused in a script without a grown style)."""
    return [k for k in slots if k[0].startswith('hair.') and k[0] not in GROW_KEEPS and k[0] not in GROW
            and k[0] != 'hair.remove']
MAKEUP_PRODUCT = {n: ('brows' if n == 'makeup.fill_brows' else n.split('.', 1)[1].replace('set_', '', 1))
                  for n in LANG.prims if n.startswith('makeup.') and n != 'makeup.remove'}
MAX_FILE_CHARS, MAX_FILE_CALLS = 262144, 1024


def selector_of(name):
    """(argument, enum) of the call's slot selector, or (None, None)."""
    A = LANG.prims.get(name, {})
    if name == 'makeup.set_sculpt':
        return 'kind', list(A['kind']['range'])
    for s in SELECTOR_ARGS:
        if s in A and name != 'makeup.remove':
            r = A[s].get('range')
            return s, (list(r) if isinstance(r, list) else None)
    return None, None


def canon(name, kw):
    """The call's arguments with a left-out selector set to its default (one region, one slot). face.set_shape: its
    weights rounded once to SHAPE_DECIMALS (the file's form; a replay applies them as written)."""
    if name == SET_SHAPE and isinstance(kw.get('weights'), list):
        kw = dict(kw, weights=[round(float(x), SHAPE_DECIMALS) + 0.0 for x in kw['weights']])
    s, _ = selector_of(name)
    if s and s not in kw:
        d = LANG.prims[name][s].get('default')
        if d is not None:
            kw = dict(kw, **{s: d})
    return kw


# 'all' is a layer of its own (not "every region") for these calls: hairline_for thins crown, top, then all, and the
# generator draws crown / top thinning on top of the whole-head share (mhc_spec HAIRLINE). Prototype choice for SPEC v2.
ALL_LAYER = {'hair.thin'}
CLEARING = set(GROW) | {'beard.grow_style'}          # calls that clear other slots of their part: emitted first


def has_all(name):
    """True if region 'all' of this call means every region (a later 'all' write overrides them)."""
    s, enum = selector_of(name)
    return bool(s and enum and 'all' in enum and name not in ALL_LAYER)


def _sel(name, kw):
    s, _ = selector_of(name)
    return ((s, kw[s]),) if s and s in kw else ()


# ------------------------------------------------------------------------------------------- document
class Document:
    """Copy-on-write: every change replaces a container, never mutates a shared one, so copy() is shallow."""
    __slots__ = ('face_start', 'face_fit', 'face_mix', 'face_ops', 'face_sum', 'face_epoch', 'feat_serial', 'slots',
                 'seq', 'sums', 'face_shape')

    def __init__(self, lang=None, sums=False):
        self.face_start = None          # None (no start) or {} (the one start pool; {} is falsy: test `is not None`)
        self.face_fit = None            # fit_measured kwargs (absolute; replaced by the next fit)
        self.face_mix = {}              # region -> {'preset', 'share'} (absolute against the base)
        self.face_ops = ()              # ((face.adjust_<f>, kwargs), ...) since the start or fit, in call order
        self.face_sum = {}              # face.adjust_<f> -> summed applied delta since the start or fit (mm)
        self.face_shape = None          # face.set_shape's weights (a tuple of SHAPE_N; absolute; replaces a fit)
        self.face_epoch = 0             # version id of the last start / fit / mix / reset (changes every feature)
        self.feat_serial = {}           # face.adjust_<f> -> version id of its last edit
        self.slots = {}                 # (name, selector) -> kwargs (never mutated in place)
        self.seq = 0                    # the light counter: one step per light added, more to skip a name in use
        self.sums = bool(sums)          # the real server's path (R2 ruling 2): the file writes face.set_delta sums

    def copy(self):
        d = Document.__new__(Document)
        for k in Document.__slots__:
            setattr(d, k, getattr(self, k))
        return d

    @property
    def face_delta(self):
        """Summed mm per adjust_<feature> (what the synthetic measure service reads)."""
        return dict(self.face_sum)

    def n_face_edits(self):
        return len(self.face_ops) + len(self.face_mix) + (self.face_fit is not None) + (self.face_shape is not None)

    def key(self):
        return (self.face_start is not None, tuple(sorted((self.face_start or {}).items())),
                tuple(sorted((self.face_fit or {}).items())),
                tuple(sorted((r, tuple(sorted(m.items()))) for r, m in self.face_mix.items())), self.face_ops,
                self.face_shape,
                tuple(sorted(((k, tuple(sorted(v.items(), key=lambda x: x[0]))) for k, v in self.slots.items()),
                             key=repr)))

    def lights(self):
        """name -> slot key of each light: the name it was added under (the call's own or the server's light<n>; S70)"""
        return {_light_name(k, v): k for k, v in self.slots.items() if k[0] == 'env.add_light'}

    # --------------------------------------------------------------------------------------- apply
    def apply(self, name, kw, vid):
        """Apply one validated call; True if the document changed."""
        ns, verb = name.split('.', 1)
        if ns in ('measure', 'render', 'doc'):
            return False
        if name == 'face.start_from':
            start = canon_start(kw)
            if self.face_start == start:
                return False
            self.face_start, self.face_fit, self.face_mix = start, None, {}
            self.face_ops, self.face_sum, self.feat_serial = (), {}, {}
            self.face_shape = None
            self.face_epoch = vid
            return True
        if name == FIT:
            fit = dict(kw)
            if self.face_fit == fit and not self.face_ops:
                return False                                     # idempotent: the same fit again changes nothing
            self.face_fit, self.face_ops, self.face_sum, self.feat_serial = fit, (), {}, {}
            self.face_shape = None                               # a fit replaces a set shape (and the reverse)
            self.face_epoch = vid
            return True
        if name == SET_SHAPE:                                    # absolute: replaces a fit, a shape and the deltas
            shape = tuple(kw['weights'])
            if self.face_shape == shape and self.face_fit is None and not self.face_ops:
                return False
            self.face_shape, self.face_fit, self.face_ops, self.face_sum, self.feat_serial = shape, None, (), {}, {}
            self.face_epoch = vid
            return True
        if name in ('face.mix_region', 'face.reset_region'):
            r = kw['region']
            mix = None if name == 'face.reset_region' or kw['share'] == 0 else \
                {'preset': kw['preset'], 'share': kw['share']}
            if self.face_mix.get(r) == mix:
                return False
            self.face_mix = {k: v for k, v in self.face_mix.items() if k != r}
            if mix is not None:
                self.face_mix[r] = mix
            self.face_epoch = vid
            return True
        if name == SET_DELTA and self.sums:                     # the real server's file form: the summed delta, set
            n, t = 'face.adjust_' + kw['feature'], kw['total_mm']
            if n in self.face_sum and self.face_sum[n] == t:
                return False
            self.face_ops = self.face_ops + ((name, dict(kw)),)
            self.face_sum = dict(self.face_sum, **{n: t})
            self.feat_serial = dict(self.feat_serial, **{n: vid})
            return True
        if name.startswith('face.adjust_'):
            if kw['delta_mm'] == 0:
                return False
            self.face_ops = self.face_ops + ((name, dict(kw)),)
            self.face_sum = dict(self.face_sum, **{name: self.face_sum.get(name, 0.0) + kw['delta_mm']})
            self.feat_serial = dict(self.feat_serial, **{name: vid})
            return True
        if ns == 'face':
            raise ValueError(f'{name}: no document rule')
        old = self.slots
        if verb == 'remove' and ns in REMOVABLE:
            # R3b: hair.remove keeps the hair colour, which the brows take (a bald head keeps its brows)
            new = {k: v for k, v in old.items() if k[0].split('.', 1)[0] != ns or k[0] == REMOVE_KEEPS.get(ns)}
            new[(name, ())] = {}
            return self._set(old, new)
        if name == 'makeup.remove':
            p = kw.get('product', 'all')
            new = {k: v for k, v in old.items()
                   if not (k[0].startswith('makeup.') and (p == 'all' or MAKEUP_PRODUCT.get(k[0]) == p))}
            return self._set(old, new)
        if name == 'env.clear_lights':
            return self._set(old, {k: v for k, v in old.items() if k[0] != 'env.add_light'})
        if name == 'env.remove_light':
            key = self.lights().get(kw.get('name'))
            return self._set(old, {k: v for k, v in old.items() if k != key})
        if name == 'expr.reset':
            return self._set(old, {k: v for k, v in old.items() if not k[0].startswith('expr.')})
        new = dict(old)
        if ns in REMOVABLE:
            new.pop((ns + '.remove', ()), None)                  # a set call after remove: the part is back
        if name in GROW:                                         # a new groom: strand ops go, the keeps stay
            new = {k: v for k, v in new.items() if not k[0].startswith('hair.') or k[0] in GROW_KEEPS}
        if name == 'beard.grow_style':                           # a beard style replaces the beard
            new = {k: v for k, v in new.items() if not k[0].startswith('beard.')}
        if name in WORLD:                                        # P3 Q7: one world slot; the later call wins
            new = {k: v for k, v in new.items() if k[0] not in WORLD or k[0] == name}
        if name in EXPR_NAMED:                                   # the named expression: the later call wins
            new = {k: v for k, v in new.items() if k[0] not in EXPR_NAMED or k[0] == name}
        if name == 'env.add_light':                              # S70: the light keeps its name
            taken, nm = self.lights(), kw.get('name', 'auto')
            if nm != 'auto' and nm in taken:
                raise dsl.DSLError(f'env.add_light: a light named {str(nm)[:64]!r} is in the scene already, and '
                                   f'env.add_light always adds: env.remove_light(name={str(nm)[:64]!r}) first, or '
                                   f'cg.doc.undo(cells=1) to take back the cell that added it')
            self.seq += 1
            while nm == 'auto' and f'light{self.seq}' in taken:   # the server's own name: never reused, never taken
                self.seq += 1
            new[(name, (('n', self.seq),))] = dict(kw)
            return self._set(old, new)
        sel = _sel(name, kw)
        if has_all(name) and sel and sel[0][1] == 'all':          # an 'all' write clears the region slots
            new = {k: v for k, v in new.items() if not (k[0] == name and k[1] and k[1][0][1] != 'all')}
        key = (name, sel)
        new[key] = dict(new.get(key, {}), **kw)
        return self._set(old, new)

    def _set(self, old, new):
        if new == old:
            return False
        self.slots = new
        return True

    # --------------------------------------------------------------------------------------- program
    def _order(self, k):
        ns, verb = k[0].split('.', 1)
        o = HAIR_ORDER.index(verb) if ns == 'hair' and verb in HAIR_ORDER else LANG.prim_order.get(k[0], 999)
        if verb == 'remove':
            # the removed mark comes first in its part; R3b: last where remove keeps a slot (the kept hair colour is
            # replayed first, then the remove, or the replayed set call would bring the part back)
            o = 10 ** 5 if ns in REMOVE_KEEPS else -2
        elif k[0] in CLEARING:
            o = -1                                               # then a call that clears the part's other slots
        s, enum = selector_of(k[0])
        if k[1] and k[1][0][0] == 'n':
            so = k[1][0][1]
        elif k[1]:
            v = k[1][0][1]
            so = -1 if v == 'all' else (enum.index(v) if enum and v in enum else 10 ** 6)
        else:
            so = -2
        return (o, so, repr(k[1]))

    def program(self, namespaces=CHAR_NS):
        """The document as calls in canonical order (what submit exports and rebuilds from)."""
        recs = []
        if 'face' in namespaces:
            if self.face_start is not None:
                recs.append(('face.start_from', dict(self.face_start)))
            if self.face_fit is not None:
                recs.append((FIT, dict(self.face_fit)))
            for r in FACE_REGIONS:
                if r in self.face_mix:
                    recs.append(('face.mix_region', {'region': r, **self.face_mix[r]}))
            if self.face_shape is not None:
                recs.append((SET_SHAPE, {'weights': list(self.face_shape)}))
            if self.sums:                                        # the real server's path (R2 ruling 2): the sums
                recs += [(SET_DELTA, {'feature': n[len('face.adjust_'):], 'total_mm': self.face_sum[n]})
                         for n in FACE_ADJUST if n in self.face_sum]
            else:
                recs += [(n, dict(kw)) for n, kw in self.face_ops]
        for ns in namespaces:
            if ns == 'face':
                continue
            for k in sorted((k for k in self.slots if k[0].split('.', 1)[0] == ns), key=self._order):
                recs.append((k[0], dict(self.slots[k])))
        return recs


def canon_start(kw):
    """The document's start: {} (one start pool; face.start_from takes no arguments, so kw is empty)."""
    return {}


# ------------------------------------------------------------------------------------------- live scene
class Scene:
    """The live character as the renderer holds it, built call by call (independent of Document's slot logic).
    base: the start, then the fit (absolute; the weights every region blends from).
    face: per region (alpha, betas, gammas): weights = alpha * base + sum beta_p * preset_p + sum gamma_f * control_f.
    parts: per namespace (removed, {call: {region or None: resolved kwargs}})."""
    __slots__ = ('start', 'base', 'face', 'parts')

    def __init__(self):
        self.start = self.base = None
        self.face = {r: (1.0, (), ()) for r in FACE_REGIONS}
        self.parts = {ns: (False, ()) for ns in CHAR_NS if ns != 'face'}

    def copy(self):
        s = Scene.__new__(Scene)
        s.start, s.base, s.face, s.parts = self.start, self.base, self.face, self.parts
        return s

    def key(self):
        return (self.start, self.base, tuple(sorted(self.face.items())), tuple(sorted(self.parts.items())))

    def apply(self, name, kw):
        """True if the scene changed."""
        ns, verb = name.split('.', 1)
        before = (self.start, self.base, self.face, self.parts)
        if name == 'face.start_from':
            start = tuple(sorted(canon_start(kw).items()))
            if start != self.start:
                self.start, self.base = start, ('start',) + start
                self.face = {r: (1.0, (), ()) for r in FACE_REGIONS}
        elif name == FIT:
            self.base = ('fit',) + tuple(sorted(kw.items()))
            self.face = {r: (a, b, ()) for r, (a, b, g) in self.face.items()}        # mixes stay; deltas go
        elif name.startswith('face.adjust_'):
            f, d = name[len('face.adjust_'):], kw['delta_mm']
            if d != 0:
                self.face = {r: (a, b, _add(g, f, d)) for r, (a, b, g) in self.face.items()}
        elif name == SET_DELTA:                                  # a replay of the real server's file: the sum, set
            f, t = kw['feature'], kw['total_mm']
            self.face = {r: (a, b, _put(g, f, t)) for r, (a, b, g) in self.face.items()}
        elif name == 'face.mix_region':
            r, p, s = kw['region'], kw['preset'], kw['share']
            g = self.face[r][2]
            self.face = dict(self.face, **{r: ((1.0 - s, ((p, s),), g) if s != 0 else (1.0, (), g))})
        elif name == 'face.reset_region':
            g = self.face[kw['region']][2]
            self.face = dict(self.face, **{kw['region']: (1.0, (), g)})
        elif ns in self.parts:
            removed, ops = self.parts[ns]
            ops = dict(ops)
            if verb == 'remove' and ns in REMOVABLE:
                removed, ops = True, {c: v for c, v in ops.items() if c == REMOVE_KEEPS.get(ns)}
            elif name == 'makeup.remove':
                p = kw.get('product', 'all')
                ops = {c: v for c, v in ops.items() if not (p == 'all' or MAKEUP_PRODUCT.get(c) == p)}
            else:
                removed = False
                if name in GROW:
                    ops = {c: v for c, v in ops.items() if c in GROW_KEEPS}
                if name == 'beard.grow_style':
                    ops = {}
                s, enum = selector_of(name)
                args = {k: v for k, v in kw.items() if k != s}
                cur = dict(ops.get(name, ()))
                if s is None:
                    cur[None] = _merge(cur.get(None), args)
                elif kw.get(s) == 'all' and has_all(name):
                    cur['all'] = _merge(cur.get('all'), args)
                    for t in enum:                                # every region takes the 'all' values
                        if t != 'all':
                            cur[t] = cur['all']
                else:
                    t = kw.get(s)
                    base = cur.get(t)
                    if base is None and has_all(name):
                        base = cur.get('all')                     # a region inherits 'all' until set itself
                    cur[t] = _merge(base, args)
                ops[name] = tuple(sorted(cur.items(), key=repr))
            self.parts = dict(self.parts, **{ns: (removed, tuple(sorted(ops.items())))})
        return before != (self.start, self.base, self.face, self.parts)


def _merge(pairs, args):
    return tuple(sorted(dict(dict(pairs or ()), **args).items()))


def _add(pairs, k, v):
    d = dict(pairs)
    d[k] = d.get(k, 0.0) + v
    return tuple(sorted(d.items()))


def _put(pairs, k, v):
    d = dict(pairs)
    d[k] = v
    return tuple(sorted(d.items()))


def _light_name(key, kw):
    """A light slot's name (S70): the one its call gave; light<n> for a slot written without one (the server's own
    name, n from the document's light counter; make_example builds slots without one)."""
    nm = kw.get('name', 'auto')
    return f'light{key[1][0][1]}' if nm in (None, 'auto') else nm


# ------------------------------------------------------------------------------------------- canonical file
HEADER = '# chargen character file (canonical: generated from the call log at submit)\nimport chargen as cg\n\n'
# the one-line comment before the first face.set_delta line of a real server's file (the coordinator's Q3 ruling of
# 12 Nov 2026 on ruling 8: doc.export keeps the replay form, with a line that says what it is)
SUMS_COMMENT = ('# face.set_delta(feature, total_mm) is the sum of that feature\'s face.adjust_<feature> edits since '
                'the start or fit; it is generator-only (the agent edits with face.adjust_*)')


def export_text(doc):
    lines = ['cg.' + line for line in dsl.dsl_text(doc.program(CHAR_NS)).splitlines()]
    if doc.sums:
        first = next((i for i, x in enumerate(lines) if x.startswith(f'cg.{SET_DELTA}(')), None)
        if first is not None:
            lines.insert(first, SUMS_COMMENT)
    return HEADER + '\n'.join(lines) + '\n'


def _lit(node, depth=0, max_list=8):
    if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, (bool, int, float, str))):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and \
            isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float):
        return -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
    if isinstance(node, ast.List) and depth == 0 and len(node.elts) <= max_list:
        out = [_lit(e, 1) for e in node.elts]
        if max_list > 8 and not all(type(x) in (int, float) for x in out):     # a long list: numbers only
            raise ValueError(f'line {getattr(node, "lineno", "?")}: a long list holds numbers only')
        return out
    raise ValueError(f'line {getattr(node, "lineno", "?")}: only literal arguments are allowed')


def parse_program(text):
    """[(name, kwargs)] of a canonical character file: 'import chargen as cg' and cg.<ns>.<call>(k=<literal>, ...)
    lines only. Anything else raises ValueError. Never executes the text (P5)."""
    if not isinstance(text, str) or len(text) > MAX_FILE_CHARS:
        raise ValueError('not a character file (type or size)')
    tree = ast.parse(text, '<character file>', 'exec')
    body = list(tree.body)
    if not body or not (isinstance(body[0], ast.Import) and len(body[0].names) == 1 and
                        body[0].names[0].name == 'chargen' and body[0].names[0].asname == 'cg'):
        raise ValueError('a character file starts with: import chargen as cg')
    calls = []
    for st in body[1:]:
        if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)):
            raise ValueError(f'line {st.lineno}: only cg.<part>.<call>(...) lines')
        c = st.value
        f = c.func
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute) and
                isinstance(f.value.value, ast.Name) and f.value.value.id == 'cg') or c.args:
            raise ValueError(f'line {st.lineno}: only cg.<part>.<call>(keyword=literal, ...)')
        kw = {}
        name = f'{f.value.attr}.{f.attr}'
        for k in c.keywords:
            if k.arg is None or k.arg in kw:
                raise ValueError(f'line {st.lineno}: keyword arguments only, each once')
            # face.set_shape's weights (the fitter round): one list of SHAPE_N numbers; every other list <= 8
            kw[k.arg] = _lit(k.value, max_list=SHAPE_N if (name, k.arg) == (SET_SHAPE, 'weights') else 8)
        calls.append((name, kw))
        if len(calls) > MAX_FILE_CALLS:
            raise ValueError('too many calls')
    return calls
