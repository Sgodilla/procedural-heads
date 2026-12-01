"""stable_v1 unit tests (PREREG P16 section 6.2, steps 5-6). chargen P16. No Blender.

  python3 -I scene_server/hairlib/tests/test_hairlib_stable.py [--no-data | --no-p17 | --lash] [--no-continuity]
                                                                    exit 0 = every check passed, 1 = a failure

Synthetic fixtures (always run):
  F1  the full-count property of pigment (M4): dropping strands leaves every other strand's pigment byte-equal
  F2  the trim's group tag (M2): 'main' and 'part' (same name length) draw from their own tag's stream
  F3  the direct offset (M5, S2): baby roots sit along the interpolated vertex normal, not the face normal
  F4  float32 ties (M6): candidates that tie in float32 but not in float64 come back in float64 order
  F5  the pool keeps item order when blocks finish in reverse order (M8, NIT 6)
  F6  SCALP_TINT_DEFAULTS equals mh_hair/mh_groom.py DEFAULTS['scalp_tint'] (read by ast, no import)
  F7  the baby band offset h0 is per branch and recorded (N9)
  F8  MOTTLE_DEFAULTS equals the q defaults of mh_run.scalp_mottle and bwrite.scalp_mottle (P17 RP1; ast, no import)
  F9  the baby band anchor (N9 as ruled 15 Nov 18:45): baby.anchor_curve fed the roots' elevation equals legacy
      h1/hairfit.py measure_hairline's curve, bins and smoothing exactly (legacy loaded by path, in this test only)
  F11 the stable tint_w is '<f4', C-contiguous, shape (nv,) (P17 RP10: TintRecord in main f3a184c refuses anything else)
  P4  place_hair's tint_w on mh01: '<f4', C-contiguous, (nv,) (RP10)
  F10 band_roots with an anchor: every root lies in [f(theta) + above - band, f(theta) + above], and the anchored band
      holds roots the flat band [above - band, above] would refuse (M24)
  F12 the lash tie test (M26): two tied nearest card vertices; one moved 1 um across the tie moves rule (c')'s pivot
      <= K_k x 1 um (a hard argmin jumps by their separation)
  F13 the lash clamp test (M27): two card vertices inside the skin at different depths get equal weights
  F14 rule (c')'s exact signed distance (brute force over every triangle; sign + outside; the region's reach doubles
      with the same bytes), small cards and L = 1 left alone, scale_cards = r + (v - r) L
Adversarial tests on the reference head mh01 (local D: arrays; skipped with --no-data or when the arrays are absent):
  A1  trim (M3) and scalp region (M18): a target perturbed until the rule evaluated on the TARGET flips a decision;
      the stable kept ids, roots (tri, bary) and scalp record stay byte-equal
  A2  part rule (M14): the target-evaluated part reference density moves; the stable one is byte-equal
  A3  baby roots (M21): the stable baby (tri, bary) and the band anchor f are byte-equal; a closest-vertex re-bind on the target moves
  A4  the adversarial lash test (M1): legacy's pair of one mh01 card flips under a nudge of one lash vertex; every rule
      (c') pivot moves <= K_k x the nudge
  A5  the lash continuity test (L-g): on the dev faces, R3's k = 0-3 at 1 um and R4's dev form, |dr_k| <= K_k dh
      (--lash runs the synthetic checks, A4 and A5 only; --no-continuity skips A5, as M1's run does)
  P1  fibre_scale (P17 RP4): None gives the same bytes; 1.3 scales the stored groups' radii once as float32, baby not
  P2  baby count (P17 RP2): count = baby_look.n gives today's bytes; 0 gives none; 123 gives 123; length_mm replaces
      the range; count with n_mul is refused
  P3  the output form P17 relies on (RP5, RP6): ids int64 increasing < n_full, baby ids in draw order, float32 pts and
      rad, tint from the kept main roots (unchanged by dropping a group); the per-key merges pass a resolved entry
      (catalogue.local_entry) through with the same arrays
Every module comes through the one loader (hairlib/loader.py load(); the repository root never goes on sys.path).
"""
import ast
import importlib
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
SS = os.path.dirname(PKG)
ROOT = os.path.dirname(SS)
_spec = importlib.util.spec_from_file_location('scene_server_hairlib_loader', os.path.join(PKG, 'loader.py'))
_ld = importlib.util.module_from_spec(_spec)
sys.modules['scene_server_hairlib_loader'] = _ld
_spec.loader.exec_module(_ld)
_ld.load()
BB = importlib.import_module('scene_server.hairlib.baby')
PG = importlib.import_module('scene_server.hairlib.pigment')
PL = importlib.import_module('scene_server.hairlib.place')
RG = importlib.import_module('scene_server.hairlib.rng')
SF = importlib.import_module('scene_server.hairlib.surface')
TN = importlib.import_module('scene_server.hairlib.tint')
TR = importlib.import_module('scene_server.hairlib.trim')
LR = importlib.import_module('scene_server.hairlib.lashroots')

FAILS = []


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''), flush=True)
    if not ok:
        FAILS.append(name)


def grid_mesh(n=12, size=0.1, wobble=0.004):
    g = np.linspace(0, size, n)
    X, Y = np.meshgrid(g, g, indexing='ij')
    Z = wobble * np.sin(X * 40) * np.cos(Y * 30)
    V = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    T = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            T += [(a, b, c), (a, c, d)]
    return V, np.array(T, np.int64)


# ------------------------------------------------------------------------------------------------ synthetic
def t_full_count():
    col = {'melanin': 0.6, 'redness': 0.2, 'grey_frac': 0.15}
    S = 600
    full = PG.strand_pigment_ids(np.arange(S), S, col, 11, 'main')['c']
    keep = np.ones(S, bool)
    keep[[0, 5, 77, 300, 599]] = False
    ids = np.nonzero(keep)[0]
    part = PG.strand_pigment_ids(ids, S, col, 11, 'main')['c']
    check('F1 dropping strands leaves every other strand\'s pigment byte-equal (full count, M4)',
          np.array_equal(full[ids], part) and part.dtype == np.float32)


def _trim_fixture(S=400, seed=3):
    rs = np.random.default_rng(seed)
    nv = 50
    tri = rs.integers(0, nv, (S, 3))
    bary = rs.dirichlet(np.ones(3), S).astype(np.float32)
    ed = np.full(nv, 0.003, np.float32)                     # every root 3 mm inside the line: in the 7 mm edge zone
    G = {'counts': np.full(S, 4, np.int32), 'r_tri': tri.astype(np.int32), 'r_bary': bary, 'rooted': np.ones(S, bool)}
    roots = rs.random((S, 3)) * 0.1
    return G, roots, ed


def t_group_tag():
    G, roots, ed = _trim_fixture()
    S = len(G['counts'])
    head = {'edge': {'irregular_mm': 0.0, 'fine_mm': 0.0}, 'thin': {'all': 0.5}, 'seed': 4}
    km, _, _ = TR.hairline_trim_stable(G, roots, ed, head, None, group='main')
    kp, _, _ = TR.hairline_trim_stable(G, roots, ed, head, None, group='part')
    e = {**PL.HEAD_DEFAULTS['edge'], 'irregular_mm': 0.0, 'fine_mm': 0.0}
    dd = (G['r_bary'] * ed[G['r_tri']]).sum(1)
    dm = RG.full_draws(4, 'trim', 'main', S, TR.PLAN)
    dp = RG.full_draws(4, 'trim', 'part', S, TR.PLAN)
    w = PL.smoothstep(0.0, float(e['width_mm']) * 1e-3, dd)
    pk = float(e['keep_min']) + (1 - float(e['keep_min'])) * w
    want_m = (dd > 0) & (dm['keep'] < pk) & (dm['thin'] >= np.float32(0.5))
    want_p = (dd > 0.002) & (dp['thin'] >= np.float32(0.5))
    check('F2 the trim draws come from the group tag\'s own stream (main and part differ; M2)',
          np.array_equal(km, want_m) and np.array_equal(kp, want_p) and not np.array_equal(dm['thin'], dp['thin'])
          and len(TR.PLAN) == 2, f'main kept {int(km.sum())}, part kept {int(kp.sum())} of {S}')


def t_direct_offset():
    V, T = grid_mesh(wobble=0.012)
    Nv = SF.vertex_normals(V, T)
    if float(np.median(Nv[:, 2])) < 0:
        Nv = -Nv
    A = SF.tri_areas(V, T)
    u = RG.full_draws(5, 'test', 'roots', 300, [('t', 'uniform', 1), ('b', 'uniform', 2)])
    tri, bary = SF.sample_tri_bary(A, u['t'], u['b'])
    p = {'n': 300, 'length_mm': [4, 15], 'curl': 0.6}
    B, _ = BB.build(V, T, Nv, tri, bary, p, 7, None)
    P0 = SF.evaluate(V, T, tri, bary)
    off = B[:, 0] - P0
    n_int = SF.interp_normals(Nv, T, tri, bary)
    e1, e2 = V[T[tri, 1]] - V[T[tri, 0]], V[T[tri, 2]] - V[T[tri, 0]]
    nf = np.cross(e1, e2)
    nf /= np.linalg.norm(nf, axis=1, keepdims=True)
    nf *= np.sign((nf * n_int).sum(1))[:, None]
    ou = off / np.linalg.norm(off, axis=1, keepdims=True)
    par_int = float(np.linalg.norm(np.cross(ou, n_int), axis=1).max())
    par_face = float(np.linalg.norm(np.cross(ou, nf), axis=1).max())
    check('F3 every baby root offset runs along the interpolated vertex normal, not the face normal (M5, S2)',
          par_int < 1e-9 and par_face > 1e-3 and np.allclose(np.linalg.norm(off, axis=1), BB.ROOT_OFFSET, rtol=1e-9),
          f'|offset x n_interp| max {par_int:.1e}, |offset x n_face| max {par_face:.1e}')


def t_float32_ties():
    X = np.zeros((1, 3))
    Y = np.array([[0.1 + 1e-12, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1 + 2e-12, 0.0], [0.0, 0.0, 0.3]])
    d32 = np.linalg.norm(Y.astype(np.float32), axis=1)
    tie32 = d32[0] == d32[1] == d32[2]
    i, d = SF.knn(X, Y, 3)
    nd = SF.nearest_distance(X, Y)
    check('F4 a float32 tie is ordered by float64 distance (M6)', bool(tie32) and i[0].tolist() == [1, 0, 2]
          and float(nd[0]) == 0.1, f'float32 tie {bool(tie32)}, order {i[0].tolist()}')


def t_pool_order():
    def fn(k):
        time.sleep(0.03 * (8 - k))                      # block 0 finishes last
        return k * k
    done = []

    def fn2(k):
        r = fn(k)
        done.append(k)
        return r
    out = PL._pool_map(fn2, range(8), threads=8)
    check('F5 the pool returns results in item order when blocks finish in reverse order (M8)',
          out == [k * k for k in range(8)] and done != sorted(done), f'finish order {done}')


def t_tint_defaults():
    src = open(os.path.join(ROOT, 'mh_hair', 'mh_groom.py'), encoding='utf-8').read()
    want = None
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'DEFAULTS' for t in node.targets):
            want = ast.literal_eval(node.value)['scalp_tint']
    check('F6 SCALP_TINT_DEFAULTS equals mh_groom.DEFAULTS[\'scalp_tint\']', want is not None and TN.SCALP_TINT_DEFAULTS == want,
          str(want))


def t_mottle_defaults():
    found = []
    for rel in (('mh_hair2', 'mh_run.py'), ('scene_server', 'hairlib', 'bwrite.py')):
        src = open(os.path.join(ROOT, *rel), encoding='utf-8').read()
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.FunctionDef) and node.name == 'scalp_mottle':
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'q' for t in sub.targets) \
                            and isinstance(sub.value, ast.Call) and sub.value.args:
                        found.append(ast.literal_eval(sub.value.args[0]))
    check('F8 MOTTLE_DEFAULTS equals scalp_mottle\'s q in mh_run.py and bwrite.py', len(found) == 2
          and all(f == TN.MOTTLE_DEFAULTS for f in found), str(found))


def t_anchor_legacy():
    spec = importlib.util.spec_from_file_location('p16_test_only_legacy_hairfit', os.path.join(ROOT, 'h1', 'hairfit.py'))
    hf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hf)
    rs = np.random.default_rng(9)
    c = np.array([0.0, 0.01, 1.60])
    n = 4000
    th = rs.uniform(-1.9, 1.9, n)
    ph = 0.25 + 0.15 * np.cos(th) + rs.gamma(2.0, 0.03, n)
    R = hf.from_chart(th, ph, 0.09, c)
    keep = ~((th > 0.9) & (th < 1.2))                          # an empty stretch: the interpolation runs
    R = R[keep]
    frame = {'centre': c, 'x_mid': 0.0, 'brow': np.array([0.0, -0.08, 1.55]), 'third': 0.06}
    m = hf.measure_hairline(R, frame)
    cen_l, curve_l = m['_curve']
    th_r, ph_r, _ = hf.chart(R, c)
    cen_s, curve_s = BB.anchor_curve(ph_r, th_r, **BB.ANCHOR)
    check('F9 anchor_curve = legacy measure_hairline (bins, q = 2, minimum 8, interpolation, smoothing) on the same roots',
          np.array_equal(cen_l, cen_s) and np.array_equal(curve_l, curve_s) and BB.ANCHOR == {'q': 2.0, 'n_bins': 37,
                                                                                           'sector_deg': 95.0, 'min_count': 8},
          f'max |diff| {float(np.abs(curve_l - curve_s).max()):.1e} rad over {len(cen_s)} bins')


def t_anchor_band():
    V, T = grid_mesh(n=40, size=0.1, wobble=0.0)
    V = V - np.array([0.05, 0.05, 0.0])
    centre = np.array([0.0, 0.12, 0.0])
    e = V[:, 1].copy()                                         # a known edge distance: the y coordinate (m)
    cen = np.linspace(-1.0, 1.0, 21)
    curve = 0.004 + 0.003 * np.sin(2.5 * cen)
    above, band = 0.001, 0.002
    tri, bary, _ = BB.band_roots(T, V, e, centre, 300, band, above, 35.0, 11, anchor=(cen, curve))
    P = SF.evaluate(V, T, tri, bary)
    ep = (bary * e[T[tri]]).sum(1)
    f = np.interp(BB.azimuth(P, centre), cen, curve)
    inside = bool(((ep >= f + above - band - 1e-12) & (ep <= f + above + 1e-12)).all())
    flat_out = int(((ep < above - band) | (ep > above)).sum())
    check('F10 anchored band: every root in [f(theta) + above - band, f(theta) + above]; the flat band would refuse some (M24)',
          inside and flat_out > 0 and len(tri) == 300, f'{flat_out} of {len(tri)} roots outside the flat band')


def t_tint_form():
    V, T = grid_mesh(n=24, size=0.1, wobble=0.003)
    nv = len(V)
    sv = V[:, 1] > 0.03
    edge = np.where(sv, V[:, 1] - 0.03, -(0.03 - V[:, 1]))
    rs = np.random.default_rng(5)
    tri = T[rs.integers(0, len(T), 400)]
    tri = tri[sv[tri].all(1)]
    bary = rs.dirichlet(np.ones(3), len(tri))
    w, _ = TN.tint_weights_stable(nv, T, V * 1.01, V, tri, bary, edge, sv, dict(TN.SCALP_TINT_DEFAULTS))
    ok = w.dtype.str == '<f4' and w.flags['C_CONTIGUOUS'] and w.shape == (nv,)
    check("F11 stable tint_w is '<f4', C-contiguous, shape (nv,) (P17 RP10)", ok,
          f'{w.dtype.str} C {w.flags["C_CONTIGUOUS"]} shape {w.shape} of nv {nv}')


def t_h0_branch():
    ok = isinstance(BB.H0_MM, dict) and set(BB.H0_MM) == {'coil', 'plain'} \
        and all(isinstance(v, float) for v in BB.H0_MM.values()) and BB.H0_MM == {'coil': -0.4, 'plain': 0.6}
    check('F7 h0 is one float per baby_look branch, coil and plain, the N9 runs of record (-0.4, 0.6 mm)', ok, str(BB.H0_MM))


# ------------------------------------------------------------------------------------------------ lashes, rule (c')
def _plane(n=13, size=0.12):
    """A flat skin z = 0 over [-size/4, 3 size/4]^2 (wobble 0), +z outward with sign +1; every vertex outer."""
    V, T = grid_mesh(n, size, 0.0)
    return V - np.array([size / 4, size / 4, 0.0]), T


def _strip(x0, z_root, rows=5, dz=0.002):
    """One synthetic lash card: a quad strip of 2 x rows vertices at x0, x0 + 2 mm; row 0 at heights z_root (2,)."""
    V = []
    for r in range(rows):
        for k in (0, 1):
            V.append([x0 + 0.002 * k, 0.0, (z_root[k] if r == 0 else max(z_root) + dz * r)])
    return np.array(V)


def t_lash_tie():
    """F12 (M26): the card's two nearest vertices tie at 1 mm; moving one of them 1 um down (across the tie) moves the
    pivot <= K_k x 1 um. A hard argmin jumps by their separation (2 mm), a nearest pair (tie 2nd/3rd) by half of it."""
    V, T = _plane()
    co = _strip(0.0, (0.001, 0.001)).astype(np.float32)
    card = np.zeros(len(co), np.int64)
    r0, i0 = LR.lash_pivots(co, card, V, T, 1.0)
    c1 = co.copy()
    c1[1, 2] = np.float32(0.001) - np.float32(1e-6)
    dh = float(np.linalg.norm(c1.astype(np.float64) - co, axis=1).max())
    r1, _ = LR.lash_pivots(c1, card, V, T, 1.0)
    K = float(LR.K_factor(i0['D'][0], dh))
    mv = float(np.linalg.norm(r1[0] - r0[0]))
    check('F12 lash tie: moving a tied nearest vertex 1 um across the tie moves the pivot <= K_k x 1 um (M26)',
          bool(i0['s'][0] == i0['s'][1]) and mv <= K * dh,
          f'pivot move {mv:.3e} m <= {K * dh:.3e} (K {K:.2f}, dh {dh:.3e}); a hard argmin jumps '
          f'{float(np.linalg.norm(co[1].astype(np.float64) - co[0])):.3e} m')


def t_lash_clamp():
    """F13 (M27): two card vertices inside the skin at different depths (-0.3 and -0.8 mm) get equal weights."""
    V, T = _plane()
    co = _strip(0.01, (-0.0003, -0.0008)).astype(np.float32)
    card = np.zeros(len(co), np.int64)
    r, info = LR.lash_pivots(co, card, V, T, 1.0)
    w = LR.card_weights(info['s'])
    want = (w[:, None] * co.astype(np.float64)).sum(0)
    check('F13 lash clamp: two vertices inside the skin at different depths weigh the same (M27)',
          bool(info['s'][0] < 0 and info['s'][1] < info['s'][0]) and w[0] == w[1] and np.array_equal(r[0], want),
          f's {1e3 * info["s"][0]:.3f}, {1e3 * info["s"][1]:.3f} mm; w {w[0]:.6f}, {w[1]:.6f}')


def t_lash_exact():
    """F14: OuterSkin's signed distance equals the brute-force closest point over every triangle (exact, the same
    tie-break), + outside and - inside; a point 15 mm out needs the reach doubled and gets the same bytes as a wide
    region; cards under MIN_CARD_VERTS are left alone; L = 1 returns the rest bytes; scale_cards is r + (v - r) L."""
    V, T = grid_mesh(12, 0.1, 0.004)
    rs = np.random.default_rng(7)
    P = np.c_[rs.uniform(0.01, 0.09, (300, 2)), rs.uniform(-0.006, 0.009, 300)]
    sk = LR.OuterSkin(V, T, 1.0, P, reach_mm=40.0)
    s = sk.signed(P)
    bf = np.empty(len(P))
    Nv = SF.vertex_normals(V, T)
    for i, p in enumerate(P):
        b = LR.closest_bary(np.repeat(p[None], len(T), 0), V[T[:, 0]], V[T[:, 1]], V[T[:, 2]])
        Q = SF.evaluate(V, T, np.arange(len(T)), b)
        d = np.linalg.norm(p - Q, axis=1)
        t = int(np.lexsort((np.arange(len(T)), d))[0])
        n = SF.interp_normals(Nv, T, np.array([t]), b[t:t + 1])[0]
        sg = np.sign(float(((p - Q[t]) * n).sum()))
        bf[i] = (sg if sg != 0 else 1.0) * d[t]
    h = P[:, 2] - 0.004 * np.sin(P[:, 0] * 40) * np.cos(P[:, 1] * 30)        # height over grid_mesh's surface
    clear = np.abs(h) > 0.0003                       # the side is unambiguous (chord error < 0.1 mm on this grid)
    Vp, Tp = _plane()
    far = np.array([[0.02, 0.0, 0.015], [0.021, 0.0, 0.0151], [0.02, 0.001, 0.0152], [0.022, 0.001, 0.0153]])
    rf, inf = LR.lash_pivots(far.astype(np.float32), np.zeros(4, np.int64), Vp, Tp, 1.0)
    wide = LR.OuterSkin(Vp, Tp, 1.0, far.astype(np.float32).astype(np.float64), reach_mm=80.0).signed(far.astype(np.float32).astype(np.float64))
    co = np.r_[_strip(0.0, (0.001, 0.0012)), _strip(0.02, (0.0011, 0.001)), [[0.05, 0.0, 0.002], [0.051, 0.0, 0.003]]].astype(np.float32)
    card = np.r_[np.zeros(10, np.int64), np.ones(10, np.int64), [2, 2]]
    r, _ = LR.lash_pivots(co, card, Vp, Tp, 1.0)
    out = LR.scale_cards(co, card, r, 1.3)
    want = co.astype(np.float64).copy()
    for c in (0, 1):
        want[card == c] = r[c] + (co[card == c].astype(np.float64) - r[c]) * 1.3
    check('F14 rule (c\') distances are exact (brute force, sign + outside); the reach doubles; small cards and L = 1 are '
          'left alone; scale = r + (v - r) L',
          np.array_equal(s, bf) and bool((np.sign(s[clear]) == np.sign(h[clear])).all()) and int(clear.sum()) > 250
          and inf['reach_mm'] == 20.0 and np.array_equal(inf['s'], wide)
          and bool(np.isnan(r[2]).all()) and np.array_equal(out[card == 2], co[card == 2])
          and np.array_equal(out, want.astype(np.float32)) and np.array_equal(LR.scale_cards(co, card, r, 1.0), co),
          f'brute-force equal {np.array_equal(s, bf)}, max candidates {sk.max_candidates} of {len(T)}, reach {inf["reach_mm"]} mm')


# ------------------------------------------------------------------------------------------------ mh01 adversarial
def _data():
    sys.path.insert(0, os.path.join(SS, 'tests'))
    try:
        import p16_inputs as IN
        need = [os.path.join(IN.STORE, 'ref_head.npz'), os.path.join(IN.STORE, 'braids.npz')]
        if not all(os.path.isfile(p) for p in need):
            return None
        return IN
    finally:
        sys.path.pop(0)


def _scaled(V, c, s):
    return c + (np.asarray(V, np.float64) - c) * (1.0 + s)


def t_adversarial(IN):
    import json
    TP = importlib.import_module('scene_server.hairlib.topology')
    HR = importlib.import_module('scene_server.hairlib.hair')
    topo = TP.Topology(*IN.head_faces(IN.topology()))
    V_ref, ref_meta = IN.ref_head()
    V_tgt = np.asarray(IN.rest('mh01')[IN.HEAD], np.float64)
    st = 'braids'
    sty = json.load(open(os.path.join(ROOT, 'mh_hair2', 'styles2.json')))['styles'][st]
    groups, meta = PL.load(os.path.join(IN.STORE, st + '.npz'))
    hl = {**PL.HEAD_DEFAULTS['scalp'], **(sty.get('scalp') or {}), **IN.D6_HAIRLINE}
    c = np.asarray(topo.frame(V_tgt)['centre'], np.float64)
    Gm = PL.with_tix(groups['main'], topo.T)
    roots = Gm['pts'][PL.starts_of(Gm['counts'])]
    tcfg = {'scalp': hl, 'edge': sty.get('edge') or {}, 'thin': {}, 'seed': 0}

    def target_rule(V):
        sc_t = TR.scalp_region_ref(topo, V, hl)       # the stable functions fed the TARGET: what M3 / M18 would do
        k, _, _ = TR.hairline_trim_stable(Gm, roots, sc_t['edge_dist'], tcfg, None, group='main')
        return k, sc_t
    k0, sc0 = target_rule(V_tgt)
    flip_s, V1 = None, None
    for s in (0.002, 0.005, 0.01, 0.02, 0.04):
        k1, sc1 = target_rule(_scaled(V_tgt, c, s))
        if not np.array_equal(k0, k1):
            flip_s, V1 = s, _scaled(V_tgt, c, s)
            break
    if V1 is None:
        check('A1 a target perturbation flips the target-evaluated trim', False, 'no flip up to 4 %')
        return
    a = HR.place_hair(groups, meta, sty, V_ref, ref_meta, topo, V_tgt, hairline=IN.D6_HAIRLINE, seed=0)
    b = HR.place_hair(groups, meta, sty, V_ref, ref_meta, topo, V1, hairline=IN.D6_HAIRLINE, seed=0)
    same = all(np.array_equal(a['placed'][g][k], b['placed'][g][k]) for g in a['placed'] for k in ('ids', 'r_tri', 'r_bary')) \
        and set(a['placed']) == set(b['placed']) and json.dumps(a['sc']['record'], sort_keys=True) == json.dumps(b['sc']['record'], sort_keys=True) \
        and np.array_equal(a['sc']['verts'], b['sc']['verts']) and np.array_equal(a['sc']['edge_dist'], b['sc']['edge_dist'])
    n_flip = int((k0 != target_rule(V1)[0]).sum())
    scalp_moved = int((sc0['verts'] != sc1['verts']).sum())
    check('A1 trim and scalp region: the target-evaluated rule flips, the stable kept ids, roots and region do not (M3, M18)',
          same, f'scale +{100 * flip_s:g} %: {n_flip} target-rule trim decisions flip, {scalp_moved} target-rule scalp '
                f'vertices move; stable kept main {len(a["placed"]["main"]["ids"])} both')
    # part rule
    tp = {**TN.SCALP_TINT_DEFAULTS, **(meta['params'].get('scalp_tint') or {}), 'part': 1.0}
    rt, rb_ = a['placed']['main']['r_tri'][a['rooted']], a['placed']['main']['r_bary'][a['rooted']]
    _, wa = TN.tint_weights_stable(topo.nv, topo.T, V_tgt, V_ref, rt, rb_, a['sc']['edge_dist'], a['sc']['verts'], tp)
    _, wb = TN.tint_weights_stable(topo.nv, topo.T, V1, V_ref, rt, rb_, a['sc']['edge_dist'], a['sc']['verts'], tp)
    _, la = TN.tint_weights_stable(topo.nv, topo.T, V_tgt, V_tgt, rt, rb_, a['sc']['edge_dist'], a['sc']['verts'], tp)
    _, lb = TN.tint_weights_stable(topo.nv, topo.T, V1, V1, rt, rb_, a['sc']['edge_dist'], a['sc']['verts'], tp)
    check('A2 part rule: the target-evaluated reference density moves, the stable one is byte-equal (M14)',
          wa['part_ref_density'] == wb['part_ref_density'] and wa['part_branch_covered'] == wb['part_branch_covered']
          and la['part_ref_density'] != lb['part_ref_density'],
          f'stable {wa["part_ref_density"]:.6g} / {wb["part_ref_density"]:.6g}; target-evaluated '
          f'{la["part_ref_density"]:.6g} / {lb["part_ref_density"]:.6g}')
    # baby roots
    ba, bb_ = a['placed'].get('baby'), b['placed'].get('baby')
    ok = ba is not None and bb_ is not None and np.array_equal(ba['r_tri'], bb_['r_tri']) and np.array_equal(ba['r_bary'], bb_['r_bary'])
    moved = None
    if ok:
        P_a = (ba['r_bary'][:, :, None].astype(np.float64) * V_tgt[ba['r_tri']]).sum(1)     # r_tri: vertex triplets
        sv = np.nonzero(a['sc']['verts'])[0]
        near0 = sv[SF.knn(P_a, V_tgt[sv], 1)[0][:, 0]]
        near1 = sv[SF.knn(P_a, V1[sv], 1)[0][:, 0]]
        moved = int((near0 != near1).sum())
    an_a, an_b = (a['record']['baby'] or {}).get('anchor'), (b['record']['baby'] or {}).get('anchor')
    # an anisotropic target (x 1.03, y 0.97 about its mean): azimuths on the target change, so an anchor read on the
    # target would change; the uniform scale above keeps azimuths about the centre (M25)
    mu = V_tgt.mean(0)
    V2 = mu + (V_tgt - mu) * np.array([1.03, 0.97, 1.0])
    c2 = HR.place_hair(groups, meta, sty, V_ref, ref_meta, topo, V2, hairline=IN.D6_HAIRLINE, seed=0)
    bc = c2['placed'].get('baby')
    an_c = (c2['record']['baby'] or {}).get('anchor')
    ok_c = bc is not None and ba is not None and np.array_equal(ba['r_tri'], bc['r_tri']) and np.array_equal(ba['r_bary'], bc['r_bary'])
    check('A3 baby roots: the stable (tri, bary) and the band anchor f are byte-equal (a 1 % scale and an anisotropic '
          'target); a closest-vertex re-bind on the target moves (M21, M25; N9 as ruled 18:45)',
          ok and ok_c and moved is not None and moved > 0 and an_a is not None and an_a == an_b == an_c
          and an_a['roots'] >= 200,
          f'{moved} of {0 if ba is None else len(ba["r_tri"])} re-bound roots move; anchor from '
          f'{None if an_a is None else an_a["roots"]} kept rooted main roots, equal {an_a == an_b} / {an_a == an_c}')


def t_lash(IN):
    """A4 (M1) and A5 on the D: arrays. A4: on mh01, one lash vertex of the card closest to a flip is nudged toward
    the head until legacy's pair of that card (its 2 vertices nearest a head vertex, nearest_root_pairs in float64)
    flips; every card's rule (c') pivot moves <= K_k x the nudge. A5 (L-g's continuity test): on the dev faces, under
    R3's perturbations k = 0-3 at 1 um and R4's dev form (k = 1 at 0.48 um), every card's |dr_k| <= K_k dh."""
    TP = importlib.import_module('scene_server.hairlib.topology')
    TOP = IN.topology()
    topo = TP.Topology(*IN.head_faces(TOP))
    To = LR.outer_triangles(topo.T, topo.outer)
    V_ref, _ = IN.ref_head()
    sgn = LR.outward_sign_ref(V_ref, To)
    M0 = IN.rest('mh01')
    tl = TOP[IN.LASH]
    _n, card = LR.card_ids(len(M0[IN.LASH]), LR.face_edges(tl['vi'], tl['ls'], tl['lt']))
    lash32 = np.asarray(M0[IN.LASH], np.float32)
    lash, head = lash32.astype(np.float64), np.asarray(M0[IN.HEAD], np.float64)
    # A4
    d = SF.nearest_distance(lash, head)
    near0 = LR.nearest_root_pairs(lash, head, card)
    best = None
    for c in range(int(card.max()) + 1):
        ids = np.nonzero(card == c)[0]
        if len(ids) < LR.MIN_CARD_VERTS:
            continue
        o = ids[np.lexsort((ids, d[ids]))]
        if best is None or d[o[2]] - d[o[1]] < best[0]:
            best = (float(d[o[2]] - d[o[1]]), c, int(o[2]), float(d[o[1]]))
    gap, c, v, d2 = best
    hv = int(SF.knn(lash[v:v + 1], head, 1)[0][0, 0])
    lv = lash.copy()
    lv[v] = head[hv] + (lash[v] - head[hv]) * ((d2 - 0.5e-6) / d[v])
    lv32 = lv.astype(np.float32)
    near1 = LR.nearest_root_pairs(lv32.astype(np.float64), head, card)
    flipped = not np.array_equal(np.sort(near0[c]), np.sort(near1[c]))
    nu = float(np.linalg.norm(lv32.astype(np.float64) - lash, axis=1).max())
    r0, i0 = LR.lash_pivots(lash32, card, head, To, sgn)
    r1, _ = LR.lash_pivots(lv32, card, head, To, sgn)
    has = np.isfinite(r0[:, 0])
    mv = np.linalg.norm(r1 - r0, axis=1)
    K = LR.K_factor(i0['D'], nu)
    jump = float(np.linalg.norm(lash[near0[c]].mean(0) - lv32[near1[c]].astype(np.float64).mean(0)))
    check("A4 adversarial lash (M1): legacy's pair of one mh01 card flips under a nudge; every rule (c') pivot moves "
          "<= K_k x the nudge", flipped and bool((mv[has] <= K[has] * nu).all()),
          f'card {c}, vertex {v}, gap {1e6 * gap:.3f} um, nudge {1e6 * nu:.3f} um, flipped {flipped}; pivot move '
          f'{1e6 * mv[c]:.4f} um <= {1e6 * K[c] * nu:.4f} (K {K[c]:.2f}); legacy jumps {1e6 * jump:.1f} um')
    if '--no-continuity' in sys.argv:
        print('skip  A5 (--no-continuity)')
        return
    # A5
    worst, rows = 0.0, {}
    for face in ['mh01'] + list(IN.dev_ids()):
        F0 = IN.rest(face)
        rb, ib = LR.lash_pivots(F0[IN.LASH], card, F0[IN.HEAD], To, sgn)
        hb = np.isfinite(rb[:, 0])
        for k, delta in ((0, 1e-6), (1, 1e-6), (2, 1e-6), (3, 1e-6), ('r4', 0.48e-6)):
            Fp = IN.perturb(F0, 1 if k == 'r4' else k, TOP, delta)
            dh = max(float(np.linalg.norm(np.asarray(Fp[nm], np.float64) - np.asarray(F0[nm], np.float64), axis=1).max())
                     for nm in (IN.HEAD, IN.LASH))
            rp, ip = LR.lash_pivots(Fp[IN.LASH], card, Fp[IN.HEAD], To, sgn)
            ratio = float((np.linalg.norm(rp[hb] - rb[hb], axis=1) / (LR.K_factor(ib['D'][hb], dh) * dh)).max())
            flips = int(((np.sign(ip['s']) != np.sign(ib['s'])) & (np.abs(ib['s']) > 2 * dh)).sum())
            rows[f'{face}/{k}'] = (round(ratio, 4), flips)
            worst = max(worst, ratio if flips == 0 else np.inf)
    check("A5 lash continuity (L-g): every card's |dr_k| <= K_k dh on the dev faces, R3 k = 0-3 at 1 um and R4's dev form",
          worst <= 1.0, f'max |dr| / (K dh) {worst:.4f}; (ratio, sign flips away from 0) {rows}')


def _same(a, b):
    if set(a['placed']) != set(b['placed']):
        return False
    return all(np.array_equal(a['placed'][g][k], b['placed'][g][k]) and a['placed'][g][k].dtype == b['placed'][g][k].dtype
               for g in a['placed'] for k in a['placed'][g] if k != 'n_full') \
        and np.array_equal(a['tint_w'], b['tint_w'])


def t_p17(IN):
    import json
    TP = importlib.import_module('scene_server.hairlib.topology')
    HR = importlib.import_module('scene_server.hairlib.hair')
    CT = importlib.import_module('scene_server.hairlib.catalogue')
    topo = TP.Topology(*IN.head_faces(IN.topology()))
    V_ref, ref_meta = IN.ref_head()
    V_tgt = np.asarray(IN.rest('mh01')[IN.HEAD], np.float64)
    st = 'braids'
    rows = json.load(open(os.path.join(ROOT, 'mh_hair2', 'styles2.json')))['styles']
    sty = rows[st]
    groups, meta = PL.load(os.path.join(IN.STORE, st + '.npz'))
    kw = dict(hairline=IN.D6_HAIRLINE, seed=0)

    def run(**extra):
        return HR.place_hair(groups, meta, sty, V_ref, ref_meta, topo, V_tgt, **kw, **extra)
    a = run()
    b = run(fibre_scale=None)
    c = run(fibre_scale=1.3)
    fs = np.float32(1.3)
    ok_c = all(np.array_equal(c['placed'][g]['rad'], (a['placed'][g]['rad'] * fs).astype(np.float32))
               for g in a['placed'] if g != 'baby') and np.array_equal(c['placed']['baby']['rad'], a['placed']['baby']['rad']) \
        and all(np.array_equal(c['placed'][g]['pts'], a['placed'][g]['pts']) for g in a['placed'])
    check('P1 fibre_scale None leaves every byte; 1.3 scales stored radii once as float32, baby radii and points not (RP4)',
          _same(a, b) and ok_c and 'fibre_scale' not in a['record'] and c['record'].get('fibre_scale') == float(fs))
    n = int(meta['baby_look']['n'])
    d = run(baby={'count': n})
    e = run(baby={'count': 0})
    f = run(baby={'count': 123, 'length_mm': [3.0, 5.0]})
    refused = 0
    for bad in ({'count': 5, 'n_mul': 1.0}, {'count': -1}, {'count': 2.5}, {'count': 5, 'length_mm': [5.0, 3.0]}):
        try:
            run(baby=bad)
        except ValueError:
            refused += 1
    md = f['record']['baby'].get('length_mm_drawn_median')
    md0 = a['record']['baby'].get('length_mm_drawn_median')
    check('P2 baby count = baby_look.n gives today\'s bytes; 0 none; 123 exact; length_mm replaces the range; bad forms refused (RP2)',
          _same(a, d) and 'baby' not in e['placed'] and len(f['placed']['baby']['counts']) == 123
          and md is not None and 3.0 <= md <= 5.0 and md != md0 and refused == 4,
          f'n {n}; drawn length median {md0} mm, with length_mm [3, 5] {md} mm; refused {refused}/4')
    ent = CT.local_entry(st, IN.STORE, rows)
    r = HR.place_hair(groups, meta, sty, V_ref, ref_meta, topo, V_tgt, seed=0, colour=ent['colour'], edge=ent['edge'],
                      thin=ent['thin'], scalp_tint=ent['scalp_tint'], hairline={**ent['scalp'], **IN.D6_HAIRLINE})
    form = []
    for g, dd in a['placed'].items():
        ids = dd['ids']
        form.append(ids.dtype == np.int64 and bool((np.diff(ids) > 0).all()) and int(ids[-1]) < int(dd['n_full'])
                    and dd['pts'].dtype == np.float32 and dd['rad'].dtype == np.float32)
    bab = a['placed']['baby']
    rooted = a['rooted']
    w2, _ = TN.tint_weights_stable(topo.nv, topo.T, V_tgt, V_ref, a['placed']['main']['r_tri'][rooted],
                                   a['placed']['main']['r_bary'][rooted], a['sc']['edge_dist'], a['sc']['verts'], a['tint_params'])
    gd = run(group_opts={'fly': {'drop': True}}) if 'fly' in a['placed'] else a
    check('P3 output form: int64 increasing ids < n_full, baby ids in draw order, float32 pts/rad, tint from the kept '
          'main roots (a dropped group leaves it); a resolved entry passes the merges with the same arrays (RP5, RP6)',
          all(form) and np.array_equal(bab['ids'], np.arange(len(bab['counts']))) and np.array_equal(w2, a['tint_w'])
          and np.array_equal(gd['tint_w'], a['tint_w']) and _same(a, r) and r['record']['colour'].get('grey_frac') == 0.0,
          f'groups {sorted(a["placed"])}; dropped-fly run {"yes" if gd is not a else "no fly group"}')
    tw = a['tint_w']
    check("P4 place_hair's tint_w on mh01 is '<f4', C-contiguous, shape (nv,) (P17 RP10)",
          isinstance(tw, np.ndarray) and tw.dtype.str == '<f4' and tw.flags['C_CONTIGUOUS'] and tw.shape == (topo.nv,),
          f'{tw.dtype.str} C {tw.flags["C_CONTIGUOUS"]} shape {tw.shape} of nv {topo.nv}')


if __name__ == '__main__':
    t_full_count()
    t_group_tag()
    t_direct_offset()
    t_float32_ties()
    t_pool_order()
    t_tint_defaults()
    t_h0_branch()
    t_mottle_defaults()
    t_anchor_legacy()
    t_anchor_band()
    t_tint_form()
    t_lash_tie()
    t_lash_clamp()
    t_lash_exact()
    IN = None if '--no-data' in sys.argv else _data()
    if IN is None:
        print('skip  A1-A5 (the mh01 arrays are not on this machine, or --no-data)')
    elif '--lash' in sys.argv:
        t_lash(IN)
        print('skip  A1-A3, P1-P4 (--lash)')
    else:
        t_adversarial(IN)
        t_lash(IN)
        if '--no-p17' in sys.argv:
            print('skip  P1-P3 (--no-p17)')
        else:
            t_p17(IN)
    print(f'{len(FAILS)} failed' if FAILS else 'all passed')
    sys.exit(1 if FAILS else 0)
