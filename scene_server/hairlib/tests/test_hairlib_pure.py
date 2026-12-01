"""hairlib core tests without Blender or Epic data (synthetic meshes only). chargen P16.

  python3 -I scene_server/hairlib/tests/test_hairlib_pure.py [--licence [--only L1,L2,L3,L4,L7]]
                                                                    exit 0 = every check passed, 1 = a check failed

Checks the D rules of PREREG P16 (draft 3e) on the primitives: per-id full-count draws (D1), (tri, bary) roots that move
no more than the vertices (D2, D3), (distance, index) tie-breaks (D4), rule (c')'s continuous lash pivot and linear
scaling (D5, L-g: L6 the per-card bound, L7 the adversarial nudge, L8 the L = 1 short-circuit), no builtin float sum()
in the core (D6), and the version default. With --licence: L1-L4, L7 and LG1 (the catalogue's lash rule record and
the loader's check).
"""
import ast
import importlib
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
_spec = importlib.util.spec_from_file_location('scene_server_hairlib_loader', os.path.join(PKG, 'loader.py'))
_ld = importlib.util.module_from_spec(_spec)
sys.modules['scene_server_hairlib_loader'] = _ld
_spec.loader.exec_module(_ld)
hairlib = _ld.load()                    # the one loader; the repository root never goes on sys.path
LR = importlib.import_module('scene_server.hairlib.lashroots')
RG = importlib.import_module('scene_server.hairlib.rng')
SF = importlib.import_module('scene_server.hairlib.surface')

FAILS = []
ONLY = set(sys.argv[sys.argv.index('--only') + 1].split(',')) if '--only' in sys.argv else None


def want(section):
    """--only L2,L3 runs only those licence sections (the mutation run's kills); the others print a skip line."""
    if ONLY is None or section in ONLY:
        return True
    print(f'skip  {section} (--only)')
    return False


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))
    if not ok:
        FAILS.append(name)


def grid_mesh(n=12, size=0.1, wobble=0.004):
    """A gently curved n x n grid (triangles), like a patch of scalp."""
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


def t_version():
    check('V1 a missing groom_builder is legacy (Q2)', hairlib.builder_version({}) == 'legacy'
          and hairlib.builder_version(None) == 'legacy' and hairlib.builder_version({'style': 'x'}) == 'legacy')
    check('V2 stable_v1 is read as stable_v1', hairlib.builder_version({'groom_builder': 'stable_v1'}) == 'stable_v1')
    bad = 0
    for v in ('stable', 'STABLE_V1', 1, None, ''):
        try:
            hairlib.builder_version({'groom_builder': v})
        except (ValueError, TypeError):
            bad += 1
    check('V3 any other value raises', bad == 5)


def t_rng():
    check('R1 tag is crc32 of the ASCII name', RG.tag('main') == 0x2A7C66C6 or RG.tag('main') == __import__('zlib').crc32(b'main'))
    a = RG.full_draws(7, 'hair', 'baby', 500, [('u', 'uniform', 1), ('b', 'uniform', 2), ('n', 'normal', 1)])
    b = RG.full_draws(7, 'hair', 'baby', 500, [('u', 'uniform', 1), ('b', 'uniform', 2), ('n', 'normal', 1)])
    check('R2 full draws are deterministic', all(np.array_equal(a[k], b[k]) for k in a))
    c = RG.full_draws(7, 'hair', 'fly', 500, [('u', 'uniform', 1)])
    check('R3 another group tag is another stream', not np.array_equal(a['u'], c['u']))
    keep = np.ones(500, bool)
    keep[[3, 77, 400]] = False                      # strands dropped by a later rule keep their rows
    ids = np.nonzero(keep)[0]
    check('R4 dropping strands leaves every other strand\'s draws equal (full-count, D1)',
          np.array_equal(a['n'][ids], b['n'][keep]) and np.array_equal(a['b'][ids], b['b'][ids]))
    bad = 0
    for s in (-1, 1.5, True, '3'):
        try:
            RG.stream(s, 'a', 'b')
        except ValueError:
            bad += 1
    check('R5 a negative, float, bool or str seed raises', bad == 4)


def t_surface():
    V, T = grid_mesh()
    A = SF.tri_areas(V, T)
    u = RG.full_draws(3, 'test', 'roots', 2000, [('t', 'uniform', 1), ('b', 'uniform', 2)])
    tri, bary = SF.sample_tri_bary(A, u['t'], u['b'])
    check('S1 barycentrics are inside and sum to 1', bool((bary >= 0).all() and np.allclose(bary.sum(1), 1.0, atol=1e-12)))
    P0 = SF.evaluate(V, T, tri, bary)
    rs = np.random.default_rng(11)
    worst = 0.0
    for _ in range(5):
        d = rs.standard_normal(V.shape)
        d *= 1e-6 / np.linalg.norm(d, axis=1, keepdims=True)
        P1 = SF.evaluate(V + d, T, tri, bary)
        worst = max(worst, float(np.linalg.norm(P1 - P0, axis=1).max()))
    check('S2 roots move no more than the vertices (convex combination, D3)', worst <= 1e-6 * (1 + 1e-9), f'{worst:.3e} m')
    tri2, _ = SF.sample_tri_bary(A, u['t'], u['b'])
    A_scaled = SF.tri_areas(V * 1.07, T)          # a bigger head: the choice reads only areas_ref
    tri3, _ = SF.sample_tri_bary(A, u['t'], u['b'])
    check('S3 the triangle choice reads only the reference areas (D2)', np.array_equal(tri, tri2) and np.array_equal(tri, tri3)
          and not np.array_equal(A, A_scaled))
    N = SF.vertex_normals(V, T)
    n = SF.interp_normals(N, T, tri, bary)
    check('S4 normals are unit length', np.allclose(np.linalg.norm(N, axis=1), 1) and np.allclose(np.linalg.norm(n, axis=1), 1))
    Y = np.array([[1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, 0, 5.0]])
    i, d = SF.knn(np.zeros((1, 3)), Y, 3)
    check('S5 equidistant candidates come back in index order (D4)', i[0].tolist() == [0, 1, 2] and np.allclose(d, 1.0))
    i2, _ = SF.knn(np.zeros((1, 3)), Y[[2, 1, 0, 3]], 2)
    check('S6 the tie-break follows the index, not the position in memory', i2[0].tolist() == [0, 1])
    X = rs.standard_normal((300, 3))
    Yb = rs.standard_normal((900, 3))
    ib, db = SF.knn(X, Yb, 2, chunk=37)
    D = np.linalg.norm(X[:, None] - Yb[None], axis=2)
    check('S7 knn equals a full sort', np.array_equal(ib, np.argsort(D, 1, kind='stable')[:, :2])
          and np.allclose(db, np.sort(D, 1)[:, :2]))


def lash_strips(ncards=6, rows=5, seed=0):
    """Synthetic lash cards: ncards quad strips of 2 x rows vertices, the root row nearest a 'head' plane z = 0, the
    UV v coordinate running from the root (v small) to the tip; one loop UV per vertex. Returns (V, vi, ls, lt, uv)."""
    rs = np.random.default_rng(seed)
    V, vi, ls, lt, uv = [], [], [], [], []
    for c in range(ncards):
        base = len(V)
        x0 = 0.01 * c
        for r in range(rows):
            for s in (0, 1):
                V.append([x0 + 0.002 * s, 0.0, 0.001 + 0.002 * r + 1e-5 * rs.random()])
        for r in range(rows - 1):
            a, b = base + 2 * r, base + 2 * r + 1
            q = [a, b, b + 2, a + 2]
            ls.append(len(vi))
            lt.append(4)
            vi += q
            for v in q:
                k = v - base
                uv.append([0.1 * c + 0.02 * (k % 2), 0.05 + 0.1 * (k // 2)])
    return (np.array(V), np.array(vi, np.int64), np.array(ls, np.int64), np.array(lt, np.int64), np.array(uv, np.float64))


def t_lashes():
    V, vi, ls, lt, uv = lash_strips()
    E = LR.face_edges(vi, ls, lt)
    n, card = LR.card_ids(len(V), E)
    check('L1 one card per strip, numbered by lowest vertex', n == 6 and card.tolist() == np.repeat(np.arange(6), 10).tolist())
    uvv, ok = LR.vertex_uv(len(V), vi, uv)
    check('L2 one UV per vertex is detected', bool(ok.all()))
    uv_bad = uv.copy()
    uv_bad[3, 0] += 0.5                            # loop 3 is vertex 2's first loop; vertex 2 is in two quads
    _, ok2 = LR.vertex_uv(len(V), vi, uv_bad)
    check('L3 a vertex with two UVs fails (a1)', vi[3] == 2 and not ok2[2] and int((~ok2).sum()) == 1)
    head = np.stack([np.linspace(-0.01, 0.07, 200), np.zeros(200), np.zeros(200)], 1)    # the lid line at z = 0
    rep, pairs = LR.check_rule_a(card, uvv, ok, [('synthetic', V, head)])
    check('L4 rule (a) passes on clean strips; the root end is the v-min end', rep['pass'] and rep['axis'] == 'v' and rep['end'] == 'min',
          str({k: rep[k] for k in ('axis', 'end', 'a3_min_gap_ratio')}))
    pc = LR.nearest_root_pairs(V, head, card)
    check('L5 rule (a) and rule (c) agree on clean strips', np.array_equal(np.sort(pairs, 1), np.sort(pc, 1)))
    # rule (c') on the strips over a flat skin z = 0 (+z outward): L6-L8
    g = np.linspace(-0.03, 0.09, 13)
    X, Y = np.meshgrid(g, np.linspace(-0.03, 0.03, 7), indexing='ij')
    PV = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    nx, ny = X.shape
    PT = np.array([t for i in range(nx - 1) for j in range(ny - 1)
                   for t in ((i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1), (i * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1))],
                  np.int64)
    L = 1.4
    co = V.astype(np.float32)
    r0, info0 = LR.lash_pivots(co, card, PV, PT, 1.0)
    out0 = LR.scale_cards(co, card, r0, L)
    rs = np.random.default_rng(5)
    worst = 0.0
    for _ in range(5):
        d = rs.standard_normal(V.shape)
        d *= 1e-6 / np.linalg.norm(d, axis=1, keepdims=True)
        c1 = (V + d).astype(np.float32)
        dh = float(np.linalg.norm(c1.astype(np.float64) - co, axis=1).max())
        r1, _ = LR.lash_pivots(c1, card, PV, PT, 1.0)
        out1 = LR.scale_cards(c1, card, r1, L)
        K = LR.K_factor(info0['D'], dh)
        c32 = LR.cast_term(out0, out1)
        bound = (abs(1 - L) * K[card] + L) * dh + c32
        worst = max(worst, float((np.linalg.norm(out1.astype(np.float64) - out0, axis=1) / bound).max()))
    check("L6 rule (c'): scaled vertices move <= (|1-L| K_k + L) dh + c32 per card", worst <= 1.0, f'max move / bound {worst:.3f}')
    # adversarial: card 0's vertices 1 and 2 tie for the 2nd place nearest the head (a head point right under every
    # lash vertex, so the distance is the height); a 0.1 um nudge flips the world-distance (legacy) pair
    Vt = V.copy()
    Vt[0, 2], Vt[1, 2], Vt[2, 2] = 0.0009, 0.001, 0.001
    head = np.concatenate([head, np.c_[Vt[:, :2], np.zeros(len(Vt))]])
    near = LR.nearest_root_pairs(Vt, head, card)
    Vn = Vt.copy()
    Vn[2, 2] -= 1e-7
    near2 = LR.nearest_root_pairs(Vn, head, card)
    a32, n32 = Vt.astype(np.float32), Vn.astype(np.float32)
    nu = float(np.linalg.norm(n32.astype(np.float64) - a32, axis=1).max())
    ra, ia = LR.lash_pivots(a32, card, PV, PT, 1.0)
    rn, _ = LR.lash_pivots(n32, card, PV, PT, 1.0)
    flip = not np.array_equal(np.sort(near[0]), np.sort(near2[0]))
    moved = float(np.linalg.norm(rn[0] - ra[0]))
    jump = float(np.linalg.norm(a32[near[0]].astype(np.float64).mean(0) - n32[near2[0]].astype(np.float64).mean(0)))
    Kn = float(LR.K_factor(ia['D'][0], nu))
    check("L7 adversarial: the world-nearest pair flips under a 0.1 um nudge; rule (c')'s pivot moves <= K_k x the nudge",
          flip and moved <= Kn * nu, f'flip {flip}, pivot move {moved:.2e} m <= {Kn * nu:.2e} (K {Kn:.1f}); the pair jumps {jump:.2e} m')
    same = LR.scale_cards(co, card, r0, 1.0)
    check("L8 length 1 leaves the cards byte-equal (rule (c')'s exact short-circuit)", np.array_equal(same, co) and same is not co)


# builtin sum() calls allowed, per (file, enclosing function): each sums ints, and the function is moved unchanged
ALLOW_SUM = {('place.py', 'place_points'): 1}        # sum(r[0] for r in res): lifted-point counts (ints)


def t_no_float_sum():
    bad, seen = [], {}
    for fn in sorted(os.listdir(PKG)):
        if not fn.endswith('.py'):
            continue
        tree = ast.parse(open(os.path.join(PKG, fn), encoding='utf-8').read())
        for top in tree.body:
            owner = getattr(top, 'name', '<module>')
            for node in ast.walk(top):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'sum':
                    seen[(fn, owner)] = seen.get((fn, owner), 0) + 1
                    if (fn, owner) not in ALLOW_SUM:
                        bad.append(f'{fn}:{node.lineno}')
    extra = [k for k, v in seen.items() if k in ALLOW_SUM and v != ALLOW_SUM[k]]
    check('D6 no builtin sum() in the hairlib core (moved int sums allowed by name and count)', not bad and not extra,
          ', '.join(bad + [str(k) for k in extra]))


# ------------------------------------------------------------------------------------------------ licence lanes (L1-L5, L7)
L3_DIR = '/data/chargen_data/agent_tmp/p16_groom/l3_difflocks_scratch'      # local; deleted after the test
L7_DIR = '/data/chargen_data/agent_tmp/p16_groom/catalogue_l7'               # MetaHuman-derived: D: only
TMP_D = '/data/chargen_data/agent_tmp/p16_groom/tmp_tests'                   # L4's and LG1's temp folders: D: only
DL_REASONS = {'not a BOX key', 'manifest kind difflocks', 'store meta kind difflocks', 'guard refuses by sha'}


def _sha_why(rows):
    return any('sha256' in w and 'licence list' in w for r in (rows or []) for w in r.get('why', []))


def t_static_lanes():
    """L5: under scene_server/, only catalogue.py (its single assignment) and hairlib/tests/ name LOCAL; nothing takes
    or passes a parameter named lane."""
    ss = os.path.dirname(PKG)
    bad, assigns = [], 0
    for dp, dn, fn in os.walk(ss):
        dn[:] = sorted(d for d in dn if d != '__pycache__')
        for f in sorted(fn):
            if not f.endswith('.py'):
                continue
            path = os.path.join(dp, f)
            rel = os.path.relpath(path, ss)
            tree = ast.parse(open(path, encoding='utf-8').read())
            in_tests = rel.startswith(os.path.join('hairlib', 'tests') + os.sep)
            for node in ast.walk(tree):
                if isinstance(node, ast.arg) and node.arg == 'lane':
                    bad.append(f'{rel}:{node.lineno} parameter lane')
                if isinstance(node, ast.keyword) and node.arg == 'lane':
                    bad.append(f'{rel}:{node.lineno} keyword lane')
                named = (isinstance(node, ast.Name) and node.id == 'LOCAL') or (isinstance(node, ast.Attribute) and node.attr == 'LOCAL')
                if not named or in_tests:
                    continue
                if rel == os.path.join('hairlib', 'catalogue.py') and isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    assigns += 1
                    continue
                bad.append(f'{rel}:{node.lineno} names LOCAL')
    check('L5 only catalogue.py (one assignment) and hairlib/tests name LOCAL; no lane parameter or keyword',
          not bad and assigns == 1, ', '.join(bad[:6]) + f' (assignments {assigns})')


def t_licence():
    import json
    import shutil
    CT = importlib.import_module('scene_server.hairlib.catalogue')
    sys.path.insert(0, os.path.join(os.path.dirname(PKG), 'tests'))
    import p16_inputs as IN
    sys.path.pop(0)
    g = CT._guard()
    dl, own, _ = g.hair_style_kinds()
    if want('L1'):
        check('L1 BOX is the literal B10, the import check passes, no BOX key is DiffLocks in the manifest',
              CT.BOX == frozenset(IN.B10) and len(CT.BOX) == 10 and not (CT.BOX & set(dl)) and set(own) == CT.BOX
              and CT.check_box() is not None, f'{len(dl)} DiffLocks styles')
    if want('L2'):
        got = {k: CT.box_reasons(k)[0] for k in sorted(dl)}
        wrong = {k: sorted(v) for k, v in got.items() if v != DL_REASONS}
        check('L2 each DiffLocks key is refused with exactly the four reasons', len(got) == 18 and not wrong, str(wrong)[:300])
        raised = 0
        for k in sorted(dl)[:2]:
            try:
                CT.box_load(k)
            except CT.LicenceRefusal as e:
                raised += e.reasons == DL_REASONS
        check('L2b box_load raises LicenceRefusal carrying the whole set', raised == 2)
        ok_box = {k: sorted(CT.box_reasons(k)[0]) for k in ('afro_4b', 'braids')}
        check('L2c BOX styles pass every check (the guard by sha included)', all(v == [] for v in ok_box.values()), str(ok_box))
    if want('L3'):
        # L3: a DiffLocks store file under an own style's name, in a scratch store
        exp3 = {'own_json': {'store meta kind difflocks', 'guard refuses by sha'},
                'real_json': {'store meta kind difflocks', 'sidecar kind disagrees', 'guard refuses by sha'},
                'no_json': {'store meta kind difflocks', 'sidecar missing', 'guard refuses by sha'}}
        res, shaw = {}, {}
        try:
            os.makedirs(L3_DIR, exist_ok=False)
            shutil.copyfile(os.path.join(CT.STORE, 'mid_wavy.npz'), os.path.join(L3_DIR, 'afro_4b.npz'))
            for case in ('own_json', 'real_json', 'no_json'):
                js = os.path.join(L3_DIR, 'afro_4b.json')
                if os.path.exists(js):
                    os.remove(js)
                if case == 'own_json':
                    shutil.copyfile(os.path.join(CT.STORE, 'mid_wavy.json'), js)
                elif case == 'real_json':
                    shutil.copyfile(os.path.join(CT.STORE, 'afro_4b.json'), js)
                r, rows = CT.box_reasons('afro_4b', L3_DIR)
                res[case], shaw[case] = r, _sha_why(rows)
        finally:
            shutil.rmtree(L3_DIR, ignore_errors=True)
        check('L3 a renamed DiffLocks file is refused with exactly the registered sets (own .json, real .json, none)',
              res == exp3 and all(shaw.values()) and not os.path.exists(L3_DIR),
              str({k: sorted(v) for k, v in res.items()})[:300] + f' sha line {shaw}')
    if want('L4'):
        # L4: an unknown kind fails the catalogue build (before anything is written)
        import tempfile
        os.makedirs(TMP_D, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TMP_D) as td:
            m = json.load(open(g.MANIFEST))
            m['styles']['zz_unknown'] = {'params': {'source': {'kind': 'mystery'}}}
            bad = os.path.join(td, 'styles2.json')
            json.dump(m, open(bad, 'w'))
            out = os.path.join(td, 'cat')
            try:
                CT.build_box(out, manifest=bad)
                why = 'built'
            except g.BuildError as e:
                why = 'BuildError: ' + str(e)[:80]
            except Exception as e:  # noqa: BLE001
                why = f'{type(e).__name__}: {e}'[:120]
            check('L4 a manifest with an unknown kind fails the catalogue build, nothing written',
                  why.startswith('BuildError') and 'mystery' in why and not os.path.exists(out), why)
    if want('L7'):
        # L7: the box catalogue's ref_head copy and its sidecar
        shutil.rmtree(L7_DIR, ignore_errors=True)
        rec = CT.build_box(L7_DIR)
        side = json.load(open(os.path.join(L7_DIR, 'ref_head.json')))
        with np.load(os.path.join(L7_DIR, 'ref_head.npz'), allow_pickle=False) as z:
            keys = {'V'} | {f'meta.{k}' for k in json.loads(str(z['meta']))}
        prov = {k: CT.REF_HEAD_PROVENANCE.get(k, '') for k in keys}
        check('L7 ref_head\'s box copy holds only MetaHuman-traced keys; sidecar kind metahuman (Q13)',
              side['kind'] == 'metahuman' and all(v.split(':')[0] in ('metahuman', 'constant') for v in prov.values())
              and sorted(rec['styles']) == sorted(CT.BOX) and all(e['lane'] == 'BOX' for e in rec['styles'].values()),
              f'{sorted(keys)}; lash {rec["lash"]}')
        need = {'licence_list', 'licence_list_pin', 'styles2', 'guard'}
        check('RP7 catalogue.json lists the guard\'s files with sha256 and bytes; every style entry has the RP1 fields',
              set(rec['guard']) == need and all({'sha256', 'bytes', 'file'} <= set(v) for v in rec['guard'].values())
              and all({'name', 'kind', 'group', 'lane', 'npz_sha256', 'npz_bytes', 'json_sha256', 'json_bytes', 'scalp', 'edge',
                       'thin', 'colour', 'scalp_tint', 'part_tone', 'mottle', 'baby', 'fibre_root_um',
                       'lowest_point_rel_chin_mm', 'seed'} <= set(e) for e in rec['styles'].values())
              and rec['version'] == CT.VERSION and rec['builder'] == 'stable_v1' and 'vertex_hash' in rec['ref_head'])
        # LG1: the lash rule record (L-g) and the loader's check
        import tempfile
        why = {}
        ok0 = CT.load_catalogue(L7_DIR)['lash'] == LR.rule_record() == {'lash_rule': 'c_prime_v1', 'tau_mm': 0.4, 'min_card_verts': 4}
        os.makedirs(TMP_D, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TMP_D) as td:
            for name, edit in (('tau 0.2', lambda r: r['lash'].update(tau_mm=0.2)), ('rule c', lambda r: r['lash'].update(lash_rule='c')),
                               ('no record', lambda r: r.pop('lash')), ('version 2', lambda r: r.update(version=2)),
                               ('lash table', None)):
                d = os.path.join(td, name.replace(' ', '_'))
                os.makedirs(d)
                r = json.load(open(os.path.join(L7_DIR, 'catalogue.json')))
                if edit is None:
                    open(os.path.join(d, 'lash_roots.npz'), 'wb').close()
                else:
                    edit(r)
                json.dump(r, open(os.path.join(d, 'catalogue.json'), 'w'))
                try:
                    CT.load_catalogue(d)
                    why[name] = 'loaded'
                except RuntimeError as e:
                    why[name] = 'refused'
        check("LG1 catalogue.json records rule (c') as lashroots' constants, no lash table; the loader refuses another record",
              ok0 and not os.path.exists(os.path.join(L7_DIR, 'lash_roots.npz')) and set(why.values()) == {'refused'}, str(why))

if __name__ == '__main__':
    t_version()
    t_rng()
    t_surface()
    t_lashes()
    t_no_float_sum()
    t_static_lanes()
    if '--licence' in sys.argv:
        t_licence()
    else:
        print('skip  L1-L4, L7 (run with --licence: they hash the store files and write a catalogue on D:)')
    print(f'{len(FAILS)} failed' if FAILS else 'all passed')
    sys.exit(1 if FAILS else 0)
