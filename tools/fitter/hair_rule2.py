"""The fitter round, Phase 1b: the hair read's rule, chosen on TRAIN photos only (5 person-wise folds),
NOTE (found 30 Nov): its photo filter reads mp_pose[1], the PITCH, not the yaw, so it kept photos at every yaw;
hair_read_eval.py has the corrected filter and the shipped read's numbers.
reported on dev+eval (never used to choose). Input: hair_study.py rows (a photo counts when a face was found and it is
turned at most YAW_MAX deg). The read has three parts:
  texture  the style group (straight / wavy / curly / coily, or none: no hair): a softmax regression on standardised
           texture + silhouette signals (L2; the strength chosen by TRAIN folds)
  length   the style length (very short / short / medium / long / tied back): the same, on the silhouette signals
  colour   melanin, redness, grey share: ridge regressions on the colour signals, clipped to the drawn ranges
Truth (the target's style and colour) only fits the rule on TRAIN and counts hits. Prints the TRAIN folds' scores, the
dev+eval report and the portrait check; writes OUT.json with the fitted constants (small: they go in the read's code).
    <numpy python> -I -B hair_rule2.py TREE HS_TRN.jsonl HS_DE.jsonl HS_CHECK.jsonl OUT.json"""
import hashlib
import json
import os
import sys

import numpy as np

TREE, TRN, DE, CHK, OUT = sys.argv[1:6]
sys.path.insert(0, TREE)
YAW_MAX = 30.0
GROUPS = ('none', 'straight', 'wavy', 'curly', 'coily')
LENGTHS = ('very short', 'short', 'medium', 'long', 'tied back')
W_LUM = np.array((0.2126, 0.7152, 0.0722))
TEX = ('coh3', 'coh6', 'coh12', 'hp1.5', 'hp4', 'ori20')
TEX2 = ('coh1.5', 'coh3', 'coh6', 'coh12', 'coh24', 'hp1.5', 'hp4', 'ori10', 'ori20', 'ori40')
TEXR = ('coh3', 'coh6', 'coh12', 'coh24', 'ori10', 'ori20', 'ori40')   # no high-pass contrast and no 1.5 px scale:
# both read photo noise and sharpening (the portrait's high-pass contrast is twice any render's)
MERGED = os.environ.get('HAIR_MERGED') == '1'     # v2 rows: the segmenter's hat class counted as hair
SIL = ('r_temple', 'r_ear', 'crown_h', 'below_chin', 'hair_area', 'scalp', 'top_hair', 'forehead', 'cens_bottom')
SILR = ('r_temple', 'r_ear', 'crown_h', 'below_chin', 'hair_area', 'scalp', 'top_hair', 'cens_bottom')   # no forehead:
# a real hairline sits higher than any render's (the portrait 0.43 vs 0.27-0.35)


def load(p, need_truth=True):
    out = []
    for ln in open(p):
        r = json.loads(ln)
        if r.get('status') != 'ok' or r['sil'].get('status') != 'ok':
            continue
        if abs((r.get('mp_pose') or [0, 0, 0])[1]) > YAW_MAX:
            continue
        out.append(r)
    return out


def fvec(r, keys):
    m = MERGED and 'sil2' in r and r['sil2'].get('status') == 'ok'
    s, t = (r['sil2'], r['tex2']) if m else (r['sil'], r['tex'])
    d = {k: s.get(k) for k in ('r_temple', 'r_ear', 'crown_h', 'scalp', 'below_chin', 'hair_area')}
    d.update({k: t.get(k) for k in TEX2})
    d['forehead'] = r.get('forehead2' if m else 'forehead')
    d['top_hair'] = (r.get('top2' if m else 'top') or {}).get('hair')
    d['cens_bottom'] = 1.0 if s.get('cens_bottom') else 0.0
    return [np.nan if d.get(k) is None else float(d[k]) for k in keys]


def cvec(r):
    c = r['col']
    if not c.get('dark'):
        return None
    dark, med, p90, skin = (np.array(c[k], float) for k in ('dark', 'med', 'p90', 'skin'))
    L = lambda x: max(float(x @ W_LUM), 1e-5)  # noqa: E731
    lr = lambda x: float(np.log(max(x[0], 1e-5) / max(x[2], 1e-5)))  # noqa: E731
    return [np.log(L(dark) / L(skin)), np.log(L(med) / L(skin)), np.log(L(p90) / L(skin)), c['chroma_dark'],
            c['chroma_med'], lr(med), lr(dark), c['grey3'], c['grey5']]


C_KEYS = ('log_dark_skin', 'log_med_skin', 'log_p90_skin', 'chroma_dark', 'chroma_med', 'logRB_med', 'logRB_dark',
          'grey3', 'grey5')


def standardise(X, mu=None, sd=None):
    if mu is None:
        mu = np.nanmean(X, 0)
        sd = np.nanstd(X, 0) + 1e-6
    Z = (X - mu) / sd
    return np.where(np.isfinite(Z), Z, 0.0), mu, sd


def softmax_fit(Z, y, k, lam, iters=600, lr=0.5):
    n, d = Z.shape
    W = np.zeros((d + 1, k))
    Zb = np.hstack([Z, np.ones((n, 1))])
    Y = np.eye(k)[y]
    for _ in range(iters):
        P = Zb @ W
        P = np.exp(P - P.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        G = Zb.T @ (P - Y) / n
        G[:-1] += lam * W[:-1]
        W -= lr * G
    return W


def softmax_pred(W, Z):
    P = np.hstack([Z, np.ones((len(Z), 1))]) @ W
    P = np.exp(P - P.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def ridge_fit(Z, y, lam):
    Zb = np.hstack([Z, np.ones((len(Z), 1))])
    A = Zb.T @ Zb + lam * np.diag([1.0] * Z.shape[1] + [0.0])
    return np.linalg.solve(A, Zb.T @ y)


def ridge_pred(w, Z):
    return np.hstack([Z, np.ones((len(Z), 1))]) @ w


def fold(pid):
    return int(hashlib.sha256(('hair1b fold ' + pid).encode()).hexdigest()[:8], 16) % 5


def main():
    from design.primitives.r2 import families_r3a as FR
    STY = json.load(open(os.path.join(TREE, 'mh_hair2', 'styles2.json')))['styles']
    cache = {}

    def listed(q):
        if q not in cache:
            cache[q] = [n for n, _t in FR.hair_find(q)]
        return cache[q]
    trn, de, chk = load(TRN), load(DE), load(CHK)
    out = {'n_photos': {'trn': len(trn), 'de': len(de), 'check': len(chk)}}
    yg = lambda rows: np.array([GROUPS.index(r['truth']['group']) for r in rows])  # noqa: E731
    yl = lambda rows: np.array([LENGTHS.index(r['truth']['length']) if r['truth']['length'] in LENGTHS else -1
                                for r in rows])  # noqa: E731
    F = {'tex': TEX, 'tex+sil': TEX + SIL}
    if 'coh1.5' in trn[0]['tex']:
        F.update({'tex2': TEX2, 'tex2+sil': TEX2 + SIL, 'texR+sil': TEXR + SIL, 'texR+silR': TEXR + SILR})
    folds = np.array([fold(r['pid']) for r in trn])
    # ---- texture (group)
    best = None
    out['cv_group'] = {}
    for fname, keys in F.items():
        X = np.array([fvec(r, keys) for r in trn])
        y = yg(trn)
        for lam in (0.0, 1e-3, 1e-2, 1e-1):
            hit = tight = 0
            for k in range(5):
                tr, te = folds != k, folds == k
                Z, mu, sd = standardise(X[tr])
                W = softmax_fit(Z, y[tr], len(GROUPS), lam)
                p = softmax_pred(W, standardise(X[te], mu, sd)[0]).argmax(1)
                hit += int((p == y[te]).sum())
                tight += int(((p >= 3) == (y[te] >= 3)).sum() * 0 + ((np.minimum(p, 3) >= 3) == (y[te] >= 3)).sum())
            acc = hit / len(y)
            out['cv_group'][f'{fname} lam={lam}'] = round(acc, 4)
            if best is None or acc > best[0]:
                best = (acc, fname, lam)
    if os.environ.get('HAIR_GSET'):
        fs, lam = os.environ['HAIR_GSET'].split(':')
        best = (out['cv_group'][f'{fs} lam={float(lam)}'], fs, float(lam))
    out['chosen_group'] = {'features': best[1], 'lam': best[2], 'cv': round(best[0], 4)}
    gkeys = F[best[1]]
    Xg = np.array([fvec(r, gkeys) for r in trn])
    Zg, gmu, gsd = standardise(Xg)
    Wg = softmax_fit(Zg, yg(trn), len(GROUPS), best[2])
    # ---- length (people with hair only)
    hair_t = [r for r in trn if r['truth']['length'] in LENGTHS]
    fh = np.array([fold(r['pid']) for r in hair_t])
    best = None
    out['cv_length'] = {}
    LF = {'sil': SIL, 'tex+sil': TEX + SIL}
    if 'coh1.5' in trn[0]['tex']:
        LF['tex2+sil'] = TEX2 + SIL
        LF['texR+sil'] = TEXR + SIL
        LF['texR+silR'] = TEXR + SILR
    for fname, keys in LF.items():
        X = np.array([fvec(r, keys) for r in hair_t])
        y = yl(hair_t)
        for lam in (0.0, 1e-3, 1e-2, 1e-1):
            hit = near = 0
            for k in range(5):
                tr, te = fh != k, fh == k
                Z, mu, sd = standardise(X[tr])
                W = softmax_fit(Z, y[tr], len(LENGTHS), lam)
                p = softmax_pred(W, standardise(X[te], mu, sd)[0]).argmax(1)
                hit += int((p == y[te]).sum())
            acc = hit / len(y)
            out['cv_length'][f'{fname} lam={lam}'] = round(acc, 4)
            if best is None or acc > best[0]:
                best = (acc, fname, lam)
    if os.environ.get('HAIR_LSET'):
        fs, lam = os.environ['HAIR_LSET'].split(':')
        best = (out['cv_length'][f'{fs} lam={float(lam)}'], fs, float(lam))
    out['chosen_length'] = {'features': best[1], 'lam': best[2], 'cv': round(best[0], 4)}
    lkeys = LF[best[1]]
    Xl = np.array([fvec(r, lkeys) for r in hair_t])
    Zl, lmu, lsd = standardise(Xl)
    Wl = softmax_fit(Zl, yl(hair_t), len(LENGTHS), best[2])
    # ---- colour (people with hair and a colour read)
    col_t = [r for r in trn if r['truth']['group'] != 'none' and cvec(r) is not None]
    Xc = np.array([cvec(r) for r in col_t])
    Zc, cmu, csd = standardise(Xc)
    fc = np.array([fold(r['pid']) for r in col_t])
    out['cv_colour_mae'] = {}
    cw = {}
    for name in ('melanin', 'redness', 'grey_share'):
        y = np.array([r['truth'][name] for r in col_t], float)
        base = float(np.mean(np.abs(y - np.median(y))))
        bestc = None
        for lam in (0.1, 1.0, 10.0, 100.0):
            err = []
            for k in range(5):
                tr, te = fc != k, fc == k
                Z, mu, sd = standardise(Xc[tr])
                w = ridge_fit(Z, y[tr], lam)
                pr = np.clip(ridge_pred(w, standardise(Xc[te], mu, sd)[0]), y.min(), y.max())
                err.append(np.abs(pr - y[te]))
            mae = float(np.mean(np.concatenate(err)))
            if bestc is None or mae < bestc[0]:
                bestc = (mae, lam)
        out['cv_colour_mae'][name] = {'mae': round(bestc[0], 4), 'lam': bestc[1], 'median_guess_mae': round(base, 4)}
        cw[name] = (ridge_fit(Zc, y, bestc[1]), float(y.min()), float(y.max()), float(np.median(y)))

    def read(r):
        pg = softmax_pred(Wg, standardise(np.array([fvec(r, gkeys)]), gmu, gsd)[0])[0]
        pl = softmax_pred(Wl, standardise(np.array([fvec(r, lkeys)]), lmu, lsd)[0])[0]
        g, l = GROUPS[int(pg.argmax())], LENGTHS[int(pl.argmax())]
        col = None
        cv = cvec(r)
        if cv is not None:
            z = standardise(np.array([cv]), cmu, csd)[0]
            col = {n: round(float(np.clip(ridge_pred(w, z)[0], lo, hi)), 3) for n, (w, lo, hi, _m) in cw.items()}
        return g, l, col, {GROUPS[i]: round(float(pg[i]), 3) for i in range(len(GROUPS))}

    def report(rows):
        n = hg = ht = hl = hq_g = hq_gl = 0
        per = {}
        conf = {}
        cerr = {k: [] for k in cw}
        cbase = {k: [] for k in cw}
        for r in rows:
            g, l, col, _p = read(r)
            tg, tl, ts = r['truth']['group'], r['truth']['length'], r['truth']['style']
            conf[f'{tg}->{g}'] = conf.get(f'{tg}->{g}', 0) + 1
            n += 1
            hg += g == tg
            ht += (g in ('curly', 'coily')) == (tg in ('curly', 'coily')) and (g == 'none') == (tg == 'none')
            if tg != 'none':
                hl += l == tl
                hq_g += g != 'none' and ts in listed(g)
                hq_gl += g != 'none' and ts in listed(f'{g} {l}')
                if col:
                    for k in cw:
                        cerr[k].append(abs(col[k] - r['truth'][k]))
                        cbase[k].append(abs(cw[k][3] - r['truth'][k]))
            else:
                hq_g += g == 'none'
                hq_gl += g == 'none'
            y = abs((r.get('mp_pose') or [0, 0, 0])[1])
            if r['pid'] not in per or y < per[r['pid']][0]:
                per[r['pid']] = (y, g == tg, (g in ('curly', 'coily')) == (tg in ('curly', 'coily')))
        # pooled: the group probabilities averaged over a person's photos (a read of all the photos together)
        pool = {}
        for r in rows:
            pool.setdefault(r['pid'], [r['truth']['group'], []])[1].append(read(r)[3])
        pg_hit = pt_hit = 0
        for tg, ps in pool.values():
            avg = {k: sum(p[k] for p in ps) / len(ps) for k in GROUPS}
            g = max(avg, key=avg.get)
            pg_hit += g == tg
            pt_hit += (g in ('curly', 'coily')) == (tg in ('curly', 'coily')) and (g == 'none') == (tg == 'none')
        # greying: truth grey_share >= 0.3 vs the read's >= GREY_SAY
        gy = [(r['truth']['grey_share'] >= 0.3, (read(r)[2] or {}).get('grey_share', 0.0)) for r in rows
              if r['truth']['group'] != 'none' and r['truth']['grey_share'] is not None]
        grey = {}
        for t in (0.15, 0.2, 0.25, 0.3):
            pos = [p >= t for g, p in gy if g]
            neg = [p >= t for g, p in gy if not g]
            grey[str(t)] = {'hit': f'{sum(pos)}/{len(pos)}', 'false': f'{sum(neg)}/{len(neg)}'}
        nh = sum(1 for r in rows if r['truth']['group'] != 'none')
        return {'photos': n, 'group': round(hg / n, 4), 'tight_vs_loose': round(ht / n, 4),
                'length': round(hl / max(1, nh), 4), 'listed_by_group': round(hq_g / n, 4),
                'listed_by_group_length': round(hq_gl / n, 4), 'people': len(per),
                'people_group': round(sum(v[1] for v in per.values()) / len(per), 4),
                'people_tight': round(sum(v[2] for v in per.values()) / len(per), 4),
                'people_pooled_group': round(pg_hit / len(pool), 4), 'people_pooled_tight': round(pt_hit / len(pool), 4),
                'greying_at': grey,
                'colour_mae': {k: round(float(np.mean(v)), 4) for k, v in cerr.items()},
                'colour_mae_median_guess': {k: round(float(np.mean(v)), 4) for k, v in cbase.items()},
                'confusion': dict(sorted(conf.items()))}
    out['trn_fit'] = report(trn)
    out['de_report'] = report(de)
    out['check'] = [{'pid': r['pid'], 'ref': r['ref'], 'read': read(r)} for r in chk]
    out['constants'] = {'group': {'keys': list(gkeys), 'mu': gmu.tolist(), 'sd': gsd.tolist(), 'W': Wg.tolist(),
                                  'classes': list(GROUPS)},
                        'length': {'keys': list(lkeys), 'mu': lmu.tolist(), 'sd': lsd.tolist(), 'W': Wl.tolist(),
                                   'classes': list(LENGTHS)},
                        'colour': {'keys': list(C_KEYS), 'mu': cmu.tolist(), 'sd': csd.tolist(),
                                   'w': {k: [v[0].tolist(), v[1], v[2]] for k, v in cw.items()}}}
    json.dump(out, open(OUT, 'w'), indent=1)
    for k in ('n_photos', 'cv_group', 'chosen_group', 'cv_length', 'chosen_length', 'cv_colour_mae'):
        print(k, out[k])
    for k in ('trn_fit', 'de_report'):
        print(k, {kk: v for kk, v in out[k].items() if kk != 'confusion'})
        print('   ', out[k]['confusion'])
    print('check', out['check'])


if __name__ == '__main__':
    main()
