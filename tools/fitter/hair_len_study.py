"""Hair length for TIGHT hair (after the fv2 Obama build grew short_4a, a ~5 cm round
afro, on a close crop): can the hair photo signals tell a close crop from longer tight hair? Bins of the true style:
  close   fade_4c, twa_4c                                  (the close crops)
  short   short_4a, short_curly, curly_3c_short
  long    mid_curly, curly_3c_medium, curly_3b_long, afro_4b, puff_4a, twists, braids   (medium and longer)
Photos: hair_study.py rows (hs2_*: the silhouette over the segmenter's hair class with the hat class merged, the
texture signals, the visible forehead, the top share) of people whose true hair is curly or coily, |yaw| <= 45 (the
texture read's limit). Features: the texture read's 19 signals + the photo's pitch and face height (brow to chin per
temple width): the skull is not fitted here, so the crown height above the brows is read beside the pitch and face
proportions that move it.
Chosen on TRAIN only (5 person-wise folds, the texture read's fold hash): the L2 strength and the decision (3 bins, or
close against the rest). Reported on dev+eval (never used to choose): every photo, and ref1 alone; the confusion by
style. The Obama portrait is read last (never used to choose).
    <numpy python> -I -B hair_len_study.py HS2_TRN HS2_DE HS2_OBAMA OUT.json [CONST.json]"""
import hashlib
import json
import sys

import numpy as np

TRN, DE, OBA, OUT = sys.argv[1:5]
CONST = sys.argv[5] if len(sys.argv) > 5 else None
BINS = ('close', 'short', 'long')
BIN = {'fade_4c': 'close', 'twa_4c': 'close',
       'short_4a': 'short', 'short_curly': 'short', 'curly_3c_short': 'short',
       'mid_curly': 'long', 'curly_3c_medium': 'long', 'curly_3b_long': 'long', 'afro_4b': 'long', 'puff_4a': 'long',
       'twists': 'long', 'braids': 'long'}
TEX2 = ('coh1.5', 'coh3', 'coh6', 'coh12', 'coh24', 'hp1.5', 'hp4', 'ori10', 'ori20', 'ori40')
SIL = ('r_temple', 'r_ear', 'crown_h', 'below_chin', 'hair_area', 'scalp', 'top_hair', 'forehead', 'cens_bottom')
EXTRA = ('pitch', 'brow_chin_u', 'cens_crown')
KEYS = TEX2 + SIL + EXTRA
LAMS = (1e-3, 1e-2, 1e-1, 1.0)
YAW = 45.0


def load(p, tight_only=True):
    out = []
    for ln in open(p):
        r = json.loads(ln)
        if r.get('status') != 'ok' or not r.get('sil') or r['sil'].get('status') != 'ok' or not r.get('mp_pose'):
            continue
        if abs(float(r['mp_pose'][0])) > YAW:
            continue
        if tight_only and (r['truth'] or {}).get('style') not in BIN:
            continue
        out.append(r)
    return out


def fvec(r):
    m = 'sil2' in r and (r.get('sil2') or {}).get('status') == 'ok'
    s, t = (r['sil2'], r['tex2']) if m else (r['sil'], r['tex'])
    d = {k: s.get(k) for k in ('r_temple', 'r_ear', 'crown_h', 'scalp', 'below_chin', 'hair_area', 'brow_chin_u')}
    d.update({k: (t or {}).get(k) for k in TEX2})
    d['forehead'] = r.get('forehead2' if m else 'forehead')
    d['top_hair'] = (r.get('top2' if m else 'top') or {}).get('hair')
    d['cens_bottom'] = 1.0 if s.get('cens_bottom') else 0.0
    d['cens_crown'] = 1.0 if s.get('cens_crown') else 0.0
    d['pitch'] = float(r['mp_pose'][1])
    return [np.nan if d.get(k) is None else float(d[k]) for k in KEYS]


def standardise(X, mu=None, sd=None):
    if mu is None:
        mu = np.nanmean(X, 0)
        sd = np.nanstd(X, 0) + 1e-6
    Z = (X - mu) / sd
    return np.where(np.isfinite(Z), Z, 0.0), mu, sd


def softmax_fit(Z, y, k, lam, iters=1500, lr=0.5):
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


def fold(pid):
    return int(hashlib.sha256(('hair1b fold ' + pid).encode()).hexdigest()[:8], 16) % 5


def fit(rows, lam, two):
    X = np.array([fvec(r) for r in rows])
    Z, mu, sd = standardise(X)
    y = np.array([label(r, two) for r in rows])
    return mu, sd, softmax_fit(Z, y, 2 if two else 3, lam)


def label(r, two):
    b = BIN[r['truth']['style']]
    return (0 if b == 'close' else 1) if two else BINS.index(b)


def predict(model, rows):
    mu, sd, W = model
    return softmax_pred(W, standardise(np.array([fvec(r) for r in rows]), mu, sd)[0])


def reads(P, two):
    """the read bin of each row: two -> close | longer; three -> the argmax bin."""
    if two:
        return ['close' if p[0] >= 0.5 else 'longer' for p in P]
    return [BINS[i] for i in P.argmax(1)]


def truth_word(r, two):
    b = BIN[r['truth']['style']]
    return ('close' if b == 'close' else 'longer') if two else b


def cv(trn, lam, two):
    out = {}
    for k in range(5):
        tr = [r for r in trn if fold(r['pid']) != k]
        te = [i for i, r in enumerate(trn) if fold(r['pid']) == k]
        P = predict(fit(tr, lam, two), [trn[i] for i in te])
        for j, w in zip(te, reads(P, two)):
            out[j] = w
    return out


def score(rows, got, two):
    pairs = [(truth_word(r, two), got[i]) for i, r in enumerate(rows) if i in got]
    conf, by_style = {}, {}
    for (t, g), r in zip(pairs, rows):
        conf[f'{t}->{g}'] = conf.get(f'{t}->{g}', 0) + 1
        s = by_style.setdefault(r['truth']['style'], {})
        s[g] = s.get(g, 0) + 1
    close = [(t == 'close', g == 'close') for t, g in pairs]
    return {'n': len(pairs), 'hit': round(sum(t == g for t, g in pairs) / max(1, len(pairs)), 4),
            'close_vs_longer': round(sum(a == b for a, b in close) / max(1, len(close)), 4),
            'close_recall': round(sum(a and b for a, b in close) / max(1, sum(a for a, _ in close)), 4),
            'close_precision': round(sum(a and b for a, b in close) / max(1, sum(b for _, b in close)), 4),
            'confusion': dict(sorted(conf.items())), 'by_style': dict(sorted(by_style.items()))}


def main():
    trn, de, oba = load(TRN), load(DE), load(OBA, tight_only=False)
    rep = {'what': __doc__.split('\n')[0], 'bins': BIN, 'keys': KEYS, 'yaw_max_deg': YAW,
           'trn_photos': len(trn), 'trn_people': len({r['pid'] for r in trn}),
           'de_photos': len(de), 'de_people': len({r['pid'] for r in de}), 'cv': {}}
    best = None
    for two in (False, True):
        for lam in LAMS:
            got = cv(trn, lam, two)
            s = score(trn, got, two)
            key = f'{"two" if two else "three"} lam={lam:g}'
            rep['cv'][key] = {k: s[k] for k in ('n', 'hit', 'close_vs_longer', 'close_recall', 'close_precision')}
            print('TRAIN CV', key, rep['cv'][key])
            if best is None or s['close_vs_longer'] > best[0]:
                best = (s['close_vs_longer'], two, lam)
    _, two, lam = best
    rep['chosen'] = {'two': two, 'lam': lam, 'by': 'TRAIN CV close-vs-longer accuracy'}
    s = score(trn, cv(trn, lam, two), two)
    rep['trn_cv_chosen'] = s
    model = fit(trn, lam, two)
    P = predict(model, de)
    got = dict(enumerate(reads(P, two)))
    rep['de_all'] = score(de, got, two)
    ref1 = [i for i, r in enumerate(de) if r['ref'] == 'ref1']
    rep['de_ref1'] = score([de[i] for i in ref1], {j: got[i] for j, i in enumerate(ref1)}, two)
    for k in ('de_all', 'de_ref1'):
        print(k, {x: rep[k][x] for x in ('n', 'hit', 'close_vs_longer', 'close_recall', 'close_precision', 'confusion')})
    print('by style (dev+eval):', rep['de_all']['by_style'])
    if oba:
        Po = predict(model, oba)
        rep['obama'] = [{'ref': r['ref'], 'p': [round(float(x), 4) for x in p], 'read': w}
                        for r, p, w in zip(oba, Po, reads(Po, two))]
        print('OBAMA', rep['obama'])
    json.dump(rep, open(OUT, 'w'), indent=1)
    if CONST:
        mu, sd, W = model
        json.dump({'what': 'tight hair length read constants (hair_len_study.py; MetaHuman-derived: D: only, never git)',
                   'keys': list(KEYS), 'mu': mu.tolist(), 'sd': sd.tolist(), 'W': W.tolist(),
                   'classes': ['close', 'longer'] if two else list(BINS), 'yaw_max_deg': YAW, 'lam': lam},
                  open(CONST, 'w'))


if __name__ == '__main__':
    main()
