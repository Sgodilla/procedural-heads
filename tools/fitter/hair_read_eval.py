"""The fitter round, phase 1b (TWO groups, tight (curly/coily) vs loose (straight/wavy), plus none): the shipped hair read's TRAIN choice, its dev+eval report and its constants file.

Corrects hair_rule2.py's photo filter: that one kept |mp_pose[1]| <= 30 (the PITCH; no photo was dropped by it), so
its numbers counted photos at every yaw. Here a photo counts when |yaw| (mp_pose[0], the plain pass's matrix, as the
read itself takes it) is at most the limit; the read refuses past it. Fixed from hair_rule2's TRAIN choice: the
features (tex2+sil, the segmenter's hat class counted as hair) and the L2 strength 1e-3. Chosen here on TRAIN 5-fold
person-wise CV only: the yaw limit (30 or 45) and the photos the model is fitted on (all yaws, or within the limit).
The read is the class of the largest summed probability: none, loose (straight + wavy), tight (curly + coily).

Reported on dev+eval (never used to choose): every photo within the limit, and ref1 alone (the photo a build reads);
the build cost: the share of ref1 reads whose class is not the true one (the build's hair changes class), the share
that says none on hair or hair on none (those builds are dropped) and the share refused (turned past the limit or no
face). The same shares on TRAIN's ref1 photos from the CV folds. The portrait check (the Obama upload) last.

Writes OUT.json (the report) and CONST.json (the read's constants: MetaHuman-derived, D: only, never git; a box gets it
in CHARGEN_FITTER_DIR as hair_read_v1.json).
    <numpy python> -I -B hair_read_eval.py HS2_TRN HS2_DE HS2_CHECK OUT.json CONST.json"""
import hashlib
import json
import sys

import numpy as np

TRN, DE, CHK, OUT, CONST = sys.argv[1:6]
GROUPS = ('none', 'straight', 'wavy', 'curly', 'coily')
READ = ('none', 'loose', 'tight')
TEXTURE = {'none': 'none', 'straight': 'loose', 'wavy': 'loose', 'curly': 'tight', 'coily': 'tight'}
TEX2 = ('coh1.5', 'coh3', 'coh6', 'coh12', 'coh24', 'hp1.5', 'hp4', 'ori10', 'ori20', 'ori40')
SIL = ('r_temple', 'r_ear', 'crown_h', 'below_chin', 'hair_area', 'scalp', 'top_hair', 'forehead', 'cens_bottom')
KEYS = TEX2 + SIL
LAM = 1e-3
YAW_LIMITS = (30.0, 45.0)


def load(p):
    """Rows with a face and a hair silhouette (hair_rule2's rule), each with its |yaw| (None: no matrix)."""
    out = []
    for ln in open(p):
        r = json.loads(ln)
        if r.get('status') != 'ok' or r['sil'].get('status') != 'ok':
            continue
        r['_yaw'] = abs(float(r['mp_pose'][0])) if r.get('mp_pose') else None
        out.append(r)
    return out


def fvec(r):
    m = 'sil2' in r and r['sil2'].get('status') == 'ok'
    s, t = (r['sil2'], r['tex2']) if m else (r['sil'], r['tex'])
    d = {k: s.get(k) for k in ('r_temple', 'r_ear', 'crown_h', 'scalp', 'below_chin', 'hair_area')}
    d.update({k: t.get(k) for k in TEX2})
    d['forehead'] = r.get('forehead2' if m else 'forehead')
    d['top_hair'] = (r.get('top2' if m else 'top') or {}).get('hair')
    d['cens_bottom'] = 1.0 if s.get('cens_bottom') else 0.0
    return [np.nan if d.get(k) is None else float(d[k]) for k in KEYS]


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


def read_of(P):
    """(the read class of each row, by the largest summed probability; the 4-way argmax mapped, for comparison)."""
    S = np.stack([P[:, 0], P[:, 1] + P[:, 2], P[:, 3] + P[:, 4]], 1)
    return [READ[i] for i in S.argmax(1)], [TEXTURE[GROUPS[i]] for i in P.argmax(1)]


def fold(pid):
    return int(hashlib.sha256(('hair1b fold ' + pid).encode()).hexdigest()[:8], 16) % 5


def truth(r):
    return TEXTURE[r['truth']['group']]


def fit(rows):
    X = np.array([fvec(r) for r in rows])
    Z, mu, sd = standardise(X)
    W = softmax_fit(Z, np.array([GROUPS.index(r['truth']['group']) for r in rows]), len(GROUPS), LAM)
    return mu, sd, W


def predict(model, rows):
    mu, sd, W = model
    return softmax_pred(W, standardise(np.array([fvec(r) for r in rows]), mu, sd)[0]) if rows else np.zeros((0, 5))


def within(r, lim):
    return r['_yaw'] is not None and r['_yaw'] <= lim


def cv_reads(trn, lim, fit_all):
    """{row index: (summed read, mapped read)} for TRAIN's photos within lim, each read by the fold model that did not
    see its person (fitted on every photo, or on the photos within lim)."""
    out = {}
    for k in range(5):
        tr = [r for r in trn if fold(r['pid']) != k and (fit_all or within(r, lim))]
        te = [i for i, r in enumerate(trn) if fold(r['pid']) == k and within(r, lim)]
        P = predict(fit(tr), [trn[i] for i in te])
        s, m = read_of(P)
        for j, i in enumerate(te):
            out[i] = (s[j], m[j])
    return out


def score(pairs):
    """pairs [(truth, read)] -> {n, hit, confusion}."""
    n = len(pairs)
    conf = {}
    for t, g in pairs:
        conf[f'{t}->{g}'] = conf.get(f'{t}->{g}', 0) + 1
    return {'n': n, 'hit': round(sum(t == g for t, g in pairs) / max(1, n), 4), 'confusion': dict(sorted(conf.items()))}


def build_cost(rows_ref1, reads, lim):
    """The ref1 builds: refused (turned past lim or no matrix), changed (hair read as the other class: the build grows a
    style of the read's class), dropped (none on hair, or hair on none), kept as true."""
    n = len(rows_ref1)
    refused = changed = dropped = same = 0
    for r in rows_ref1:
        if not within(r, lim):
            refused += 1
            continue
        t, g = truth(r), reads[id(r)]
        if t == g:
            same += 1
        elif 'none' in (t, g):
            dropped += 1
        else:
            changed += 1
    return {'builds': n, 'refused': refused, 'same': same, 'changed': changed, 'dropped': dropped,
            'changed_share': round(changed / max(1, n), 4), 'dropped_share': round(dropped / max(1, n), 4),
            'refused_share': round(refused / max(1, n), 4)}


def main():
    trn, de, chk = load(TRN), load(DE), load(CHK)
    out = {'n_rows': {'trn': len(trn), 'de': len(de), 'check': len(chk)}, 'fixed': {'features': 'tex2+sil merged',
                                                                                    'lam': LAM}}
    # ---- TRAIN choice: the yaw limit and the photos fitted on
    out['cv'] = {}
    best = None
    for lim in YAW_LIMITS:
        for fit_all in (True, False):
            cvr = cv_reads(trn, lim, fit_all)
            pairs = [(truth(trn[i]), v[0]) for i, v in cvr.items()]
            mapped = [(truth(trn[i]), v[1]) for i, v in cvr.items()]
            ref1 = [(truth(trn[i]), v[0]) for i, v in cvr.items() if trn[i]['ref'] == 'ref1']
            key = f'yaw<={lim:g} fit={"all" if fit_all else "within"}'
            out['cv'][key] = {'photos': score(pairs)['n'], 'hit': score(pairs)['hit'],
                              'hit_mapped_argmax': score(mapped)['hit'], 'ref1_hit': score(ref1)['hit'],
                              'ref1_n': len(ref1)}
            # the choice: the ref1 hit (the photo a build reads), then the limit that refuses less
            cand = (score(ref1)['hit'], lim, fit_all)
            if best is None or cand[0] > best[0] + 0.005 or (abs(cand[0] - best[0]) <= 0.005 and lim > best[1]):
                best = cand
    lim, fit_all = best[1], best[2]
    out['chosen'] = {'yaw_max': lim, 'fit_on': 'all photos' if fit_all else f'photos with |yaw| <= {lim:g}',
                     'rule': 'ref1 CV hit; within 0.5 points the larger limit'}
    # TRAIN's ref1 build cost from the chosen setting's folds
    cvr = cv_reads(trn, lim, fit_all)
    reads_t = {id(trn[i]): v[0] for i, v in cvr.items()}
    out['trn_ref1_cost'] = build_cost([r for r in trn if r['ref'] == 'ref1'], reads_t, lim)
    out['trn_cv_by_yaw'] = {}
    for a, b in ((0, 15), (15, 30), (30, 45)):
        if b > lim:
            break
        pr = [(truth(trn[i]), v[0]) for i, v in cvr.items() if a <= trn[i]['_yaw'] < b or (b == lim and trn[i]['_yaw'] == b)]
        out['trn_cv_by_yaw'][f'{a}-{b}'] = score(pr)
    # ---- the final model and its constants
    model = fit([r for r in trn if fit_all or within(r, lim)])
    mu, sd, W = model
    const = {'version': 'hair_read_v1', 'made': '2026-11-30', 'yaw_max_deg': lim, 'classes': list(GROUPS),
             'read': {'none': ['none'], 'loose': ['straight', 'wavy'], 'tight': ['curly', 'coily']},
             'keys': list(KEYS), 'mu': [float(x) for x in mu], 'sd': [float(x) for x in sd],
             'W': [[float(x) for x in row] for row in W], 'tex_u_px': 300.0, 'hat_as_hair': True,
             'note': 'softmax regression on picture signals of MetaHuman renders (TRAIN people only); '
                     'tools/fitter/hair_read_eval.py; read = the largest summed class probability'}
    with open(CONST, 'w') as f:
        json.dump(const, f, indent=1)
    out['const_sha256'] = hashlib.sha256(open(CONST, 'rb').read()).hexdigest()
    # ---- dev+eval report
    dw = [r for r in de if within(r, lim)]
    P = predict(model, dw)
    s, m = read_of(P)
    reads_d = {id(r): g for r, g in zip(dw, s)}
    out['de_photos'] = score([(truth(r), g) for r, g in zip(dw, s)])
    out['de_photos_mapped_argmax'] = score([(truth(r), g) for r, g in zip(dw, m)])['hit']
    out['de_ref1'] = score([(truth(r), reads_d[id(r)]) for r in dw if r['ref'] == 'ref1'])
    out['de_ref1_cost'] = build_cost([r for r in de if r['ref'] == 'ref1'], reads_d, lim)
    out['de_by_yaw'] = {}
    for a, b in ((0, 15), (15, 30), (30, 45)):
        if b > lim:
            break
        out['de_by_yaw'][f'{a}-{b}'] = score([(truth(r), reads_d[id(r)]) for r in dw
                                              if a <= r['_yaw'] < b or (b == lim and r['_yaw'] == b)])
    # the old report's tight-vs-loose figure counted every yaw: the same on all of dev+eval's photos, for comparison
    Pa = predict(model, de)
    out['de_all_yaws_for_comparison'] = score([(truth(r), g) for r, g in zip(de, read_of(Pa)[0])])['hit']
    # ---- the portrait check
    Pc = predict(model, chk)
    out['check'] = [{'pid': r['pid'], 'ref': r['ref'], 'yaw': r['_yaw'], 'read': read_of(Pc[i:i + 1])[0][0],
                     'p': {k: round(float(v), 3) for k, v in zip(('none', 'loose', 'tight'),
                                                                (Pc[i, 0], Pc[i, 1] + Pc[i, 2], Pc[i, 3] + Pc[i, 4]))}}
                    for i, r in enumerate(chk)]
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)
    for k in ('n_rows', 'cv', 'chosen', 'trn_ref1_cost', 'trn_cv_by_yaw', 'de_photos', 'de_photos_mapped_argmax',
              'de_ref1', 'de_ref1_cost', 'de_by_yaw', 'de_all_yaws_for_comparison', 'check', 'const_sha256'):
        print(k, json.dumps(out[k]))


if __name__ == '__main__':
    main()
