"""The fitter round, Phase 1b: choose the hair read's rule on TRAIN photos only, then report it on
NOTE (found 30 Nov): its photo filter reads mp_pose[1], the PITCH, not the yaw, so it kept photos at every yaw;
hair_read_eval.py has the corrected filter and the shipped read's numbers.
dev+eval (never used to choose). Input: hair_study.py rows. A photo counts when a face was found and it is turned
at most YAW_MAX deg (the read refuses past that). Truth (the target's style, its group and length, its colour) is
used only to fit the rule on TRAIN and to count hits.
    python -I -B hair_rule_study.py TREE HS_TRN.jsonl HS_DE.jsonl OUT.json"""
import collections
import json
import math
import os
import sys

TREE, TRN, DE, OUT = sys.argv[1:5]
sys.path.insert(0, TREE)
YAW_MAX = 30.0
GROUPS = ('straight', 'wavy', 'curly', 'coily')
LENGTHS = ('very short', 'short', 'medium', 'long', 'tied back')


def load(p):
    out = []
    for ln in open(p):
        r = json.loads(ln)
        if r.get('status') != 'ok' or r['sil'].get('status') != 'ok':
            continue
        yaw = abs((r.get('mp_pose') or [0, 0, 0])[1])
        if yaw > YAW_MAX:
            continue
        out.append(r)
    return out


def feats(r):
    s, t, c = r['sil'], r['tex'], r['col']
    f = {k: s.get(k) for k in ('r_temple', 'r_ear', 'crown_h', 'scalp', 'below_chin', 'hair_area')}
    f.update({k: t.get(k) for k in ('coh3', 'coh6', 'coh12', 'hp1.5', 'hp4', 'ori20')})
    f['forehead'] = r.get('forehead')
    f['top_hair'] = (r.get('top') or {}).get('hair')
    f['cens_bottom'] = 1.0 if s.get('cens_bottom') else 0.0
    return f


def median(v):
    v = sorted(v)
    return round(v[len(v) // 2], 4) if v else None


def zstats(rows, keys):
    st = {}
    for k in keys:
        v = [float(x[k]) for x in rows if x.get(k) is not None]
        m = sum(v) / len(v)
        sd = math.sqrt(sum((a - m) ** 2 for a in v) / max(1, len(v) - 1)) or 1.0
        st[k] = (m, sd)
    return st


def gnb_fit(X, y, keys):
    """Gaussian naive Bayes per class (means, sds per feature; missing values skipped)."""
    model = {}
    for cls in sorted(set(y)):
        rows = [x for x, c in zip(X, y) if c == cls]
        model[cls] = {'n': len(rows), 'p': {}}
        for k in keys:
            v = [float(x[k]) for x in rows if x.get(k) is not None]
            m = sum(v) / len(v)
            sd = math.sqrt(sum((a - m) ** 2 for a in v) / max(1, len(v) - 1))
            model[cls]['p'][k] = (m, max(sd, 1e-3))
    return model


def gnb_pred(model, x, keys, prior=False):
    best = None
    tot = sum(m['n'] for m in model.values())
    for cls, m in model.items():
        ll = math.log(m['n'] / tot) if prior else 0.0
        for k in keys:
            if x.get(k) is None:
                continue
            mu, sd = m['p'][k]
            ll += -0.5 * ((float(x[k]) - mu) / sd) ** 2 - math.log(sd)
        if best is None or ll > best[0]:
            best = (ll, cls)
    return best[1]


def main():
    from design.primitives.r2 import families_r3a as FR
    trn, de = load(TRN), load(DE)
    listed_cache = {}

    def listed(q):
        if q not in listed_cache:
            listed_cache[q] = [n for n, _t in FR.hair_find(q)]
        return listed_cache[q]

    out = {'n_photos': {'trn': len(trn), 'de': len(de)}}
    Xt, Xd = [feats(r) for r in trn], [feats(r) for r in de]
    gt = [r['truth']['group'] for r in trn]
    lt = [r['truth']['length'] for r in trn]
    gd = [r['truth']['group'] for r in de]
    ld = [r['truth']['length'] for r in de]
    # per class medians on TRAIN (what the rule can lean on)
    keys_all = list(Xt[0].keys())
    med = {}
    for cls in sorted(set(gt)):
        rows = [x for x, c in zip(Xt, gt) if c == cls]
        med[cls] = {k: median([float(x[k]) for x in rows if x.get(k) is not None]) for k in keys_all}
    out['group_medians_trn'] = med
    medl = {}
    for cls in sorted(set(lt)):
        rows = [x for x, c in zip(Xt, lt) if c == cls]
        medl[cls] = {k: median([float(x[k]) for x in rows if x.get(k) is not None]) for k in keys_all}
    out['length_medians_trn'] = medl
    # candidate feature sets for the group and the length, scored by TRAIN 5-fold accuracy (person-wise folds)
    pid_t = [r['pid'] for r in trn]
    folds = [int(hashlib_hex(p)[:8], 16) % 5 for p in pid_t]

    def cv(keys, y, prior):
        hit = 0
        for k in range(5):
            tr = [i for i in range(len(Xt)) if folds[i] != k]
            te = [i for i in range(len(Xt)) if folds[i] == k]
            m = gnb_fit([Xt[i] for i in tr], [y[i] for i in tr], keys)
            hit += sum(gnb_pred(m, Xt[i], keys, prior) == y[i] for i in te)
        return hit / len(Xt)
    G_SETS = {'tex6': ['coh3', 'coh6', 'coh12', 'hp1.5', 'hp4', 'ori20'],
              'tex3': ['coh6', 'hp1.5', 'ori20'],
              'tex+sil': ['coh3', 'coh6', 'coh12', 'hp1.5', 'hp4', 'ori20', 'r_temple', 'crown_h', 'below_chin',
                          'hair_area'],
              'all': keys_all}
    L_SETS = {'sil': ['r_temple', 'r_ear', 'crown_h', 'below_chin', 'hair_area', 'scalp'],
              'sil+top': ['r_temple', 'r_ear', 'crown_h', 'below_chin', 'hair_area', 'scalp', 'top_hair',
                          'forehead', 'cens_bottom'],
              'all': keys_all}
    out['cv_group'] = {f'{n} prior={p}': round(cv(k, gt, p), 4) for n, k in G_SETS.items() for p in (False, True)}
    out['cv_length'] = {f'{n} prior={p}': round(cv(k, lt, p), 4) for n, k in L_SETS.items() for p in (False, True)}
    gbest = max(out['cv_group'], key=out['cv_group'].get)
    lbest = max(out['cv_length'], key=out['cv_length'].get)
    gk, gp = G_SETS[gbest.split(' ')[0]], gbest.endswith('True')
    lk, lp = L_SETS[lbest.split(' ')[0]], lbest.endswith('True')
    out['chosen'] = {'group': gbest, 'length': lbest}
    # B: one Gaussian naive Bayes over the STYLE (every drawn style + none); the read is the top style's group and
    # length. Scored by TRAIN 5-fold: the share of photos whose query lists the true style, and the group's share.
    STY = json.load(open(os.path.join(TREE, 'mh_hair2', 'styles2.json')))['styles']
    st_t = [r['truth']['style'] or 'none' for r in trn]

    def gl(style):
        row = STY.get(style) or {}
        return row.get('group', 'none'), row.get('length', 'none')

    def cv_style(keys, prior):
        hit_g = hit_q = hit_t = n = 0
        for k in range(5):
            tr = [i for i in range(len(Xt)) if folds[i] != k]
            te = [i for i in range(len(Xt)) if folds[i] == k]
            m = gnb_fit([Xt[i] for i in tr], [st_t[i] for i in tr], keys)
            for i in te:
                pg, pl = gl(gnb_pred(m, Xt[i], keys, prior))
                n += 1
                hit_g += pg == gt[i]
                hit_t += (pg in ('curly', 'coily')) == (gt[i] in ('curly', 'coily')) and (pg == 'none') == (gt[i] == 'none')
                hit_q += st_t[i] == 'none' and pg == 'none' or (pg != 'none' and st_t[i] in listed(f'{pg} {pl}'))
        return round(hit_q / n, 4), round(hit_g / n, 4), round(hit_t / n, 4)
    out['cv_style (listed, group, tight)'] = {f'{n} prior={p}': cv_style(k, p) for n, k in G_SETS.items()
                                              for p in (False, True)}
    gm, lm = gnb_fit(Xt, gt, gk), gnb_fit(Xt, lt, lk)
    out['model'] = {'group': {'keys': gk, 'prior': gp, 'classes': gm}, 'length': {'keys': lk, 'prior': lp,
                                                                                   'classes': lm}}
    # report on dev+eval: per photo and per person (the front-most photo)

    def score(rows, X):
        conf_g, conf_l = collections.Counter(), collections.Counter()
        n = hg = hl = hq = 0
        per = {}
        for r, x in zip(rows, X):
            pg, pl = gnb_pred(gm, x, gk, gp), gnb_pred(lm, x, lk, lp)
            tg, tl, ts = r['truth']['group'], r['truth']['length'], r['truth']['style']
            if tg == 'none':
                conf_g[(tg, pg)] += 1
                continue
            n += 1
            hg += pg == tg
            hl += pl == tl
            ok = pg != 'none' and pl != 'none' and ts in listed(f'{pg} {pl}')
            hq += ok
            conf_g[(tg, pg)] += 1
            conf_l[(tl, pl)] += 1
            y = abs((r.get('mp_pose') or [0, 0, 0])[1])
            if r['pid'] not in per or y < per[r['pid']][0]:
                per[r['pid']] = (y, pg == tg, ok)
        return {'photos': n, 'group': round(hg / max(1, n), 4), 'length': round(hl / max(1, n), 4),
                'listed': round(hq / max(1, n), 4),
                'people': len(per), 'people_group': round(sum(v[1] for v in per.values()) / max(1, len(per)), 4),
                'people_listed': round(sum(v[2] for v in per.values()) / max(1, len(per)), 4),
                'confusion_group': {f'{a}->{b}': v for (a, b), v in sorted(conf_g.items())},
                'confusion_length': {f'{a}->{b}': v for (a, b), v in sorted(conf_l.items())}}
    out['trn_fit'] = score(trn, Xt)
    out['de_report'] = score(de, Xd)
    json.dump(out, open(OUT, 'w'), indent=1)
    for k in ('n_photos', 'cv_group', 'cv_length', 'chosen', 'cv_style (listed, group, tight)'):
        print(k, out[k])
    for k in ('trn_fit', 'de_report'):
        print(k, {kk: v for kk, v in out[k].items() if not kk.startswith('confusion')})
        print('  ', out[k]['confusion_group'])


def hashlib_hex(s):
    import hashlib
    return hashlib.sha256(('hair1b fold ' + s).encode()).hexdigest()


if __name__ == '__main__':
    main()
