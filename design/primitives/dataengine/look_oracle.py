"""Look oracle: a visible rule for the discrete look choices (SPEC v3 D7; training review 1 problem 4 and experiment 5).
Claude-written TOOLING code: it ranks library entries by measured attributes; it writes no text into any example.

Problem (v1): the oracle set skin index 16, a stored hair style, a beard style and a top with no measure leading to
them; the model would learn to guess or to copy a constant. Rule (v2): find() ranks every entry by numbers the agent
can also read, and the oracle takes the top entry, or the best of the top 3 by compare_colour on renders in the
reference's view and light. The same ranking is what cg.find(kind, query=<measured values>) returns to the agent.

Library attribute tables (to measure once, on a box, under the standard light; job spec 'look_oracle_check'):
  skin   612 sets (153 indices x 4 tones): cheeks and forehead CIELAB (median, measure.skin_colour), ITA, and the
         skin_labels wrinkle / stubble / age labels
  hair   28 stored styles + the 3 procedural short classes (E3 round 2 supplements) + the coilgen / P1 generators at
         their preset parameters: measure.hair keys on a front P2 render of a reference head (below_chin_mm,
         above_forehead_mm, r_temple, r_ear, crown_h, length_class, curl_class) and fibre colour (melanin, redness);
         v3 (coordinator ruling): no entry is left out, weighted or ranked by top_hat_share or by the R0
         bands; the hat share and the bands only print warnings (the v2 "fails the hat guard -> left out" rule
         flagged dark coily grooms: T4 19/50 vs T1 0/50 on pilot renders, graphics review 2)
  top    the palette: clothes CIELAB under the standard light
The reference side uses the same measure calls on the reference images (same_on_refs_and_renders), so the agent can
compute the same ranking. Light mismatch (photo refs vs the standard light) is the known risk: the top-3
re-check by compare_colour under the reference's own light is there for it.
"""
import math


def de2000(l1, l2):
    """CIEDE2000 between two (L, a, b) tuples (Sharma, Wu and Dalal 2005)."""
    L1, a1, b1 = l1
    L2, a2, b2 = l2
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - math.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360
    h2p = math.degrees(math.atan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    if C1p * C2p == 0:
        dh = 0
    elif dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    if C1p * C2p == 0:
        hbp = hs
    elif abs(h1p - h2p) <= 180:
        hbp = hs / 2
    else:
        hbp = (hs + 360) / 2 if hs < 360 else (hs - 360) / 2
    T = (1 - 0.17 * math.cos(math.radians(hbp - 30)) + 0.24 * math.cos(math.radians(2 * hbp))
         + 0.32 * math.cos(math.radians(3 * hbp + 6)) - 0.20 * math.cos(math.radians(4 * hbp - 63)))
    dth = 30 * math.exp(-((hbp - 275) / 25) ** 2)
    Rc = 2 * math.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / math.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -math.sin(math.radians(2 * dth)) * Rc
    return math.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def rank_skin(ref, table, labels=None, k=3):
    """ref: {'cheeks': (L, a, b), 'forehead': (L, a, b)} from measure.skin_colour on the references; table: {entry_id:
    same keys under the standard light}; labels: optional {entry_id: {'stubble': bool, ...}} that must match ref's
    labels. Score = mean dE2000 over the regions both sides have. Returns the k best [(id, score)]."""
    out = []
    for eid, t in table.items():
        if labels and any(t.get('labels', {}).get(n) != v for n, v in labels.items()):
            continue
        regs = [r for r in ('cheeks', 'forehead') if r in ref and r in t]
        if regs:
            out.append((eid, sum(de2000(ref[r], t[r]) for r in regs) / len(regs)))
    return sorted(out, key=lambda x: x[1])[:k]


HAIR_SCALE = {'below_chin_mm': 25.0, 'above_forehead_mm': 10.0, 'r_temple': 0.08, 'r_ear': 0.08, 'crown_h': 0.08,
              'melanin': 0.08, 'redness': 0.15}     # estimated noise scales; set by the check. The silhouette keys are
# E3's (e3_obs.py, u = face width at the temple row); their FairFace R0 warn bands (p5-p95) are 0.09-0.83 wide
# (measured, frozen/r0_hair_bands_ff_r2b.json), so 0.08 is a guess to be replaced by the check's repeat-render spread.
CLASS_COST = {'length_class': 2.0, 'curl_class': 3.0}


def rank_hair(ref, table, k=3):
    """ref and table entries: measure.hair keys. Score = sum of squared scaled differences of the numeric keys both
    have + class mismatch costs (curl class weighs most: a wrong curl family cannot be fixed by ops in tier 1)."""
    out = []
    for eid, t in table.items():
        s = sum(((ref[n] - t[n]) / sc) ** 2 for n, sc in HAIR_SCALE.items() if n in ref and n in t)
        s += sum(c for n, c in CLASS_COST.items() if n in ref and n in t and ref[n] != t[n])
        out.append((eid, s))
    return sorted(out, key=lambda x: x[1])[:k]


def rank_top(ref_lab, table, k=3):
    return sorted(((eid, de2000(ref_lab, lab)) for eid, lab in table.items()), key=lambda x: x[1])[:k]


def oracle_pick(ranked, recheck=None):
    """Top entry, or with recheck (a function id -> compare_colour dE2000 on a matched render) the best of the top 3."""
    if not ranked:
        return None
    if recheck is None:
        return ranked[0][0]
    return min((eid for eid, _ in ranked[:3]), key=recheck)


if __name__ == '__main__':
    import random
    r = random.Random(20261111)
    assert abs(de2000((50, 2.6772, -79.7751), (50, 0, -82.7485)) - 2.0425) < 1e-3     # Sharma et al. test pair 1
    skins = {f's{i:03d}_T{t}': {'cheeks': (r.uniform(30, 75), r.uniform(8, 22), r.uniform(10, 28)),
                                'forehead': (r.uniform(30, 75), r.uniform(6, 20), r.uniform(10, 28))}
             for i in range(153) for t in range(1, 5)}
    hit = 0
    for trial in range(200):
        true = r.choice(sorted(skins))
        noisy = {k: tuple(v + r.gauss(0, 1.5) for v in skins[true][k]) for k in ('cheeks', 'forehead')}
        hit += oracle_pick(rank_skin(noisy, skins)) == true
    print(f'synthetic self-test: true skin entry ranked first in {hit} of 200 (noise sd 1.5 per Lab channel)')
