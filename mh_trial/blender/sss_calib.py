"""Random Walk (Skin) radius calibration (research_notes/Photoreal skin v2/skin_deep_research.md, Appendix A).

Cycles' RW Skin "Radius" is NOT the diffusion length ld. For a channel with linear albedo c (the Principled base colour,
g = 0, Subsurface IOR 1.4) the effective ld = k(c) x Radius, so the Radius that gives a target ld is

    Radius = ld / k(c)

This module re-implements the Appendix A calculator (pure Python, no bpy) and checks it against the published table.
mh_skin.py builds k(c) as three Float Curves on the linear base colour, so the radius follows the texture per texel.

  python3 -I mh_trial/blender/sss_calib.py          # prints the table and the self-check
"""
import math

IOR_SSS = 1.4
G = 0.0
LD_WEYRICH_MM = (1.82, 1.02, 0.65)          # R4a target ld per channel (Weyrich 2006 via out/ld1/README.md)
F1_CONSTANT_MM = {'light': (3.9, 2.0, 1.2), 'medium': (3.6, 1.7, 1.0), 'dark': (3.0, 1.4, 0.8)}
TABLE_C = (0.03, 0.05, 0.07, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85)
TABLE_K = (0.923, 0.884, 0.851, 0.808, 0.747, 0.695, 0.649, 0.609, 0.576, 0.549, 0.527, 0.509, 0.494, 0.483, 0.473,
           0.467, 0.464, 0.470, 0.499)


def dipole_Rd(ap, A):
    s = math.sqrt(3 * (1 - ap))
    return 0.5 * ap * (1 + math.exp(-A * s)) * math.exp(-s)


def dipole_alpha_prime(rd, A):
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if dipole_Rd(mid, A) < rd:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def legacy(c, d, g):
    g2 = g * g; g3 = g2 * g; g4 = g3 * g; g5 = g4 * g; g6 = g5 * g; g7 = g6 * g  # noqa: E702
    A = (1.8260523782 - 1.28451056436 * g - 1.79904629312 * g2 + 9.19393289202 * g3 - 22.8215585862 * g4
         + 32.0234874259 * g5 - 23.6264803333 * g6 + 7.21067002658 * g7)
    B = 4.98511194385 + 0.127355959438 * math.exp(31.1491581433 * g - 201.847017512 * g2 + 841.576016723 * g3
                                                  - 2018.09288505 * g4 + 2731.71560286 * g5 - 1935.41424244 * g6
                                                  + 559.009054474 * g7)
    C = (1.09686102424 - 0.394704063468 * g + 1.05258115941 * g2 - 8.83963712726 * g3 + 28.8643230661 * g4
         - 46.8802913581 * g5 + 38.5402837518 * g6 - 12.7181042538 * g7)
    D = (0.496310210422 + 0.360146581622 * g - 2.15139309747 * g2 + 17.8896899217 * g3 - 55.2984010333 * g4
         + 82.065982243 * g5 - 58.5106008578 * g6 + 15.8478295021 * g7)
    E = 4.23190299701 + 0.00310603949088 * math.exp(76.7316253952 * g - 594.356773233 * g2 + 2448.8834203 * g3
                                                    - 5576.68528998 * g4 + 7116.60171912 * g5 - 4763.54467887 * g6
                                                    + 1303.5318055 * g7)
    F = (2.40602999408 - 2.51814844609 * g + 9.18494908356 * g2 - 79.2191708682 * g3 + 259.082868209 * g4
         - 403.613804597 * g5 + 302.85712436 * g6 - 87.4370473567 * g7)
    bl = c ** 0.25
    a = (1 - bl) * A * math.atan(B * c) ** C + bl * D * math.atan(E * c) ** F
    return min(max(a, 0), 0.999999), (1 / d) / (1 - g)


def ld_over_radius(c, g=G, ior=IOR_SSS):
    """k(c): effective diffusion length / Radius for RANDOM_WALK_SKIN."""
    inv = 1 / ior
    Fdr = inv * (-1.440 * inv + 0.710) + 0.668 + 0.0636 * ior
    ap = dipole_alpha_prime(c, 4 / 3 * (1 + Fdr) / (1 - Fdr))
    d = math.sqrt(3 * (1 - ap))
    a, st = legacy(c, d, g)
    sa = st * (1 - a)
    ssr = st * a * (1 - g)
    return 1 / math.sqrt(3 * sa * (sa + ssr))


def radius_for(ld_mm, rgb):
    """Per-channel Radius (mm) for target ld (mm) on linear albedo rgb."""
    return tuple(l / ld_over_radius(min(max(c, 0.01), 0.95)) for l, c in zip(ld_mm, rgb))


def curve_points(n=None):
    """(c, k) points for the Float Curve: the Appendix A grid plus end points at c = 0.01 and 0.95 (c is clamped there;
    very dark channels also hit Cycles' min_alpha = 0.2 clamp, which the calculator ignores)."""
    cs = [0.01] + list(TABLE_C) + [0.90, 0.95]
    return [(c, ld_over_radius(c)) for c in cs]


def selfcheck(tol=0.0015):
    bad = [(c, k, ld_over_radius(c)) for c, k in zip(TABLE_C, TABLE_K) if abs(ld_over_radius(c) - k) > tol]
    return bad


if __name__ == '__main__':
    for c, k in zip(TABLE_C, TABLE_K):
        print(f'c {c:.2f}  k table {k:.3f}  calc {ld_over_radius(c):.4f}  1/k {1 / ld_over_radius(c):.3f}')
    bad = selfcheck()
    print('Weyrich ld at c = (0.75, 0.55, 0.45) ->', [round(x, 3) for x in radius_for(LD_WEYRICH_MM, (0.75, 0.55, 0.45))], 'mm')
    print('@@SSS_CALIB@@', 'OK' if not bad else f'MISMATCH {bad}')
    raise SystemExit(1 if bad else 0)
