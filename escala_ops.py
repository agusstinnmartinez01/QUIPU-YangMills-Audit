#!/usr/bin/env python3
"""Operadores por canal: A1 (0++) y E (2++) a partir de lazos resueltos por plano. Suavizado APE en unidad física."""
import numpy as np
import glueball2 as g2
from glueball import SU2Alg, ape_step, APE_ALPHA

ASIG = {2.2: 0.467, 2.3: 0.3687, 2.4: 0.2673, 2.5: 0.186, 2.6: 0.135}
LBOX = {2.2: 8, 2.3: 10, 2.4: 12, 2.5: 18, 2.6: 24}
PLANAR = ["p11", "p12", "p22", "p23", "p33"]
NONPL = ["h6", "b8"]

def levels_for(beta):
    n = max(1, round(10 * (0.2673 / ASIG[beta]) ** 2))
    return [max(1, round(0.4 * n)), n]

def window_for(beta):
    a = ASIG[beta]
    tmin = max(1, round(0.27 / a)); tmax = max(tmin + 2, round(0.80 / a))
    return tmin, tmax

def _groups(name):
    gs = {(0, 1): [], (0, 2): [], (1, 2): []}
    for p in g2.ORBITS[name]:
        gs[tuple(sorted({g2.AX.index(c.lower()) for c in p}))].append(p)
    return gs
GROUPS = {n: _groups(n) for n in PLANAR}

def operator_names(levels):
    a1 = [f"{s}@{l}" for l in levels for s in PLANAR + NONPL]
    e = [f"{s}@{l}" for l in levels for s in PLANAR]
    return a1, e

def operators_ch(Us, levels):
    """Devuelve A1 (nA, T) y E (nE, 2, T)."""
    cur, done, A1, E = Us, 0, [], []
    for lev in levels:
        for _ in range(lev - done):
            cur = ape_step(SU2Alg, cur, APE_ALPHA)
        done = lev
        cache = g2.LinkCache(cur)
        for name in PLANAR:
            P = {}
            for pl, paths in GROUPS[name].items():
                tot = 0.0
                for p in paths:
                    tot = tot + g2.path_trace(cache, p)
                P[pl] = tot.sum(axis=(0, 1, 2)) / len(paths)
            a, b, c = P[(0, 1)], P[(0, 2)], P[(1, 2)]
            A1.append((a + b + c) / 3.0)
            E.append(np.stack([(2 * a - b - c) / np.sqrt(6), (b - c) / np.sqrt(2)]))
        for name in NONPL:
            tot = 0.0
            for p in g2.ORBITS[name]:
                tot = tot + g2.path_trace(cache, p)
            A1.append(tot.sum(axis=(0, 1, 2)) / len(g2.ORBITS[name]))
    return np.array(A1), np.array(E)
