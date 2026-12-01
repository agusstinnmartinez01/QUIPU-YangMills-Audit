#!/usr/bin/env python3
"""
Glueball 0++ con base avanzada de operadores (SU(2)).

Mejoras respecto de glueball.py:
  * lazos definidos por caminos de pasos (x,y,z = +; X,Y,Z = -), proyectados al grupo
    cúbico completo (48 elementos, deduplicados): planares 1x1, 1x2, 2x2, 2x3, 3x3 y
    NO planares (hexágono de 6 enlaces, 'quebrados' de 8 enlaces);
  * suavizado APE profundo (4 y 10 pasos) para que el operador se parezca a la partícula;
  * todo sumado sobre el volumen espacial (momento cero) por capa temporal.

Uso:
    python3 glueball2.py test
    python3 glueball2.py run --L 12 --T 12 --beta 2.4 --nmeas 600 --out g2_a
"""
import argparse
import itertools
import time
import numpy as np
from su2_confinement import SU2Lattice, qmul, qdag, normalize
from glueball import SU2Alg, ape_step, APE_ALPHA, operators as ops_old

SHAPES = {
    "p11": "xyXY",
    "p12": "xxyXXY",
    "p22": "xxyyXXYY",
    "p23": "xxxyyXXXYY",
    "p33": "xxxyyyXXXYYY",
    "h6": "xyzXYZ",          # hexágono no planar (6 enlaces)
    "b8": "xyyzXYYZ",        # quebrado no planar (8 enlaces)
}
LEVELS = [4, 10]
STEP = {"x": (0, 1), "y": (1, 1), "z": (2, 1), "X": (0, -1), "Y": (1, -1), "Z": (2, -1)}
INV = {"x": "X", "X": "x", "y": "Y", "Y": "y", "z": "Z", "Z": "z"}
AX = "xyz"


def canon(path):
    """Clave de un lazo cerrado salvo rotación cíclica y reversión."""
    n = len(path)
    rev = "".join(INV[c] for c in reversed(path))
    return min(s[i:] + s[:i] for s in (path, rev) for i in range(n))


def orbit(path):
    """Todas las imágenes distintas del lazo bajo permutaciones/reflexiones de ejes."""
    out = {}
    for perm in itertools.permutations(range(3)):
        for flips in itertools.product((1, -1), repeat=3):
            new = []
            for c in path:
                a, sgn = STEP[c]
                a2 = perm[a]
                s2 = sgn * flips[a2]
                new.append(AX[a2] if s2 > 0 else AX[a2].upper())
            p = "".join(new)
            out.setdefault(canon(p), p)
    return list(out.values())


ORBITS = {k: orbit(v) for k, v in SHAPES.items()}


class LinkCache:
    def __init__(self, Us):
        self.Us = Us
        self.c = {}

    def get(self, axis, off):
        key = (axis,) + tuple(off)
        if key not in self.c:
            U = self.Us[axis]
            self.c[key] = np.roll(U, shift=(-off[0], -off[1], -off[2]), axis=(0, 1, 2)) if any(off) else U
        return self.c[key]


def path_trace(cache, path):
    """(1/2)Re Tr del lazo 'path' desde cada sitio -> campo (L,L,L,T)."""
    off = [0, 0, 0]
    P = None
    for c in path:
        a, sgn = STEP[c]
        if sgn > 0:
            M = cache.get(a, off)
            off[a] += 1
        else:
            off[a] -= 1
            M = qdag(cache.get(a, off))
        P = M if P is None else qmul(P, M)
    assert off == [0, 0, 0]
    return P[..., 0]


def operators2(Us, shapes=None):
    """Array (nop, T): para cada nivel de suavizado y forma, suma sobre volumen y órbita (promedio)."""
    shapes = shapes or list(SHAPES)
    out = []
    cur = Us
    done = 0
    for lev in LEVELS:
        for _ in range(lev - done):
            cur = ape_step(SU2Alg, cur, APE_ALPHA)
        done = lev
        cache = LinkCache(cur)
        for name in shapes:
            tot = 0.0
            for p in ORBITS[name]:
                tot = tot + path_trace(cache, p)
            out.append(tot.sum(axis=(0, 1, 2)) / len(ORBITS[name]))
    return np.array(out)


def ops_su2_adv(lat):
    return operators2([lat.U[i] for i in range(3)])


LIGHT = ["p11", "p12", "p22"]


def op_names(light=False):
    return [f"{n}@{lev}" for lev in LEVELS for n in (LIGHT if light else SHAPES)]


def test():
    print("órbitas distintas por forma:", {k: len(v) for k, v in ORBITS.items()})
    lat = SU2Lattice((6, 6, 6, 8), 2.4, seed=5)
    for _ in range(8):
        lat.sweep()
    Us = [lat.U[i] for i in range(3)]

    print("== 1) planares: misma suma que la base de glueball.py (lazos 1x1, 1x2, 2x2) ==")
    from glueball import LEVELS as LV_OLD
    import glueball as g1
    g1.LEVELS[:] = [0]          # sin suavizar
    old = g1.operators(SU2Alg, Us)          # (3, T): 1x1, 1x2(+2x1), 2x2
    # escalas distintas: viejo = promedio por plano/orientación; nuevo = promedio por órbita
    cache = LinkCache(Us)
    new = np.array([np.mean([path_trace(cache, p).sum(axis=(0, 1, 2)) for p in ORBITS[n]], axis=0) for n in ("p11", "p12", "p22")])
    g1.LEVELS[:] = LV_OLD
    print(f"   máx |viejo - nuevo| = {np.abs(old - new).max():.2e}")

    print("== 2) invariancia de gauge de todos los operadores (incluye no planares) ==")
    rng = np.random.default_rng(1)
    g = normalize(rng.normal(size=lat.dims + (4,)))
    Ug = np.empty_like(lat.U)
    for mu in range(4):
        Ug[mu] = qmul(qmul(g, lat.U[mu]), qdag(np.roll(g, -1, mu)))
    O1 = operators2(Us)
    O2 = operators2([Ug[i] for i in range(3)])
    print(f"   máx |O - O_gauge| = {np.abs(O1 - O2).max():.2e}   (|O| ~ {np.abs(O1).mean():.1f})")

    print("== 3) hexágono 'h6' contra producto explícito de matrices 2x2 ==")
    from glueball import q2m
    U = lat.U
    x0 = (1, 2, 3, 4)
    path = ORBITS["h6"][0]
    M = np.eye(2, dtype=complex)
    pos = list(x0)
    for c in path:
        a, sgn = STEP[c]
        if sgn > 0:
            M = M @ q2m(U[a][tuple(pos)])
            pos[a] = (pos[a] + 1) % 6
        else:
            pos[a] = (pos[a] - 1) % 6
            M = M @ q2m(U[a][tuple(pos)]).conj().T
    ref = 0.5 * np.trace(M).real
    got = path_trace(LinkCache(Us), path)[x0]
    print(f"   explícito = {ref:.12f}   código = {got:.12f}   dif = {abs(ref-got):.1e}")

    print("== 4) tiempos en 12^3x12 ==")
    lat = SU2Lattice((12, 12, 12, 12), 2.4, seed=1)
    for _ in range(3):
        lat.sweep()
    t = time.time()
    O = ops_su2_adv(lat)
    print(f"   {O.shape[0]} operadores en {time.time()-t:.2f} s")


def run(a):
    dims = (a.L, a.L, a.L, a.T)
    lat = SU2Lattice(dims, a.beta, seed=a.seed)
    t0 = time.time()
    for _ in range(a.therm):
        lat.sweep()
    print(f"[term listo] <P>={lat.plaquette():.5f} t={time.time()-t0:.0f}s", flush=True)
    if a.light:
        LEVELS[:] = [10]
    shapes = LIGHT if a.light else list(SHAPES)
    nop = len(LEVELS) * len(shapes)
    O = np.zeros((a.nmeas, nop, a.T))
    P = np.zeros(a.nmeas)
    for n in range(a.nmeas):
        for _ in range(a.every):
            lat.sweep()
        O[n] = operators2([lat.U[i] for i in range(3)], shapes)
        P[n] = lat.plaquette()
        if (n + 1) % 20 == 0:
            print(f"[med {n+1}/{a.nmeas}] <P>={P[:n+1].mean():.5f} t={time.time()-t0:.0f}s", flush=True)
            np.savez(a.out + ".npz", O=O[:n + 1], P=P[:n + 1], L=a.L, T=a.T, beta=a.beta, group="su2", names=np.array(op_names(a.light)))
    np.savez(a.out + ".npz", O=O, P=P, L=a.L, T=a.T, beta=a.beta, group="su2", names=np.array(op_names(a.light)))
    print("listo", f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test")
    r = sub.add_parser("run")
    r.add_argument("--L", type=int, default=12)
    r.add_argument("--T", type=int, default=12)
    r.add_argument("--beta", type=float, default=2.4)
    r.add_argument("--therm", type=int, default=200)
    r.add_argument("--nmeas", type=int, default=600)
    r.add_argument("--every", type=int, default=6)
    r.add_argument("--light", action="store_true", help="solo p11,p12,p22 a nivel 10 (más rápido)")
    r.add_argument("--seed", type=int, default=3030)
    r.add_argument("--out", default="g2")
    args = ap.parse_args()
    test() if args.cmd == "test" else run(args)
