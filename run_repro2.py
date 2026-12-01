#!/usr/bin/env python3
"""Corrida con ciclos (1 baño térmico + 3 sobrerrelajaciones) entre mediciones. Mismos operadores que run_repro.py,
así que los resultados se pueden concatenar con los anteriores."""
import sys, time, numpy as np
from su2_confinement import SU2Lattice
import glueball2 as g2
L, T, beta, nmeas, seed, out = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
g2.LEVELS[:] = [10]
shapes = ["p11", "p12", "p22", "p23", "p33", "h6", "b8"]
names = np.array([f"{s}@10" for s in shapes])
lat = SU2Lattice((L, L, L, T), beta, seed=seed)
t0 = time.time()
for _ in range(100):
    lat.cycle(3)
O = np.zeros((nmeas, len(shapes), T)); P = np.zeros(nmeas)
for n in range(nmeas):
    lat.cycle(3)
    O[n] = g2.operators2([lat.U[i] for i in range(3)], shapes)
    P[n] = lat.plaquette()
    if (n + 1) % 100 == 0 or n + 1 == nmeas:
        np.savez(out + ".npz", O=O[:n + 1], P=P[:n + 1], L=L, T=T, beta=beta, every=4, group="su2", names=names)
        print(f"[{out}] {n+1}/{nmeas} <P>={P[:n+1].mean():.5f} t={time.time()-t0:.0f}s", flush=True)
