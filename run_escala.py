#!/usr/bin/env python3
"""Uso: python3 run_escala.py BETA NMEAS SEMILLA SALIDA   (L, T y suavizado salen del plan preregistrado)"""
import sys, time, numpy as np
from su2_confinement import SU2Lattice
import escala_ops as eo
beta, nmeas, seed, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
L = eo.LBOX[beta]; T = L; levels = eo.levels_for(beta)
nA, nE = eo.operator_names(levels)
lat = SU2Lattice((L, L, L, T), beta, seed=seed)
t0 = time.time()
for _ in range(100): lat.cycle(3)
A = np.zeros((nmeas, len(nA), T)); E = np.zeros((nmeas, len(nE), 2, T)); P = np.zeros(nmeas)
for n in range(nmeas):
    lat.cycle(3)
    A[n], E[n] = eo.operators_ch([lat.U[i] for i in range(3)], levels)
    P[n] = lat.plaquette()
    if (n + 1) % 100 == 0 or n + 1 == nmeas:
        np.savez(out + ".npz", A=A[:n + 1], E=E[:n + 1], P=P[:n + 1], L=L, T=T, beta=beta, levels=levels, namesA=np.array(nA), namesE=np.array(nE))
        print(f"[{out}] beta={beta} L={L} {n+1}/{nmeas} <P>={P[:n+1].mean():.5f} t={time.time()-t0:.0f}s", flush=True)
