#!/usr/bin/env python3
"""Uso: python3 run_torelon.py BETA L NMEAS SEMILLA SALIDA [CICLOS=3]"""
import sys, time, numpy as np
import cglue, escala_ops as eo
beta, L, nmeas, seed, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
gap = int(sys.argv[6]) if len(sys.argv) > 6 else 3
levels = eo.levels_for(beta); T = L
lat = cglue.CLat(L, T, beta, seed=seed); t0 = time.time()
for _ in range(100): lat.cycle(3)
O = np.zeros((nmeas, len(levels), 3, T)); P = np.zeros(nmeas)
for n in range(nmeas):
    for _ in range(gap): lat.cycle(3)
    O[n] = lat.torelon(levels); P[n] = lat.plaquette()
    if (n + 1) % (10 if L >= 20 else 100) == 0 or n + 1 == nmeas:
        np.savez(out + ".npz", O=O[:n + 1], P=P[:n + 1], L=L, T=T, beta=beta, levels=levels)
        print(f"[{out}] beta={beta} L={L} {n+1}/{nmeas} <P>={P[:n+1].mean():.5f} t={time.time()-t0:.0f}s", flush=True)
