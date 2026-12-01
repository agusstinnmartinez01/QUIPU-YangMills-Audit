#!/usr/bin/env python3
"""
Prueba de cierre (datos sintéticos con masa CONOCIDA) del ajuste de dos estados, caja L=12.
Pregunta 1: ¿el método recupera la masa verdadera? (sesgo, y si el error que declara es honesto)
Pregunta 2: si la verdad fuera 'sin brecha' (masa ~ c/L, más baja), ¿con qué frecuencia el método daría
            por azar un valor tan alto como el medido? (p-valor por simulación, sin fórmulas)
Las hipótesis 'sin brecha' se construyen para que coincidan con los datos en tau=1 (el punto de mayor señal):
es la prueba más difícil para nosotros.
"""
import sys, numpy as np
from scipy.optimize import least_squares
import glueball_analyze as ga
from glueball2_analyze import fixed_vector
from analisis_avanzado import cov_jk, tau_int
from dos_estados import model

file = sys.argv[1] if len(sys.argv) > 1 else "repro_L12.npz"
NSIM = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
d = np.load(file, allow_pickle=True); O, T = d["O"], int(d["T"]); n, nop, _ = O.shape
tm = max(tau_int(O[:, i, :].mean(1))[0] for i in range(nop)); nb = int(min(60, max(20, n // int(np.ceil(4 * tm)))))
c, mbar = ga.raw_corr(O); bl = ga.blocks(n, nb)
Cf = ga.conn(c, mbar, np.arange(n))
Cj = [ga.conn(c, mbar, np.concatenate([bl[k] for k in range(nb) if k != b])) for b in range(nb)]
v, _ = fixed_vector(Cf, list(range(nop)), 1, 2, 0.02)
f = lambda C: np.einsum("i,ijt,j->t", v, C, v)
cf = f(Cf); cjk = np.array([f(x) for x in Cj])
taus = np.arange(1, 6)
S = cov_jk(cjk)[np.ix_(taus, taus)]
Sr = 0.9 * S + 0.1 * np.diag(np.diag(S))
Lw = np.linalg.cholesky(np.linalg.inv(Sr * (nb - 1) / (nb - len(taus) - 2))).T
Srel = Sr / np.outer(cf[taus], cf[taus])
Lrel = np.linalg.cholesky(Srel + 1e-12 * np.eye(len(taus)))
PM = dict(m0=(1.0, 1.0), D=(0.8, 0.7))

def fit(cv):
    sc = np.log(abs(cv[0]) + 1e-12)
    pm = np.array([sc, PM["m0"][0], sc, np.log(PM["D"][0])]); ps = np.array([2.0, PM["m0"][1], 2.0, PM["D"][1]])
    res = lambda p: np.concatenate([Lw @ (cv - model(p, taus, T)), (p - pm) / ps])
    best = None
    for m0, ld in ((0.6, -0.7), (1.0, -0.2), (1.5, 0.3)):
        s = least_squares(res, np.array([sc - 0.3, m0, sc - 1.0, ld]), method="lm", max_nfev=300)
        if best is None or s.cost < best.cost:
            best = s
    return best.x[1]

# parámetros "reales" ajustados a los datos
sc = np.log(cf[1]); p_data = None
sc_ = np.log(abs(cf[1]))
pm0 = np.array([sc_, 1.0, sc_, np.log(0.8)]); ps0 = np.array([2.0, 1.0, 2.0, 0.7])
res0 = lambda p: np.concatenate([Lw @ (cf[taus] - model(p, taus, T)), (p - pm0) / ps0])
p_data = min((least_squares(res0, np.array([sc_ - 0.3, m, sc_ - 1.0, l]), method="lm") for m, l in ((0.6, -0.7), (1.0, -0.2), (1.5, 0.3))), key=lambda s: s.cost).x
m_data = fit(cf[taus]); Dd = np.exp(p_data[3])
print(f"L={int(d['L'])}  n={n}  nb={nb}   masa ajustada a los datos reales: a·m = {m_data:.3f}   (error jackknife declarado ≈ 0,125)")
rng = np.random.default_rng(7)
SAVE = {}

def truth(m_true):
    """Correlador verdadero con masa m_true, igualado a los datos en tau=1."""
    f = lambda m, t: np.exp(-m * t) + np.exp(-m * (T - t))
    a1 = np.exp(p_data[2])
    base1 = a1 * f(m_true + Dd, 1.0)
    a0 = (cf[1] - base1) / f(m_true, 1.0)
    return a0 * f(m_true, taus) + a1 * f(m_true + Dd, taus)

M_GAP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.90
M_NOGAP = float(sys.argv[4]) if len(sys.argv) > 4 else 0.48
for key, m_true, lab in (("gap", M_GAP, "verdad = CON brecha"), ("nogap", M_NOGAP, "verdad = SIN brecha (~ c/L)")):
    ct = truth(m_true)
    est = np.array([fit(ct * (1 + Lrel @ rng.normal(size=len(taus)))) for _ in range(NSIM)])
    SAVE["est_" + key] = est
    print(f"\n{lab}: masa verdadera = {m_true:.2f}")
    print(f"    el método devuelve: media = {est.mean():.3f}   desv. típica = {est.std():.3f}   sesgo = {est.mean() - m_true:+.3f}")
    print(f"    P(dar ≤ {m_data:.3f}) = {np.mean(est <= m_data):.3f}     P(dar ≥ {m_data:.3f}) = {np.mean(est >= m_data):.3f}")

np.savez('cierre_L12.npz', m_data=m_data, m_gap=M_GAP, m_nogap=M_NOGAP, **SAVE)
