#!/usr/bin/env python3
"""Escala propia: tensión de cuerda por el torelón (plan_torelon.md). Sin literatura. Uso: python3 analisis_torelon.py tor_*.npz"""
import sys, json, warnings
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2dist
import glueball_analyze as ga
from analisis_avanzado import tau_int, cov_jk, inv_cov, gls_mass
from gevp_cadena import gevp_vectors
from auditoria_pura import fit_rep, jk_err, aLam
warnings.filterwarnings("ignore")
PI = np.pi

def s_luscher(E, L): return (E + PI / (3 * L)) / L
def s_ng(E, L): return (2 * PI / 3 + np.sqrt((2 * PI / 3) ** 2 + 4 * L ** 2 * E ** 2)) / (2 * L ** 2)

def analyze(path, B=200, nb_max=60):
    d = np.load(path, allow_pickle=True); O = d["O"]; beta, L, T = float(d["beta"]), int(d["L"]), int(d["T"]); n, nl = O.shape[0], O.shape[1]
    series = [O[:, l, k, :].mean(1) for l in range(nl) for k in range(3)]
    tmx = max(tau_int(s)[0] for s in series if np.std(s) > 0)
    nb = int(min(nb_max, max(20, n // max(int(np.ceil(4 * tmx)), 1))))
    cs = [ga.raw_corr(O[:, :, k, :])[0] for k in range(3)]; c = sum(cs) / 3.0; mb = np.zeros((n, nl))
    bl = ga.blocks(n, nb); conn = lambda idx: ga.conn(c, mb, idx)
    Cf = conn(np.arange(n)); Cj = [conn(np.concatenate([bl[k] for k in range(nb) if k != b])) for b in range(nb)]
    V, nk = gevp_vectors(Cf, 1, 2, nst=1); v = V[:, 0]; pr = lambda C: np.einsum("i,ijt,j->t", v, C, v)
    cf = pr(Cf); cjk = np.array([pr(x) for x in Cj])
    tmax = min(T // 2, 3); taus = list(range(1, tmax + 1))
    m, e, chi, mj, Si = fit_rep(cf, cjk, taus, T)
    rng = np.random.default_rng(3); mbt = []
    for _ in range(B):
        pick = rng.integers(0, nb, nb); idx = np.concatenate([bl[k] for k in pick]); mbt.append(gls_mass(pr(conn(idx))[taus], Si, np.asarray(taus), T)[0])
    eb = float(np.std(mbt, ddof=1)); alts = {}
    for lab, (t1, t2) in {"τmax+1": (1, tmax + 1), "(2,τmax+1)": (2, tmax + 1), "τmax-1": (1, tmax - 1)}.items():
        if t2 - t1 >= 2 and t2 <= T // 2: alts[lab] = float(fit_rep(cf, cjk, list(range(t1, t2 + 1)), T)[0])
    allm = [m] + list(alts.values()); syst = 0.5 * (max(allm) - min(allm)); estat = max(e, eb); etot = float(np.hypot(estat, syst))
    sN, sL = float(s_ng(m, L)), float(s_luscher(m, L))
    dsN = float((s_ng(m + 1e-4, L) - s_ng(m - 1e-4, L)) / 2e-4); es = abs(dsN) * etot
    smod = abs(sN - sL); es_tot = float(np.hypot(es, smod))
    return dict(beta=beta, L=L, T=T, n=n, nb=nb, nmodes=nk, aE=float(m), e_jk=e, e_boot=eb, syst_ventana=float(syst), e_tot=etot, chi2=float(chi), dof=len(taus) - 2,
                s_NG=sN, s_Luscher=sL, e_s=es_tot, asig=float(np.sqrt(sN)), e_asig=float(0.5 * es_tot / np.sqrt(sN)), tau_max=float(tmx), alts=alts, cf=cf.tolist())

if __name__ == "__main__":
    R = []
    for f in sys.argv[1:]:
        r = analyze(f); R.append(r)
        print(f"β={r['beta']} L={r['L']:2d} n={r['n']:5d} modos={r['nmodes']}: a·E_torelón = {r['aE']:.3f} (jk {r['e_jk']:.3f} | boot {r['e_boot']:.3f} | sist.ventana {r['syst_ventana']:.3f} => {r['e_tot']:.3f}; chi2/dof {r['chi2']:.2f}/{r['dof']})"
              f"  →  a²σ = {r['s_NG']:.4f} (NG) / {r['s_Luscher']:.4f} (Lüscher), a√σ = {r['asig']:.4f} ± {r['e_asig']:.4f}  | L√σ = {r['L']*r['asig']:.2f}")
    json.dump(R, open("resultados_torelon.json", "w"), indent=1, default=float)
