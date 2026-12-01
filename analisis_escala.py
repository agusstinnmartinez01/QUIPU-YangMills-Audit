#!/usr/bin/env python3
"""Análisis PREREGISTRADO del escalamiento de m/√σ (ver plan_preregistrado.md). Un solo ajuste por canal y β, ventana fija."""
import sys, json, warnings
import numpy as np
from scipy.stats import chi2 as chi2dist
import glueball_analyze as ga
from analisis_avanzado import fit_window, tau_int
from gevp_cadena import gevp_vectors
import escala_ops as eo
warnings.filterwarnings("ignore")
SIGREL = {2.2: 0.010 / 0.467, 2.3: 0.0022 / 0.3687, 2.4: 0.0015 / 0.2673, 2.5: 0.003 / 0.186, 2.6: 0.035}

def analyze(path, channel, nb_max=60):
    d = np.load(path, allow_pickle=True); beta, L, T = float(d["beta"]), int(d["L"]), int(d["T"])
    A, E = d["A"], d["E"]; n = len(A)
    series = [A[:, i, :].mean(1) for i in range(A.shape[1])] + [E[:, i, 0, :].mean(1) for i in range(E.shape[1])]
    tmx = max(tau_int(s)[0] for s in series if np.std(s) > 0)
    nb = int(min(nb_max, max(20, n // max(int(np.ceil(4 * tmx)), 1))))
    if channel == "0++":
        c, mb = ga.raw_corr(A)
    else:
        c1, _ = ga.raw_corr(E[:, :, 0, :]); c2, _ = ga.raw_corr(E[:, :, 1, :]); c = 0.5 * (c1 + c2); mb = np.zeros(E.shape[:2])
    bl = ga.blocks(n, nb)
    Cf = ga.conn(c, mb, np.arange(n))
    Cj = [ga.conn(c, mb, np.concatenate([bl[k] for k in range(nb) if k != b])) for b in range(nb)]
    V, nk = gevp_vectors(Cf, 1, 2, nst=1); v = V[:, 0]
    pr = lambda C: np.einsum("i,ijt,j->t", v, C, v)
    cf = pr(Cf); cjk = np.array([pr(x) for x in Cj])
    tmin, tmax = eo.window_for(beta); tmax = min(tmax, T // 2)
    r = fit_window(cf, cjk, list(range(tmin, tmax + 1)), T)
    me = [ga.meff_cosh(cf[t] / cf[t + 1], t, T) if cf[t] > 0 and cf[t + 1] > 0 else np.nan for t in range(min(5, T // 2))]
    mj = np.array([[ga.meff_cosh(x[t] / x[t + 1], t, T) if x[t] > 0 and x[t + 1] > 0 else np.nan for t in range(len(me))] for x in cjk])
    em = np.sqrt((nb - 1) / nb * np.nansum((mj - np.nanmean(mj, 0)) ** 2, axis=0))
    a = eo.ASIG[beta]; R = r["m"] / a; eR = R * np.hypot(r["e"] / r["m"], SIGREL[beta])
    return dict(beta=beta, L=L, T=T, n=n, nb=nb, channel=channel, nmodes=nk, window=[tmin, tmax], m=r["m"], e=r["e"], chi2=r["chi2"], dof=r["dof"],
                R=float(R), eR=float(eR), x=float(a ** 2), meff=[float(u) for u in me], emeff=[float(u) for u in em], tau_int_max=float(tmx))

def scaling(rows):
    x = np.array([r["x"] for r in rows]); R = np.array([r["R"] for r in rows]); e = np.array([r["eR"] for r in rows]); w = 1 / e ** 2
    out = {}
    m0 = (w * R).sum() / w.sum(); ch = (w * (R - m0) ** 2).sum(); dof = len(R) - 1
    out["const"] = dict(R=float(m0), eR=float(1 / np.sqrt(w.sum())), chi2=float(ch), dof=dof, p=float(chi2dist.sf(ch, dof)))
    if len(R) >= 3:
        X = np.vstack([np.ones_like(x), x]).T; W = np.diag(w); cov = np.linalg.inv(X.T @ W @ X); b = cov @ X.T @ W @ R
        ch2 = float((w * (R - X @ b) ** 2).sum())
        out["lineal"] = dict(R_cont=float(b[0]), eR_cont=float(np.sqrt(cov[0, 0])), pend=float(b[1]), epend=float(np.sqrt(cov[1, 1])), z_pend=float(b[1] / np.sqrt(cov[1, 1])), chi2=ch2, dof=len(R) - 2)
    return out

if __name__ == "__main__":
    files = sys.argv[1:]
    res = {"0++": [], "2++": []}
    for f in files:
        for ch in ("0++", "2++"):
            r = analyze(f, ch); res[ch].append(r)
            print(f"β={r['beta']} L={r['L']} n={r['n']} {ch}: a·m = {r['m']:.3f} ± {r['e']:.3f} (ventana τ={r['window'][0]}–{r['window'][1]}, chi2/dof={r['chi2']:.2f}/{r['dof']}, modos={r['nmodes']})  =>  m/√σ = {r['R']:.2f} ± {r['eR']:.2f}")
    sc = {ch: scaling(rs) for ch, rs in res.items() if len(rs) >= 2}
    for ch, s in sc.items():
        print(f"\n[{ch}] constante en β: R = {s['const']['R']:.2f} ± {s['const']['eR']:.2f}, chi2 = {s['const']['chi2']:.2f}/{s['const']['dof']}, p = {s['const']['p']:.3f}")
        if "lineal" in s:
            l = s["lineal"]; print(f"      lineal en (a√σ)²: R(a→0) = {l['R_cont']:.2f} ± {l['eR_cont']:.2f}, pendiente z = {l['z_pend']:+.1f}")
    json.dump(dict(filas=res, escalamiento=sc), open("resultados_escala.json", "w"), indent=1, default=float)
