#!/usr/bin/env python3
"""
Análisis estadístico avanzado de la brecha de masa (glueball 0++ en SU(2)).

Mejoras respecto a glueball_analyze / glueball3_analyze:
  1. Autocorrelación: tiempo integrado tau_int (ventana automática de Madras-Sokal / Wolff) y bloques
     de jackknife dimensionados con él (no a ojo).
  2. Ajuste con chi2 CORRELACIONADO (matriz de covarianza completa, regularizada, con factor de Hartlap).
  3. Promedio de modelos (pesos AIC, Jay & Neil 2021): el error sistemático sale de los datos,
     no de "media del rango de ventanas elegidas a mano".
  4. Contraste de hipótesis en el volumen: ¿la masa se queda fija (brecha) o cae como 1/L (sin brecha)?
"""
import sys, json, warnings
import numpy as np
warnings.filterwarnings('ignore', category=RuntimeWarning)
from scipy.optimize import minimize_scalar
from scipy.stats import chi2 as chi2dist, norm
import glueball_analyze as ga
from glueball2_analyze import fixed_vector

# ------------------------------------------------------------------ 1) autocorrelación
def tau_int(x, c=6.0):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    acf = acf / acf[0]
    tau, W = 0.5, 1
    for W in range(1, n // 2):
        tau = 0.5 + acf[1:W + 1].sum()
        if W >= c * tau:
            break
    return float(max(tau, 0.5)), int(W)

# ------------------------------------------------------------------ 2) ajuste correlacionado
def cov_jk(Cjk):
    nb = len(Cjk); d = Cjk - Cjk.mean(0)
    return (nb - 1) / nb * d.T @ d

def inv_cov(S, nb, lam=0.1):
    Sr = (1 - lam) * S + lam * np.diag(np.diag(S))
    npt = S.shape[0]
    hartlap = max((nb - npt - 2) / (nb - 1), 0.3)
    return np.linalg.inv(Sr) * hartlap

def gls_mass(c, Si, taus, T):
    def chi(m):
        f = np.cosh(m * (taus - T / 2))
        a = (f @ Si @ c) / (f @ Si @ f)
        r = c - a * f
        return r @ Si @ r
    grid = np.linspace(0.05, 4.0, 120)
    g = np.array([chi(m) for m in grid])
    k = int(np.argmin(g))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    r = minimize_scalar(chi, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-8))
    return float(r.x), float(r.fun)

def fit_window(Cf, Cjk, taus, T, lam=0.1):
    taus = np.asarray(taus)
    nb = len(Cjk)
    S = cov_jk(Cjk)[np.ix_(taus, taus)]
    Si = inv_cov(S, nb, lam)
    m, chi2 = gls_mass(Cf[taus], Si, taus, T)
    mj = np.array([gls_mass(Cjk[b][taus], Si, taus, T)[0] for b in range(nb)])
    err = float(np.sqrt((nb - 1) / nb * ((mj - mj.mean()) ** 2).sum()))
    dof = len(taus) - 2
    return dict(m=m, e=err, chi2=chi2, dof=dof, p=float(chi2dist.sf(chi2, dof)) if dof > 0 else np.nan, npts=len(taus))

# ------------------------------------------------------------------ análisis de una caja
def analyze_box(file, every_sweeps=None, nb_max=60, verbose=True):
    d = np.load(file, allow_pickle=True)
    O, P, L, T = d["O"], d["P"], int(d["L"]), int(d["T"])
    every = int(d["every"]) if "every" in d.files else 1
    n, nop, _ = O.shape
    # autocorrelación
    series = {"plaqueta": P}
    for i, nm in enumerate([str(x) for x in d["names"]]):
        series[nm] = O[:, i, :].mean(axis=1)
    taus_ = {k: tau_int(v) for k, v in series.items()}
    tmax = max(v[0] for v in taus_.values())
    block = int(np.ceil(4 * tmax))
    nb = int(min(nb_max, max(20, n // max(block, 1))))
    if verbose:
        print(f"\n=== L={L}  (n={n} conf., 1 cada {every} barridos) ===")
        print(f"   tau_int plaqueta = {taus_['plaqueta'][0]*every:.1f} barridos; peor operador = {tmax*every:.1f} barridos"
              f"  -> bloques de {n//nb} conf. ({n//nb*every} barridos) >= 4 tau_int: {'OK' if n//nb >= block else 'JUSTO'}")
    c, mbar = ga.raw_corr(O)
    bl = ga.blocks(n, nb)
    Cfull = ga.conn(c, mbar, np.arange(n))
    Cj = [ga.conn(c, mbar, np.concatenate([bl[k] for k in range(nb) if k != b])) for b in range(nb)]
    idx = list(range(nop))
    models = []
    effm = None
    for (t0, tref) in ((1, 2), (2, 3)):
        v, nm = fixed_vector(Cfull, idx, t0, tref, 0.02)
        f = lambda C: np.einsum("i,ijt,j->t", v, C, v)
        cf = f(Cfull); cjk = np.array([f(x) for x in Cj])
        sig = np.sqrt(np.diag(cov_jk(cjk)))
        if (t0, tref) == (1, 2):
            me = np.array([ga.meff_cosh(cf[t] / cf[t + 1], t, T) if cf[t] > 0 and cf[t + 1] > 0 else np.nan for t in range(6)])
            mj = np.array([[ga.meff_cosh(x[t] / x[t + 1], t, T) if x[t] > 0 and x[t + 1] > 0 else np.nan for t in range(6)] for x in cjk])
            em = np.sqrt((nb - 1) / nb * np.nansum((mj - np.nanmean(mj, 0)) ** 2, axis=0))
            effm = dict(meff=me.tolist(), emeff=em.tolist(), snr=(cf / sig)[:6].tolist())
        for tmin in (1, 2, 3):
            for tmax_ in (3, 4, 5):
                if tmax_ - tmin < 2:
                    continue
                r = fit_window(cf, cjk, list(range(tmin, tmax_ + 1)), T)
                r.update(t0=t0, tref=tref, tmin=tmin, tmax=tmax_, nmodes=nm)
                models.append(r)
    # ---- 3) promedio de modelos con pesos AIC
    ch = np.array([m["chi2"] for m in models]); npt = np.array([m["npts"] for m in models])
    lw = -0.5 * (ch + 2 * 2 - 2 * npt)
    w = np.exp(lw - lw.max()); w /= w.sum()
    ms = np.array([m["m"] for m in models]); es = np.array([m["e"] for m in models])
    mbar_ = float((w * ms).sum())
    stat = float(np.sqrt((w * es ** 2).sum()))
    syst = float(np.sqrt((w * (ms - mbar_) ** 2).sum()))
    ref = next(m for m in models if m["t0"] == 1 and m["tmin"] == 1 and m["tmax"] == 3)
    top = sorted(range(len(models)), key=lambda i: -w[i])[:4]
    if verbose:
        print("   masa efectiva cosh-corregida m_eff(tau=0..4): " + ", ".join(f"{a:.2f}±{b:.2f}" for a, b in zip(effm['meff'][:5], effm['emeff'][:5])))
        print("   señal/ruido del correlador (tau=1..4): " + ", ".join(f"{x:.1f}" for x in effm['snr'][1:5]))
        print(f"   ventana simple tau=1-3 (como antes, pero chi2 correlacionado): a·m = {ref['m']:.3f} ± {ref['e']:.3f}  chi2/dof={ref['chi2']:.2f}/{ref['dof']}")
        print(f"   PROMEDIO DE {len(models)} MODELOS: a·m = {mbar_:.3f} ± {stat:.3f} (est.) ± {syst:.3f} (sist.)")
        for i in top:
            m = models[i]
            print(f"      peso {w[i]:.2f}: t0={m['t0']} tau={m['tmin']}-{m['tmax']}  m={m['m']:.3f}±{m['e']:.3f}  chi2/dof={m['chi2']:.2f}/{m['dof']}")
    return dict(L=L, T=T, n=n, nb=nb, every=every, tau_plaq=taus_["plaqueta"][0] * every, tau_max=tmax * every,
                m=mbar_, stat=stat, sys=syst, tot=float(np.hypot(stat, syst)), ref=ref, effm=effm,
                plaq=float(P.mean()), nmodels=len(models))

# ------------------------------------------------------------------ 4) contraste en el volumen
def volume_tests(R):
    Ls = np.array([r["L"] for r in R], float)
    m = np.array([r["m"] for r in R]); e = np.array([r["tot"] for r in R])
    out = {}
    # (a) constante: brecha en volumen infinito
    mc = float((m / e ** 2).sum() / (1 / e ** 2).sum())
    chi_c = float((((m - mc) / e) ** 2).sum())
    # (b) c/L: sin brecha (fotón libre en caja)
    x = 1 / Ls
    cc = float((m * x / e ** 2).sum() / (x * x / e ** 2).sum())
    chi_p = float((((m - cc * x) / e) ** 2).sum())
    dof = len(m) - 1
    out["const"] = dict(m=mc, chi2=chi_c, dof=dof, p=float(chi2dist.sf(chi_c, dof)))
    out["foton_c_sobre_L"] = dict(c=cc, chi2=chi_p, dof=dof, p=float(chi2dist.sf(chi_p, dof)))
    # (c) las dos cajas más grandes: m(L2)/m(L1) comparado con L1/L2
    a, b = R[-2], R[-1]
    r = b["m"] / a["m"]; er = r * np.hypot(b["tot"] / b["m"], a["tot"] / a["m"])
    pred = a["L"] / b["L"]
    out["cociente"] = dict(L1=a["L"], L2=b["L"], r=float(r), er=float(er), pred_sin_brecha=pred,
                           z_sin_brecha=float((r - pred) / er), z_brecha=float((r - 1) / er))
    return out

if __name__ == "__main__":
    files = sys.argv[1:] or ["repro_L6.npz", "repro_L8.npz", "repro_L12.npz"]
    R = [analyze_box(f) for f in files]
    if len(R) < 2:
        sys.exit(0)
    V = volume_tests(R)
    print("\n=== CONTRASTE EN EL VOLUMEN ===")
    for r in R:
        print(f"   L={r['L']:2d}:  a·m = {r['m']:.3f} ± {r['tot']:.3f}")
    c = V["const"]; p = V["foton_c_sobre_L"]
    print(f"   hipótesis 'hay brecha' (m constante):   a·m = {c['m']:.3f}   chi2 = {c['chi2']:.2f} / {c['dof']}   p = {c['p']:.3f}")
    print(f"   hipótesis 'sin brecha' (m = c/L):       chi2 = {p['chi2']:.2f} / {p['dof']}   p = {p['p']:.4f}")
    q = V["cociente"]
    print(f"   m(L={q['L2']})/m(L={q['L1']}) = {q['r']:.2f} ± {q['er']:.2f};  sin brecha predice {q['pred_sin_brecha']:.2f} (z={q['z_sin_brecha']:+.1f}),  brecha predice 1.00 (z={q['z_brecha']:+.1f})")
    SIG, ESIG = 0.071, 0.001
    big = R[-1]
    rt = big["m"] / np.sqrt(SIG); ert = rt * np.hypot(big["tot"] / big["m"], 0.5 * ESIG / SIG)
    print(f"   m/√σ (caja L={big['L']}, σ a² = 0,071 de la literatura, NO remedida aquí) = {rt:.2f} ± {ert:.2f}   (literatura continuo: 3,74 ± 0,12)")
    json.dump(dict(boxes=R, volume=V, ratio=dict(r=rt, er=ert)), open("resultados_avanzados.json", "w"), indent=1, default=float)
