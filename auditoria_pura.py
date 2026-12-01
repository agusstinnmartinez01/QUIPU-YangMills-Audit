#!/usr/bin/env python3
"""
Auditoría con CÁLCULO PURO: varios métodos matemáticos aplicados al MISMO operador variacional (el vector del GEVP), sin literatura ni
valores externos. Escalas internas: (i) a·m(0++) medido, (ii) a·Λ_L a dos lazos (cálculo del grupo de renormalización, SU(2)).
Métodos: (1) ajuste preregistrado, (2) bootstrap por bloques vs jackknife, (3) sensibilidad a la regularización de la covarianza,
(4) Prony palindrómico (recurrencia de cosh) K=1,2, (5) positividad exacta tipo Hankel de la función exponencialmente convexa g(s)=C(T/2−s),
(6) sesgo por restar el vacío con la media de la muestra.
"""
import sys, json, warnings
import numpy as np
from scipy.stats import chi2 as chi2dist
import glueball_analyze as ga
from analisis_avanzado import cov_jk, inv_cov, gls_mass, tau_int
from gevp_cadena import gevp_vectors
import escala_ops as eo
warnings.filterwarnings("ignore")

# ---------------- grupo de renormalización a dos lazos, SU(N): a·Λ_L(β), β = 2N/g²
NC = 2
B0 = 11 * NC / (48 * np.pi ** 2); B1 = 34 * NC ** 2 / (3 * (16 * np.pi ** 2) ** 2)
def aLam(beta):
    g2 = 2 * NC / beta
    return (B0 * g2) ** (-B1 / (2 * B0 ** 2)) * np.exp(-1.0 / (2 * B0 * g2))

def jk_err(rep):
    rep = rep[np.isfinite(rep)]; nb = len(rep)
    return float(np.sqrt((nb - 1) / nb * ((rep - rep.mean()) ** 2).sum())) if nb > 3 else np.nan

def prep(path, channel, nb_max=60):
    d = np.load(path, allow_pickle=True); beta, L, T = float(d["beta"]), int(d["L"]), int(d["T"]); A, E = d["A"], d["E"]; n = len(A)
    series = [A[:, i, :].mean(1) for i in range(A.shape[1])] + [E[:, i, 0, :].mean(1) for i in range(E.shape[1])]
    tmx = max(tau_int(s)[0] for s in series if np.std(s) > 0)
    nb = int(min(nb_max, max(20, n // max(int(np.ceil(4 * tmx)), 1))))
    if channel == "0++":
        c, mb = ga.raw_corr(A)
    else:
        c1, _ = ga.raw_corr(E[:, :, 0, :]); c2, _ = ga.raw_corr(E[:, :, 1, :]); c = 0.5 * (c1 + c2); mb = np.zeros(E.shape[:2])
    bl = ga.blocks(n, nb)
    conn = lambda idx: ga.conn(c, mb, idx)
    Cf = conn(np.arange(n)); Cj = [conn(np.concatenate([bl[k] for k in range(nb) if k != b])) for b in range(nb)]
    V, nk = gevp_vectors(Cf, 1, 2, nst=1); v = V[:, 0]
    pr = lambda C: np.einsum("i,ijt,j->t", v, C, v)
    return dict(beta=beta, L=L, T=T, n=n, nb=nb, tau_max=tmx, cf=pr(Cf), cjk=np.array([pr(x) for x in Cj]), conn=conn, bl=bl, pr=pr, v=v, A=A, channel=channel, nmodes=nk)

def fit_rep(cf, cjk, taus, T, lam=0.1, Si=None):
    taus = np.asarray(taus); nb = len(cjk)
    if Si is None: Si = inv_cov(cov_jk(cjk)[np.ix_(taus, taus)], nb, lam)
    m, chi = gls_mass(cf[taus], Si, taus, T)
    mj = np.array([gls_mass(cjk[b][taus], Si, taus, T)[0] for b in range(nb)])
    return m, jk_err(mj), chi, mj, Si

def hankel_ratio(c, T):
    m = (T // 2) // 2
    H = np.array([[c[T // 2 - i - j] for j in range(m + 1)] for i in range(m + 1)]); H = 0.5 * (H + H.T)
    w = np.linalg.eigvalsh(H); return w[0] / abs(w[-1])

def _prony_rows(c, T, K):
    rows = list(range(K, T // 2 - K + 1))
    S = lambda t, j: c[t] if j == 0 else c[t - j] + c[t + j]
    return rows, np.array([[S(t, j) for j in range(K)] for t in rows]), -np.array([S(t, K) for t in rows])

def _prony_E(a, K):
    poly = [1.0, a[0]] if K == 1 else [1.0, a[1], a[0] - 2.0]
    y = np.roots(poly); y = y[np.isreal(y)].real; y = np.sort(y[y > 2.0])[::-1]
    return np.arccosh(y / 2.0) if len(y) else None

def prony_weights(cf, cjk, T, K):
    rows, M, r = _prony_rows(cf, T, K)
    if len(rows) < max(K, 1): return None
    a, *_ = np.linalg.lstsq(M, r, rcond=None)
    res = []
    for cb in cjk:
        _, Mb, rb = _prony_rows(cb, T, K); res.append(Mb @ a - rb)
    res = np.array(res); nb = len(res)
    s = np.sqrt((nb - 1) / nb * ((res - res.mean(0)) ** 2).sum(0))
    return 1.0 / np.maximum(s, 1e-300)

def prony(c, T, K, w=None):
    rows, M, r = _prony_rows(c, T, K)
    if len(rows) < max(K, 1): return None
    w = np.ones(len(rows)) if w is None else w
    a, *_ = np.linalg.lstsq(M * w[:, None], r * w, rcond=None)
    return _prony_E(a, K)

def hankel_null(cf, cjk, T, nsim=3000, seed=2):
    """Calibra la prueba de Hankel: nulo = suma POSITIVA de cosh ajustada a los datos (NNLS) + ruido con la covarianza medida."""
    from scipy.optimize import nnls
    nb = len(cjk); h = T // 2; taus = np.arange(h + 1); cf = cf[:h + 1]
    S = cov_jk(cjk)[:h + 1, :h + 1]; Sr = 0.9 * S + 0.1 * np.diag(np.diag(S))
    Lw = np.linalg.cholesky(np.linalg.inv(Sr)).T
    Es = np.linspace(0.05, 4.0, 60); B = np.cosh(np.outer(taus - T / 2, Es))
    coef, _ = nnls(Lw @ B, Lw @ cf); cnull = B @ coef
    Ls = np.linalg.cholesky(Sr + 1e-14 * np.eye(h + 1)); rng = np.random.default_rng(seed)
    sims = np.array([hankel_ratio(cnull + Ls @ rng.normal(size=h + 1), T) for _ in range(nsim)])
    obs = hankel_ratio(cf, T)
    return dict(null_mean=float(sims.mean()), null_p5=float(np.percentile(sims, 5)), p=float(np.mean(sims <= obs)), obs=float(obs))

def audit(path, channel, B=200, seed=1):
    P = prep(path, channel); T, nb, cf, cjk, beta = P["T"], P["nb"], P["cf"], P["cjk"], P["beta"]
    tmin, tmax = eo.window_for(beta); tmax = min(tmax, T // 2); taus = list(range(tmin, tmax + 1))
    out = dict(beta=beta, L=P["L"], T=T, n=P["n"], nb=nb, channel=channel, nmodes=P["nmodes"], window=[tmin, tmax])
    # (1) ajuste preregistrado
    m, e, chi, mj, Si = fit_rep(cf, cjk, taus, T); out.update(m=float(m), e_jk=e, chi2=float(chi), dof=len(taus) - 2, mj=mj.tolist())
    # (2) bootstrap por bloques
    rng = np.random.default_rng(seed); mb_ = []
    for _ in range(B):
        pick = rng.integers(0, nb, nb); idx = np.concatenate([P["bl"][k] for k in pick])
        cb = P["pr"](P["conn"](idx)); mb_.append(gls_mass(cb[taus], Si, np.asarray(taus), T)[0])
    out["e_boot"] = float(np.std(mb_, ddof=1))
    # (3) regularización de la covarianza
    out["lam"] = {str(l): [float(fit_rep(cf, cjk, taus, T, lam=l)[0]), float(chi2dist.sf(fit_rep(cf, cjk, taus, T, lam=l)[2], max(len(taus) - 2, 1)))] for l in (0.02, 0.1, 0.3, 1.0)}
    # (4) Prony palindrómico PONDERADO
    for K in (1, 2):
        w = prony_weights(cf, cjk, T, K)
        e0 = prony(cf, T, K, w) if w is not None else None
        if e0 is None: out[f"prony{K}"] = None; continue
        reps = [prony(cjk[b], T, K, w) for b in range(nb)]
        r0 = np.array([x[-1] if x is not None and len(x) else np.nan for x in reps])
        out[f"prony{K}"] = dict(E=[float(u) for u in e0], E_light=float(e0[-1]), err_light=jk_err(r0), n_ok=int(np.isfinite(r0).sum()))
    # (5) positividad de Hankel, calibrada con un nulo positivo
    h0 = hankel_ratio(cf, T); hj = np.array([hankel_ratio(cjk[b], T) for b in range(nb)]); eh = jk_err(hj)
    hn = hankel_null(cf, cjk, T)
    out["hankel"] = dict(val=float(h0), err=eh, z=float(h0 / eh) if eh > 0 else np.nan, size=(T // 2) // 2 + 1, null_mean=hn["null_mean"], p_null=hn["p"])
    # (7) sistemática por ventana (ventanas alternativas) y error total = max(jackknife, bootstrap) ⊕ sistemática
    alts = {}
    for lab, (t1, t2) in {"τmax+1": (tmin, tmax + 1), "(+1,+1)": (tmin + 1, tmax + 1), "τmax−1": (tmin, tmax - 1)}.items():
        if t2 - t1 >= 2 and t2 <= T // 2: alts[lab] = [t1, t2, float(fit_rep(cf, cjk, list(range(t1, t2 + 1)), T)[0])]
    allm = [m] + [v[2] for v in alts.values()]; syst = 0.5 * (max(allm) - min(allm))
    out["alts"] = alts; out["syst_ventana"] = float(syst); out["e_stat"] = float(max(e, out["e_boot"])); out["e_tot"] = float(np.hypot(out["e_stat"], syst))
    # (6) sesgo de restar el vacío con la media muestral (canal 0++)
    if channel == "0++":
        x = np.einsum("i,nit->n", P["v"], P["A"]) / T; ne = P["n"] / (2 * max(tau_int(x)[0], 0.5)); bias = -x.var() / ne
        out["bias_vev"] = dict(bias=float(bias), rel_tmax=float(bias / cf[tmax]) if cf[tmax] != 0 else np.nan)
    out["cf"] = cf.tolist(); out["tau_max"] = P["tau_max"]
    return out

def scale_free(A0, A2):
    """Cocientes internos: a·m0, L·m0, m2/m0 (jackknife conjunto)."""
    mj0, mj2 = np.array(A0["mj"]), np.array(A2["mj"]); rho = mj2 / mj0
    erho = float(A2["m"] / A0["m"] * np.hypot(A2["e_tot"] / A2["m"], A0["e_tot"] / A0["m"]))
    return dict(beta=A0["beta"], L=A0["L"], am0=A0["m"], eam0=A0["e_tot"], Lm0=A0["L"] * A0["m"], eLm0=A0["L"] * A0["e_tot"],
                rho=float(A2["m"] / A0["m"]), erho=erho, aLam=float(aLam(A0["beta"])))

def wfit(x, y, e, lineal=True):
    w = 1 / e ** 2
    if not lineal:
        m = (w * y).sum() / w.sum(); ch = (w * (y - m) ** 2).sum(); return dict(R=float(m), eR=float(1 / np.sqrt(w.sum())), chi2=float(ch), dof=len(y) - 1, p=float(chi2dist.sf(ch, len(y) - 1)))
    X = np.vstack([np.ones_like(x), x]).T; cov = np.linalg.inv(X.T @ (w[:, None] * X)); b = cov @ X.T @ (w * y); ch = float((w * (y - X @ b) ** 2).sum())
    return dict(R=float(b[0]), eR=float(np.sqrt(cov[0, 0])), pend=float(b[1]), epend=float(np.sqrt(cov[1, 1])), z=float(b[1] / np.sqrt(cov[1, 1])), chi2=ch, dof=len(y) - 2, p=float(chi2dist.sf(ch, max(len(y) - 2, 1))))

if __name__ == "__main__":
    files = sys.argv[1:]; R0, R2 = [], []
    for f in files:
        a0 = audit(f, "0++"); a2 = audit(f, "2++"); R0.append(a0); R2.append(a2)
        print(f"\n=== β={a0['beta']} L={a0['L']} T={a0['T']} n={a0['n']} bloques={a0['nb']} ventana τ={a0['window'][0]}–{a0['window'][1]} ===")
        for A in (a0, a2):
            pk = A.get("prony2"); p1 = A.get("prony1")
            print(f"  [{A['channel']}] a·m = {A['m']:.3f}  error: jackknife {A['e_jk']:.3f} | bootstrap {A['e_boot']:.3f} (cociente {A['e_boot']/A['e_jk']:.2f}) | sist. ventana {A['syst_ventana']:.3f} | TOTAL {A['e_tot']:.3f} | chi2/dof = {A['chi2']:.2f}/{A['dof']} | modos GEVP = {A['nmodes']}")
            print(f"        covarianza λ→ " + ", ".join(f"{l}: m={v[0]:.3f} (p={v[1]:.2f})" for l, v in A["lam"].items()))
            print(f"        Prony K=1: " + (f"E={p1['E_light']:.3f}±{p1['err_light']:.3f}" if p1 else "n/d") + "  | Prony K=2: " + (f"E1={pk['E_light']:.3f}±{pk['err_light']:.3f} (E={['%.2f'%u for u in pk['E']]}, ok {pk['n_ok']}/{A['nb']})" if pk else "n/d (pocos puntos)"))
            h = A["hankel"]; print(f"        Hankel {h['size']}x{h['size']}: λmín/λmáx = {h['val']:+.2e}; media bajo el nulo positivo = {h['null_mean']:+.2e}; p(nulo) = {h['p_null']:.2f}" + (f" | sesgo de vacío relativo en τmax = {A['bias_vev']['rel_tmax']:+.1e}" if 'bias_vev' in A else ""))
    S = [scale_free(a, b) for a, b in zip(R0, R2)]
    print("\n=== ESCALAS INTERNAS (sin literatura) ===")
    for s in S: print(f"  β={s['beta']}: a·m0 = {s['am0']:.3f} ± {s['eam0']:.3f} | L·m0 = {s['Lm0']:.1f} ± {s['eLm0']:.1f} | m2/m0 = {s['rho']:.2f} ± {s['erho']:.2f} | a·Λ_L(2 lazos) = {s['aLam']:.5f}")
    xr = np.array([s["aLam"] for s in S]) / S[0]["aLam"]; x = np.array([s["aLam"] for s in S]); y = np.array([s["am0"] / s["aLam"] for s in S]); e = np.array([s["eam0"] / s["aLam"] for s in S])
    print("  R_Λ = m0/Λ_L:  " + ", ".join(f"β={s['beta']}: {v:.1f}±{u:.1f}" for s, v, u in zip(S, y, e)))
    res = dict(constante=wfit(xr ** 2, y, e, False)); 
    if len(S) >= 3: res["lineal"] = wfit(xr ** 2, y, e, True)
    if len(S) >= 4: res["lineal_sin_b22"] = wfit(xr[1:] ** 2, y[1:], e[1:], True); res["constante_sin_b22"] = wfit(xr[1:] ** 2, y[1:], e[1:], False)
    for k, v in res.items(): print(f"  ajuste {k} de m0/Λ_L en (aΛ/aΛ₂.₂)²: " + ", ".join(f"{a}={b:.3g}" for a, b in v.items()))
    xm = np.array([(s["am0"]) ** 2 for s in S]); rho = np.array([s["rho"] for s in S]); er = np.array([s["erho"] for s in S]); ok = np.isfinite(er) & (er > 0)
    res2 = dict(constante=wfit(xm[ok], rho[ok], er[ok], False)); 
    if ok.sum() >= 3: res2["lineal"] = wfit(xm[ok], rho[ok], er[ok], True)
    for k, v in res2.items(): print(f"  ajuste {k} de m2/m0 en (a·m0)²: " + ", ".join(f"{a}={b:.3g}" for a, b in v.items()))
    # prueba de escalamiento asintótico pareada
    print("  razones consecutivas a·m0 (medidas) vs a·Λ_L (dos lazos):")
    for i in range(len(S) - 1):
        j = i + 1; rm = S[j]["am0"] / S[i]["am0"]; er_ = rm * np.hypot(S[i]["eam0"] / S[i]["am0"], S[j]["eam0"] / S[j]["am0"]); rt = S[j]["aLam"] / S[i]["aLam"]
        print(f"     β {S[i]['beta']}→{S[j]['beta']}: medida {rm:.3f} ± {er_:.3f} | predicha {rt:.3f} | desvío {(rm - rt) / er_:+.1f}σ")
    json.dump(dict(R0=[{k: v for k, v in a.items() if k not in ("mj",)} for a in R0], R2=[{k: v for k, v in a.items() if k not in ("mj",)} for a in R2], escalas=S, ajuste_Lambda=res, ajuste_rho=res2), open("auditoria_pura.json", "w"), indent=1, default=float)
