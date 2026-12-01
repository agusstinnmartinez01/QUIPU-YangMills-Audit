#!/usr/bin/env python3
"""Resultado final con escala PROPIA: m/√σ con σ medida por el torelón (plan_torelon.md) + comprobaciones declaradas. Sin literatura."""
import json, sys
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2dist
from auditoria_pura import aLam, wfit
TOR = json.load(open("resultados_torelon.json")); GB = json.load(open("auditoria_pura.json"))
PI = np.pi; out = {}

# (a) β=2,3 con tres L: ¿σ constante? ¿coeficiente de Lüscher?
r23 = sorted([t for t in TOR if abs(t["beta"] - 2.3) < 1e-9], key=lambda t: t["L"])
if len(r23) >= 3:
    L = np.array([t["L"] for t in r23], float); E = np.array([t["aE"] for t in r23]); e = np.array([t["e_tot"] for t in r23])
    def Epred(p, L): s, c = p; return s * L * np.sqrt(np.maximum(1 - c / (s * L ** 2), 1e-9))
    f2 = least_squares(lambda p: (Epred(p, L) - E) / e, [0.136, 2.0], bounds=([0.02, 0.0], [1.0, 8.0]))
    J = f2.jac; cov = np.linalg.pinv(J.T @ J); chi2_2 = 2 * f2.cost
    f1 = least_squares(lambda p: (Epred([p[0], 2 * PI / 3], L) - E) / e, [0.136], bounds=([0.02], [1.0])); chi2_1 = 2 * f1.cost
    cov1 = np.linalg.pinv(f1.jac.T @ f1.jac)
    out["torelon_b23"] = dict(L=L.tolist(), aE=E.tolist(), eaE=e.tolist(), s_libre=float(f2.x[0]), e_s_libre=float(np.sqrt(cov[0, 0])), c_libre=float(f2.x[1]), e_c_libre=float(np.sqrt(cov[1, 1])), chi2_libre=float(chi2_2),
                              s_fijo=float(f1.x[0]), e_s_fijo=float(np.sqrt(cov1[0, 0])), chi2_fijo=float(chi2_1), p_fijo=float(chi2dist.sf(chi2_1, len(L) - 1)), c_teoria=float(2 * PI / 3))
    o = out["torelon_b23"]
    print(f"[β=2,3] E(L) con L = {L.astype(int).tolist()}: a·E = {np.round(E,3).tolist()}")
    print(f"   σ y c libres: a²σ = {o['s_libre']:.4f} ± {o['e_s_libre']:.4f}, c = {o['c_libre']:.2f} ± {o['e_c_libre']:.2f} (teoría 2π/3 = {o['c_teoria']:.2f}), chi2 = {chi2_2:.2f}/{len(L)-2}")
    print(f"   c fijo = 2π/3: a²σ = {o['s_fijo']:.4f} ± {o['e_s_fijo']:.4f}, chi2 = {chi2_1:.2f}/{len(L)-1}, p = {o['p_fijo']:.2f}")

# escala por β: ajuste ponderado con c = 2π/3 fijo sobre TODAS las cajas de ese β (regla general adoptada tras ver que algunas cajas
# de alta energía son ruidosas); con una sola caja es el valor de Nambu–Goto de esa caja.
main = {}
for b in sorted(set(t["beta"] for t in TOR)):
    ts = [t for t in TOR if abs(t["beta"] - b) < 1e-9]
    if len(ts) == 1:
        t = ts[0]; main[b] = dict(beta=b, L=t["L"], n=t["n"], s_NG=t["s_NG"], e_s=t["e_s"], asig=t["asig"], e_asig=t["e_asig"], s_Luscher=t["s_Luscher"], Ls=[t["L"]])
    else:
        Ls = np.array([t["L"] for t in ts], float); Em = np.array([t["aE"] for t in ts]); ee = np.array([t["e_tot"] for t in ts])
        fx = least_squares(lambda p: (p[0] * Ls * np.sqrt(np.maximum(1 - 2 * PI / 3 / (p[0] * Ls ** 2), 1e-9)) - Em) / ee, [0.1], bounds=([0.005], [1.0]))
        sv = float(fx.x[0]); es = float(np.sqrt(np.linalg.pinv(fx.jac.T @ fx.jac)[0, 0])); wts = 1 / ee ** 2
        smod = float(np.sum(wts * np.array([abs(t["s_NG"] - t["s_Luscher"]) for t in ts])) / wts.sum()); et = float(np.hypot(es, smod))
        main[b] = dict(beta=b, L=int(Ls.max()), n=sum(t["n"] for t in ts), s_NG=sv, e_s=et, asig=float(np.sqrt(sv)), e_asig=float(0.5 * et / np.sqrt(sv)), s_Luscher=sv, Ls=[int(x) for x in Ls])
betas = sorted(main); print("\n=== ESCALA PROPIA (torelón, Nambu–Goto) ===")
for b in betas:
    t = main[b]; print(f"  β={b} cajas L={t['Ls']}: a√σ = {t['asig']:.4f} ± {t['e_asig']:.4f}  (L√σ máx = {t['L']*t['asig']:.2f}; sist. de modelo ya incluida)")
# (b) razones de a²σ vs dos lazos
print("  razones consecutivas de a²σ (medidas) vs (aΛ_L)² a dos lazos:")
rat = []
for i in range(len(betas) - 1):
    b1, b2 = betas[i], betas[i + 1]; s1, s2 = main[b1], main[b2]
    rm = s2["s_NG"] / s1["s_NG"]; er = rm * np.hypot(s1["e_s"] / s1["s_NG"], s2["e_s"] / s2["s_NG"]); rt = (aLam(b2) / aLam(b1)) ** 2
    rat.append(dict(b1=b1, b2=b2, medida=float(rm), error=float(er), predicha=float(rt), desvio=float((rm - rt) / er)))
    print(f"     β {b1}→{b2}: medida {rm:.3f} ± {er:.3f} | predicha {rt:.3f} | desvío {(rm-rt)/er:+.1f}σ")
out["razones_sigma"] = rat
# (c) √σ/Λ_L
xs = np.array([main[b]["asig"] for b in betas]); es = np.array([main[b]["e_asig"] for b in betas]); lam = np.array([aLam(b) for b in betas])
y = xs / lam; ey = es / lam; w = 1 / ey ** 2; ym = (w * y).sum() / w.sum(); ch = (w * (y - ym) ** 2).sum()
print("  √σ/Λ_L por β: " + ", ".join(f"{b}: {v:.1f}±{u:.1f}" for b, v, u in zip(betas, y, ey)))
print(f"  constante: {ym:.1f} ± {1/np.sqrt(w.sum()):.1f}, chi2 = {ch:.2f}/{len(y)-1}, p = {chi2dist.sf(ch, max(len(y)-1,1)):.2f}")
out["sqrtsigma_sobre_Lambda"] = dict(valores=y.tolist(), errores=ey.tolist(), const=float(ym), e_const=float(1 / np.sqrt(w.sum())), chi2=float(ch), dof=len(y) - 1)

# (d) m/√σ con σ propia
print("\n=== m/√σ CON ESCALA PROPIA ===")
rows = []
for a0, a2 in zip(GB["R0"], GB["R2"]):
    b = a0["beta"]
    if b not in main: continue
    t = main[b]
    R0 = a0["m"] / t["asig"]; eR0 = R0 * np.hypot(a0["e_tot"] / a0["m"], t["e_asig"] / t["asig"])
    R2 = a2["m"] / t["asig"]; eR2 = R2 * np.hypot(a2["e_tot"] / a2["m"], t["e_asig"] / t["asig"])
    rows.append(dict(beta=b, x=t["asig"] ** 2, R0=float(R0), eR0=float(eR0), R2=float(R2), eR2=float(eR2), L=t["L"]))
    print(f"  β={b}: m(0++)/√σ = {R0:.2f} ± {eR0:.2f} | m(2++)/√σ = {R2:.2f} ± {eR2:.2f}")
fits = {}
for ch, key, ekey in (("0++", "R0", "eR0"), ("2++", "R2", "eR2")):
    x = np.array([r["x"] for r in rows]); yv = np.array([r[key] for r in rows]); ev = np.array([r[ekey] for r in rows]); fits[ch] = {}
    fits[ch]["constante"] = wfit(x, yv, ev, False)
    if len(rows) >= 3: fits[ch]["lineal"] = wfit(x, yv, ev, True)
    if len(rows) >= 4: fits[ch]["lineal_sin_b22"] = wfit(x[1:], yv[1:], ev[1:], True)
    c = fits[ch]["constante"]; print(f"  [{ch}] constante: R = {c['R']:.2f} ± {c['eR']:.2f}, chi2 = {c['chi2']:.2f}/{c['dof']}, p = {c['p']:.2f}")
    for k in ("lineal", "lineal_sin_b22"):
        if k in fits[ch]: l = fits[ch][k]; print(f"      {k}: R(a→0) = {l['R']:.2f} ± {l['eR']:.2f}, pendiente z = {l['z']:+.1f}, chi2 = {l['chi2']:.2f}/{l['dof']}")
out["R"] = rows; out["ajustes"] = fits
out["escala"] = {str(b): dict(asig=float(main[b]["asig"]), e=float(main[b]["e_asig"]), Ls=main[b]["Ls"], n=int(main[b]["n"])) for b in main}
json.dump(out, open("final_propio.json", "w"), indent=1, default=float)
