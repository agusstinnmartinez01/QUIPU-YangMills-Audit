# Plan preregistrado 2 — escala propia (tensión de cuerda) por el torelón. Redactado 2026-11-26, ANTES de generar datos de torelón.
Sin literatura ni valores externos: todo sale de nuestras simulaciones y de cálculo.

## Definiciones (redefinición de la escala)
- Torelón: línea de Polyakov espacial (da la vuelta a la caja) con enlaces suavizados, dos niveles de suavizado (los del plan 1), 3 direcciones.
- Energía del torelón a·E(L): masa efectiva de su correlador temporal (sin restar vacío: la simetría del centro lo anula).
- Cuerda: dos modelos deducidos, ambos conocidos como cálculo: (i) Lüscher a primer orden, E = σL − π/(3L) (energía de punto cero con regularización zeta, D=4, 2 modos transversales);
  (ii) cuerda de Nambu–Goto cerrada, E = σL·√(1 − 2π/(3σL²)).  Despejando a²σ = s:  (i) s = (E + π/(3L))/L ;  (ii) s = [2π/3 + √((2π/3)² + 4L²E²)]/(2L²).
- Valor central: (ii) Nambu–Goto. Sistemática de modelo: |(ii) − (i)|.

## Análisis declarado
Correlador promediado sobre direcciones; GEVP 2×2 (t0=1, tref=2, eps=2·10⁻³) con vector fijo; un ajuste de un estado cosh con χ² correlacionado en la ventana τ ∈ [1, min(T/2, 3)].
Error = max(jackknife, bootstrap) ⊕ sistemática de ventana (ventanas alternativas) ⊕ sistemática de modelo de cuerda.

## Corridas
β=2,3 con L=8, 10, 12 (1500 cada una); β=2,2 L=8 (1500); β=2,4 L=12 (1500); β=2,5 L=18 (600); β=2,6 L=24 (300, si hay tiempo). Separación 3 ciclos, termalización 100 ciclos.

## Comprobaciones declaradas
(a) En β=2,3, ajuste de E(L) con tres L: σ y el coeficiente c de E = σL·√(1 − c/(σL²)); se compara c con el valor teórico 2π/3 ≈ 2,094.
(b) Razones de a²σ entre β consecutivos frente a la predicción a dos lazos.
(c) √σ/Λ_L constante en β (escalamiento asintótico).
(d) Resultado final: m(0++)/√σ y m(2++)/√σ con σ propia, ajuste lineal en (a√σ)².
No se cambian ventanas ni modelos después de ver datos.
