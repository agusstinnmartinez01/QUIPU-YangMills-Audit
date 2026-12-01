# Plan preregistrado — escalamiento de m/√σ en SU(2), canales 0++ y 2++
Fecha de redacción: 2026-11-25, ANTES de generar o mirar datos nuevos en β ≠ 2,4.

## 1. Escala física (valores de la literatura, Teper hep-th/9812187, tabla 10; NO remedidos aquí)
a√σ: β=2,2 → 0,467 ; β=2,3 → 0,3687 ; β=2,4 → 0,2673 ; β=2,5 → 0,186 ; β=2,6 → 0,135 (interpolado entre β=2,5 y 2,635: sin valor tabulado).

## 2. Caja física (L = T, condiciones periódicas; L debe ser par por el algoritmo)
Objetivo L√σ ≈ 3,2. Se usa: β=2,2 → L=8 (3,74) ; β=2,3 → L=10 (3,69) ; β=2,4 → L=12 (3,21) ; β=2,5 → L=18 (3,35) ; β=2,6 → L=24 (3,24).
El desajuste de volumen (≤ 17 %) se trata como sistemático, no se corrige.

## 3. Operador variacional
Lazos planares (1x1, 1x2, 2x2, 2x3, 3x3) y no planares (h6, b8), dos niveles de suavizado APE (α = 0,5).
Pasos de suavizado fijos en unidad física: n(β) = round(10·(0,2673/(a√σ))²) → 3, 5, 10, 21, 39 ; niveles [round(0,4 n), n].
Vector variacional: GEVP con (t0, tref) = (1, 2), eps = 2·10⁻³, calculado con la muestra completa y fijo para el jackknife.
Canal 0++ (A1): suma de los tres planos. Canal 2++ (E): (2P_xy − P_xz − P_yz)/√6 y (P_xz − P_yz)/√2, correlador promediado sobre las dos componentes.

## 4. Ventana de tiempo declarada (ajuste de un estado, coseno hiperbólico, χ² correlacionado, un solo ajuste por canal y β)
τ_min = max(1, round(0,27/(a√σ))) ; τ_max = max(τ_min+2, round(0,80/(a√σ))).
→ β=2,2: 1–3 ; 2,3: 1–3 ; 2,4: 1–3 ; 2,5: 1–4 ; 2,6: 2–6.
No se cambia la ventana después de ver los resultados. Cualquier otra ventana se reporta solo como sistemático secundario.

## 5. Estadística
Jackknife por bloques con bloque ≥ 4 τ_int del peor operador. Error = jackknife. Sin promedio de modelos en el resultado principal.

## 6. Pruebas y criterio (declarado de antemano)
R0(β) = m_0++/√σ y R2(β) = m_2++/√σ. Ajuste de R(β) = R_cont + c·(a√σ)². 
- «Escalamiento observado» si el ajuste constante en β tiene p ≥ 0,05 y la pendiente c es compatible con 0 dentro de 2σ.
- «Violación o no resuelto» en cualquier otro caso. 
- Comparación con la literatura (R0 = 3,74 ± 0,12) solo como cotejo, no como parte de la decisión.
Todo resultado es evidencia numérica a espaciado finito y NO una demostración matemática del problema del milenio.

## 7. Qué NO se hará
No se cambia la base, la ventana ni el criterio después de ver datos. Si un β no se completa, se reporta como no medido.
