#!/usr/bin/env python3
"""QUIPU — núcleo mínimo (solo biblioteca estándar; corre en Termux).

Demuestra tres ideas del diseño:
  1) Libro de Apuestas: cada pronóstico se compromete con una cadena de hashes
     ANTES de conocer el resultado, y no se puede editar sin que se note.
  2) Predicción por decisiones gemelas, con n_eff (muestra efectiva) y
     ABSTENCIÓN: si no hay precedentes suficientes, dice "no sé".
  3) Puntaje de Brier y tabla de calibración.

Los datos son SINTÉTICOS. Esto es una semilla, no el sistema real.
Uso:  python quipu_nucleo.py
"""
import hashlib
import json
import math
import random
import time

CAMPOS_HASH = ("n", "ts", "pregunta", "p", "horizonte", "prev")


def _hash(base):
    return hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()


class Libro:
    """Libro de Apuestas: registro encadenado de pronósticos."""

    def __init__(self):
        self.entradas = []

    def comprometer(self, pregunta, p, horizonte):
        prev = self.entradas[-1]["hash"] if self.entradas else "0" * 64
        e = {"n": len(self.entradas), "ts": time.time(), "pregunta": pregunta,
             "p": round(p, 4), "horizonte": horizonte, "prev": prev}
        e["hash"] = _hash(e)
        e["resultado"] = None  # queda fuera del hash: se completa después
        self.entradas.append(e)
        return e["n"]

    def resolver(self, n, resultado):
        assert self.entradas[n]["resultado"] is None, "ya resuelto"
        self.entradas[n]["resultado"] = resultado

    def verificar(self):
        prev = "0" * 64
        for e in self.entradas:
            base = {k: e[k] for k in CAMPOS_HASH}
            if e["prev"] != prev or _hash(base) != e["hash"]:
                return False
            prev = e["hash"]
        return True

    def resueltas(self):
        return [e for e in self.entradas if e["resultado"] is not None]

    def brier(self):
        r = self.resueltas()
        return sum((e["p"] - e["resultado"]) ** 2 for e in r) / len(r)

    def calibracion(self, tramos=5):
        filas = []
        for i in range(tramos):
            lo, hi = i / tramos, (i + 1) / tramos
            g = [e for e in self.resueltas()
                 if lo <= e["p"] < hi or (i == tramos - 1 and e["p"] == 1.0)]
            if g:
                filas.append((lo, hi, len(g),
                              sum(e["p"] for e in g) / len(g),
                              sum(e["resultado"] for e in g) / len(g)))
        return filas


def pronosticar(ctx, historial, h=0.15, neff_min=8.0, masa_min=3.0):
    """Gemelas: pesa cada precedente por cercanía y calidad de identificación
    causal q. Devuelve (p, n_eff, motivo). p=None significa 'me abstengo'."""
    pesos, ys = [], []
    for x, y, q in historial:
        d2 = sum((a - b) ** 2 for a, b in zip(ctx, x))
        pesos.append(q * math.exp(-d2 / (2 * h * h)))
        ys.append(y)
    sw = sum(pesos)
    sw2 = sum(w * w for w in pesos)
    if sw < 1e-12:
        return None, 0.0, "sin precedentes"
    neff = sw * sw / sw2
    if sw < masa_min:
        return None, neff, "contexto fuera de lo visto"
    if neff < neff_min:
        return None, neff, "muy pocos precedentes efectivos"
    p = sum(w * y for w, y in zip(pesos, ys)) / sw
    return min(max(p, 0.02), 0.98), neff, "ok"


# ---------------------------------------------------------------- demo
def verdad(x):
    """Regla oculta del mundo sintético (el sistema no la conoce)."""
    z = 4 * (x[0] - 0.5) + 2 * (x[1] - x[2])
    return 1 / (1 + math.exp(-z))


def demo(seed=7):
    rng = random.Random(seed)
    # Pasado: 2000 decisiones con resultado conocido y calidad q variable.
    historial = []
    for _ in range(2000):
        x = [rng.random() for _ in range(3)]
        y = 1 if rng.random() < verdad(x) else 0
        q = rng.choices([1.0, 0.7, 0.3], weights=[0.2, 0.4, 0.4])[0]
        ruido = {1.0: 0.0, 0.7: 0.05, 0.3: 0.15}[q]  # baja calidad = más ruido
        if rng.random() < ruido:
            y = 1 - y
        historial.append((x, y, q))
    base = sum(y for _, y, _ in historial) / len(historial)

    libro = Libro()
    abst = {"en_rango": 0, "fuera": 0}
    total = {"en_rango": 0, "fuera": 0}
    brier_base = []
    for i in range(600):
        fuera = i % 5 == 0  # 20% de casos nunca vistos
        x = [rng.random() + (1.0 if fuera else 0.0) for _ in range(3)]
        k = "fuera" if fuera else "en_rango"
        total[k] += 1
        p, neff, motivo = pronosticar(x, historial)
        if p is None:
            abst[k] += 1
            continue
        n = libro.comprometer(f"caso {i}", p, "backtest")
        y = 1 if rng.random() < verdad(x) else 0
        libro.resolver(n, y)
        brier_base.append((base - y) ** 2)

    print("== QUIPU núcleo (datos sintéticos) ==")
    print(f"Abstenciones en rango: {abst['en_rango']}/{total['en_rango']}")
    print(f"Abstenciones fuera de rango: {abst['fuera']}/{total['fuera']}")
    print(f"Pronósticos comprometidos: {len(libro.entradas)}")
    print(f"Brier QUIPU: {libro.brier():.4f}  | Brier tasa base: "
          f"{sum(brier_base) / len(brier_base):.4f}  (menor = mejor)")
    print("Calibración (tramo, n, p media, frecuencia real):")
    for lo, hi, n, pm, fr in libro.calibracion():
        print(f"  {lo:.1f}-{hi:.1f}  n={n:3d}  p={pm:.2f}  real={fr:.2f}")
    print("Cadena íntegra:", libro.verificar())
    libro.entradas[10]["p"] = 0.99  # intento de falsificar un pronóstico
    print("Cadena tras manipular una entrada:", libro.verificar())


if __name__ == "__main__":
    demo()
