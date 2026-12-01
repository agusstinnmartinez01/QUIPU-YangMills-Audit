"""Reconstrucción mínima del módulo que faltaba: red SU(2) con baño térmico Kennedy-Pendleton.
Convención de cuaterniones: q = q0 + i q.sigma  (la misma que usa q2m() en glueball.py)."""
import numpy as np


def qmul(a, b):
    a0, b0 = a[..., 0], b[..., 0]
    a1, a2, a3 = a[..., 1], a[..., 2], a[..., 3]
    b1, b2, b3 = b[..., 1], b[..., 2], b[..., 3]
    out = np.empty(np.broadcast(a, b).shape, dtype=float)
    out[..., 0] = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3
    out[..., 1] = a0 * b1 + b0 * a1 - (a2 * b3 - a3 * b2)
    out[..., 2] = a0 * b2 + b0 * a2 - (a3 * b1 - a1 * b3)
    out[..., 3] = a0 * b3 + b0 * a3 - (a1 * b2 - a2 * b1)
    return out


def qdag(a):
    out = a.copy()
    out[..., 1:] *= -1
    return out


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class SU2Lattice:
    def __init__(self, dims, beta, seed=0, cold=False):
        self.dims = tuple(dims)
        self.beta = float(beta)
        self.rng = np.random.default_rng(seed)
        shape = (4,) + self.dims + (4,)
        if cold:
            self.U = np.zeros(shape)
            self.U[..., 0] = 1.0
        else:
            self.U = normalize(self.rng.normal(size=shape))
        idx = np.indices(self.dims).sum(0) % 2
        self.par = [idx == 0, idx == 1]

    def staple(self, mu):
        """Suma de las 6 'grapas' del enlace en dirección mu: sum_nu U_nu(x+mu) U_mu^+(x+nu) U_nu^+(x) + inversas."""
        U = self.U
        S = 0.0
        for nu in range(4):
            if nu == mu:
                continue
            Unu_xmu = np.roll(U[nu], -1, mu)
            Umu_xnu = np.roll(U[mu], -1, nu)
            S = S + qmul(qmul(Unu_xmu, qdag(Umu_xnu)), qdag(U[nu]))
            Unu_xmnu = np.roll(U[nu], 1, nu)
            Umu_xmnu = np.roll(U[mu], 1, nu)
            Unu_xmu_mnu = np.roll(Unu_xmu, 1, nu)
            S = S + qmul(qmul(qdag(Unu_xmu_mnu), qdag(Umu_xmnu)), Unu_xmnu)
        return S

    def _kp(self, alpha):
        """a0 ~ sqrt(1-a0^2) exp(alpha a0)  (Kennedy-Pendleton), vectorizado."""
        n = alpha.shape[0]
        a0 = np.empty(n)
        todo = np.arange(n)
        while todo.size:
            al = alpha[todo]
            r = self.rng.random((4, todo.size))
            r = np.clip(r, 1e-300, 1.0)
            delta = -(np.log(r[0]) + np.cos(2 * np.pi * r[1]) ** 2 * np.log(r[2])) / al
            ok = r[3] ** 2 <= 1.0 - 0.5 * delta
            a0[todo[ok]] = 1.0 - delta[ok]
            todo = todo[~ok]
        return a0

    def sweep(self):
        for mu in range(4):
            for p in (0, 1):
                m = self.par[p]
                S = self.staple(mu)[m]                       # (N,4)
                k = np.linalg.norm(S, axis=-1)
                W = S / k[:, None]
                a0 = self._kp(self.beta * k)
                rad = np.sqrt(np.clip(1.0 - a0 ** 2, 0, None))
                v = self.rng.normal(size=(a0.shape[0], 3))
                v /= np.linalg.norm(v, axis=-1, keepdims=True)
                X = np.concatenate([a0[:, None], rad[:, None] * v], axis=1)
                self.U[mu][m] = normalize(qmul(X, qdag(W)))

    def plaquette(self):
        U = self.U
        tot, n = 0.0, 0
        for mu in range(4):
            for nu in range(mu + 1, 4):
                p = qmul(qmul(U[mu], np.roll(U[nu], -1, mu)), qmul(qdag(np.roll(U[mu], -1, nu)), qdag(U[nu])))
                tot += p[..., 0].mean()
                n += 1
        return tot / n
