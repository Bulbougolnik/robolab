"""Узел 3. Динамика ноги: рекурсивный метод Ньютона–Эйлера (RNEA), M(q), прямая динамика, энергия.

Всё считается в мировых осях по системам DH из kinematics.py. Ось сустава i — z_{i-1},
звено i крепится к системе i. Гравитация вводится приёмом «ускорение базы = a_base - g».

Уравнение движения:  M(q) qdd + h(q, qd) = tau + J^T F_ext,  h = Кориолис + гравитация.
Внешняя сила — сила реакции опоры на стопу (точка приложения в мире).
"""
from __future__ import annotations

import numpy as np

from .kinematics import LegKinematics
from .liegroups import SE3

G_VEC = np.array([0.0, 0.0, -9.81])


class LegDynamics:
    def __init__(self, kin: LegKinematics | None = None, gravity=G_VEC):
        self.kin = kin or LegKinematics()
        self.P = self.kin.p
        self.g = np.asarray(gravity, dtype=float)
        self.I = [np.asarray(I, float) for I in self.P.inertias]
        self.m = np.asarray(self.P.masses, float)
        self.com = [np.asarray(c, float) for c in self.P.coms]
        self.arm = np.asarray(self.P.armature, float)

    # ------------------------------------------------------------------ RNEA
    def rnea(self, q, qd, qdd, base: SE3 | None = None, base_acc=None, f_ext=None,
             gravity: bool = True, return_base_wrench: bool = False):
        """Обратная динамика: моменты в суставах для заданных q, qd, qdd.

        base_acc — линейное ускорение бедренной базы в мире (м/с^2), нужно при движущемся тазе.
        f_ext    — (сила_в_мире, точка_приложения_в_мире) на стопе (реакция опоры), либо None.
        """
        q = self.kin._check_q(q)
        qd, qdd = np.asarray(qd, float), np.asarray(qdd, float)
        fr = self.kin.frames(q, base)
        o = [f.p for f in fr]
        z = [f.R[:, 2] for f in fr]

        a_ref = np.zeros(3) if base_acc is None else np.asarray(base_acc, float).copy()
        if gravity:
            a_ref = a_ref - self.g
        w_prev = np.zeros(3)
        al_prev = np.zeros(3)
        W, AL, AC, C, RL = [], [], [], [], []
        for j in range(4):
            if j > 0:
                r = o[j] - o[j - 1]
                a_ref = a_ref + np.cross(al_prev, r) + np.cross(w_prev, np.cross(w_prev, r))
            zj = z[j] * qd[j]
            w = w_prev + zj
            al = al_prev + z[j] * qdd[j] + np.cross(w_prev, zj)
            c = fr[j + 1].act(self.com[j])
            rc = c - o[j]
            ac = a_ref + np.cross(al, rc) + np.cross(w, np.cross(w, rc))
            W.append(w); AL.append(al); AC.append(ac); C.append(c); RL.append(fr[j + 1].R)
            w_prev, al_prev = w, al

        tau = np.zeros(4)
        f_next = np.zeros(3)
        n_next = np.zeros(3)
        for j in range(3, -1, -1):
            Iw = RL[j] @ self.I[j] @ RL[j].T
            F = self.m[j] * AC[j]
            N = Iw @ AL[j] + np.cross(W[j], Iw @ W[j])
            f = F + f_next
            n = N + np.cross(C[j] - o[j], F) + n_next
            if j < 3:
                n = n + np.cross(o[j + 1] - o[j], f_next)
            if j == 3 and f_ext is not None:
                Fe, pe = np.asarray(f_ext[0], float), np.asarray(f_ext[1], float)
                f = f - Fe
                n = n - np.cross(pe - o[j], Fe)
            tau[j] = z[j] @ n
            f_next, n_next = f, n
        tau = tau + self.arm * qdd
        if return_base_wrench:
            # (f, n) — сила и момент (относительно начала бедра), с которыми таз действует на ногу
            return tau, (f_next, n_next)
        return tau

    # ------------------------------------------------------------------ матрицы динамики
    def mass_matrix(self, q) -> np.ndarray:
        M = np.zeros((4, 4))
        z4 = np.zeros(4)
        for i in range(4):
            e = np.zeros(4); e[i] = 1.0
            M[:, i] = self.rnea(q, z4, e, gravity=False)
        return 0.5 * (M + M.T)

    def bias(self, q, qd, base=None, base_acc=None, f_ext=None) -> np.ndarray:
        """h(q, qd): Кориолис + центробежные + гравитация (− J^T F_ext, если есть реакция)."""
        return self.rnea(q, qd, np.zeros(4), base, base_acc, f_ext)

    def gravity_torque(self, q, base=None) -> np.ndarray:
        return self.rnea(q, np.zeros(4), np.zeros(4), base)

    def forward_dynamics(self, q, qd, tau, base=None, base_acc=None, f_ext=None) -> np.ndarray:
        """Прямая динамика: ускорения суставов по моментам."""
        M = self.mass_matrix(q)
        b = self.rnea(q, qd, np.zeros(4), base, base_acc, f_ext)
        return np.linalg.solve(M, np.asarray(tau, float) - b)

    def external_torque(self, q, f_ext, base=None) -> np.ndarray:
        """Момент в суставах, уравновешивающий реакцию опоры: J_c^T F (знак — действующий на ногу)."""
        Fe, pe = f_ext
        fr = self.kin.frames(q, base)
        tau = np.zeros(4)
        for i in range(4):
            tau[i] = fr[i].R[:, 2] @ np.cross(pe - fr[i].p, Fe)
        return tau

    # ------------------------------------------------------------------ энергия
    def energy(self, q, qd, base: SE3 | None = None) -> tuple[float, float]:
        """(кинетическая, потенциальная) энергия ноги при неподвижной базе; ротор входит в M."""
        M = self.mass_matrix(q)
        T = 0.5 * float(qd @ M @ qd)
        fr = self.kin.frames(q, base)
        U = -sum(self.m[j] * (self.g @ fr[j + 1].act(self.com[j])) for j in range(4))
        return T, U

    def com_position(self, q, base: SE3 | None = None) -> np.ndarray:
        fr = self.kin.frames(q, base)
        pts = np.array([fr[j + 1].act(self.com[j]) for j in range(4)])
        return (self.m[:, None] * pts).sum(0) / self.m.sum()
