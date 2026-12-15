"""Узел 2. Прямая и обратная кинематика ноги (классический DH, как в презентации).

fk          — T_WS = T_WB · T_B0 · A1(qr) A2(qh) A3(qk) A4(qa) · T_4S 
reference   — независимая геометрия без DH-таблицы для самопроверки
jacobian    — геометрический якобиан (6x4): [v; w] = J qd
ik_pose     — аналитическая ОЗК по позе стопы (ветвь «колено вперёд»)
ik_planar   — аналитическая ОЗК по положению голеностопа и тангажу стопы (для походки)
ik_dls      — численная ОЗК (демпфированные наименьшие квадраты) с учётом пределов суставов
"""
from __future__ import annotations

import numpy as np

from .liegroups import SE3, SO3, pose_error
from .model import LegParams


class IKError(ValueError):
    """Цель недостижима для данной ветви решения."""


def dh(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """Один переход A = Rz(theta) Tz(d) Tx(a) Rx(alpha) (слайд 25)."""
    c, s = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([[c, -s * ca, s * sa, a * c],
                     [s, c * ca, -c * sa, a * s],
                     [0, sa, ca, d],
                     [0, 0, 0, 1.0]])


class LegKinematics:
    def __init__(self, params: LegParams | None = None):
        self.p = params or LegParams()
        P = self.p
        self.T_B0 = SE3(P.R_B0, np.zeros(3))
        R_B4_zero = P.R_B0 @ dh(0, 0, 0, np.pi / 2)[:3, :3]
        self.T_4S = SE3(R_B4_zero.T, [P.h, P.ell, 0.0])
        self.q_min = np.asarray(P.q_min)
        self.q_max = np.asarray(P.q_max)

    # ------------------------------------------------------------------ прямая задача
    @staticmethod
    def _check_q(q) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        if q.shape != (4,) or not np.isfinite(q).all():
            raise ValueError("Нужны четыре конечных угла (qr, qh, qk, qa) в радианах")
        return q

    def frames(self, q, base: SE3 | None = None) -> list[SE3]:
        """Системы 0..4 в мировой системе (base — поза таза/бедра в мире)."""
        q = self._check_q(q)
        T = (base if base is not None else SE3()) @ self.T_B0
        out = [T]
        for qi, a, d, al in zip(q, self.p.dh_a, self.p.dh_d, self.p.dh_alpha):
            T = T @ SE3.from_matrix(dh(qi, d, a, al))
            out.append(T)
        return out

    def fk(self, q, base: SE3 | None = None) -> SE3:
        """Поза системы стопы S (начало в носке) в мире."""
        return self.frames(q, base)[-1] @ self.T_4S

    def fk_all(self, q, base: SE3 | None = None):
        fr = self.frames(q, base)
        return fr[-1] @ self.T_4S, fr

    def reference(self, q) -> SE3:
        """Независимая геометрия: поза S в системе B (без DH)."""
        r, u, k, v = self._check_q(q)
        P = self.p
        b, t = u + k, u + k + v
        x = P.L1 * np.sin(u) + P.L2 * np.sin(b) + P.ell * np.cos(t) + P.h * np.sin(t)
        z = -P.L1 * np.cos(u) - P.L2 * np.cos(b) + P.ell * np.sin(t) - P.h * np.cos(t)
        Rx, Ry = SO3.Rx(r), SO3.Ry(-t)
        return SE3((Rx @ Ry).R, Rx.R @ np.array([x, 0.0, z]))

    def key_points(self, q, base: SE3 | None = None) -> dict[str, np.ndarray]:
        """Точки для визуализации: таз, колено, голеностоп, носок, пятка (мир)."""
        T, fr = self.fk_all(q, base)
        T4 = fr[-1]
        return {"hip": fr[0].p.copy(), "knee": fr[2].p.copy(), "ankle": fr[3].p.copy(),
                "toe": T.p.copy(), "heel": T4.act([self.p.h, -self.p.heel, 0.0])}

    def ankle_position(self, q, base: SE3 | None = None) -> np.ndarray:
        return self.frames(q, base)[3].p

    # ------------------------------------------------------------------ якобиан
    def jacobian(self, q, base: SE3 | None = None, local_point=None) -> np.ndarray:
        """Геометрический якобиан 6x4 точки стопы (по умолчанию — носок S), в мировых осях.

        Строки 0–2: линейная скорость, 3–5: угловая. Ось сустава i — z_{i-1}.
        """
        fr = self.frames(q, base)
        if local_point is None:
            p_pt = (fr[-1] @ self.T_4S).p
        else:  # точка в системе 4
            p_pt = fr[-1].act(local_point)
        J = np.zeros((6, 4))
        for i in range(4):
            z = fr[i].R[:, 2]
            J[:3, i] = np.cross(z, p_pt - fr[i].p)
            J[3:, i] = z
        return J

    # ------------------------------------------------------------------ обратная задача
    def _planar_ik(self, xa: float, za: float, knee_forward: bool = True):
        """Двузвенник в плоскости сгибания. Возвращает (u=qh, qk) по положению голеностопа."""
        L1, L2 = self.p.L1, self.p.L2
        D2 = xa * xa + za * za
        c = (D2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        if c > 1.0 + 1e-9 or c < -1.0 - 1e-9:
            raise IKError(f"Голеностоп вне рабочей зоны: |p|={np.sqrt(D2):.4f} м, "
                          f"допустимо [{abs(L1 - L2):.3f}, {L1 + L2:.3f}]")
        qk = np.arccos(np.clip(c, -1.0, 1.0))
        qk = -qk if knee_forward else qk
        phi = np.arctan2(xa, -za)                       # направление голеностопа от бедра
        delta = np.arctan2(L2 * np.sin(qk), L1 + L2 * np.cos(qk))
        return phi - delta, qk

    def ik_planar(self, p_ankle_B, pitch: float, knee_forward: bool = True, qr: float = 0.0):
        """ОЗК по положению голеностопа в базе B и суммарному тангажу стопы t = qh+qk+qa.

        При qr = 0 нога лежит в плоскости y = const: компонента y p_ankle_B должна быть 0.
        Для qr != 0 голеностоп поворачивают обратно вокруг xB.
        """
        p = SO3.Rx(-qr).R @ np.asarray(p_ankle_B, dtype=float)
        if abs(p[1]) > 1e-6:
            raise IKError(f"Нога не может сместить голеностоп вбок на {p[1]:.4f} м при qr={qr:.3f}")
        u, qk = self._planar_ik(p[0], p[2], knee_forward)
        return np.array([qr, u, qk, pitch - u - qk])

    def ik_pose(self, T_BS: SE3, knee_forward: bool = True, tol: float = 1e-6) -> np.ndarray:
        """Аналитическая ОЗК по позе S (в базе B).

        У ноги 4 степени свободы, поэтому допустимы только позы вида R_BS = Rx(qr) Ry(-t)
        с положением, лежащим в плоскости сгибания. Иначе — IKError.
        """
        R, p = T_BS.R, T_BS.p
        qr = np.arctan2(R[2, 1], R[1, 1])
        Rn = SO3.Rx(-qr).R @ R                          # = Ry(-t)
        t = np.arctan2(Rn[2, 0], Rn[0, 0])
        if abs(Rn[1, 1] - 1.0) > 1e-6 or abs(Rn[0, 1]) > 1e-6:
            raise IKError("Ориентация стопы не представима как Rx(qr)·Ry(-t)")
        pl = SO3.Rx(-qr).R @ p
        if abs(pl[1]) > tol:
            raise IKError(f"Позиция вне плоскости сгибания (y={pl[1]:.2e} м)")
        P = self.p
        xa = pl[0] - P.ell * np.cos(t) - P.h * np.sin(t)
        za = pl[2] - P.ell * np.sin(t) + P.h * np.cos(t)
        u, qk = self._planar_ik(xa, za, knee_forward)
        return np.array([qr, u, qk, t - u - qk])

    def ik_dls(self, T_target: SE3, q0, base: SE3 | None = None, weights=(1, 1, 1, 1, 1, 1),
               damping: float = 1e-2, max_iter: int = 200, tol: float = 1e-8,
               clamp: bool = True):
        """Численная ОЗК. Невозможные компоненты цели (4 DOF < 6) гасятся нулевыми весами.

        Возвращает (q, ok, невязка). Метод: q <- q + J^T (J J^T + λ² I)^-1 e (Левенберг–Марквардт).
        """
        q = self._check_q(q0).copy()
        W = np.diag(np.asarray(weights, dtype=float))
        err_norm = np.inf
        for _ in range(max_iter):
            T = self.fk(q, base)
            e = W @ pose_error(T_target, T)
            err_norm = np.linalg.norm(e)
            if err_norm < tol:
                return q, True, err_norm
            J = W @ self.jacobian(q, base)
            dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), e)
            step = np.max(np.abs(dq))
            if step > 0.3:                                # ограничение шага для устойчивости
                dq *= 0.3 / step
            q = q + dq
            if clamp:
                q = np.clip(q, self.q_min, self.q_max)
        return q, err_norm < 1e-5, err_norm

    # ------------------------------------------------------------------ сервис
    def within_limits(self, q, margin: float = 0.0) -> bool:
        q = np.asarray(q)
        return bool(np.all(q >= self.q_min - margin) and np.all(q <= self.q_max + margin))

    def reach_ok(self, p_ankle_B) -> bool:
        d = np.linalg.norm(p_ankle_B)
        return abs(self.p.L1 - self.p.L2) <= d <= self.p.L1 + self.p.L2
