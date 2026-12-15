"""Узел 4. Генератор походки «10 м за 10 с» для двух ног (сагиттальная плоскость).

Схема:
  1. Расписание шагов: N шагов, двухопорная фаза (ДОФ) + одноопорная (ООФ), края — стойка t_stand.
  2. Траектории стоп (носок/пятка с перекатом): по ним строится опорная точка давления (ZMP) .
  3. Траектория таза — модель тележки-стола (LIPM), решается МНК: ZMP(x) ≈ ZMP_ref + минимум рывка.
  4. ОЗК каждой ноги (аналитическая) -> q(t); сплайн -> qd, qdd.
  5. Обратная динамика: реакция опоры из LIPM (масса корпуса M) делится между ногами по весам ДОФ.

Допущения (см. README): нет бокового раскачивания (у ноги нет крена голеностопа), корпус — точечная масса
в тазе на постоянной высоте, трение/проскальзывание не моделируются.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from .dynamics import LegDynamics
from .kinematics import IKError, LegKinematics
from .liegroups import SE3
from .model import LegParams

G = 9.81


def _sm(u):
    """Квинтический сглаживатель 0->1 с нулевыми скоростью и ускорением на концах."""
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u**2)


@dataclass
class GaitParams:
    distance: float = 10.0        # м, перемещение таза
    duration: float = 10.0        # с, полное время
    n_steps: int = 24             # число шагов (чётное: последний шаг «закрывающий»)
    t_stand: float = 0.3          # с стойки в начале и в конце
    ds_ratio: float = 0.15        # доля двухопорной фазы в шаге
    heel_off_time: float = 0.20   # с, длительность переката на носок перед отрывом (начинается в ООФ)
    pelvis_height: float = 0.74   # м, высота таза (колени согнуты)
    hip_half_width: float = 0.09  # м, боковое смещение бедра от оси таза
    swing_clearance: float = 0.05 # м, подъём голеностопа в середине переноса
    toe_off_angle: float = 0.35   # рад, отрыв пятки (тангаж < 0 — носок вниз)
    heel_strike_angle: float = 0.15
    cop_offset: float = 0.04      # м, точка давления в плоской стопе: вперёд от голеностопа
    body_mass: float = 30.0       # кг, таз+корпус (без ног)
    dt: float = 0.005             # с, шаг выходных данных
    lipm_dt: float = 0.01
    lipm_reg: float = 1e-9        # вес штрафа рывка в МНК


class WalkPlan:
    """Результат генерации: массивы по времени + метод summary()."""

    def __init__(self):
        self.t = None
        self.pelvis = None        # (n,3) положение таза в мире
        self.pelvis_acc = None    # (n,3)
        self.q = {}               # 'L','R' -> (n,4)
        self.qd = {}
        self.qdd = {}
        self.tau = {}
        self.foot = {}            # 'L','R' -> dict(ankle(n,3), pitch(n), weight(n), cop(n,3))
        self.grf = {}             # 'L','R' -> (n,3) сила реакции опоры на стопу
        self.zmp_ref = None
        self.zmp_act = None
        self.params = None
        self.leg = None
        self.hip_y = {"L": None, "R": None}
        self.landings = []        # (t, 'L'/'R', x)
        self.step_length = None
        self.step_time = None

    def support_range(self, i: int):
        """[x_min, x_max] опорного многоугольника в сагиттальной плоскости в момент i (по стопам с весом)."""
        L, h, hl = self.leg.p.ell, self.leg.p.h, self.leg.p.heel
        xs = []
        for s in ("L", "R"):
            f = self.foot[s]
            if f["weight"][i] <= 1e-9:
                continue
            xa, th = f["ankle"][i, 0], f["pitch"][i]
            toe = xa + L * np.cos(th) + h * np.sin(th)
            heel = xa - hl * np.cos(th) + h * np.sin(th)
            # при перекате на носок пятно контакта плавно сжимается от стопы до носка
            k = float(np.clip(1.0 + th / self.params.toe_off_angle, 0.0, 1.0))
            xs += [toe, toe - (toe - heel) * k]
        return (min(xs), max(xs)) if xs else (np.nan, np.nan)

    def zmp_margin(self) -> np.ndarray:
        """Запас ZMP до границы опорного многоугольника, м (>=0 — внутри)."""
        m = np.zeros(len(self.t))
        for i in range(len(self.t)):
            lo, hi = self.support_range(i)
            m[i] = min(self.zmp_act[i] - lo, hi - self.zmp_act[i])
        return m

    def base(self, i: int, side: str) -> SE3:
        return SE3.trans(self.pelvis[i, 0], self.hip_y[side], self.pelvis[i, 2])

    def summary(self) -> dict:
        P, kin = self.params, self.leg
        out = {
            "перемещение_таза_м": float(self.pelvis[-1, 0] - self.pelvis[0, 0]),
            "время_с": float(self.t[-1] - self.t[0]),
            "средняя_скорость_м/с": float((self.pelvis[-1, 0] - self.pelvis[0, 0]) / (self.t[-1] - self.t[0])),
            "макс_скорость_таза_м/с": float(np.max(np.gradient(self.pelvis[:, 0], self.t))),
            "длина_шага_м": float(self.step_length),
            "время_шага_с": float(self.step_time),
            "шагов": P.n_steps,
            "ZMP_мин_запас_до_границы_опоры_мм": float(1e3 * np.min(self.zmp_margin())),
        }
        for s in ("L", "R"):
            q, qd, tau = self.q[s], self.qd[s], self.tau[s]
            out[f"{s}_макс|q|_град"] = np.rad2deg(np.max(np.abs(q), axis=0)).round(1).tolist()
            out[f"{s}_макс|qd|_рад/с"] = np.max(np.abs(qd), axis=0).round(2).tolist()
            out[f"{s}_макс|tau|_Н·м"] = np.max(np.abs(tau), axis=0).round(1).tolist()
            out[f"{s}_пределы_суставов_ок"] = bool(np.all(q >= kin.q_min - 1e-9) and np.all(q <= kin.q_max + 1e-9))
            out[f"{s}_момент_в_пределах_ок"] = bool(np.all(np.abs(tau) <= np.asarray(kin.p.tau_max)))
            out[f"{s}_скорость_в_пределах_ок"] = bool(np.all(np.abs(qd) <= np.asarray(kin.p.qd_max)))
        return out


class GaitGenerator:
    def __init__(self, leg: LegParams | None = None, gait: GaitParams | None = None):
        self.leg = leg or LegParams()
        self.g = gait or GaitParams()
        self.kin = LegKinematics(self.leg)
        self.dyn = LegDynamics(self.kin)
        P = self.g
        if P.n_steps % 2:
            raise ValueError("n_steps должно быть чётным: последний шаг закрывающий")
        self.Ts = (P.duration - 2 * P.t_stand) / P.n_steps
        self.Td = P.ds_ratio * self.Ts
        self.S = P.distance / (P.n_steps - 1.5)
        self._build_schedule()

    # ------------------------------------------------------------------ расписание
    def _build_schedule(self):
        P = self.g
        N = P.n_steps
        self.t0 = [P.t_stand + n * self.Ts for n in range(N)]        # начало шага n (индекс с 0)
        xs = [(n + 0.5) * self.S for n in range(N - 1)]               # приземления шагов 1..N-1
        xs.append(xs[-1])                                             # N-й шаг закрывающий
        self.x_land = xs
        # шаг n (с 1): маховая нога — R при нечётном n, L при чётном
        self.swing_side = ["R" if (n + 1) % 2 == 1 else "L" for n in range(N)]
        self.stance_side = ["L" if s == "R" else "R" for s in self.swing_side]
        # события для каждой стопы
        self.ev = {"L": [], "R": []}
        x_prev = {"L": 0.0, "R": 0.0}
        for n in range(N):
            f = self.swing_side[n]
            t_lo = self.t0[n] + self.Td
            t_prev = self.ev[f][-1]["t_land"] if self.ev[f] else 0.0
            t_ho = max(t_lo - P.heel_off_time, t_prev + 0.02)
            self.ev[f].append(dict(n=n, t_ho=t_ho, t_lo=t_lo, t_land=self.t0[n] + self.Ts,
                                   x0=x_prev[f], x1=xs[n]))
            x_prev[f] = xs[n]
        self.t_end_walk = self.t0[-1] + self.Ts

    # ------------------------------------------------------------------ состояние стопы
    def _sole_rel(self, pitch):
        """z-координата носка и пятки относительно голеностопа в плоскости при тангаже стопы."""
        L, h, hl = self.leg.ell, self.leg.h, self.leg.heel
        z_toe = L * np.sin(pitch) - h * np.cos(pitch)
        z_heel = -hl * np.sin(pitch) - h * np.cos(pitch)
        return z_toe, z_heel

    def foot_state(self, f: str, t: float):
        """(x_ankle, z_ankle, pitch, y4_cop, in_contact) стопы f в момент t."""
        P, L, h = self.g, self.leg.ell, self.leg.h
        x_flat, x_hold = 0.0, 0.0
        for e in self.ev[f]:
            if t < e["t_ho"]:
                x_hold = e["x0"]
                return x_hold, h, 0.0, P.cop_offset, True
            if t < e["t_lo"]:                                   # перекат на носок
                u = (t - e["t_ho"]) / (e["t_lo"] - e["t_ho"])
                pitch = -P.toe_off_angle * _sm(u)
                x_toe = e["x0"] + L
                xa = x_toe - (L * np.cos(pitch) + h * np.sin(pitch))
                za = -L * np.sin(pitch) + h * np.cos(pitch)
                cop = P.cop_offset + (L - P.cop_offset) * _sm(u)
                return xa, za, pitch, cop, True
            if t < e["t_land"]:                                  # перенос
                s = (t - e["t_lo"]) / (e["t_land"] - e["t_lo"])
                pitch = self._swing_pitch(s)
                xa_lo = e["x0"] + L - (L * np.cos(-P.toe_off_angle) + h * np.sin(-P.toe_off_angle))
                xa = xa_lo + (e["x1"] - xa_lo) * _sm(s)
                z_toe, z_heel = self._sole_rel(pitch)
                d = 0.05                                          # гладкое переключение носок <-> пятка
                beta = _sm((pitch + d) / (2 * d))
                za = -((1 - beta) * z_toe + beta * z_heel) + P.swing_clearance * np.sin(np.pi * s) ** 4
                return xa, za, pitch, P.cop_offset, False
            x_flat = e["x1"]
            x_hold = x_flat
        return x_hold, h, 0.0, P.cop_offset, True

    def _swing_pitch(self, s):
        P = self.g
        a, b = -P.toe_off_angle, P.heel_strike_angle
        if s < 0.55:
            return a + (b - a) * _sm(s / 0.55)
        return b * (1 - _sm((s - 0.55) / 0.45))

    # ------------------------------------------------------------------ веса опоры
    def weights(self, t: float) -> dict:
        P = self.g
        if t < self.t0[0]:
            return {"L": 0.5, "R": 0.5}
        if t >= self.t_end_walk:                                 # финальная передача на 0.5/0.5
            u = _sm((t - self.t_end_walk) / self.Td)
            ws = self.stance_side[-1]
            w = {ws: 1 - 0.5 * u}
            w["L" if ws == "R" else "R"] = 0.5 * u
            return w
        n = min(int((t - self.t0[0]) // self.Ts), P.n_steps - 1)
        tau = t - self.t0[n]
        sw, st = self.swing_side[n], self.stance_side[n]
        if tau < self.Td:
            sig = _sm(tau / self.Td)
            w_rear = (0.5 if n == 0 else 1.0) * (1 - sig)
            return {sw: w_rear, st: 1 - w_rear}
        return {sw: 0.0, st: 1.0}

    def zmp_reference(self, t_arr):
        zr = np.zeros_like(t_arr)
        for i, t in enumerate(t_arr):
            w = self.weights(t)
            x = 0.0
            for f in ("L", "R"):
                xa, _, pitch, cop, _c = self.foot_state(f, t)
                x += w[f] * (xa + cop * np.cos(pitch) + self.leg.h * np.sin(pitch))
            zr[i] = x
        return zr

    # ------------------------------------------------------------------ опорный многоугольник
    def support_range_t(self, t: float):
        """[lo, hi] опорного многоугольника (по x) в момент t с учётом переката на носок."""
        P = self.g
        L, h, hl = self.leg.ell, self.leg.h, self.leg.heel
        w = self.weights(t)
        xs = []
        for f in ("L", "R"):
            if w[f] <= 1e-6:
                continue
            xa, _, th, _, _ = self.foot_state(f, t)
            toe = xa + L * np.cos(th) + h * np.sin(th)
            heel = xa - hl * np.cos(th) + h * np.sin(th)
            k = float(np.clip(1.0 + th / P.toe_off_angle, 0.0, 1.0))
            xs += [toe, toe - (toe - heel) * k]
        return min(xs), max(xs)

    # ------------------------------------------------------------------ LIPM: QP по траектории CoM
    def solve_com(self, t_arr, zmp_ref, lo, hi, w_zmp: float = 1.0, w_jerk: float = 1e-9):
        """QP (OSQP): положение CoM x_k, тележка-стол  zmp_k = x_k - (zc/g) * a_k.

        минимизируем  w_zmp * |zmp - zmp_ref|^2 + w_jerk * |рывок|^2
        при условиях  lo <= zmp <= hi  (ZMP внутри опорного многоугольника),
                      старт и финиш в покое: x(0)=zmp_ref[0], x(T)=zmp_ref[-1], скорость 0 на концах.
        """
        import scipy.sparse as sp
        try:
            import osqp
        except ImportError as e:                       # pragma: no cover
            raise ImportError("Для генератора походки нужен пакет osqp: pip install osqp") from e
        P = self.g
        M = len(t_arr)
        dt = t_arr[1] - t_arr[0]
        k = P.pelvis_height / G
        Z = sp.lil_matrix((M - 2, M))
        for i in range(1, M - 1):
            Z[i - 1, i - 1] = -k / dt**2
            Z[i - 1, i] = 1 + 2 * k / dt**2
            Z[i - 1, i + 1] = -k / dt**2
        Z = Z.tocsr()
        D3 = sp.lil_matrix((M - 3, M))
        for i in range(M - 3):
            D3[i, i:i + 4] = np.array([-1, 3, -3, 1]) / dt**3
        D3 = D3.tocsr()
        H = 2 * (w_zmp * (Z.T @ Z) + w_jerk * (D3.T @ D3)) + 1e-9 * sp.eye(M)
        q = -2 * w_zmp * (Z.T @ zmp_ref[1:-1])
        E = sp.lil_matrix((4, M))
        E[0, 0] = 1
        E[1, M - 1] = 1
        E[2, 0], E[2, 1] = -1, 1
        E[3, M - 1], E[3, M - 2] = 1, -1
        e_val = np.array([zmp_ref[0], zmp_ref[-1], 0.0, 0.0])
        Aq = sp.vstack([Z, E.tocsr()]).tocsc()
        lb = np.concatenate([lo[1:-1], e_val])
        ub = np.concatenate([hi[1:-1], e_val])
        prob = osqp.OSQP()
        prob.setup(sp.csc_matrix(H), q, Aq, lb, ub, verbose=False, eps_abs=1e-8, eps_rel=1e-8,
                   max_iter=50000, polish=True)
        res = prob.solve()
        if res.x is None or res.info.status_val not in (1, 2):
            raise RuntimeError(f"QP для CoM не решён: {res.info.status}. Ослабьте параметры походки "
                               f"(меньше шагов, ниже таз или длиннее стойка).")
        self.last_qp_status = res.info.status
        return np.asarray(res.x)

    # ------------------------------------------------------------------ основной расчёт
    def generate(self, with_dynamics: bool = True) -> WalkPlan:
        P = self.g
        plan = WalkPlan()
        plan.params, plan.leg = P, self.kin
        plan.step_length, plan.step_time = self.S, self.Ts
        plan.hip_y = {"L": P.hip_half_width, "R": -P.hip_half_width}

        tc = np.arange(0.0, P.duration + 1e-9, P.lipm_dt)
        zmp_c = self.zmp_reference(tc)
        lo_hi = np.array([self.support_range_t(ti) for ti in tc])
        shrink = np.where(lo_hi[:, 1] - lo_hi[:, 0] > 0.04, 0.01, 0.0)       # запас 10 мм
        lo, hi = lo_hi[:, 0] + shrink, lo_hi[:, 1] - shrink
        hi = np.maximum(hi, lo + 1e-4)                                        # bvls требует lo < hi
        zmp_c = np.clip(zmp_c, lo, hi)
        xc = self.solve_com(tc, zmp_c, lo, hi)
        cs = CubicSpline(tc, xc, bc_type=((1, 0.0), (1, 0.0)))

        t = np.arange(0.0, P.duration + 1e-9, P.dt)
        kz = P.pelvis_height / G
        a_c = np.zeros_like(xc)
        a_c[1:-1] = (xc[2:] - 2 * xc[1:-1] + xc[:-2]) / P.lipm_dt**2     # то же ускорение, что в QP
        x, v, a = cs(t), cs(t, 1), np.interp(t, tc, a_c)
        n = len(t)
        plan.t = t
        plan.pelvis = np.c_[x, np.zeros(n), np.full(n, P.pelvis_height)]
        plan.pelvis_acc = np.c_[a, np.zeros(n), np.zeros(n)]
        plan.zmp_ref = np.interp(t, tc, zmp_c)
        plan.zmp_act = x - kz * a

        for s in ("L", "R"):
            ank = np.zeros((n, 3)); pit = np.zeros(n); w = np.zeros(n); cop = np.zeros((n, 3))
            q = np.zeros((n, 4)); cont = np.zeros(n, bool)
            for i, ti in enumerate(t):
                xa, za, pitch, y4, c = self.foot_state(s, ti)
                ank[i] = (xa, plan.hip_y[s], za)
                pit[i] = pitch
                w[i] = self.weights(ti)[s]
                cop[i] = (xa + y4 * np.cos(pitch) + self.leg.h * np.sin(pitch), plan.hip_y[s],
                          za + y4 * np.sin(pitch) - self.leg.h * np.cos(pitch))
                cont[i] = c
                p_b = np.array([xa - x[i], 0.0, za - P.pelvis_height])
                try:
                    q[i] = self.kin.ik_planar(p_b, pitch)
                except IKError as e:
                    raise IKError(f"t={ti:.3f} c, нога {s}: {e}") from None
            plan.q[s] = q
            qs = CubicSpline(t, q)
            plan.qd[s], plan.qdd[s] = qs(t, 1), qs(t, 2)
            plan.foot[s] = dict(ankle=ank, pitch=pit, weight=w, cop=cop, contact=cont)

        plan.landings = [(e['t_land'], sd, e['x1']) for sd in ('L', 'R') for e in self.ev[sd]]
        plan.landings.sort()

        # --- реакция опоры и моменты
        M = P.body_mass
        F_tot = np.c_[M * a, np.zeros(n), np.full(n, M * G)]
        for s in ("L", "R"):
            plan.grf[s] = F_tot * plan.foot[s]["weight"][:, None]
        if with_dynamics:
            for s in ("L", "R"):
                tau = np.zeros((n, 4))
                for i in range(n):
                    base = plan.base(i, s)
                    fe = None
                    if plan.foot[s]["weight"][i] > 1e-9:
                        fe = (plan.grf[s][i], plan.foot[s]["cop"][i])
                    tau[i] = self.dyn.rnea(plan.q[s][i], plan.qd[s][i], plan.qdd[s][i], base,
                                           base_acc=plan.pelvis_acc[i], f_ext=fe)
                plan.tau[s] = tau
        return plan
