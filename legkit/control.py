"""Узел 5. Управление ногой: регулятор по вычисляемому моменту (computed torque) и замкнутая симуляция.

tau = RNEA(q, qd, qdd_ref + Kd (qd_ref - qd) + Kp (q_ref - q)),  затем насыщение по tau_max.
Симуляция — прямая динамика из dynamics.py: база (таз) движется по плану, реакция опоры берётся из плана.
Сторонний симулятор не нужен.
"""
from __future__ import annotations

import numpy as np

from .dynamics import LegDynamics


class ComputedTorque:
    def __init__(self, dyn: LegDynamics, kp=(400., 400., 400., 300.), kd=(40., 40., 40., 35.), saturate=True):
        self.dyn = dyn
        self.kp, self.kd = np.asarray(kp, float), np.asarray(kd, float)
        self.tau_max = np.asarray(dyn.P.tau_max, float) if saturate else None

    def __call__(self, q, qd, q_ref, qd_ref, qdd_ref, base=None, base_acc=None, f_ext=None):
        a = qdd_ref + self.kd * (qd_ref - qd) + self.kp * (q_ref - q)
        tau = self.dyn.rnea(q, qd, a, base, base_acc, f_ext)
        return np.clip(tau, -self.tau_max, self.tau_max) if self.tau_max is not None else tau


def simulate_tracking(dyn: LegDynamics, plan, side: str, ctrl: ComputedTorque | None = None,
                      q0_error=(0.0, 0.05, -0.05, 0.05), i_start: int = 0, i_end: int | None = None,
                      substeps: int = 2):
    """Замкнутая симуляция одной ноги вдоль плана походки.

    Возвращает dict: t, q, q_ref, err (n,4), tau (n,4). Начальная ошибка q0_error показывает сходимость.
    """
    ctrl = ctrl or ComputedTorque(dyn)
    i_end = len(plan.t) if i_end is None else i_end
    q = plan.q[side][i_start] + np.asarray(q0_error)
    qd = plan.qd[side][i_start].copy()
    dt = (plan.t[1] - plan.t[0]) / substeps
    out = {k: [] for k in ("t", "q", "q_ref", "tau")}
    for i in range(i_start, i_end):
        base = plan.base(i, side)
        fe = None
        if plan.foot[side]["weight"][i] > 1e-9:
            fe = (plan.grf[side][i], plan.foot[side]["cop"][i])
        tau = ctrl(q, qd, plan.q[side][i], plan.qd[side][i], plan.qdd[side][i], base,
                   plan.pelvis_acc[i], fe)
        out["t"].append(plan.t[i]); out["q"].append(q.copy())
        out["q_ref"].append(plan.q[side][i]); out["tau"].append(tau)
        for _ in range(substeps):          # полунеявный Эйлер, момент постоянен на шаге
            qdd = dyn.forward_dynamics(q, qd, tau, base, plan.pelvis_acc[i], fe)
            qd = qd + qdd * dt
            q = q + qd * dt
    res = {k: np.array(v) for k, v in out.items()}
    res["err"] = res["q"] - res["q_ref"]
    return res
