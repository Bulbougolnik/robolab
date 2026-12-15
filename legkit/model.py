"""Параметры учебной ноги из презентации «Кинематическая цепь и параметры Денавита–Хартенберга».

Порядок суставов q = (qr, qh, qk, qa):
  qr  — отведение бедра, вращение вокруг +xB;
  qh  — сгибание бедра, ось -yB в нуле;
  qk  — колено, ось -yB в нуле (сгибание => qk < 0);
  qa  — голеностоп, ось -yB в нуле.
База B: x вперёд, y влево, z вверх. Единицы: метры, радианы, килограммы.
Система стопы S имеет начало в носке; T_4S = (R_B4(0)^T, (h, ell, 0)).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

JOINT_NAMES = ("hip_abd", "hip_flex", "knee", "ankle")


@dataclass
class LegParams:
    # --- геометрия (слайды 8, 28, 35)
    L1: float = 0.40          # бедро
    L2: float = 0.40          # голень
    ell: float = 0.15         # вынос носка от оси голеностопа вперёд
    h: float = 0.06           # высота оси голеностопа над подошвой
    heel: float = 0.05        # вынос пятки назад (слайд 46: (h, -0.05, 0))

    # --- массы звеньев (нога i крепится к системе i); звено 1 — промежуточное (узел бедра)
    masses: tuple = (1.5, 4.0, 2.5, 1.0)
    # центры масс в системах звеньев 1..4 (x_i в нуле смотрит вниз; y4 — вперёд)
    coms: tuple = ((0.0, 0.0, 0.0),
                   (-0.20, 0.0, 0.0),     # бедро: середина между бедром и коленом
                   (-0.20, 0.0, 0.0),     # голень
                   (0.03, 0.04, 0.0))     # стопа
    # тензоры инерции относительно центра масс, в осях звена (кг*м^2)
    inertias: tuple = field(default_factory=lambda: (
        np.diag([1e-3, 1e-3, 1e-3]),
        np.diag([1e-3, 5.3e-2, 5.3e-2]),   # стержень 0.4 м, 4 кг: m L^2/12 ≈ 0.053
        np.diag([1e-3, 3.3e-2, 3.3e-2]),
        np.diag([2e-3, 3e-3, 3e-3])))
    armature: tuple = (0.02, 0.02, 0.02, 0.01)   # приведённая инерция роторов (кг*м^2), регуляризует M(q)

    # --- ограничения привода (учебные)
    q_min: tuple = tuple(np.deg2rad([-30, -60, -135, -60]))
    q_max: tuple = tuple(np.deg2rad([30, 100, 0, 65]))
    tau_max: tuple = (150.0, 300.0, 360.0, 140.0)   # Н*м (класс приводов средних гуманоидов)
    qd_max: tuple = (8.0, 14.0, 16.0, 14.0)         # рад/с

    # --- система B0 (слайд 36): столбцы R_B0 = (x0, y0, z0) = (-zB, yB, xB)
    @property
    def R_B0(self) -> np.ndarray:
        return np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])

    @property
    def dh_a(self):
        return (0.0, self.L1, self.L2, 0.0)

    @property
    def dh_alpha(self):
        return (np.pi / 2, 0.0, 0.0, 0.0)

    @property
    def dh_d(self):
        return (0.0, 0.0, 0.0, 0.0)

    @property
    def leg_length(self) -> float:
        return self.L1 + self.L2

    @property
    def total_mass(self) -> float:
        return float(sum(self.masses))

    def dh_table(self) -> list[tuple]:
        """Строки (theta_offset, d, a, alpha) — как в таблице слайда 35 (theta = q + offset)."""
        return [(0.0, d, a, al) for d, a, al in zip(self.dh_d, self.dh_a, self.dh_alpha)]
