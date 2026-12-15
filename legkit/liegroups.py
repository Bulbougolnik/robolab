"""Узел 1. Группы SO(3) и SE(3): повороты, однородные преобразования, exp/log, присоединённое представление.

Конвенции: правая система координат, матрицы действуют на столбцы,
T = [[R, p], [0, 1]] переводит координаты из дочерней системы в родительскую (ATB: B -> A).
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-12


# ----------------------------------------------------------------- векторные операции
def hat(w) -> np.ndarray:
    """Кососимметрическая матрица [w]x: hat(w) @ v == cross(w, v)."""
    w = np.asarray(w, dtype=float)
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]])


def vee(W) -> np.ndarray:
    """Обратная операция к hat."""
    return np.array([W[2, 1], W[0, 2], W[1, 0]])


# ----------------------------------------------------------------- SO(3)
class SO3:
    """Поворот в R^3. Хранит матрицу 3x3."""

    def __init__(self, R=None):
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=float).copy()

    # --- конструкторы
    @staticmethod
    def Rx(a: float) -> "SO3":
        c, s = np.cos(a), np.sin(a)
        return SO3([[1, 0, 0], [0, c, -s], [0, s, c]])

    @staticmethod
    def Ry(a: float) -> "SO3":
        c, s = np.cos(a), np.sin(a)
        return SO3([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    @staticmethod
    def Rz(a: float) -> "SO3":
        c, s = np.cos(a), np.sin(a)
        return SO3([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    @staticmethod
    def exp(w) -> "SO3":
        """Формула Родрига: вектор вращения w (ось * угол) -> поворот."""
        w = np.asarray(w, dtype=float)
        th = np.linalg.norm(w)
        W = hat(w)
        if th < 1e-8:
            return SO3(np.eye(3) + W + 0.5 * W @ W)
        return SO3(np.eye(3) + np.sin(th) / th * W + (1 - np.cos(th)) / th**2 * W @ W)

    @staticmethod
    def from_rpy(roll: float, pitch: float, yaw: float) -> "SO3":
        """R = Rz(yaw) Ry(pitch) Rx(roll) (оси корпуса: x вперёд, y влево, z вверх)."""
        return SO3.Rz(yaw) @ SO3.Ry(pitch) @ SO3.Rx(roll)

    # --- операции
    def log(self) -> np.ndarray:
        """Вектор вращения (ось * угол), угол в [0, pi]."""
        R = self.R
        c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
        th = np.arccos(c)
        if th < 1e-8:
            return vee(R - R.T) / 2.0
        if np.pi - th < 1e-6:  # окрестность угла pi: ось из симметричной части
            B = (R + np.eye(3)) / 2.0
            k = np.argmax(np.diag(B))
            axis = B[:, k] / np.sqrt(B[k, k])
            w = axis * th
            # знак выбираем по антисимметричной части, если она ненулевая
            if np.dot(vee(R - R.T), axis) < 0:
                w = -w
            return w
        return th / (2 * np.sin(th)) * vee(R - R.T)

    def inv(self) -> "SO3":
        return SO3(self.R.T)

    def act(self, v) -> np.ndarray:
        return self.R @ np.asarray(v, dtype=float)

    def to_rpy(self) -> tuple[float, float, float]:
        R = self.R
        pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
        if abs(R[2, 0]) < 1 - 1e-9:
            return (np.arctan2(R[2, 1], R[2, 2]), pitch, np.arctan2(R[1, 0], R[0, 0]))
        return (0.0, pitch, np.arctan2(-R[0, 1], R[1, 1]))  # карданов замок

    def is_valid(self, tol: float = 1e-9) -> bool:
        return bool(np.allclose(self.R.T @ self.R, np.eye(3), atol=tol)
                    and abs(np.linalg.det(self.R) - 1.0) < tol)

    def renormalize(self) -> "SO3":
        """Ближайший поворот (SVD) — защита от накопления ошибки округления."""
        U, _, Vt = np.linalg.svd(self.R)
        D = np.diag([1, 1, np.linalg.det(U @ Vt)])
        return SO3(U @ D @ Vt)

    def __matmul__(self, other):
        if isinstance(other, SO3):
            return SO3(self.R @ other.R)
        return self.R @ np.asarray(other, dtype=float)

    def __repr__(self):
        return f"SO3(\n{np.array2string(self.R, precision=6, suppress_small=True)})"


# ----------------------------------------------------------------- SE(3)
class SE3:
    """Жёсткое преобразование: поворот R и перенос p."""

    def __init__(self, R=None, p=None):
        self.R = np.eye(3) if R is None else (R.R.copy() if isinstance(R, SO3) else np.asarray(R, float).copy())
        self.p = np.zeros(3) if p is None else np.asarray(p, dtype=float).reshape(3).copy()

    # --- конструкторы
    @staticmethod
    def from_matrix(T) -> "SE3":
        T = np.asarray(T, dtype=float)
        return SE3(T[:3, :3], T[:3, 3])

    @staticmethod
    def trans(x=0.0, y=0.0, z=0.0) -> "SE3":
        return SE3(np.eye(3), [x, y, z])

    @staticmethod
    def exp(xi) -> "SE3":
        """Экспонента твиста xi = (v, w) (линейная часть первой, как в Modern Robotics)."""
        xi = np.asarray(xi, dtype=float)
        v, w = xi[:3], xi[3:]
        th = np.linalg.norm(w)
        R = SO3.exp(w).R
        if th < 1e-8:
            return SE3(R, v)
        W = hat(w)
        V = (np.eye(3) + (1 - np.cos(th)) / th**2 * W + (th - np.sin(th)) / th**3 * W @ W)
        return SE3(R, V @ v)

    # --- свойства / операции
    @property
    def T(self) -> np.ndarray:
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = self.R, self.p
        return M

    def log(self) -> np.ndarray:
        """Твист xi = (v, w) такой, что exp(xi) = self."""
        w = SO3(self.R).log()
        th = np.linalg.norm(w)
        if th < 1e-8:
            return np.r_[self.p, w]
        W = hat(w)
        Vinv = (np.eye(3) - 0.5 * W
                + (1 / th**2 - (1 + np.cos(th)) / (2 * th * np.sin(th))) * W @ W)
        return np.r_[Vinv @ self.p, w]

    def inv(self) -> "SE3":
        return SE3(self.R.T, -self.R.T @ self.p)

    def act(self, pt) -> np.ndarray:
        """Преобразование точки (R p + t)."""
        return self.R @ np.asarray(pt, dtype=float) + self.p

    def adjoint(self) -> np.ndarray:
        """Матрица 6x6: преобразует твист (v, w) из дочерней системы в родительскую."""
        Ad = np.zeros((6, 6))
        Ad[:3, :3] = self.R
        Ad[:3, 3:] = hat(self.p) @ self.R
        Ad[3:, 3:] = self.R
        return Ad

    def is_valid(self, tol: float = 1e-9) -> bool:
        return SO3(self.R).is_valid(tol)

    def __matmul__(self, other):
        if isinstance(other, SE3):
            return SE3(self.R @ other.R, self.R @ other.p + self.p)
        o = np.asarray(other, dtype=float)
        return self.act(o) if o.shape == (3,) else self.T @ o

    def __repr__(self):
        return f"SE3(\n{np.array2string(self.T, precision=6, suppress_small=True)})"


def pose_error(T_des: SE3, T_cur: SE3) -> np.ndarray:
    """Ошибка позы в мировой системе: (dp, dw), где dw = log(R_des R_cur^T)."""
    dp = T_des.p - T_cur.p
    dw = SO3(T_des.R @ T_cur.R.T).log()
    return np.r_[dp, dw]
