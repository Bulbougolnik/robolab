"""Узел 6. Визуализация без внешнего симулятора (только matplotlib).

animate_walk  — анимация походки: сагиттальный вид + 3D + ZMP; сохраняет GIF (Pillow) или показывает окно.
plot_report   — графики: таз, ZMP/опора, углы, моменты, реакции опоры.
plot_pose     — статичная 3D-поза ноги (удобно в VS Code Interactive / Jupyter).
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from .kinematics import LegKinematics
from .liegroups import SE3
from .model import JOINT_NAMES

COL = {"L": "#1f77b4", "R": "#d62728"}


def _pts(kin, q, base):
    k = kin.key_points(q, base)
    return k


def plot_pose(kin: LegKinematics, q, base: SE3 | None = None, ax=None, color="tab:blue", frames=True):
    """3D-поза ноги: звенья, носок/пятка и (опционально) DH-системы координат."""
    if ax is None:
        ax = plt.figure(figsize=(6, 6)).add_subplot(111, projection="3d")
    k = kin.key_points(q, base)
    chain = np.array([k["hip"], k["knee"], k["ankle"], k["toe"]])
    ax.plot(*chain.T, "o-", color=color, lw=3)
    ax.plot(*np.array([k["heel"], k["toe"]]).T, color="k", lw=4)
    if frames:
        for F in kin.frames(q, base):
            for j, c in enumerate("rgb"):
                ax.quiver(*F.p, *F.R[:, j] * 0.08, color=c, linewidth=1)
    ax.set(xlabel="x, м", ylabel="y, м", zlabel="z, м")
    ax.set_box_aspect((1, 1, 1.6))
    return ax


def _draw_leg_xz(ax, kin, q, base, color, alpha=1.0, lw=4):
    k = kin.key_points(q, base)
    chain = np.array([k["hip"], k["knee"], k["ankle"]])
    ax.plot(chain[:, 0], chain[:, 2], "-", color=color, lw=lw, alpha=alpha, solid_capstyle="round")
    ax.plot(chain[:, 0], chain[:, 2], "o", color="white", mec=color, ms=6, alpha=alpha, zorder=4)
    sole = np.array([k["heel"], k["toe"]])
    ax.plot(sole[:, 0], sole[:, 2], "-", color="k", lw=lw, alpha=alpha, solid_capstyle="round")
    ax.plot([k["ankle"][0], sole[0, 0], sole[1, 0]], [k["ankle"][2], sole[0, 2], sole[1, 2]],
            "-", color=color, lw=1.5, alpha=alpha * 0.8)


def animate_walk(plan, path: str | None = "walk.gif", fps: int = 25, show: bool = False,
                 dpi: int = 70, window: float = 1.6):
    """Анимация походки. path=None — не сохранять. show=True — открыть окно matplotlib."""
    kin = plan.leg
    t = plan.t
    step = max(1, int(round(1.0 / fps / (t[1] - t[0]))))
    idx = np.arange(0, len(t), step)

    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], width_ratios=[2.2, 1], hspace=0.28, wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    ax3 = fig.add_subplot(gs[0, 1], projection="3d")
    axt = fig.add_subplot(gs[1, :])

    # --- нижняя панель: x(t) и ZMP
    axt.plot(t, plan.pelvis[:, 0], color="k", lw=1.5, label="таз x(t)")
    axt.plot(t, plan.zmp_act, color="tab:green", lw=1, alpha=.8, label="ZMP")
    for s in ("L", "R"):
        axt.plot(t, plan.foot[s]["ankle"][:, 0], color=COL[s], lw=1, alpha=.7, label=f"голеностоп {s}")
    axt.set(xlabel="t, с", ylabel="x, м", xlim=(0, t[-1]))
    axt.axhline(10, color="gray", ls=":", lw=1); axt.legend(ncol=4, fontsize=8, loc="upper left")
    cursor = axt.axvline(0, color="k")
    axt.grid(alpha=.3)

    touch_marks = []

    def draw(frame):
        i = idx[frame]
        ax.clear(); ax3.clear()
        xp = plan.pelvis[i, 0]
        # --- сагиттальный вид
        ax.axhline(0, color="saddlebrown", lw=2)
        ticks = np.arange(np.floor((xp - window) / 0.5) * 0.5, xp + window + 0.5, 0.5)
        for tk in ticks:
            ax.plot([tk, tk], [-0.02, 0], color="saddlebrown", lw=1)
        for (tl, s, xl) in plan.landings:
            if tl <= t[i]:
                ax.plot([xl + 0.0], [0.0], "s", color=COL[s], ms=3, alpha=.5)
        for s in ("R", "L"):
            _draw_leg_xz(ax, kin, plan.q[s][i], plan.base(i, s), COL[s], alpha=1.0 if s == "L" else 0.75)
        ax.plot([xp], [plan.pelvis[i, 2]], "s", color="k", ms=10, zorder=5)        # таз/CoM
        ax.plot([xp - 0.12, xp + 0.12], [plan.pelvis[i, 2]] * 2, "-", color="k", lw=3)
        ax.plot([plan.zmp_act[i]], [0.0], "v", color="tab:green", ms=9, zorder=6, label="ZMP")
        for s in ("L", "R"):                                                         # векторы реакции опоры
            F = plan.grf[s][i]
            if plan.foot[s]["weight"][i] > 1e-3:
                c = plan.foot[s]["cop"][i]
                sc = 0.0012
                ax.annotate("", xy=(c[0] + F[0] * sc, c[2] + F[2] * sc), xytext=(c[0], c[2]),
                            arrowprops=dict(arrowstyle="-|>", color=COL[s], lw=1.8))
        ax.set(xlim=(xp - window, xp + window), ylim=(-0.08, 1.0), aspect="equal",
               xlabel="x, м", ylabel="z, м")
        v = np.gradient(plan.pelvis[:, 0], t)[i]
        ax.set_title(f"t = {t[i]:5.2f} с   x = {xp:5.2f} м   v = {v:4.2f} м/с   "
                     f"(синий — левая, красный — правая нога)", fontsize=10)
        ax.grid(alpha=.25)
        # --- 3D
        for s in ("L", "R"):
            plot_pose(kin, plan.q[s][i], plan.base(i, s), ax=ax3, color=COL[s], frames=False)
        ax3.plot([xp], [0], [plan.pelvis[i, 2]], "ks")
        ax3.set(xlim=(xp - 0.8, xp + 0.8), ylim=(-0.5, 0.5), zlim=(0, 1.0), xlabel="", ylabel="", zlabel="")
        ax3.view_init(elev=18, azim=-55)
        ax3.set_box_aspect((1.6, 1, 1))
        ax3.set_title("3D", fontsize=9)
        cursor.set_xdata([t[i], t[i]])
        return ()

    anim = FuncAnimation(fig, draw, frames=len(idx), interval=1000 / fps, blit=False)
    if path:
        anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return anim


def plot_report(plan, path: str | None = "walk_report.png", show: bool = False):
    """Сводные графики по плану походки."""
    t = plan.t
    fig, ax = plt.subplots(4, 2, figsize=(13, 13), constrained_layout=True)
    v = np.gradient(plan.pelvis[:, 0], t)
    ax[0, 0].plot(t, plan.pelvis[:, 0], "k", label="x таза, м")
    ax[0, 0].plot(t, v, "tab:orange", label="скорость, м/с")
    ax[0, 0].axhline(10, ls=":", c="gray"); ax[0, 0].set_title("Таз: 10 м за 10 с"); ax[0, 0].legend()
    lo_hi = np.array([plan.support_range(i) for i in range(len(t))])
    ax[0, 1].fill_between(t, lo_hi[:, 0], lo_hi[:, 1], color="tab:green", alpha=.25, label="опорный многоугольник")
    ax[0, 1].plot(t, plan.zmp_act, "tab:green", label="ZMP")
    ax[0, 1].plot(t, plan.pelvis[:, 0], "k", lw=.8, label="CoM")
    ax[0, 1].set_title("ZMP внутри опоры"); ax[0, 1].legend(fontsize=8)
    for k, s in enumerate(("L", "R")):
        for j, nm in enumerate(JOINT_NAMES):
            if j == 0:
                continue
            ax[1, k].plot(t, np.rad2deg(plan.q[s][:, j]), label=nm)
            ax[2, k].plot(t, plan.tau[s][:, j], label=nm) if plan.tau else None
        ax[1, k].set_title(f"Углы суставов, нога {s}, град"); ax[1, k].legend(fontsize=8)
        if plan.tau:
            ax[2, k].set_title(f"Моменты (обратная динамика), нога {s}, Н·м"); ax[2, k].legend(fontsize=8)
        ax[3, 0].plot(t, plan.grf[s][:, 2], color=COL[s], label=f"Fz {s}")
        ax[3, 1].plot(t, plan.foot[s]["ankle"][:, 2], color=COL[s], label=f"z голеностопа {s}")
    ax[3, 0].set_title("Вертикальная реакция опоры, Н"); ax[3, 0].legend()
    ax[3, 1].set_title("Высота голеностопа, м"); ax[3, 1].legend()
    for a in ax.ravel():
        a.set_xlabel("t, с"); a.grid(alpha=.3)
    if path:
        fig.savefig(path, dpi=110)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
