"""Пример: нога робота проходит 10 м за 10 с. Запуск: python examples/walk_10m.py [--show] [--control] [--html]"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
ap = argparse.ArgumentParser()
ap.add_argument("--out", default="out", help="папка результатов")
ap.add_argument("--show", action="store_true", help="открыть интерактивное окно matplotlib")
ap.add_argument("--control", action="store_true", help="замкнутая симуляция computed-torque для правой ноги")
ap.add_argument("--fps", type=int, default=25)
a = ap.parse_args()
if not a.show:
    matplotlib.use("Agg")
from legkit import GaitGenerator, GaitParams, LegDynamics, simulate_tracking
from legkit import viz

os.makedirs(a.out, exist_ok=True)
gen = GaitGenerator(gait=GaitParams(distance=10.0, duration=10.0))
t0 = time.time()
plan = gen.generate()
print(f"План построен за {time.time()-t0:.1f} с")
for k, v in plan.summary().items():
    print(f"  {k}: {v}")

np.savez(os.path.join(a.out, "walk_plan.npz"), t=plan.t, pelvis=plan.pelvis,
         q_L=plan.q["L"], q_R=plan.q["R"], qd_L=plan.qd["L"], qd_R=plan.qd["R"],
         tau_L=plan.tau["L"], tau_R=plan.tau["R"], zmp=plan.zmp_act,
         grf_L=plan.grf["L"], grf_R=plan.grf["R"])
header = "t,pelvis_x," + ",".join(f"{s}_{j}" for s in "LR" for j in ("abd", "hip", "knee", "ankle"))
np.savetxt(os.path.join(a.out, "joint_refs.csv"),
           np.c_[plan.t, plan.pelvis[:, 0], plan.q["L"], plan.q["R"]], delimiter=",", header=header, comments="")

viz.plot_report(plan, os.path.join(a.out, "walk_report.png"))
if a.control:
    r = simulate_tracking(LegDynamics(gen.kin), plan, "R", i_start=0, i_end=int(3.0 / plan.params.dt))
    print(f"Computed-torque: макс ошибка угла {np.rad2deg(np.abs(r['err']).max()):.2f}°, "
          f"после 0.5 с {np.rad2deg(np.abs(r['err'][100:]).max()):.3f}°")
print("Рендер анимации...")
viz.animate_walk(plan, os.path.join(a.out, "walk.gif"), fps=a.fps, show=a.show)
print("Готово:", os.path.abspath(a.out))
