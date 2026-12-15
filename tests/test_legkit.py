import numpy as np
import pytest
from legkit import *

k = LegKinematics(); d = LegDynamics(k)
Q = np.deg2rad([0, 20, -40, 20])


def test_so3_se3():
    R = SO3.exp([0.3, -0.2, 0.5]); assert R.is_valid()
    assert np.allclose(SO3.exp(R.log()).R, R.R)
    T = SE3.exp([0.1, 0.2, 0.3, 0.4, -0.2, 0.1]); assert np.allclose(SE3.exp(T.log()).T, T.T)
    assert np.allclose((T @ T.inv()).T, np.eye(4))
    v = np.array([1., 2, 3]); assert np.allclose(SE3.trans(1, 0, 0) @ SE3(SO3.Rz(np.pi/2).R) @ v, [1 - 2, 1, 3] if False else SE3.trans(1,0,0).act(SO3.Rz(np.pi/2).R @ v))


def test_fk_reference_values_from_slides():
    base = SE3.trans(0, 0, 0.86)
    assert np.allclose(k.fk(Q, base).p, [0.15, 0, 0.048246], atol=1e-6)
    assert np.allclose(k.fk(np.deg2rad([10, 20, -40, 20]), base).p, [0.15, 0.140960, 0.060578], atol=1e-6)
    assert np.allclose(k.fk(np.zeros(4), base).p, [0.15, 0, 0])


def test_fk_equals_independent_geometry():
    rng = np.random.default_rng(7)
    for q in rng.uniform(-0.7, 0.7, (100, 4)):
        assert np.allclose(k.fk(q).T, k.reference(q).T, atol=1e-12)


def test_ik_roundtrip_and_errors():
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = np.array([rng.uniform(-.4, .4), rng.uniform(-.5, .9), rng.uniform(-1.8, -.05), rng.uniform(-.5, .5)])
        assert np.allclose(k.ik_pose(k.reference(q)), q, atol=1e-8)
    with pytest.raises(IKError):
        k.ik_planar([0.0, 0.0, -1.0], 0.0)


def test_jacobian_numeric():
    J = k.jacobian(Q); eps = 1e-6
    Jn = np.array([(k.fk(Q + eps*e).p - k.fk(Q - eps*e).p) / (2*eps) for e in np.eye(4)]).T
    assert np.allclose(J[:3], Jn, atol=1e-7)


def test_dynamics_energy_and_mass_matrix():
    M = d.mass_matrix(Q); assert np.allclose(M, M.T) and np.all(np.linalg.eigvalsh(M) > 0)
    f = lambda x: np.r_[x[4:], d.forward_dynamics(x[:4], x[4:], np.zeros(4))]
    x = np.r_[Q, np.zeros(4)]; E0 = sum(d.energy(x[:4], x[4:])); dt = 1e-3
    for _ in range(500):
        k1 = f(x); k2 = f(x + dt/2*k1); k3 = f(x + dt/2*k2); k4 = f(x + dt*k3); x = x + dt/6*(k1+2*k2+2*k3+k4)
    assert abs(sum(d.energy(x[:4], x[4:])) - E0) < 1e-8


def test_gravity_matches_potential_gradient():
    U = lambda q: d.energy(q, np.zeros(4))[1]; eps = 1e-6
    g = np.array([(U(Q + eps*e) - U(Q - eps*e)) / (2*eps) for e in np.eye(4)])
    assert np.allclose(g, d.gravity_torque(Q), atol=1e-6)


def test_walk_10m_in_10s():
    plan = GaitGenerator().generate()
    s = plan.summary()
    assert abs(s["перемещение_таза_м"] - 10.0) < 1e-3 and abs(s["время_с"] - 10.0) < 1e-9
    assert s["ZMP_мин_запас_до_границы_опоры_мм"] > 0
    for side in "LR":
        assert s[f"{side}_пределы_суставов_ок"] and s[f"{side}_момент_в_пределах_ок"]
    for i in range(0, len(plan.t), 50):          # FK замыкает цель IK: ступня стоит на земле
        for sd in "LR":
            T = k.fk(plan.q[sd][i], plan.base(i, sd))
            assert T.p[2] > -0.02


def test_closed_loop_converges():
    plan = GaitGenerator().generate()
    r = simulate_tracking(d, plan, "R", i_end=300)
    assert np.abs(r["err"][100:]).max() < np.deg2rad(5.0) and np.abs(r["err"][-1]).max() < np.deg2rad(1.0)
