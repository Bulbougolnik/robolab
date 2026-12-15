"""legkit — библиотека для ноги антропоморфного робота: SO(3)/SE(3), кинематика, динамика, походка, визуализация."""
from .liegroups import SO3, SE3, hat, vee, pose_error
from .model import LegParams, JOINT_NAMES
from .kinematics import LegKinematics, IKError, dh
from .dynamics import LegDynamics
from .gait import GaitGenerator, GaitParams, WalkPlan
from .control import ComputedTorque, simulate_tracking

__all__ = ["SO3", "SE3", "hat", "vee", "pose_error", "LegParams", "JOINT_NAMES", "LegKinematics", "IKError",
           "dh", "LegDynamics", "GaitGenerator", "GaitParams", "WalkPlan", "ComputedTorque", "simulate_tracking"]
# визуализация импортируется отдельно: from legkit import viz
