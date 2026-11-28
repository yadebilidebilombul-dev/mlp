"""Official I/O standard and policy interface for the MuJoCo Humanoid Running Competition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable
import numpy as np

STANDARD_VERSION = "1.0.0"

# Simulation & Competition Timing
SIM_TIMESTEP: float = 0.002       # 500 Hz physics
FRAME_SKIP: int = 10              # 10 physics steps per control step
CONTROL_DT: float = SIM_TIMESTEP * FRAME_SKIP  # 0.02 s (50 Hz)
MAX_DURATION_SEC: float = 120.0   # 120 seconds competition limit
MAX_STEPS: int = int(round(MAX_DURATION_SEC / CONTROL_DT))  # 6000 steps

# Allowed floor-contact geoms
ALLOWED_FLOOR_GEOMS: tuple[str, ...] = ("foot_right", "foot_left")

# Ordered list of actuated joints / motors (ACT_DIM = 21)
ACTUATOR_JOINTS: tuple[str, ...] = (
    # Abdomen (0..2)
    "abdomen_z",
    "abdomen_y",
    "abdomen_x",
    # Right Leg (3..8)
    "hip_x_right",
    "hip_z_right",
    "hip_y_right",
    "knee_right",
    "ankle_y_right",
    "ankle_x_right",
    # Left Leg (9..14)
    "hip_x_left",
    "hip_z_left",
    "hip_y_left",
    "knee_left",
    "ankle_y_left",
    "ankle_x_left",
    # Right Arm (15..17)
    "shoulder1_right",
    "shoulder2_right",
    "elbow_right",
    # Left Arm (18..20)
    "shoulder1_left",
    "shoulder2_left",
    "elbow_left",
)

ACT_DIM: int = len(ACTUATOR_JOINTS)  # 21
ACTION_LOW: float = -1.0
ACTION_HIGH: float = 1.0

# Observation vector layout (OBS_DIM = 58)
# [0]     torso_z      (1)  : torso world Z height (m)
# [1:5]   torso_quat   (4)  : torso orientation quaternion (w, x, y, z)
# [5:8]   torso_vel    (3)  : torso linear velocity in torso frame (m/s)
# [8:11]  torso_gyro   (3)  : torso angular velocity in torso frame (rad/s)
# [11:14] torso_accel  (3)  : torso linear acceleration in torso frame (m/s^2)
# [14:35] joint_pos    (21) : joint angles (rad) in ACTUATOR_JOINTS order
# [35:56] joint_vel    (21) : joint angular velocities (rad/s) in ACTUATOR_JOINTS order
# [56:58] foot_touch   (2)  : normalized foot touch force tanh(F / 500.0) [right, left]
OBS_SLICES: dict[str, slice] = {
    "torso_z": slice(0, 1),
    "torso_quat": slice(1, 5),
    "torso_vel": slice(5, 8),
    "torso_gyro": slice(8, 11),
    "torso_accel": slice(11, 14),
    "joint_pos": slice(14, 35),
    "joint_vel": slice(35, 56),
    "foot_touch": slice(56, 58),
}

OBS_DIM: int = 58
OBS_DTYPE = np.float32
ACT_DTYPE = np.float32


@runtime_checkable
class Policy(Protocol):
    """Protocol that every participant MLP / controller must implement."""

    name: str

    def reset(self) -> None:
        """Called at the start of an evaluation episode."""
        ...

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Given obs of shape (58,) float32, return action of shape (21,) in [-1, 1]."""
        ...


@dataclass
class EpisodeResult:
    """Standardized evaluation result for a single 120s run."""

    policy_name: str
    distance_x: float
    survived_sec: float
    steps: int
    fell: bool
    fall_reason: str | None
    official_score: float
    avg_speed_x: float
    max_x: float
    wall_time_sec: float


def validate_action(action: np.ndarray) -> np.ndarray:
    """Validate, sanitize, and clip participant action to [-1.0, 1.0] float32."""
    arr = np.asarray(action, dtype=ACT_DTYPE).reshape(-1)
    if arr.shape != (ACT_DIM,):
        raise ValueError(
            f"Action must have shape ({ACT_DIM},), got {np.asarray(action).shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Action contains NaN or Inf values.")
    return np.clip(arr, ACTION_LOW, ACTION_HIGH)
