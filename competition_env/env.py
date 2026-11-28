"""MuJoCo Humanoid Competition Environment."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import mujoco
import numpy as np

from .standard import (
    ACT_DIM,
    ACTUATOR_JOINTS,
    ALLOWED_FLOOR_GEOMS,
    CONTROL_DT,
    FRAME_SKIP,
    MAX_DURATION_SEC,
    MAX_STEPS,
    OBS_DIM,
    OBS_DTYPE,
    SIM_TIMESTEP,
    validate_action,
)

DEFAULT_XML_PATH = Path(__file__).resolve().parent.parent / "assets" / "humanoid.xml"


class HumanoidCompetitionEnv:
    """
    Standardized MuJoCo environment for the 120-second humanoid running competition.

    Rules:
    - Episode runs for up to 120.0 seconds (6000 control steps at 50 Hz).
    - Fall detection: Any contact between `floor` and any geom other than
      `foot_left` / `foot_right` immediately terminates the episode (`fell=True`).
    - Observation: 58-dim float32 vector built strictly from MuJoCo sensors.
    - Action: 21-dim float32 vector in [-1.0, 1.0] driving all 21 joint motors.
    """

    def __init__(
        self,
        xml_path: str | Path = DEFAULT_XML_PATH,
        max_duration_sec: float = MAX_DURATION_SEC,
        reset_noise_scale: float = 0.0,
    ) -> None:
        self.xml_path = Path(xml_path)
        if not self.xml_path.exists():
            raise FileNotFoundError(f"MJCF XML not found: {self.xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)

        if abs(self.model.opt.timestep - SIM_TIMESTEP) > 1e-9:
            raise ValueError(
                f"XML timestep {self.model.opt.timestep} != expected {SIM_TIMESTEP}"
            )
        if self.model.nu != ACT_DIM:
            raise ValueError(f"XML actuator count {self.model.nu} != expected {ACT_DIM}")

        self.frame_skip = FRAME_SKIP
        self.dt = CONTROL_DT
        self.max_duration_sec = float(max_duration_sec)
        self.max_steps = int(round(self.max_duration_sec / self.dt))
        self.reset_noise_scale = float(reset_noise_scale)

        # Resolve geom IDs for exact fall detection
        self._floor_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor"
        )
        if self._floor_geom_id < 0:
            raise ValueError("XML must contain a geom named 'floor'.")

        self._allowed_foot_geom_ids = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ALLOWED_FLOOR_GEOMS
        }
        if any(gid < 0 for gid in self._allowed_foot_geom_ids):
            raise ValueError(f"XML missing allowed foot geoms: {ALLOWED_FLOOR_GEOMS}")

        self._pelvis_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"
        )

        # Cache sensor slices from MuJoCo model
        self._sensor_slices = self._build_sensor_slices()

        # State tracking
        self._rng = np.random.default_rng(0)
        self._step_count = 0
        self._start_x = 0.0
        self._max_x = 0.0
        self._fell = False
        self._fall_reason: str | None = None

    def _build_sensor_slices(self) -> dict[str, slice]:
        slices: dict[str, slice] = {}
        for i in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            adr = int(self.model.sensor_adr[i])
            dim = int(self.model.sensor_dim[i])
            slices[name] = slice(adr, adr + dim)

        required = [
            "torso_pos",
            "torso_quat",
            "torso_vel",
            "torso_gyro",
            "torso_accel",
            "touch_foot_right",
            "touch_foot_left",
        ]
        for jname in ACTUATOR_JOINTS:
            required.append(f"jp_{jname}")
            required.append(f"jv_{jname}")

        missing = [r for r in required if r not in slices]
        if missing:
            raise ValueError(f"XML missing required sensors: {missing}")
        return slices

    def _get_obs(self) -> np.ndarray:
        sd = self.data.sensordata
        sl = self._sensor_slices

        torso_z = sd[sl["torso_pos"]][2:3]
        torso_quat = sd[sl["torso_quat"]]
        torso_vel = sd[sl["torso_vel"]]
        torso_gyro = sd[sl["torso_gyro"]]
        torso_accel = sd[sl["torso_accel"]]

        jpos = np.array(
            [sd[sl[f"jp_{j}"]][0] for jname in ACTUATOR_JOINTS for j in (jname,)],
            dtype=OBS_DTYPE,
        )
        jvel = np.array(
            [sd[sl[f"jv_{j}"]][0] for jname in ACTUATOR_JOINTS for j in (jname,)],
            dtype=OBS_DTYPE,
        )

        touch_r = np.tanh(sd[sl["touch_foot_right"]][0] / 500.0)
        touch_l = np.tanh(sd[sl["touch_foot_left"]][0] / 500.0)
        foot_touch = np.array([touch_r, touch_l], dtype=OBS_DTYPE)

        obs = np.concatenate(
            [
                torso_z,
                torso_quat,
                torso_vel,
                torso_gyro,
                torso_accel,
                jpos,
                jvel,
                foot_touch,
            ]
        ).astype(OBS_DTYPE, copy=False)

        assert obs.shape == (OBS_DIM,), f"Expected obs dim {OBS_DIM}, got {obs.shape}"
        return obs

    def _check_fall(self) -> tuple[bool, str | None]:
        """Return (fell, reason) if any non-foot geom touches the floor."""
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self._floor_geom_id:
                other = g2
            elif g2 == self._floor_geom_id:
                other = g1
            else:
                continue

            if other not in self._allowed_foot_geom_ids:
                geom_name = (
                    mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other)
                    or f"geom_{other}"
                )
                return True, f"Non-foot geom '{geom_name}' touched the floor"

        return False, None

    def _current_x(self) -> float:
        return float(self.data.xpos[self._pelvis_body_id, 0])

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)

        if self.reset_noise_scale > 0.0:
            c = self.reset_noise_scale
            self.data.qpos[:] = self.model.qpos0 + self._rng.uniform(
                -c, c, size=self.model.nq
            )
            self.data.qvel[:] = self._rng.uniform(-c, c, size=self.model.nv)

        mujoco.mj_forward(self.model, self.data)

        self._step_count = 0
        self._start_x = self._current_x()
        self._max_x = self._start_x
        self._fell = False
        self._fall_reason = None

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        ctrl = validate_action(action)

        self.data.ctrl[:] = ctrl

        fell = False
        fall_reason: str | None = None
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            fell, fall_reason = self._check_fall()
            if fell:
                break

        self._step_count += 1
        x_after = self._current_x()
        if x_after > self._max_x:
            self._max_x = x_after

        if fell:
            self._fell = True
            self._fall_reason = fall_reason

        obs = self._get_obs()
        reward = 0.0

        terminated = bool(fell)
        truncated = (not terminated) and (self._step_count >= self.max_steps)

        info = self._get_info()
        return obs, float(reward), terminated, truncated, info

    def _get_info(self) -> dict[str, Any]:
        cur_x = self._current_x()
        torso_z = float(self.data.sensordata[self._sensor_slices["torso_pos"]][2])
        return {
            "step": self._step_count,
            "time": self._step_count * self.dt,
            "distance_x": cur_x - self._start_x,
            "max_x": self._max_x - self._start_x,
            "torso_z": torso_z,
            "fell": self._fell,
            "fall_reason": self._fall_reason,
        }
