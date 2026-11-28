"""Official Competition Evaluator for the 120-second MuJoCo Humanoid Run."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from competition_env import (
    ACT_DIM,
    EpisodeResult,
    HumanoidCompetitionEnv,
    MAX_DURATION_SEC,
    OBS_DIM,
    Policy,
)

DEFAULT_ATTEMPTS = 10


class NpzMLPModel:
    """Compatible MLP loader for standard .npz weight files.

    Expected keys:
      - w0, b0, w1, b1, ..., w{L-1}, b{L-1}
      - optional `activation`: "tanh" (default) or "relu" for hidden layers.
        Output layer always uses tanh to stay in [-1, 1].
    """

    def __init__(self, path: Path) -> None:
        self.name = path.stem
        data = np.load(path, allow_pickle=False)
        self.weights: list[tuple[np.ndarray, np.ndarray]] = []
        idx = 0
        while f"w{idx}" in data and f"b{idx}" in data:
            w = np.asarray(data[f"w{idx}"], dtype=np.float32)
            b = np.asarray(data[f"b{idx}"], dtype=np.float32)
            self.weights.append((w, b))
            idx += 1

        if not self.weights:
            raise ValueError(
                f"{path} must contain weights w0, b0, w1, b1, ... (at least 1 layer)."
            )
        if self.weights[0][0].shape[0] != OBS_DIM:
            raise ValueError(
                f"{path} input dim {self.weights[0][0].shape[0]} != {OBS_DIM}."
            )
        if self.weights[-1][0].shape[1] != ACT_DIM:
            raise ValueError(
                f"{path} output dim {self.weights[-1][0].shape[1]} != {ACT_DIM}."
            )

        act_name = str(data["activation"].item()) if "activation" in data else "tanh"
        if act_name not in ("tanh", "relu"):
            raise ValueError(f"Unsupported activation '{act_name}' in {path}.")
        self.activation = act_name

    def reset(self) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float32)
        for i, (w, b) in enumerate(self.weights):
            x = x @ w + b
            if i < len(self.weights) - 1:
                x = np.tanh(x) if self.activation == "tanh" else np.maximum(0.0, x)
            else:
                x = np.tanh(x)
        return x.astype(np.float32)


def load_model_from_file(path: Path) -> Policy:
    """Load a compatible participant MLP model from .npz or .py."""
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    if path.suffix.lower() == ".npz":
        return NpzMLPModel(path)

    spec = importlib.util.spec_from_file_location(f"participant_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec from {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    if hasattr(module, "create_model"):
        model = module.create_model()
    elif hasattr(module, "create_policy"):
        model = module.create_policy()
    elif hasattr(module, "MLPModel"):
        model = module.MLPModel()
    elif hasattr(module, "MLPPolicy"):
        model = module.MLPPolicy()
    else:
        raise AttributeError(
            f"{path} must define `create_model()`, `MLPModel`, or `MLPPolicy`."
        )

    if not hasattr(model, "act"):
        raise TypeError(f"Loaded model from {path} does not implement `.act(obs)`.")
    if not hasattr(model, "name"):
        model.name = path.stem
    return model


def evaluate_once(
    model: Policy,
    *,
    max_seconds: float = MAX_DURATION_SEC,
    seed: int = 0,
    render: bool = False,
    render_speed: float = 1.0,
) -> EpisodeResult:
    """Run a single competition attempt and return standardized EpisodeResult."""
    env = HumanoidCompetitionEnv(max_duration_sec=max_seconds, reset_noise_scale=0.005)
    obs, info = env.reset(seed=seed)

    if hasattr(model, "reset"):
        model.reset()

    wall_start = time.perf_counter()
    terminated = False
    truncated = False

    if render:
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env._pelvis_body_id
            viewer.cam.distance = 3.5
            viewer.cam.elevation = -15.0
            viewer.cam.azimuth = 120.0
            viewer.sync()
            while viewer.is_running() and not (terminated or truncated):
                step_start = time.perf_counter()
                action = model.act(obs)
                obs, _, terminated, truncated, info = env.step(action)
                viewer.sync()

                target_dt = env.dt / max(render_speed, 1e-3)
                elapsed = time.perf_counter() - step_start
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
    else:
        while not (terminated or truncated):
            action = model.act(obs)
            obs, _, terminated, truncated, info = env.step(action)

    wall_time = time.perf_counter() - wall_start
    survived = float(info["time"])
    dist_x = float(info["distance_x"])
    fell = bool(info["fell"])
    official_score = dist_x if not fell else 0.0
    avg_speed = dist_x / survived if survived > 0 else 0.0

    return EpisodeResult(
        policy_name=getattr(model, "name", "unknown"),
        distance_x=dist_x,
        survived_sec=survived,
        steps=int(info["step"]),
        fell=fell,
        fall_reason=info["fall_reason"],
        official_score=official_score,
        avg_speed_x=avg_speed,
        max_x=float(info["max_x"]),
        wall_time_sec=wall_time,
    )


def evaluate_model(
    model: Policy,
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    max_seconds: float = MAX_DURATION_SEC,
    seed: int = 0,
    render: bool = False,
    render_speed: float = 1.0,
) -> list[EpisodeResult]:
    """Run N attempts for a model (10 by default)."""
    results: list[EpisodeResult] = []
    for i in range(attempts):
        res = evaluate_once(
            model,
            max_seconds=max_seconds,
            seed=seed + i,
            render=render and (i == 0),
            render_speed=render_speed,
        )
        results.append(res)
    return results


def print_leaderboard(all_runs: dict[str, list[EpisodeResult]]) -> None:
    summaries = []
    for name, runs in all_runs.items():
        best = max(
            runs,
            key=lambda r: (not r.fell, r.official_score, r.survived_sec, r.distance_x),
        )
        finished_count = sum(1 for r in runs if not r.fell)
        summaries.append((name, best, finished_count, len(runs)))

    summaries.sort(
        key=lambda item: (
            item[2] > 0,
            item[1].official_score,
            item[1].survived_sec,
            item[1].distance_x,
        ),
        reverse=True,
    )

    print("\n" + "=" * 96)
    print(
        f"{'Rank':<5} {'Model':<22} {'Finish':<8} {'Best Score':<12} "
        f"{'Best DistX':<12} {'Time (s)':<10} {'Avg v_x':<8}"
    )
    print("-" * 96)
    for idx, (name, best, fin, total) in enumerate(summaries, start=1):
        fin_str = f"{fin}/{total}"
        print(
            f"{idx:<5} {name:<22} {fin_str:<8} {best.official_score:<12.3f} "
            f"{best.distance_x:<12.3f} {best.survived_sec:<10.2f} {best.avg_speed_x:<8.3f}"
        )
        if best.fell and best.fall_reason:
            print(f"      -> Last/best attempt fall: {best.fall_reason}")
    print("=" * 96 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate participant MLP models in the 120s MuJoCo Humanoid Competition."
    )
    parser.add_argument(
        "models",
        nargs="*",
        type=Path,
        help="Path(s) to participant .npz or .py model files.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all .npz and .py models in participants/.",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=DEFAULT_ATTEMPTS,
        help=f"Number of attempts per model (default: {DEFAULT_ATTEMPTS}).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=MAX_DURATION_SEC,
        help=f"Attempt duration in seconds (default: {MAX_DURATION_SEC}).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base RNG seed.")
    parser.add_argument("--render", action="store_true", help="Open MuJoCo 3D viewer on attempt 1.")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier when --render is enabled.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save JSON evaluation results.",
    )

    args = parser.parse_args()
    targets: list[Path] = list(args.models)
    if args.all:
        pdir = Path(__file__).resolve().parent / "participants"
        targets.extend(
            sorted(
                p
                for p in pdir.iterdir()
                if p.suffix.lower() in (".npz", ".py") and not p.name.startswith("_")
            )
        )

    if not targets:
        parser.error("Provide at least one model path or pass --all.")

    print(
        f"MuJoCo Humanoid Competition | OBS_DIM={OBS_DIM}, ACT_DIM={ACT_DIM}, "
        f"Duration={args.max_seconds:.1f}s, Attempts={args.attempts}"
    )

    all_runs: dict[str, list[EpisodeResult]] = {}
    for path in targets:
        model = load_model_from_file(path)
        runs = evaluate_model(
            model,
            attempts=args.attempts,
            max_seconds=args.max_seconds,
            seed=args.seed,
            render=args.render,
            render_speed=args.speed,
        )
        all_runs[getattr(model, "name", path.stem)] = runs

    print_leaderboard(all_runs)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            name: [asdict(r) for r in runs] for name, runs in all_runs.items()
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved results to {args.json_out}")


if __name__ == "__main__":
    main()
