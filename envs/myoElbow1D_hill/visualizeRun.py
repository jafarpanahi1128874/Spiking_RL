"""Replay a saved episode with automatic headed/headless rendering.

Examples:
    python envs/myoElbow1D_hill/visualizeRun.py
    python envs/myoElbow1D_hill/visualizeRun.py --headless
    python envs/myoElbow1D_hill/visualizeRun.py --headless --backend osmesa

Headless Linux rendering requires working EGL drivers or Mesa's OSMesa library.
"""

if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from bootstrap import ensure_dependencies
    ensure_dependencies(__file__)

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import pickle
import subprocess
import sys


def probe_python(code, environ):
    """Probe native graphics in a child process: GLFW can terminate Python."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code], env=environ,
            capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired:
        return False, "graphics initialization timed out"
    return result.returncode == 0, result.stderr.strip()


def backend_environment(backend):
    environ = os.environ.copy()
    environ["MUJOCO_GL"] = backend
    if backend in ("egl", "osmesa"):
        environ["PYOPENGL_PLATFORM"] = backend
    else:
        environ.pop("PYOPENGL_PLATFORM", None)
    return environ


def configure_rendering(args):
    """Select graphics before importing MuJoCo, MyoSuite, or PyOpenGL."""
    show_viewer = False
    if not args.headless:
        # The usual Linux GLFW build needs X11 (including XWayland's DISPLAY).
        has_display = sys.platform != "linux" or bool(os.environ.get("DISPLAY"))
        if has_display:
            show_viewer, _ = probe_python(
                "import glfw; ok = glfw.init(); glfw.terminate(); "
                "raise SystemExit(0 if ok else 1)", os.environ.copy(),
            )
        if args.headed and not show_viewer:
            raise RuntimeError("No usable GLFW display. Use --headless on this system.")

    requested = args.backend or os.environ.get("MUJOCO_GL")
    if requested:
        candidates = [requested.lower()]
    elif show_viewer or sys.platform != "linux":
        candidates = ["glfw"]
    else:
        candidates = ["egl", "osmesa"]

    errors = []
    for backend in candidates:
        environ = backend_environment(backend)
        ok, error = probe_python(
            "import mujoco\n"
            "model = mujoco.MjModel.from_xml_string('<mujoco/>')\n"
            "data = mujoco.MjData(model)\n"
            "with mujoco.Renderer(model, height=16, width=16) as renderer:\n"
            "    renderer.update_scene(data)\n"
            "    renderer.render()\n", environ,
        )
        if ok:
            os.environ["MUJOCO_GL"] = backend
            if "PYOPENGL_PLATFORM" in environ:
                os.environ["PYOPENGL_PLATFORM"] = environ["PYOPENGL_PLATFORM"]
            else:
                os.environ.pop("PYOPENGL_PLATFORM", None)
            print(f"Rendering: {'headed' if show_viewer else 'headless'} ({backend})")
            return show_viewer
        errors.append(f"{backend}: {error or 'graphics process exited unsuccessfully'}")
    raise RuntimeError(
        "Cannot initialize off-screen rendering. On headless Linux, install/configure "
        "EGL drivers or Mesa OSMesa. Select a backend with --backend egl or "
        "--backend osmesa (also overrides MUJOCO_GL).\n" + "\n".join(errors)
    )


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="Save files without a viewer.")
    mode.add_argument("--headed", action="store_true", help="Require an interactive viewer.")
    parser.add_argument("--backend", choices=("glfw", "egl", "osmesa"))
    parser.add_argument("--run-number", type=int, default=1)
    parser.add_argument("--episode-index", type=int, default=2,
                        help="Zero-based index in the saved episode histories.")
    parser.add_argument("--checkpoint", type=Path, help="Override the model checkpoint path.")
    parser.add_argument("--output-dir", type=Path, default=script_dir / "dump")
    return parser.parse_args()


def main():
    args = parse_args()
    show_viewer = configure_rendering(args)

    # These imports must follow graphics backend selection.
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use("Agg")  # Plots are saved to files in both modes.
    import matplotlib.pyplot as plt
    import mujoco
    from myosuite.utils import gym
    import numpy as np
    import pandas as pd
    from PIL import Image
    import torch
    from myoElbow1D_hill import registerEnv

    run_dir = Path(__file__).resolve().parents[2] / "runs_data" / str(args.run_number)
    checkpoint = args.checkpoint or run_dir / "SNN_PPO_0.003_0.2_10_0.99_1_maxSeed_10000.pth"
    with (run_dir / "actions.pkl").open("rb") as file:
        loaded_data = pickle.load(file)
    main_file = torch.load(checkpoint, map_location="cpu", weights_only=False)
    run_data = loaded_data[args.episode_index]
    extended_run_data = main_file["train_history"][args.episode_index]
    print("Run Data:", run_data)
    for label, key in (("Episode", "episode"), ("Won", "isWon"), ("State", "state"),
                    ("Timesteps", "timesteps"), ("Points", "points")):
        print(f"{label}:", extended_run_data[key])

    kwargs = {
        "target": 1.74533,
        "suitableThetaRange": [1.6580635, 1.8325965],
        "suitableOmegaRange": [-0.01, 0.01],
        "activeTendons": ["BRA", "TRIlat"],
        "rewardWeights": {
            "shaping": 1, "distance": -0.1, "velocity": -0.1, "step": -0.1,
            "inRange": 1, "inRangeTheta": 1, "inRangeThetaDot": 0,
            "termination_success": 50, "termination_failure": 10, "truncation": 0,
        },
        "activationStep": 0.01,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    registerEnv(**kwargs)
    with ExitStack() as resources:
        env = gym.make("myoElbow1D_hill", **kwargs)
        resources.callback(env.close)
        obs, _ = env.reset(seed=run_data["seed"])
        base_env = env.unwrapped
        sim = base_env.sim
        sim.forward()
        print("Seed:", run_data["seed"])
        print("State:", base_env.state)
        print("Observations:", base_env.get_obs_dict(sim))
        (args.output_dir / "model.xml").write_text(sim.model.get_xml())

        # A standalone camera works without creating any window.
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(sim.model.ptr, cam)
        cam.azimuth = 0
        cam.elevation = 0
        cam.distance = 1.5
        cam.lookat[:] = (0.0, -0.14, 1.2)

        muscle_names = [sim.model.id2name(i, "actuator") for i in range(sim.model.nu)]
        print("Action space:")
        for i, name in enumerate(muscle_names):
            print(f"  Index {i}: {name}")
        for i in range(min(4, sim.model.ngeom)):
            sim.model.geom(i).rgba[3] = 0.0

        viewer = None
        if show_viewer:
            from mujoco import viewer as mj_viewer
            viewer = resources.enter_context(mj_viewer.launch_passive(sim.model.ptr, sim.data.ptr))
            with viewer.lock():
                viewer.cam.azimuth = cam.azimuth
                viewer.cam.elevation = cam.elevation
                viewer.cam.distance = cam.distance
                viewer.cam.lookat[:] = cam.lookat
            viewer.sync()

        # MyoSuite caches its renderer's initial dimensions; use one size throughout.
        renderer = sim.renderer
        first_frame = renderer.render_offscreen(width=640, height=480, camera_id=cam)
        resources.callback(renderer._renderer.close)
        Image.fromarray(first_frame).save(args.output_dir / "plt_starting_position.png")

        def observation_row(observation):
            values = base_env.get_obs_dict(sim)
            return [sim.data.time, *values["qpos"], *values["qvel"], *values["act"], *observation]

        rows = [observation_row(obs)]
        frames = []
        rewards = []
        for action in run_data["actions"]:
            # Closing the viewer does not interrupt file generation.
            if viewer is not None and viewer.is_running():
                with viewer.lock():
                    obs, reward, terminated, truncated, info = env.step(action)
                viewer.sync()
            else:
                obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            rows.append(observation_row(obs))
            frames.append(renderer.render_offscreen(width=640, height=480, camera_id=cam))

        print("Episode reward:", np.sum(rewards))
        imageio.mimsave(args.output_dir / "plt_simulation.gif", frames or [first_frame], duration=1000 / 30, loop=0)

    # Accommodate both older two-value observations and current activation inputs.
    observation_columns = ["thetaError", "omegaError"] + [
        f"activationCommand_{i}" for i in range(len(obs) - 2)
    ]
    df = pd.DataFrame(rows, columns=["time", "theta", "omega", *muscle_names, *observation_columns])
    for column, title in (("theta", "Theta"), ("omega", "Omega")):
        fig, ax = plt.subplots()
        ax.plot(df.time, df[column])
        ax.set_title(title)
        fig.savefig(args.output_dir / f"plt_{title}_time.png")
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for ax, name in zip(axes, muscle_names):
        ax.plot(df.time, df[name])
        ax.set_title(name)
        ax.grid(True)
        ax.set_ylim([-1, 1])
    for ax in axes[len(muscle_names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(args.output_dir / "plot_muscle_activations.png")
    plt.close(fig)
    print(f"Saved visualization to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()



