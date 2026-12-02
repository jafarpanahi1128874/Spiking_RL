"""Inference-only rollouts shared by discrete PPO and DDQN controllers."""

import copy
import json
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch


class PeriodicEvaluation:
    """Evaluate at completed-episode boundaries, by steps or legacy episode counts."""

    def __init__(self, options, training_env, env_options, output_dir=None):
        self.options = copy.deepcopy(options)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.last_episode = 0
        self.last_training_timesteps = None
        self.best_success_rate = None
        self.best_improved = False
        self.latest_result = None
        if not self.options:
            return
        from evaluation_report import validate_target

        validate_target(self.options.get("successThresholdPercent", 95.0),
                        self.options.get("consecutiveEvaluations", 3))
        intervals = [key for key in ("intervalTimesteps", "intervalEpisodes") if key in self.options]
        if len(intervals) != 1:
            raise ValueError("Specify exactly one evaluation interval: intervalTimesteps or intervalEpisodes")
        for name in (*intervals, "numEpisodes", "maxNumTimeSteps"):
            value = self.options[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"evaluation.{name} must be a positive integer")
        if len(self.options["initialAnglesRad"]) != self.options["numEpisodes"]:
            raise ValueError("evaluation.initialAnglesRad must contain numEpisodes angles")
        activation = self.options.get("initialMuscleActivation", 0.0)
        if not np.isfinite(activation) or not 0 <= activation <= 1:
            raise ValueError("evaluation.initialMuscleActivation must be between 0 and 1")
        velocity = self.options.get("initialVelocityRadPerSec", 0.0)
        if not np.isfinite(velocity) or not np.isfinite(self.options["initialAnglesRad"]).all():
            raise ValueError("Evaluation angles and velocity must be finite")
        self.reset_cases = [
            {"options": {"initState": [angle, velocity], "initialMuscleActivation": activation}}
            for angle in self.options["initialAnglesRad"]
        ]
        # Gym specs retain the original constructor arguments and wrapper limits.
        self.env_spec = copy.deepcopy(getattr(training_env, "spec", None))
        self.env_class = type(training_env)
        self.env_options = copy.deepcopy({
            key: value for key, value in env_options.items() if key != "obsNormalizer"
        })

    def is_due(self, completed_episodes, training_timesteps=None, *, final=False):
        if not self.options:
            return False
        if (final and self.options.get("evaluateAtEnd", False)
                and training_timesteps is not None and training_timesteps > 0
                and training_timesteps != self.last_training_timesteps):
            return True
        if "intervalTimesteps" in self.options:
            interval = self.options["intervalTimesteps"]
            return (training_timesteps is not None and training_timesteps > 0
                    and training_timesteps // interval > (self.last_training_timesteps or 0) // interval)
        return completed_episodes > self.last_episode and completed_episodes % self.options["intervalEpisodes"] == 0

    def state_dict(self):
        return {"lastEpisode": self.last_episode,
                "lastTrainingTimesteps": self.last_training_timesteps,
                "bestSuccessRatePercent": self.best_success_rate}

    def load_state_dict(self, state):
        # The loaded checkpoint is authoritative; result files may be ahead of it.
        self.last_episode = state.get("lastEpisode", 0)
        self.last_training_timesteps = state.get("lastTrainingTimesteps")
        self.best_success_rate = state.get("bestSuccessRatePercent")
        self.best_improved = False

    def _make_env(self):
        if self.env_spec is not None:
            return gym.make(copy.deepcopy(self.env_spec))
        return self.env_class(**copy.deepcopy(self.env_options))

    def run_if_due(self, completed_episodes, network, normalizer=None, *, training_timesteps=None, final=False):
        self.best_improved = False
        if not self.is_due(completed_episodes, training_timesteps, final=final):
            return
        print(f"Evaluating after {completed_episodes} training episodes...")
        records = evaluate_controller(
            network, self._make_env, self.reset_cases, self.options["maxNumTimeSteps"],
            normalizer=normalizer,
        )
        self.latest_result = {
            "trainingEpisode": completed_episodes,
            "trainingTimesteps": int(training_timesteps) if training_timesteps is not None else None,
            "evaluationOptions": copy.deepcopy(self.options),
            "episodes": records,
            "summary": summarize_evaluation(records),
        }
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.output_dir / f"episode_{completed_episodes:08d}.json"
            temporary = path.with_suffix(".json.tmp")
            try:
                with temporary.open("w") as stream:
                    json.dump(self.latest_result, stream, indent=2, allow_nan=False,
                              default=lambda value: value.tolist() if isinstance(value, np.ndarray) else value.item())
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        self.last_episode = completed_episodes
        self.last_training_timesteps = int(training_timesteps) if training_timesteps is not None else None
        rate = self.latest_result["summary"]["successRatePercent"]
        if rate is not None and (self.best_success_rate is None or rate > self.best_success_rate):
            self.best_success_rate = rate
            self.best_improved = True
        print(f"Evaluation complete: {len(records)} episodes.")
        return self.latest_result


def summarize_evaluation(records):
    """Aggregate all episodes; completion times include successful episodes only."""
    def statistic(field, operation):
        values = [row[field] for row in records if row[field] is not None]
        return float(operation(values)) if values else None

    summary = {
        "numEpisodes": len(records),
        "numSuccesses": sum(row["success"] for row in records),
        "successRatePercent": (
            100.0 * sum(row["success"] for row in records) / len(records) if records else None
        ),
        "timeoutRatePercent": (
            100.0 * sum(row["terminationReason"] == "timeout" for row in records) / len(records)
            if records else None
        ),
        "failureBreakdown": {
            "timeouts": sum(row["terminationReason"] == "timeout" for row in records),
            "jointLimitViolations": sum(row["terminationReason"] == "joint_limit" for row in records),
        },
    }
    for field in ("return", "completionTimeSeconds", "finalAngularErrorRad", "finalAngularSpeedRadPerSec"):
        suffix = field[0].upper() + field[1:]
        summary["mean" + suffix] = statistic(field, np.mean)
        summary["std" + suffix] = statistic(field, np.std)  # Population standard deviation.
    return summary


def terminal_metrics(info, *, truncated=False):
    """Physical terminal measurements, independent of normalized observations."""
    angle, target = info.get("angleRad"), info.get("targetAngleRad")
    velocity = info.get("angularVelocityRadPerSec")
    return {
        "terminationReason": info.get("terminationReason") or ("timeout" if truncated else None),
        "finalAngularErrorRad": abs(float(target) - float(angle)) if target is not None and angle is not None else None,
        "finalAngularSpeedRadPerSec": abs(float(velocity)) if velocity is not None else None,
    }


def summarize_training(history):
    """Rolling success, timeouts and physical errors for lightweight progress files."""
    summary = {
        "successRatePercent": 100.0 * sum(bool(row["isWon"]) for row in history) / len(history),
        "timeoutRatePercent": 100.0 * sum(row.get("terminationReason") == "timeout" for row in history) / len(history),
    }
    for field in ("finalAngularErrorRad", "finalAngularSpeedRadPerSec"):
        values = [row[field] for row in history if row.get(field) is not None]
        summary["mean" + field[0].upper() + field[1:]] = float(np.mean(values)) if values else None
    return summary


def evaluate_controller(network, make_env, reset_cases, max_steps, *, normalizer=None, seed=0):
    """Run fixed evaluation cases without changing the training controller.

    ``make_env`` must create a fresh environment with the training environment's
    dynamics, rewards and termination rules. Each entry in ``reset_cases`` is a
    dictionary of keyword arguments for that environment's reset(), e.g.
    {"initState": [angle, velocity]} for an unwrapped elbow environment, or
    {"options": ...} when its wrappers and reset implementation support it.
    Pass the 100 predefined cases from the evaluation configuration here.

    The network returns (action scores, debug info), as both repository policy
    architectures do. Scores are PPO logits or DDQN Q-values; actions are greedy.
    A normalizer, if supplied, must support normalize(observation, update=False).
    Physical metrics come from info, independently of policy normalization.
    Environments without physical metadata report None for those measurements.
    Returns per-episode rollout records; scheduling and persistence are separate.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    reset_cases = list(reset_cases)
    if not reset_cases:
        raise ValueError("At least one evaluation reset case is required")

    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    mps_rng = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    try:
        # fork_rng restores CPU and CUDA generators, including on exceptions.
        with torch.random.fork_rng(), torch.no_grad():
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

            # SNN membrane buffers can retain a training graph. Detach only the
            # copies so deepcopy works without disturbing that graph or state.
            memo = {id(buffer): buffer.detach().clone() for buffer in network.buffers()}
            policy = copy.deepcopy(network, memo).eval()
            frozen_normalizer = copy.deepcopy(normalizer)
            parameter = next(policy.parameters())
            records = []
            env = None
            try:
                env = make_env()
                for episode, case in enumerate(reset_cases):
                    reset_kwargs = copy.deepcopy(case)
                    reset_kwargs.setdefault("seed", seed + episode)
                    observation, info = env.reset(**reset_kwargs)
                    initial_observation = np.array(observation, copy=True)
                    initial_state = (
                        [info["angleRad"], info["angularVelocityRadPerSec"]]
                        if "angleRad" in info and "angularVelocityRadPerSec" in info else
                        copy.deepcopy(reset_kwargs.get("options", {}).get("initState", reset_kwargs.get("initState")))
                    )
                    episode_return = 0.0
                    for step in range(1, max_steps + 1):
                        policy_observation = np.array(observation, copy=True)
                        if frozen_normalizer is not None:
                            policy_observation = frozen_normalizer.normalize(
                                policy_observation, update=False
                            )
                        inputs = torch.as_tensor(
                            policy_observation, device=parameter.device, dtype=parameter.dtype
                        ).unsqueeze(0)
                        scores, _ = policy(inputs)
                        action = int(scores.argmax(dim=-1).item())
                        observation, reward, terminated, truncated, info = env.step(action)
                        episode_return += float(reward)
                        if terminated or truncated:
                            break

                    step_limit_reached = not (terminated or truncated) and step == max_steps
                    terminal_info = copy.deepcopy(info)
                    reason = terminal_info.get("terminationReason")
                    # Joint limits take priority over success, then any time limit.
                    if reason != "joint_limit":
                        if terminated and terminal_info.get("isWon", False):
                            reason = "success"
                        elif truncated or step_limit_reached:
                            reason = "timeout"
                    success = reason == "success"
                    terminal_info.update(terminationReason=reason, isWon=success)
                    elapsed = terminal_info.get("elapsedTimeSeconds")
                    angle = terminal_info.get("angleRad")
                    target = terminal_info.get("targetAngleRad")
                    velocity = terminal_info.get("angularVelocityRadPerSec")
                    records.append({
                        "episode": episode + 1,
                        "seed": reset_kwargs["seed"],
                        "initialState": initial_state,
                        "initialAngleRad": float(initial_state[0]) if initial_state is not None else None,
                        "initialObservation": initial_observation,
                        "return": episode_return,
                        "timesteps": step,
                        "terminated": bool(terminated),
                        "truncated": bool(truncated or step_limit_reached),
                        "stepLimitReached": step_limit_reached,
                        "finalObservation": np.array(observation, copy=True),
                        "info": terminal_info,
                        "success": success,
                        "terminationReason": reason,
                        "elapsedTimeSeconds": elapsed,
                        "completionTimeSeconds": elapsed if success else None,
                        "finalAngularErrorRad": (
                            abs(float(target) - float(angle))
                            if target is not None and angle is not None else None
                        ),
                        "finalAngularSpeedRadPerSec": abs(float(velocity)) if velocity is not None else None,
                    })
            finally:
                if env is not None:
                    env.close()
            return records
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        if mps_rng is not None:
            torch.mps.set_rng_state(mps_rng)
