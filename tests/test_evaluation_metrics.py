"""Physical evaluation metrics and repeatable elbow reset/termination behavior."""

import contextlib
import io
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from evaluation import evaluate_controller, summarize_evaluation, terminal_metrics, summarize_training
from test_evaluation import InferencePolicy


class MetricEnv(gym.Env):
    def reset(self, *, seed=None, options=None):
        self.reason = options["reason"]
        self.steps = 0
        return np.zeros(2), {}

    def step(self, action):
        self.steps += 1
        done = self.steps == 2
        reason = self.reason if done else None
        return np.zeros(2), float(self.steps), reason in ("success", "joint_limit"), reason == "timeout", {
            "angleRad": 0.75, "targetAngleRad": 1.0,
            "angularVelocityRadPerSec": -0.2, "elapsedTimeSeconds": self.steps * 0.01,
            "terminationReason": reason, "isWon": reason == "success",
        }


class DistortingNormalizer:
    def normalize(self, observation, update=True):
        assert not update
        observation[:] = 999
        return observation


class EvaluationMetricsTest(unittest.TestCase):
    def test_training_progress_uses_physical_errors_and_actual_episode_count(self):
        info = {"angleRad": 0.75, "targetAngleRad": 1.0, "angularVelocityRadPerSec": -0.2}
        history = [{"isWon": False, **terminal_metrics(info, truncated=True)},
                   {"isWon": True, **terminal_metrics({**info, "terminationReason": "success"})}]
        summary = summarize_training(history)
        self.assertEqual(summary["successRatePercent"], 50)
        self.assertEqual(summary["timeoutRatePercent"], 50)
        self.assertEqual(summary["meanFinalAngularErrorRad"], 0.25)
        self.assertEqual(summary["meanFinalAngularSpeedRadPerSec"], 0.2)
        self.assertIsNone(terminal_metrics({})["finalAngularErrorRad"])

    def test_standard_deviations_and_successful_completion_count(self):
        records = [
            {"return": reward, "completionTimeSeconds": completion,
             "finalAngularErrorRad": 0.1, "finalAngularSpeedRadPerSec": 0.2,
             "success": completion is not None,
             "terminationReason": "success" if completion is not None else "timeout"}
            for reward, completion in ((1, 0.01), (3, 0.03), (5, None))
        ]
        summary = summarize_evaluation(records)
        self.assertEqual(summary["numSuccesses"], 2)
        self.assertEqual(summary["meanReturn"], 3)
        self.assertAlmostEqual(summary["stdReturn"], np.sqrt(8 / 3))
        self.assertAlmostEqual(summary["meanCompletionTimeSeconds"], 0.02)
        self.assertAlmostEqual(summary["stdCompletionTimeSeconds"], 0.01)
        self.assertIsNone(summarize_evaluation(records[-1:])["stdCompletionTimeSeconds"])

    def test_metrics_use_physical_info_and_all_episode_denominator(self):
        records = evaluate_controller(
            InferencePolicy(), MetricEnv,
            [{"options": {"reason": reason}} for reason in ("success", "timeout", "joint_limit")],
            5, normalizer=DistortingNormalizer(),
        )
        summary = summarize_evaluation(records)
        self.assertAlmostEqual(summary["successRatePercent"], 100 / 3)
        self.assertEqual(summary["meanReturn"], 3)
        self.assertEqual(summary["meanCompletionTimeSeconds"], 0.02)
        self.assertEqual(summary["meanFinalAngularErrorRad"], 0.25)
        self.assertAlmostEqual(summary["meanFinalAngularSpeedRadPerSec"], 0.2)
        self.assertEqual(summary["failureBreakdown"], {"timeouts": 1, "jointLimitViolations": 1})
        self.assertEqual([r["completionTimeSeconds"] for r in records], [0.02, None, None])
        for record in records:
            self.assertEqual(record["finalAngularErrorRad"], 0.25)
            self.assertEqual(record["finalAngularSpeedRadPerSec"], 0.2)
            np.testing.assert_array_equal(record["finalObservation"], [0, 0])

    def test_wrapper_and_evaluator_timeouts_and_success_at_time_limit(self):
        for reason, max_steps, wrapper_steps, expected in (
            (None, 1, 10, "timeout"), (None, 10, 1, "timeout"),
            ("success", 10, 2, "success"), ("joint_limit", 10, 2, "joint_limit"),
        ):
            with self.subTest(reason=reason, max_steps=max_steps, wrapper_steps=wrapper_steps):
                records = evaluate_controller(
                    InferencePolicy(), lambda: gym.wrappers.TimeLimit(MetricEnv(), wrapper_steps),
                    [{"options": {"reason": reason}}], max_steps,
                )
                row, = records
                self.assertEqual(row["terminationReason"], expected)
                self.assertEqual(row["info"]["terminationReason"], expected)
                self.assertEqual(row["success"], expected == "success")
                if expected != "success":
                    self.assertIsNone(summarize_evaluation(records)["meanCompletionTimeSeconds"])


WEIGHTS = {
    "distance": -0.1, "velocity": -0.1, "step": -0.1, "shaping": 1,
    "inRange": 1, "inRangeTheta": 1, "inRangeThetaDot": 0,
    "termination_success": 50, "termination_failure": 10, "truncation": 0,
}


def make_elbow(kind):
    if kind == "myo":
        from envs.myoElbow1D_hill.myoElbow1D_hill import myoElbow1D_hill, _resolved_model_path
        return myoElbow1D_hill(
            model_path=_resolved_model_path(), target=1.0,
            target_jnt_range={"r_elbow_flex": (1.0, 1.0)}, viz_site_targets=("wrist",),
            normalize_act=True, pose_thd=0.175, reset_type="random",
            activeTendons=["BRA", "TRIlat"], activationStep=0.01,
            suitableThetaRange=[0.9, 1.1], suitableOmegaRange=[-0.01, 0.01],
            rewardWeights=WEIGHTS.copy(),
        )
    from envs.hill2dArm.hill2dArm import hill2dArm
    return hill2dArm(
        initialConditions=[0.5, 0], target=1.0, targetOffset=0.1,
        rewardWeights=WEIGHTS.copy(), envParams={
            "thetaMin": 0, "thetaMax": 2.2, "omegaMin": -5, "omegaMax": 5,
            "suitableThetaRange": [0.9, 1.1], "suitableOmegaRange": [-0.01, 0.01],
            "maxStepNumber": 1000, "dt": 0.01, "activationUnit": 0.01, "forearmInertia": 0.02,
        },
    )


class ElbowStateTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_position_alone_does_not_earn_bonus_with_updated_config(self):
        import json
        from pathlib import Path

        config = json.loads((Path(__file__).resolve().parents[1] / "confExamples/elbow_snn_actor_ann_critic.json").read_text())
        env = make_elbow("myo")
        self.addCleanup(env.close)
        env.weights.update(config["env_options"]["rewardWeights"])
        env.reset(options={"initState": [1.0, 1.0]})
        calc = env._myoElbow1D_hill__calcRewards
        for _ in range(10):
            reward, terminated, _, won, _ = calc()
            self.assertAlmostEqual(reward, -0.1)
            self.assertFalse(won or terminated)
        env.reset(options={"initState": [1.0, 0.0]})
        for _ in range(9):
            reward, terminated, _, won, _ = calc()
            self.assertAlmostEqual(reward, 0.9)
            self.assertFalse(won or terminated)
        reward, terminated, _, won, _ = calc()
        self.assertAlmostEqual(reward, 50.9)
        self.assertTrue(won and terminated)

    def test_predefined_resets_repeat_after_different_history(self):
        for kind in ("hill", "myo"):
            with self.subTest(kind=kind):
                env = make_elbow(kind)
                self.addCleanup(env.close)
                initial = np.array([0.8, -0.15])
                options = {"initState": initial, "initialMuscleActivation": 0.2}
                obs, info = env.reset(seed=12, options=options)
                self.assertEqual(info["angleRad"], 0.8)
                self.assertEqual(info["angularVelocityRadPerSec"], -0.15)
                self.assertEqual(info["elapsedTimeSeconds"], 0)
                self.assertIsNone(info["terminationReason"])
                self.assertFalse(info["isWon"])
                if kind == "myo":
                    self.assertEqual(env.input_seed, 12)
                    for sim in (env.sim, env.sim_obsd):
                        np.testing.assert_array_equal(sim.data.qpos, [0.8])
                        np.testing.assert_array_equal(sim.data.qvel, [-0.15])
                        np.testing.assert_array_equal(sim.data.act, env.allTendonActivations)
                    self.assertEqual(np.count_nonzero(env.sim.data.act), 2)
                    np.testing.assert_allclose(obs[2:], [0.2, 0.2])
                    sensors = env.robot.get_sensor_from_cache()["default_robot"]
                    np.testing.assert_array_equal(sensors["qpos"], [0.8])
                else:
                    self.assertEqual(env.bicepsActivation, 0.2)
                    self.assertEqual(env.tricepsActivation, 0.2)
                first_step = env.step(4)
                np.testing.assert_array_equal(initial, [0.8, -0.15])
                env.reset(seed=99, options={"initState": [1.5, 0.3]})
                for _ in range(3):
                    env.step(0)
                repeated_obs, repeated_info = env.reset(seed=12, options=options)
                np.testing.assert_array_equal(repeated_obs, obs)
                self.assertEqual(repeated_info, info)
                repeated_step = env.step(4)
                np.testing.assert_allclose(first_step[0], repeated_step[0], rtol=0, atol=1e-12)
                self.assertAlmostEqual(first_step[1], repeated_step[1])
                if kind == "myo":
                    final = repeated_step[4]
                    self.assertEqual(final["angleRad"], env.sim.data.qpos[0])
                    self.assertEqual(final["angularVelocityRadPerSec"], env.sim.data.qvel[0])
                    self.assertAlmostEqual(final["elapsedTimeSeconds"], env.dt)
                    np.testing.assert_allclose(repeated_step[0][:2], env.targetArray - env.state)
                    self.assertAlmostEqual(final["velocityReward"], WEIGHTS["velocity"] * env.sim.data.qvel[0] ** 2)
                else:
                    self.assertEqual(repeated_step[4]["elapsedTimeSeconds"], env.envParams["dt"])
                env.reset(seed=12, options={"initState": [0.8, 0]})
                if kind == "myo":
                    np.testing.assert_array_equal(env.sim.data.act, np.zeros(6))
                else:
                    self.assertEqual(env.bicepsActivation, 0)
                    self.assertEqual(env.tricepsActivation, 0)

    def test_exclusive_outcome_priority(self):
        for kind in ("hill", "myo"):
            env = make_elbow(kind)
            self.addCleanup(env.close)
            for angle, velocity, expected in ((1.0, 0, "success"), (0, 0, "joint_limit"), (1.0, 1, "timeout")):
                with self.subTest(kind=kind, expected=expected):
                    env.reset(options={"initState": [angle, velocity]})
                    env._stepsInRange = env.targetStepsInRange
                    env._stepNum = 1
                    if kind == "myo":
                        env.maxStepNumber = 1
                        env.suitableThetaRange = [0, 2.2]
                    else:
                        env.envParams["maxStepNumber"] = 1
                        env.envParams["suitableThetaRange"] = [0, 2.2]
                    calc = getattr(env, f"_{type(env).__name__}__calcRewards")
                    _, terminated, truncated, won, _ = calc()
                    self.assertEqual(env._physical_info()["terminationReason"], expected)
                    self.assertEqual(won, expected == "success")
                    self.assertEqual(terminated, expected != "timeout")
                    self.assertEqual(truncated, expected == "timeout")
                    self.assertEqual(env.stepWiseParams["terminationReward_success"], 50 if won else 0)

    def test_success_requires_exactly_ten_consecutive_suitable_steps(self):
        for kind in ("hill", "myo"):
            with self.subTest(kind=kind):
                env = make_elbow(kind)
                self.addCleanup(env.close)
                env.reset(options={"initState": [1.0, 0.0]})
                calc = getattr(env, f"_{type(env).__name__}__calcRewards")
                for _ in range(5):
                    self.assertFalse(calc()[3])
                env.state[1] = 1.0  # One unsuitable velocity resets the hold counter.
                self.assertFalse(calc()[3])
                self.assertEqual(env._stepsInRange, 0)
                env.state[1] = 0
                for _ in range(9):
                    self.assertFalse(calc()[3])
                self.assertTrue(calc()[3])
                self.assertEqual(env._stepsInRange, 10)

    def test_myo_registration_uses_same_wrapper_and_environment_horizon(self):
        from envs.myoElbow1D_hill.myoElbow1D_hill import registerEnv, PoseEnvV0
        env_id = "myoElbow1D_hill"
        previous_spec = gym.envs.registry.get(env_id)
        if previous_spec is None:
            self.addCleanup(gym.envs.registry.pop, env_id, None)
        else:
            self.addCleanup(gym.envs.registry.__setitem__, env_id, previous_spec)
        for configured_horizon in (None, 3):
            with self.subTest(horizon=configured_horizon):
                options = {"target": 1.0, "activeTendons": ["BRA", "TRIlat"]}
                if configured_horizon is not None:
                    options["maxStepNumber"] = configured_horizon
                registerEnv(**options)
                env = gym.make(env_id, target=1.0, activationStep=0.01,
                               suitableThetaRange=[0.9, 1.1], suitableOmegaRange=[-0.01, 0.01],
                               rewardWeights=WEIGHTS.copy())
                self.addCleanup(env.close)
                horizon = configured_horizon or 1000
                self.assertEqual(env.spec.max_episode_steps, horizon)
                self.assertEqual(env.unwrapped.maxStepNumber, horizon)
                env.reset(options={"initState": [0.8, 0]})
                # Hold physics fixed outside the target so only the time limit can end it.
                with patch.object(PoseEnvV0, "step", return_value=(None, 0, False, False, {})):
                    for _ in range(horizon - 1):
                        _, _, terminated, truncated, _ = env.step(4)
                        self.assertFalse(terminated or truncated)
                    _, _, terminated, truncated, info = env.step(4)
                self.assertFalse(terminated)
                self.assertTrue(truncated)
                self.assertEqual(info["terminationReason"], "timeout")


if __name__ == "__main__":
    unittest.main()
