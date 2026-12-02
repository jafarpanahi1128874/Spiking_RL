"""Exercise evaluation milestones through the actual PPO and DDQN training loops."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from DDQN import DDQN
from PPO import PPO
from evaluation import PeriodicEvaluation, evaluate_controller
from models import qNetwork_ANN, qNetwork_SNN, computeGradientNorms
from utils import ObservationNormalizer_RMS, saveModel

ROOT = Path(__file__).resolve().parents[1]


class TinyElbow(gym.Env):
    instances = []

    def __init__(self, episode_steps=2, **kwargs):
        self.episode_steps = episode_steps
        self.observation_space = gym.spaces.Box(-10, 10, shape=(2,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(2)
        self.total_steps = 0
        self.starts = []
        self.closed = False
        self.instances.append(self)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.array((options or {}).get("initState", [0.2, 0.0]), dtype=np.float32)
        self.starts.append(self.state.copy())
        self.steps = 0
        return self.state.copy(), {}

    def step(self, action):
        self.steps += 1
        self.total_steps += 1
        self.state[0] += 0.01
        done = self.steps >= self.episode_steps
        return self.state.copy(), float(self.steps), done, False, {"isWon": done}

    def close(self):
        self.closed = True


def evaluation_options():
    return {
        "intervalEpisodes": 10000,
        "numEpisodes": 100,
        "maxNumTimeSteps": 5,
        "initialAnglesRad": np.linspace(0.1, 2.2, 100).tolist(),
        "initialVelocityRadPerSec": 0.0,
        "initialMuscleActivation": 0.0,
    }


class EvaluationScheduleTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        old_cwd = os.getcwd()
        self.addCleanup(os.chdir, old_cwd)
        os.chdir(temporary.name)
        Path("run").mkdir()
        for name in ("conf.json", "run/conf.json"):
            Path(name).write_text('{"finished": false}')
        TinyElbow.instances.clear()
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(patch("DDQN.plotEpisodeReward"))
        self.enterContext(patch("DDQN.plotTrainingProcess"))
        self.enterContext(patch("DDQN.plotGradientNorms"))
        self.enterContext(patch.object(PPO, "plotProgress"))
        self.enterContext(patch.object(DDQN, "saveActionsToPickle"))

    def agent(self, algorithm, start, end, stop_condition=None, enabled=True,
              resume=False, backup=False, normalizer=None, evaluation_config=None):
        args = json.loads((ROOT / "confExamples" / f"{algorithm}_conf.json").read_text())
        args.update({
            "env": TinyElbow(), "envName": "TinyElbow", "env_options": {},
            "stateSize": (2,), "action_space": [0, 1], "customEnvironment": True,
            "run_save_path": "run", "continue_run": resume, "debug": True,
            "local_backup": backup, "upload_to_cloud": False,
            "stop_condition": stop_condition or {},
        })
        if normalizer is not None:
            args["customEnvironment"] = False
            args["env_options"].update(observationNormalization=True, obsNormalizer=normalizer)
        if enabled:
            args["algorithm_options"]["evaluation"] = evaluation_config or evaluation_options()
        actor = qNetwork_ANN([2, 4, 2])
        if algorithm == "PPO":
            # These test networks are ANNs regardless of the example config.
            args.update(network_actor="ann", network_critic="ann")
            critic = qNetwork_ANN([2, 4, 1])
            args["algorithm_options"].update({
                "maxEpisodesCount": end, "timeStepsPerBatch": 20, "nUpdatesPerIteration": 1,
            })
            agent = PPO("test", args, {
                "actorNetwork": actor, "criticNetwork": critic,
                "optimActor": torch.optim.Adam(actor.parameters()),
                "optimCritic": torch.optim.Adam(critic.parameters()),
            })
        else:
            target = qNetwork_ANN([2, 4, 2])
            target.load_state_dict(actor.state_dict())
            args["network"] = "ann"
            args["algorithm_options"].update({"nEpisodes": end, "batch": 2, "numUpdateTS": 1})
            agent = DDQN("test", args, {
                "qNetwork_model": actor, "targetNetwork_model": target,
                "optimizer_main": torch.optim.Adam(actor.parameters()),
                "optimizer_target": torch.optim.Adam(target.parameters()),
            })
        if not resume:
            agent.startEpisode = start
        agent._printProgress = lambda *args, **kwargs: 0
        return agent

    def run_agent(self, agent):
        if isinstance(agent, PPO):
            return agent.learn()
        return agent.train()

    def test_progress_refreshes_each_second_during_and_across_episodes(self):
        for algorithm in ("PPO", "DDQN"):
            for episode_steps in (1, 12):
                with self.subTest(algorithm=algorithm, episode_steps=episode_steps):
                    agent = self.agent(algorithm, 0, 12 // episode_steps, enabled=False)
                    agent.env.episode_steps = episode_steps
                    # The fixture normally silences progress; exercise the actual printer.
                    agent._printProgress = type(agent)._printProgress.__get__(agent)
                    clock = [100.0]
                    original_step = agent.env.step
                    emissions = []

                    def step(action):
                        clock[0] += 0.25
                        return original_step(action)

                    def record(*args, **kwargs):
                        if args and str(args[0]).startswith("ElapsedTime:"):
                            emissions.append((clock[0], agent.env.total_steps, len(agent.lstHistory), args[0]))

                    agent.env.step = step
                    with patch(f"{algorithm}.time.time", side_effect=lambda: clock[0]), \
                            patch(f"{algorithm}.os.system") as clear, \
                            patch("builtins.print", side_effect=record) as output:
                        self.run_agent(agent)

                    self.assertEqual([row[0] for row in emissions], [101.0, 102.0, 103.0])
                    self.assertEqual([row[1] for row in emissions], [4, 8, 12])
                    self.assertEqual(clear.call_count, 3)
                    self.assertEqual(sum(call.kwargs.get("flush", False) for call in output.call_args_list), 3)
                    if episode_steps == 12:
                        # The first two refreshes must happen before the episode ends.
                        self.assertEqual([row[2] for row in emissions], [0, 0, 0])
                        self.assertIn("Timestep: 4", emissions[0][3])
                        self.assertIn("Timestep: 8", emissions[1][3])

    def test_ppo_refreshes_plots_after_each_updated_batch_including_final_batch(self):
        for stop_condition, expected_episodes in (({}, [2, 4, 6, 7]), ({"maxTimesteps": 3}, [2])):
            with self.subTest(stop_condition=stop_condition):
                agent = self.agent("PPO", 0, 7, stop_condition, enabled=False)
                agent.timeStepsPerBatch = 4
                snapshots = []
                environment_plots = []

                def plot():
                    snapshots.append(copy.deepcopy(agent.lstHistory))
                    self.assertTrue(agent.optimActor.state)
                    self.assertTrue(agent.optimCritic.state)
                    self.assertAlmostEqual(agent.avgActorLoss, np.mean(agent.actorLossMem[-agent.avgWindow:]))
                    self.assertAlmostEqual(agent.avgCriticLoss, np.mean(agent.criticLossMem[-agent.avgWindow:]))
                    self.assertGreater(agent.avgCriticLoss, 0)

                agent.plotProgress = plot
                agent.env.plotProgress = lambda history, path: environment_plots.append(len(history))
                agent.learn()
                self.assertEqual([history[-1]["episode"] for history in snapshots], expected_episodes)
                self.assertEqual(environment_plots, expected_episodes)
                for history in snapshots:
                    self.assertEqual([row["episode"] for row in history], list(range(1, history[-1]["episode"] + 1)))
                    self.assertTrue(all(np.isfinite(row["avgActorLoss"]) and np.isfinite(row["avgCriticLoss"])
                                        for row in history))

    def test_ddqn_refreshes_plots_after_each_completed_episode(self):
        agent = self.agent("DDQN", 0, 7, enabled=False)
        snapshots = []
        environment_plots = []
        agent.env.plotProgress = lambda history, path: environment_plots.append(len(history))
        with patch("DDQN.plotEpisodeReward", side_effect=lambda history, path: snapshots.append(history.copy())):
            agent.train()
        self.assertEqual([len(history) for history in snapshots], list(range(1, 8)))
        self.assertEqual(environment_plots, list(range(1, 8)))
        self.assertEqual([history.iloc[-1]["episode"] for history in snapshots], list(range(7)))

    def test_exact_boundary_then_training_resumes(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                agent = self.agent(algorithm, 9998, 10002)
                observations = []

                def observe_evaluation(*args, **kwargs):
                    optimizer = agent.optimActor if algorithm == "PPO" else agent.optimizer_main
                    observations.append((len(agent.lstHistory), agent.overallTimestep, bool(optimizer.state)))
                    return evaluate_controller(*args, **kwargs)

                with patch("evaluation.evaluate_controller", side_effect=observe_evaluation):
                    self.run_agent(agent)
                self.assertEqual(observations, [(2, 4, True)])
                self.assertEqual(agent.evaluation.latest_result["trainingEpisode"], 10000)
                self.assertEqual(agent.evaluation.latest_result["trainingTimesteps"], 4)
                self.assertEqual(len(agent.evaluation.latest_result["episodes"]), 100)
                self.assertEqual(len(agent.lstHistory), 4)
                self.assertEqual(agent.overallTimestep, 8)
                self.assertEqual(agent.env.total_steps, 8)
                self.assertFalse(agent.env.closed)
                if algorithm == "DDQN":
                    self.assertEqual(agent.mem.len, 8)

    def test_final_milestone_for_episode_and_step_limits(self):
        for algorithm in ("PPO", "DDQN"):
            for stop in ({}, {"maxEpisodes": 20000}, {"maxTimesteps": 2}):
                with self.subTest(algorithm=algorithm, stop=stop):
                    # The empty stop condition exercises the algorithm's own episode cap.
                    agent = self.agent(algorithm, 19999, 20000 if not stop else 20005, stop)
                    self.run_agent(agent)
                    self.assertEqual(agent.evaluation.last_episode, 20000)
                    self.assertEqual(len(agent.evaluation.latest_result["episodes"]), 100)
                    self.assertEqual(len(agent.lstHistory), 1)
                    self.assertEqual(agent.overallTimestep, 2)

    def test_evaluation_optional_and_no_duplicate_milestones(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                agent = self.agent(algorithm, 9999, 10000, enabled=False)
                with patch("evaluation.evaluate_controller") as evaluator:
                    self.run_agent(agent)
                    evaluator.assert_not_called()
                self.assertIsNone(agent.evaluation.latest_result)
        evaluation = PeriodicEvaluation(evaluation_options(), TinyElbow(), {})
        with patch("evaluation.evaluate_controller", return_value=[]) as evaluator:
            for episode in (0, 9999, 10000, 10000, 10001, 19999, 20000):
                evaluation.run_if_due(episode, None)
            self.assertEqual(evaluator.call_count, 2)

    def test_ppo_single_step_batch_at_milestone_stays_finite(self):
        agent = self.agent("PPO", 9999, 10000)
        agent.env.episode_steps = 1
        agent.learn()
        self.assertEqual(agent.evaluation.last_episode, 10000)
        self.assertEqual(agent.overallTimestep, 1)
        for network in (agent.actorNetwork, agent.criticNetwork):
            self.assertTrue(all(torch.isfinite(parameter).all() for parameter in network.parameters()))
        self.assertTrue(np.isfinite(agent.actorLossMem).all())
        self.assertTrue(np.isfinite(agent.criticLossMem).all())

    def test_registered_environment_preserves_wrappers_and_starting_states(self):
        env_id = "EvaluationScheduleTest-v0"
        gym.register(env_id, entry_point=TinyElbow, max_episode_steps=1)
        self.addCleanup(gym.envs.registry.pop, env_id)
        training_env = gym.make(env_id, episode_steps=5)
        self.addCleanup(training_env.close)
        evaluator = PeriodicEvaluation(evaluation_options(), training_env, {})
        result = evaluator.run_if_due(10000, qNetwork_ANN([2, 4, 2]))
        self.assertTrue(all(row["timesteps"] == 1 and row["truncated"] for row in result["episodes"]))
        self.assertEqual(training_env.unwrapped.total_steps, 0)
        evaluation_env = TinyElbow.instances[-1]
        np.testing.assert_allclose(
            np.array(evaluation_env.starts)[:, 0], evaluation_options()["initialAnglesRad"]
        )
        self.assertTrue(evaluation_env.closed)

    def test_checkpoint_matches_evaluated_policy_and_resume_does_not_repeat(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                normalizer = ObservationNormalizer_RMS((2,), clipRange=2)
                agent = self.agent(algorithm, 9998, 10000, backup=True, normalizer=normalizer)
                evaluated_weights = []

                def observe(network, *args, **kwargs):
                    evaluated_weights.append(copy.deepcopy(network.state_dict()))
                    before = copy.deepcopy(normalizer.state_dict())
                    counters = (agent.overallTimestep, len(agent.lstHistory))
                    result = evaluate_controller(network, *args, **kwargs)
                    for key in ("mean", "var", "count", "clipRange"):
                        np.testing.assert_array_equal(normalizer.state_dict()[key], before[key])
                    self.assertEqual(counters, (agent.overallTimestep, len(agent.lstHistory)))
                    return result

                with patch("evaluation.evaluate_controller", side_effect=observe):
                    self.run_agent(agent)
                path = Path("run") / agent.saveFileName
                checkpoint = torch.load(path, weights_only=False)
                self.assertEqual(checkpoint["evaluation_state"], {
                    "lastEpisode": 10000, "lastTrainingTimesteps": 4, "bestSuccessRatePercent": 100.0,
                })
                network_key = "actor_network_state_dict" if algorithm == "PPO" else "qNetwork_state_dict"
                for key, value in evaluated_weights[0].items():
                    torch.testing.assert_close(checkpoint[network_key][key], value, rtol=0, atol=0)
                result_path = Path("run/evaluation/episode_00010000.json")
                saved = json.loads(result_path.read_text())
                self.assertEqual(saved["trainingEpisode"], 10000)
                self.assertEqual(saved["summary"]["numSuccesses"], 100)
                self.assertEqual(saved["summary"]["stdReturn"], 0)
                self.assertEqual(len(saved["episodes"]), 100)
                self.assertEqual(saved["episodes"][0]["initialState"], [0.1, 0])
                self.assertEqual(saved["episodes"][-1]["seed"], 99)
                original_json = result_path.read_bytes()

                resumed = self.agent(algorithm, 0, 10002, resume=True, backup=True,
                                     normalizer=ObservationNormalizer_RMS((2,)))
                self.assertEqual(resumed.startEpisode, 10000)
                self.assertEqual(resumed.overallTimestep, 4)
                self.assertEqual(resumed.evaluation.last_episode, 10000)
                for key in ("mean", "var", "count", "clipRange"):
                    np.testing.assert_array_equal(resumed.normalizer.state_dict()[key], normalizer.state_dict()[key])
                with patch("evaluation.evaluate_controller") as evaluator:
                    self.run_agent(resumed)
                    evaluator.assert_not_called()
                self.assertEqual(resumed.overallTimestep, 8)
                self.assertEqual(resumed.env.total_steps, 4)
                self.assertEqual(result_path.read_bytes(), original_json)

    def test_exact_step_cap_inside_episode_and_physical_initial_log_without_debug(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                Path("conf.json").write_text('{"finished": false}')
                Path("run/conf.json").write_text('{"finished": false}')
                agent = self.agent(algorithm, 0, 100, {"maxTimesteps": 3}, backup=True)
                agent.env.episode_steps = 5
                agent.debugMode = False
                agent.managedExperiment = True
                self.run_agent(agent)
                self.assertEqual(agent.overallTimestep, 3)
                self.assertEqual(agent.env.total_steps, 3)
                self.assertEqual(len(agent.lstHistory), 1)
                self.assertEqual(agent.lstHistory[0]["timesteps"], 3)
                self.assertEqual(agent.lstHistory[0]["overallTimestep"], 3)
                self.assertAlmostEqual(agent.lstHistory[0]["initialAngleRad"], 0.2)
                self.assertFalse(json.loads(Path("conf.json").read_text())["finished"])
                self.assertTrue(json.loads(Path("run/conf.json").read_text())["finished"])
                rows = [json.loads(line) for line in Path("run/episode_initial_conditions.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["seed"], agent.lstHistory[0]["seed"])
                self.assertAlmostEqual(rows[0]["initialAngleRad"], 0.2)
                checkpoint = torch.load(Path("run") / agent.saveFileName, weights_only=False)
                steps = checkpoint.get("overallTimestep", checkpoint.get("hyperparameters", {}).get("overallTimestep"))
                self.assertEqual(steps, 3)

    def test_initial_angle_captured_before_normalizing_observation(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                normalizer = ObservationNormalizer_RMS((2,))
                agent = self.agent(algorithm, 0, 1, normalizer=normalizer)
                self.run_agent(agent)
                self.assertAlmostEqual(agent.lstHistory[0]["initialAngleRad"], 0.2)
                self.assertNotAlmostEqual(float(agent.lstHistory[0]["initialObservation"][0]), 0.2)

    def test_legacy_boundary_checkpoint_evaluates_before_final_stop(self):
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                agent = self.agent(algorithm, 9999, 10000, backup=True)
                self.run_agent(agent)
                path = Path("run") / agent.saveFileName
                checkpoint = torch.load(path, weights_only=False)
                for key in ("evaluation_state", "normalizer_state", "completedEpisodes"):
                    checkpoint.pop(key, None)
                saveModel(checkpoint, path)
                resumed = self.agent(algorithm, 0, 10000, {"maxEpisodes": 10000}, resume=True, backup=True)
                self.assertEqual(resumed.startEpisode, 10000)
                with patch("evaluation.evaluate_controller", wraps=evaluate_controller) as evaluator:
                    self.run_agent(resumed)
                    self.assertEqual(evaluator.call_count, 1)
                self.assertEqual(resumed.env.total_steps, 0)
                self.assertEqual(len(list(Path("run/evaluation").glob("episode_*.json"))), 1)
                saved = torch.load(path, weights_only=False)
                self.assertEqual(saved["evaluation_state"], {
                    "lastEpisode": 10000, "lastTrainingTimesteps": 2, "bestSuccessRatePercent": 100.0,
                })

    def test_step_milestones_final_evaluation_best_policy_and_resume(self):
        options = evaluation_options()
        options.pop("intervalEpisodes")
        options.update(intervalTimesteps=3, evaluateAtEnd=True)
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                agent = self.agent(algorithm, 0, 100, {"maxTimesteps": 11},
                                   backup=True, evaluation_config=options)
                evaluated = []

                def observe(network, *args, **kwargs):
                    evaluated.append((agent.overallTimestep, copy.deepcopy(network.state_dict())))
                    return evaluate_controller(network, *args, **kwargs)

                with patch("evaluation.evaluate_controller", side_effect=observe):
                    self.run_agent(agent)
                self.assertEqual([step for step, _ in evaluated], [4, 6, 10, 11])
                self.assertEqual(agent.env.total_steps, 11)
                self.assertEqual(sum(row["timesteps"] for row in agent.lstHistory), 11)
                best = torch.load("run/best/checkpoint.pth", weights_only=False)
                self.assertEqual(best["evaluation_result"]["trainingTimesteps"], 4)
                key = "actor_network_state_dict" if algorithm == "PPO" else "qNetwork_state_dict"
                for name, value in evaluated[0][1].items():
                    torch.testing.assert_close(best[key][name], value, rtol=0, atol=0)
                checkpoint = torch.load(Path("run") / agent.saveFileName, weights_only=False)
                self.assertEqual(checkpoint["evaluation_state"]["lastTrainingTimesteps"], 11)
                self.assertEqual(checkpoint["evaluation_result"]["trainingTimesteps"], 11)
                resumed = self.agent(algorithm, 0, 100, {"maxTimesteps": 11},
                                     backup=True, resume=True, evaluation_config=options)
                with patch("evaluation.evaluate_controller") as evaluator:
                    self.run_agent(resumed)
                    evaluator.assert_not_called()
                self.assertEqual(resumed.env.total_steps, 0)
                self.assertEqual(resumed.evaluation.best_success_rate, 100)

    def test_final_evaluation_before_first_step_milestone(self):
        options = evaluation_options()
        options.pop("intervalEpisodes")
        options.update(intervalTimesteps=10, evaluateAtEnd=True)
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                agent = self.agent(algorithm, 0, 100, {"maxTimesteps": 3}, evaluation_config=options)
                with patch("evaluation.evaluate_controller", wraps=evaluate_controller) as evaluator:
                    self.run_agent(agent)
                    self.assertEqual(evaluator.call_count, 1)
                self.assertEqual(agent.evaluation.latest_result["trainingTimesteps"], 3)

    def test_best_checkpoint_survives_later_regression(self):
        options = evaluation_options()
        options.pop("intervalEpisodes")
        options.update(intervalTimesteps=2, evaluateAtEnd=True)
        for algorithm in ("PPO", "DDQN"):
            with self.subTest(algorithm=algorithm):
                agent = self.agent(algorithm, 0, 100, {"maxTimesteps": 6},
                                   backup=True, evaluation_config=options)
                successes = iter((25, 75, 50))

                def evaluate(*args, **kwargs):
                    records = evaluate_controller(*args, **kwargs)
                    count = next(successes)
                    for index, row in enumerate(records):
                        row["success"] = index < count
                        row["terminationReason"] = "success" if row["success"] else "timeout"
                    return records

                with patch("evaluation.evaluate_controller", side_effect=evaluate):
                    self.run_agent(agent)
                best = torch.load("run/best/checkpoint.pth", weights_only=False)
                self.assertEqual(best["evaluation_result"]["trainingTimesteps"], 4)
                self.assertEqual(best["evaluation_result"]["summary"]["successRatePercent"], 75)
                checkpoint = torch.load(Path("run") / agent.saveFileName, weights_only=False)
                self.assertEqual(checkpoint["evaluation_result"]["summary"]["successRatePercent"], 50)
                self.assertEqual(checkpoint["evaluation_state"]["bestSuccessRatePercent"], 75)

    def test_ppo_clips_both_networks_before_every_optimizer_step(self):
        agent = self.agent("PPO", 0, 4, enabled=False)
        agent.maxGradNorm = 1e-4
        norms = {"actor": [], "critic": []}
        for label, network, optimizer in (("actor", agent.actorNetwork, agent.optimActor),
                                          ("critic", agent.criticNetwork, agent.optimCritic)):
            original = optimizer.step

            def step(*args, label=label, network=network, original=original, **kwargs):
                norms[label].append(computeGradientNorms(network)[0])
                return original(*args, **kwargs)

            optimizer.step = step
        agent.learn()
        for label in norms:
            self.assertTrue(norms[label])
            self.assertTrue(all(norm <= agent.maxGradNorm * 1.001 for norm in norms[label]))
            self.assertTrue(all(np.isfinite(row[label + "GradientNorm"]) for row in agent.lstHistory))
        self.assertGreater(agent.lstHistory[-1]["criticGradientNorm"], agent.maxGradNorm)

    def test_ppo_spike_averages_use_each_episode_length(self):
        agent = self.agent("PPO", 0, 100, {"maxTimesteps": 5}, enabled=False)
        agent.actorNetwork = qNetwork_SNN([2, 4, 2], beta=0.95, tSteps=2, DEBUG=True)
        agent.optimActor = torch.optim.Adam(agent.actorNetwork.parameters())
        agent.networkArchitecture = "snn"
        agent.learn()
        self.assertEqual([row["timesteps"] for row in agent.lstHistory], [2, 2, 1])
        for row in agent.lstHistory:
            self.assertAlmostEqual(row["avgSpikes"], row["totalSpikes"] / row["timesteps"])
            np.testing.assert_allclose(row["avgSpikesPerLayer"], np.array(row["spikesPerLayer"]) / row["timesteps"])

    def test_failed_result_and_checkpoint_writes_preserve_previous_files(self):
        evaluator = PeriodicEvaluation(evaluation_options(), TinyElbow(), {}, "run/evaluation")
        policy = qNetwork_ANN([2, 4, 2])
        evaluator.run_if_due(10000, policy)
        path = Path("run/evaluation/episode_00010000.json")
        original = path.read_bytes()
        evaluator.load_state_dict({"lastEpisode": 0})

        def interrupted_json(data, stream, **kwargs):
            stream.write('{"partial":')
            raise OSError("disk write failed")

        with patch("evaluation.json.dump", side_effect=interrupted_json):
            with self.assertRaises(OSError):
                evaluator.run_if_due(10000, policy)
        self.assertEqual(evaluator.last_episode, 0)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(path.with_suffix(".json.tmp").exists())

        checkpoint_path = Path("run/checkpoint.pth")
        saveModel({"marker": 1}, checkpoint_path)

        def interrupted_checkpoint(data, location):
            Path(location).write_bytes(b"partial")
            raise OSError("disk write failed")

        with patch("utils.torch.save", side_effect=interrupted_checkpoint):
            with self.assertRaises(OSError):
                saveModel({"marker": 2}, checkpoint_path)
        self.assertEqual(torch.load(checkpoint_path, weights_only=False), {"marker": 1})
        self.assertFalse(Path(str(checkpoint_path) + ".tmp").exists())


if __name__ == "__main__":
    unittest.main()
