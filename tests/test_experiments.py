"""Experiment isolation and sustained-evaluation reporting contracts."""

import json
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation_report import create_report, sustained_success
from run_experiments import run_experiments, trial_configs, training_command

ROOT = Path(__file__).resolve().parents[1]


def result(episode, steps, rate):
    return {"trainingEpisode": episode, "trainingTimesteps": steps,
            "summary": {"successRatePercent": rate, "meanReturn": 4,
                        "meanCompletionTimeSeconds": 0.5, "meanFinalAngularErrorRad": 0.01,
                        "meanFinalAngularSpeedRadPerSec": 0.02,
                        "failureBreakdown": {"timeouts": 5, "jointLimitViolations": 0}}}


class ExperimentTest(unittest.TestCase):
    def config(self):
        return json.loads((ROOT / "confExamples/elbow_comparison.json").read_text())

    def test_independent_design_for_both_algorithms(self):
        for algorithm in ("PPO", "DDQN"):
            config = json.loads((ROOT / f"confExamples/{algorithm}_conf.json").read_text())
            trials = dict(trial_configs(config))
            self.assertEqual(len(trials), 20)
            for arch in ("ann", "snn"):
                seeds = []
                for name, trial in trials.items():
                    if not name.startswith(arch):
                        continue
                    seeds.append(trial["seed"])
                    self.assertEqual(trial["stop_condition"], {"maxTimesteps": 1_000_000})
                    self.assertFalse(trial["continue_run"])
                    self.assertFalse(trial["finished"])
                    self.assertTrue(trial["managed_experiment"])
                    options = trial["algorithm_options"]["evaluation"]
                    self.assertEqual(options["intervalTimesteps"], 100_000)
                    self.assertTrue(options["evaluateAtEnd"])
                    self.assertEqual(len(options["initialAnglesRad"]), 100)
                self.assertEqual(seeds, list(range(10)))

    def test_invalid_or_duplicate_training_seeds_rejected(self):
        for experiment in ({"numRuns": 9}, {"seeds": [0] * 10}, {"seeds": [-1] + list(range(9))}):
            config = self.config()
            config["experiments"] = experiment
            with self.assertRaises(ValueError):
                list(trial_configs(config))

    def test_runner_honors_configured_evaluation_interval(self):
        for options in ({"intervalTimesteps": 50_000}, {"intervalEpisodes": 100}):
            config = self.config()
            evaluation = config["algorithm_options"]["evaluation"]
            evaluation.pop("intervalTimesteps", None)
            evaluation.pop("intervalEpisodes", None)
            evaluation.update(options)
            for _, trial in trial_configs(config):
                saved = trial["algorithm_options"]["evaluation"]
                for key, value in options.items():
                    self.assertEqual(saved[key], value)

    def test_mixed_actor_critic_trials_preserve_options_and_seeds(self):
        config = json.loads((ROOT / "confExamples/elbow_snn_actor_ann_critic.json").read_text())
        before = copy.deepcopy(config)
        trials = dict(trial_configs(config))
        self.assertEqual(len(trials), 10)
        self.assertEqual([trial["seed"] for trial in trials.values()], list(range(10)))
        for name, trial in trials.items():
            self.assertTrue(name.startswith("snn_actor_ann_critic_seed_"))
            self.assertEqual(trial["network_actor"], "snn")
            self.assertEqual(trial["network_critic"], "ann")
            self.assertEqual(trial["network_actor_options"], before["network_actor_options"])
            self.assertEqual(trial["network_critic_options"], before["network_critic_options"])
            command = training_command(trial, Path("/tmp") / name)
            self.assertEqual(command[command.index("--network_actor") + 1], "snn")
            self.assertEqual(command[command.index("--network_critic") + 1], "ann")
            self.assertEqual(json.loads(command[-1])["network_critic"], "ann")
        self.assertEqual(config, before)
        trials["snn_actor_ann_critic_seed_0"]["network_actor_options"]["hidden_layers"][0] = 1
        self.assertEqual(trials["snn_actor_ann_critic_seed_1"]["network_actor_options"]["hidden_layers"], [64, 64])

    def test_architecture_pairs_can_be_compared_without_directory_collisions(self):
        config = self.config()
        config["experiments"]["architectures"] = [
            "ann", "snn", {"actor": "snn", "critic": "ann"}, {"actor": "ann", "critic": "snn"},
        ]
        trials = dict(trial_configs(config))
        self.assertEqual(len(trials), 40)
        self.assertEqual(trials["snn_actor_ann_critic_seed_0"]["network_critic"], "ann")
        self.assertEqual(trials["ann_actor_snn_critic_seed_0"]["network_critic"], "snn")
        self.assertEqual(trials["snn_seed_0"]["network_critic"], "snn")
        self.assertEqual(trials["ann_seed_0"]["network_critic"], "ann")

    def test_invalid_pairs_and_equivalent_duplicates_rejected(self):
        invalid = ([], "snn", [None], [{"actor": "snn"}],
                   [{"actor": "snn", "critic": "bad"}],
                   [{"actor": "snn", "critic": "ann", "other": 1}],
                   ["snn", {"actor": "snn", "critic": "snn"}],
                   [{"actor": "snn", "critic": "ann"}] * 2)
        for architectures in invalid:
            with self.subTest(architectures=architectures):
                config = self.config()
                config["experiments"]["architectures"] = architectures
                with self.assertRaises(ValueError):
                    list(trial_configs(config))
        config = self.config()
        config["algorithm"] = "DDQN"
        config["experiments"]["architectures"] = [{"actor": "snn", "critic": "ann"}]
        with self.assertRaises(ValueError):
            list(trial_configs(config))

    def test_training_command_matches_entrypoint_parser(self):
        from utils import modelParamParser

        for algorithm in ("PPO", "DDQN"):
            config = json.loads((ROOT / f"confExamples/{algorithm}_conf.json").read_text())
            name, trial = list(trial_configs(config))[-1]
            command = training_command(trial, Path("/tmp") / name, resume=True)
            args, unknown = modelParamParser().parse_known_args(command[2:])
            self.assertTrue(args.continue_run)
            self.assertTrue(args.local_backup)
            self.assertTrue(args.managed_experiment)
            self.assertEqual(args.seed, 9)
            self.assertEqual(unknown, ["--forcedconfig", json.dumps(trial)])

    def test_runner_uses_separate_processes_and_resumes_each_trial(self):
        self.check_runner(self.config(), 20)

    def test_runner_resumes_independent_mixed_trials_without_changing_networks(self):
        config = json.loads((ROOT / "confExamples/elbow_snn_actor_ann_critic.json").read_text())
        self.check_runner(config, 10, expected_pair=("snn", "ann"))

    def check_runner(self, config, trial_count, expected_pair=None):
        import torch

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            calls = []

            def train(command, **kwargs):
                path = Path(command[command.index("--run_save_path") + 1])
                self.assertIn("--managed_experiment", command)
                self.assertTrue(kwargs["check"])
                if expected_pair is not None:
                    trial = json.loads(command[-1])
                    self.assertEqual((trial["network_actor"], trial["network_critic"]), expected_pair)
                checkpoint = path / "test.pth"
                resumed = "--continue_run" in command
                calls.append((path.name, resumed))
                # Exercise a time-limited process followed by a resume for each seed.
                torch.save({"overallTimestep": 1_000_000 if resumed else 5}, checkpoint)

            with patch("run_experiments.subprocess.run", side_effect=train), patch("evaluation_report.create_report"), patch("builtins.print"):
                run_experiments(config, output)
                self.assertEqual(len(calls), trial_count * 2)
                self.assertEqual(len({name for name, _ in calls}), trial_count)
                self.assertTrue(all(calls[i] == (calls[i + 1][0], False) and calls[i + 1][1]
                                    for i in range(0, trial_count * 2, 2)))
                run_experiments(config, output)
                self.assertEqual(len(calls), trial_count * 2)
                changed = copy.deepcopy(config)
                changed["algorithm_options"]["learning_rate"] *= 2
                with self.assertRaises(ValueError):
                    run_experiments(changed, output)


class SustainedSuccessTest(unittest.TestCase):
    def test_step_streak_tolerates_episode_boundary_overshoot_and_rejects_gaps(self):
        results = [result(episode, steps, 95) for episode, steps in
                   ((101, 100_700), (205, 200_200), (310, 300_900))]
        self.assertEqual(sustained_success(results, interval_timesteps=100_000)["timestepsToThreshold"], 300_900)
        self.assertIsNone(sustained_success(results[:2] + [result(420, 400_100, 95)],
                                           interval_timesteps=100_000)["timestepsToThreshold"])
        # A final evaluation before the next milestone cannot provide an early third confirmation.
        self.assertIsNone(sustained_success(results[:2] + [result(260, 250_000, 95)],
                                           interval_timesteps=100_000)["timestepsToThreshold"])

    def test_streak_resets_on_failure_or_missing_evaluation(self):
        results = [result(i * 10_000, i * 100_000, rate)
                   for i, rate in enumerate((95, 96, 94, 95, 95, 95), start=1)]
        self.assertEqual(sustained_success(results), {
            "timestepsToThreshold": 600_000, "confirmationEpisode": 60_000,
            "streakStartTimesteps": 400_000,
        })
        self.assertEqual(sustained_success(results, 94)["timestepsToThreshold"], 300_000)
        self.assertIsNone(sustained_success([results[0], results[1], results[3]])["timestepsToThreshold"])
        results[2]["trainingTimesteps"] = None
        self.assertIsNone(sustained_success(results[:3], 94)["timestepsToThreshold"])

    def test_threshold_and_streak_validation(self):
        for threshold, streak in ((101, 3), (-1, 3), (float("nan"), 3), (95, 0), (95, 2.5)):
            with self.assertRaises(ValueError):
                sustained_success([], threshold, streak)

    def test_report_keeps_unreached_seeds_and_writes_real_figures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in range(3):
                run = root / f"seed_{seed}"
                run.mkdir()
                (run / "conf.json").write_text(json.dumps({
                    "algorithm": "PPO", "network_actor": "ann" if seed == 0 else "snn", "seed": seed,
                }))
                (run / "evaluation").mkdir()
                for i in range(1, 4 if seed < 2 else 2):
                    evaluation = result(i * 10_000, i * 200_000, 95 if seed == 0 else 94)
                    (run / "evaluation" / f"episode_{i:08d}.json").write_text(json.dumps(evaluation))
            rows = create_report(root, root / "figures")
            self.assertEqual([row["status"] for row in rows], ["reached", "not reached", "insufficient evaluations"])
            self.assertEqual(rows[0]["timestepsToThreshold"], 600_000)
            for file in ("evaluation_metrics.png", "timesteps_to_success.png", "timesteps_to_success.csv", "success_summary.json"):
                self.assertGreater((root / "figures" / file).stat().st_size, 100)

    def test_report_distinguishes_actor_critic_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for actor, critic in (("ann", "ann"), ("snn", "snn"), ("snn", "ann"), ("ann", "snn")):
                run = root / f"{actor}_{critic}"
                run.mkdir()
                (run / "conf.json").write_text(json.dumps({
                    "algorithm": "PPO", "network_actor": actor, "network_critic": critic,
                    "seed": 0, "experiments": None,
                }))
            rows = create_report(root, root / "figures")
            self.assertEqual({row["architecture"] for row in rows}, {
                "ANN", "SNN", "SNN actor / ANN critic", "ANN actor / SNN critic",
            })
            summary = json.loads((root / "figures/success_summary.json").read_text())
            self.assertEqual(len(summary["architectures"]), 4)


if __name__ == "__main__":
    unittest.main()
