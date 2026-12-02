"""Automatic experiment selection and checkpoint recovery without training."""

import copy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from run_experiments import run_experiments


ROOT = Path(__file__).resolve().parents[1]


class AutomaticResumeTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "confExamples/elbow_snn_actor_ann_critic.json").read_text())
        self.config["continue_run"] = True
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.steps = {}
        self.calls = []
        for mock in (
            patch("run_experiments.ROOT", self.root),
            patch("run_experiments.checkpoint_steps", side_effect=lambda path: self.steps.get(path, 0)),
            patch("run_experiments.subprocess.run", side_effect=self.train),
            patch("evaluation_report.create_report"),
            patch("builtins.print"),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def train(self, command, **kwargs):
        path = Path(command[command.index("--run_save_path") + 1])
        self.calls.append((path, "--continue_run" in command))
        self.steps[path] = 1_000_000

    def test_restart_resumes_partial_trial_and_skips_finished_trials(self):
        def interrupted(command, **kwargs):
            path = Path(command[command.index("--run_save_path") + 1])
            if path.name.endswith("seed_1"):
                self.steps[path] = 400_000
                raise subprocess.CalledProcessError(1, command)
            self.train(command, **kwargs)

        with patch("run_experiments.subprocess.run", side_effect=interrupted):
            with self.assertRaises(subprocess.CalledProcessError):
                run_experiments(self.config)
        first_path = self.calls[0][0]
        self.calls.clear()
        output = run_experiments(self.config)
        self.assertEqual(output, first_path.parent)
        self.assertEqual(len(self.calls), 9)
        self.assertEqual(self.calls[0], (output / "snn_actor_ann_critic_seed_1", True))
        self.assertTrue(all(not resumed for _, resumed in self.calls[1:]))
        self.assertNotIn(first_path, [path for path, _ in self.calls])

    def test_completed_experiment_is_reused_without_training(self):
        output = run_experiments(self.config)
        self.calls.clear()
        self.assertEqual(run_experiments(self.config), output)
        self.assertEqual(self.calls, [])

    def test_false_or_force_new_creates_separate_experiment(self):
        first = run_experiments(self.config)
        second = run_experiments(self.config, force_new=True)
        self.assertNotEqual(first, second)
        self.config["continue_run"] = False
        third = run_experiments(self.config)
        fourth = run_experiments(self.config)
        self.assertEqual(len({first, second, third, fourth}), 4)

    def test_enabling_resume_reuses_previous_experiment(self):
        self.config["continue_run"] = False
        output = run_experiments(self.config)
        self.config["continue_run"] = True
        self.assertEqual(run_experiments(self.config), output)

    def test_any_other_config_change_starts_new_experiment(self):
        output = run_experiments(self.config)
        for key, value in (
            ("algorithm_options", {**self.config["algorithm_options"], "learning_rate": 0.01}),
            # trial_configs overrides these, so the source snapshot must detect them.
            ("stop_condition", {"maxTimesteps": 123}),
            ("name", "changed"),
        ):
            with self.subTest(key=key):
                changed = copy.deepcopy(self.config)
                changed[key] = value
                self.assertNotEqual(run_experiments(changed), output)
        self.assertEqual(run_experiments(self.config), output)

    def test_newest_matching_experiment_is_selected(self):
        import os

        first = run_experiments(self.config)
        second = run_experiments(self.config, force_new=True)
        os.utime(first / "experiment.json", ns=(1, 1))
        os.utime(second / "experiment.json", ns=(2, 2))
        self.assertEqual(run_experiments(self.config), second)

    def test_formatting_and_key_order_do_not_change_identity(self):
        output = run_experiments(self.config)
        snapshot = output / "experiment_config.json"
        reversed_config = dict(reversed(list(self.config.items())))
        snapshot.write_text(json.dumps(reversed_config, separators=(",", ":")))
        self.assertEqual(run_experiments(self.config), output)

    def test_explicit_directory_resumes_even_when_flag_is_false(self):
        output = run_experiments(self.config)
        self.config["continue_run"] = False
        self.assertEqual(run_experiments(self.config, output), output)
        self.config["name"] = "changed"
        with self.assertRaises(ValueError):
            run_experiments(self.config, output)

    def test_legacy_manifest_can_be_resumed_and_gets_snapshot(self):
        output = run_experiments(self.config)
        snapshot = output / "experiment_config.json"
        snapshot.unlink()
        self.assertEqual(run_experiments(self.config), output)
        self.assertEqual(json.loads(snapshot.read_text()), self.config)

    def test_invalid_metadata_is_skipped_without_overwriting_it(self):
        output = run_experiments(self.config)
        snapshot = output / "experiment_config.json"
        snapshot.write_text("{broken")
        self.assertNotEqual(run_experiments(self.config), output)
        self.assertEqual(snapshot.read_text(), "{broken")


if __name__ == "__main__":
    unittest.main()
