"""Dependency setup must run before imports and preserve resumed CLI arguments."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import bootstrap


ROOT = Path(__file__).resolve().parents[1]


class BootstrapTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spiking bootstrap ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("bootstrap.py", "install_dependencies.sh", "requirements-training.txt"):
            shutil.copyfile(ROOT / name, self.root / name)
        self.enterContext(patch("bootstrap.ROOT", self.root))
        self.enterContext(patch("bootstrap._READY_FINGERPRINT", None))
        self.enterContext(patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True))

    def test_switches_interpreter_preserving_all_cli_arguments(self):
        arguments = ["run_experiments.py", "--config", "config with spaces.json",
                     "--output-dir", "runs_data/existing", "--forcenewrun"]
        with patch.object(sys, "argv", arguments), patch.object(sys, "prefix", "/other/python"), \
                patch("bootstrap.subprocess.run") as install, patch("bootstrap.os.execv") as restart:
            bootstrap.ensure_dependencies(self.root / arguments[0])
        install.assert_called_once_with(["bash", str(self.root / "install_dependencies.sh")], check=True)
        python = str(self.root / ".venv/bin/python")
        restart.assert_called_once()
        executable, restarted = restart.call_args.args
        self.assertEqual(executable, python)
        self.assertEqual(restarted[:-1], [python, str(self.root / arguments[0]), *arguments[1:]])
        self.assertEqual(restarted[-1], bootstrap.READY_ARGUMENT + bootstrap._READY_FINGERPRINT)
        self.assertEqual(dict(os.environ), {"PATH": "/usr/bin"})

    def test_same_process_reuses_setup_but_requirements_changes_are_checked(self):
        with patch.object(sys, "prefix", str(self.root / ".venv")), \
                patch("bootstrap.subprocess.run") as install, patch("bootstrap.os.execv") as restart:
            bootstrap.ensure_dependencies(self.root / "run_experiments.py")
            bootstrap.ensure_dependencies(self.root / "train_PPO.py")
            self.assertEqual(install.call_count, 1)
            with (self.root / "requirements-training.txt").open("a") as requirements:
                requirements.write("\n# changed requirements\n")
            bootstrap.ensure_dependencies(self.root / "train_DDQN.py")
            self.assertEqual(install.call_count, 2)
            restart.assert_not_called()

    def test_install_failure_prevents_interpreter_restart(self):
        with patch("bootstrap.subprocess.run", side_effect=subprocess.CalledProcessError(23, "bash")), \
                patch("bootstrap.os.execv") as restart:
            with self.assertRaises(subprocess.CalledProcessError):
                bootstrap.ensure_dependencies(self.root / "run.py")
            restart.assert_not_called()
            self.assertIsNone(bootstrap._READY_FINGERPRINT)
            self.assertEqual(dict(os.environ), {"PATH": "/usr/bin"})

    def test_ready_argument_is_consumed_without_mutating_environment(self):
        with patch.object(sys, "prefix", str(self.root / ".venv")), \
                patch("bootstrap.subprocess.run") as install:
            bootstrap.ensure_dependencies(self.root / "run_experiments.py")
            ready = bootstrap.READY_ARGUMENT + bootstrap._READY_FINGERPRINT
            bootstrap._READY_FINGERPRINT = None
            arguments = ["run_experiments.py", "--config", "config with spaces.json"]
            with patch.object(sys, "argv", [*arguments, ready]):
                bootstrap.ensure_dependencies(self.root / "run_experiments.py")
                self.assertEqual(sys.argv, arguments)
            self.assertEqual(install.call_count, 1)
        self.assertEqual(dict(os.environ), {"PATH": "/usr/bin"})

    def test_launcher_restart_skips_completed_github_check(self):
        with patch.object(sys, "prefix", "/other/python"), \
                patch.object(sys, "argv", ["run.py", "--forcenewrun"]), \
                patch("bootstrap.subprocess.run"), patch("bootstrap.os.execv") as restart:
            bootstrap.ensure_dependencies(self.root / "run.py", project_checked=True)
        self.assertIn("--skipupdate", restart.call_args.args[1])
        self.assertEqual(dict(os.environ), {"PATH": "/usr/bin"})


class InstallerIntegrationTest(unittest.TestCase):
    def environment(self):
        environment = os.environ.copy()
        environment.update(UV_OFFLINE="true", PIP_NO_INDEX="1", MPLBACKEND="Agg",
                           MPLCONFIGDIR="/tmp/spiking-rl-matplotlib")
        return environment

    def test_ready_environment_does_not_need_package_indexes(self):
        result = subprocess.run(["bash", str(ROOT / "install_dependencies.sh")],
                                env=self.environment(), capture_output=True, text=True, check=True)
        self.assertIn("Training dependencies are ready.", result.stdout)
        self.assertNotIn("Installing training dependencies", result.stdout)

    def test_fresh_setup_creates_venv_and_stops_on_installer_failure(self):
        with tempfile.TemporaryDirectory(prefix="spiking installer ") as directory:
            root = Path(directory)
            shutil.copyfile(ROOT / "install_dependencies.sh", root / "install_dependencies.sh")
            shutil.copyfile(ROOT / "requirements-training.txt", root / "requirements-training.txt")
            commands = root / "commands"
            commands.mkdir()
            installer = commands / "uv"
            installer.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\" > \"$INSTALL_ARGS\"\nexit 23\n")
            installer.chmod(0o755)
            environment = self.environment()
            environment.update(SPIKING_RL_PYTHON=sys._base_executable,
                               INSTALL_ARGS=str(root / "arguments.txt"),
                               PATH=str(commands) + os.pathsep + environment["PATH"])
            result = subprocess.run(["bash", str(root / "install_dependencies.sh")],
                                    env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 23, result.stderr)
            self.assertTrue((root / ".venv/bin/python").exists())
            arguments = (root / "arguments.txt").read_text().splitlines()
            self.assertEqual(arguments[arguments.index("--python") + 1], str(root / ".venv/bin/python"))
            self.assertEqual(arguments[arguments.index("-r") + 1], str(root / "requirements-training.txt"))

    def test_launchers_bootstrap_from_system_python_before_package_imports(self):
        # The base Python has no training packages; these commands must switch to
        # the project venv before importing models, torch, matplotlib, or pandas.
        entries = (
            ("run_experiments.py", "--help", "usage:"),
            ("run.py", "--onlyshowrunninginstances", "running instances"),
            ("train.py", "--help", "usage:"),
            ("train_PPO.py", "--help", "usage:"),
            ("train_DDQN.py", "--help", "usage:"),
            ("evaluation_report.py", "--help", "usage:"),
            ("resultAggregator.py", "--help", "no valid flag found"),
            ("envs/myoElbow1D_hill/visualizeRun.py", "--help", "usage:"),
        )
        for entry, argument, expected in entries:
            with self.subTest(entry=entry):
                result = subprocess.run([sys._base_executable, str(ROOT / entry), argument],
                                        cwd="/tmp", env=self.environment(), capture_output=True,
                                        text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(expected, result.stdout.lower())
                self.assertEqual(result.stdout.count("Training dependencies are ready."), 1)


if __name__ == "__main__":
    unittest.main()
