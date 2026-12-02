"""Fresh-server downloads must work before any training packages are installed."""

import ast
from contextlib import chdir
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def launcher_helpers():
    # Load only the standard-library preamble, without launching training.
    source = ast.parse((ROOT / "run.py").read_text())
    definitions = []
    for node in source.body:
        if isinstance(node, ast.If):
            break
        definitions.append(node)
    module = types.ModuleType("standalone_launcher")
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(ROOT / "run.py"), "exec"),
         module.__dict__)
    return module


def archive_bytes(files):
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for name, content in files.items():
            archive.writestr("Spiking_RL-revision/" + name, content)
    return payload.getvalue()


class StandaloneLauncherTest(unittest.TestCase):
    REPOSITORY = "example/training-project"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spiking standalone ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.helpers = launcher_helpers()
        self.helpers.__file__ = str(self.root / "run.py")
        self.enterContext(patch.dict(os.environ, {"code_base_link": self.REPOSITORY}, clear=True))

    def test_dotenv_repository_and_branch_with_environment_override(self):
        os.environ.pop("code_base_link")
        (self.root / ".env").write_text(
            '  export code_base_link = "someone/fork" # custom repository\n'
            "code_base_branch='feature/server'\n"
        )
        self.assertEqual(self.helpers.repository_settings(self.root),
                         ("someone/fork", "feature/server"))
        os.environ["code_base_link"] = "another/repo"
        self.assertEqual(self.helpers.repository_settings(self.root),
                         ("another/repo", "feature/server"))

    def test_no_repository_setting_skips_github_even_with_a_previous_download_record(self):
        self.create_cached_project()
        with patch.dict(os.environ, {}, clear=True), patch.object(self.helpers, "urlopen") as fetch:
            self.assertEqual(self.helpers.repository_settings(self.root), ("", "main"))
            self.assertFalse(self.helpers.ensure_project_files())
        fetch.assert_not_called()
        self.assertFalse((self.root / self.helpers.UPDATE_LOCK_FILE).exists())
        self.assertFalse((self.root / ".env").exists())

    def test_unrelated_dotenv_settings_do_not_enable_downloads(self):
        self.create_cached_project()
        (self.root / ".env").write_text("session_name=homePC_Ubuntu\ncode_base_branch=main\n")
        with patch.dict(os.environ, {}, clear=True), patch.object(self.helpers, "urlopen") as fetch:
            self.assertFalse(self.helpers.ensure_project_files())
        fetch.assert_not_called()

    def test_explicit_dotenv_repository_enables_download_without_exporting_settings(self):
        (self.root / ".env").write_text("code_base_link=someone/fork\n")
        with patch.dict(os.environ, {}, clear=True), patch.object(self.helpers, "urlopen", side_effect=[
            self.commit_response(), io.BytesIO(archive_bytes(self.project_files()))
        ]) as fetch:
            self.assertTrue(self.helpers.ensure_project_files())
            self.assertEqual(dict(os.environ), {})
        self.assertIn("/repos/someone/fork/commits/main", fetch.call_args_list[0].args[0])

    def test_both_entry_points_make_no_requests_without_dotenv_or_repository_variable(self):
        shutil.copyfile(ROOT / "run.py", self.root / "run.py")
        shutil.copyfile(ROOT / "run_experiments.py", self.root / "run_experiments.py")
        wrapper = '''
import runpy, sys, urllib.request
def fail(*args, **kwargs):
    print("UNEXPECTED_NETWORK_REQUEST")
    raise AssertionError("No repository was configured")
urllib.request.urlopen = fail
entry = sys.argv[1]
sys.path.insert(0, str(__import__("pathlib").Path(entry).parent))
sys.argv = [entry, "--onlyupdate"]
runpy.run_path(entry, run_name="__main__")
'''
        for complete in (False, True):
            if complete:
                for name in self.helpers.BOOTSTRAP_FILES:
                    (self.root / name).touch(exist_ok=True)
            for entry in ("run.py", "run_experiments.py"):
                with self.subTest(complete=complete, entry=entry):
                    result = subprocess.run(
                        [sys.executable, "-I", "-S", "-c", wrapper, str(self.root / entry)],
                        cwd=self.root, env={}, capture_output=True, text=True, timeout=20
                    )
                    self.assertEqual(result.returncode, 0 if complete else 1, result.stderr)
                    self.assertNotIn("UNEXPECTED_NETWORK_REQUEST", result.stdout)
                    self.assertNotIn("Downloading ", result.stdout)
                    if not complete:
                        self.assertIn("Project files are missing", result.stderr)
                    self.assertFalse((self.root / ".env").exists())
                    self.assertFalse((self.root / "conf.json").exists())
                    self.assertFalse((self.root / self.helpers.UPDATE_STATE_FILE).exists())

    def test_archive_keeps_local_settings_and_downloads_nested_assets(self):
        for name in ("conf.json", ".env", "studios.json"):
            (self.root / name).write_text("local settings")
        files = {name: "remote settings" for name in ("conf.json", ".env", "studios.json")}
        files["envs/elbow/assets/model.xml"] = "<model/>"
        with patch.object(self.helpers, "urlopen", return_value=io.BytesIO(archive_bytes(files))) as fetch:
            result = self.helpers.download_repo_files("owner/repo", "feature/server", local_dir=self.root)
        self.assertIn("feature%2Fserver", fetch.call_args.args[0])
        self.assertEqual(result["downloaded"], ["envs/elbow/assets/model.xml"])
        self.assertEqual((self.root / "envs/elbow/assets/model.xml").read_text(), "<model/>")
        for name in ("conf.json", ".env", "studios.json"):
            self.assertEqual((self.root / name).read_text(), "local settings")

    def test_unsafe_archive_fails_before_replacing_existing_files(self):
        (self.root / "bootstrap.py").write_text("original")
        for unsafe in ("../outside.py", "nested/../../outside.py", "nested\\outside.py"):
            with self.subTest(path=unsafe), patch.object(
                self.helpers, "urlopen", return_value=io.BytesIO(archive_bytes({"bootstrap.py": "new", unsafe: "bad"}))
            ):
                with self.assertRaisesRegex(ValueError, "Unsafe repository path"):
                    self.helpers.download_repo_files("owner/repo", local_dir=self.root)
                self.assertEqual((self.root / "bootstrap.py").read_text(), "original")

    def test_archive_cannot_write_through_a_symlink_outside_project(self):
        with tempfile.TemporaryDirectory() as outside:
            (self.root / "assets").symlink_to(outside, target_is_directory=True)
            with patch.object(self.helpers, "urlopen", return_value=io.BytesIO(
                archive_bytes({"assets/model.xml": "bad"})
            )):
                with self.assertRaisesRegex(ValueError, "escapes project"):
                    self.helpers.download_repo_files("owner/repo", local_dir=self.root)
            self.assertFalse((Path(outside) / "model.xml").exists())

    COMMIT = "a" * 40
    NEXT_COMMIT = "b" * 40

    def project_files(self):
        return {name: "# downloaded" for name in self.helpers.BOOTSTRAP_FILES}

    def commit_response(self, commit=None):
        return io.BytesIO(json.dumps({"sha": commit or self.COMMIT}).encode())

    def create_cached_project(self, commit=None):
        for name in self.helpers.BOOTSTRAP_FILES:
            (self.root / name).write_text("# local code")
        state = {"repository": self.REPOSITORY, "branch": "main",
                 "commit": commit or self.COMMIT}
        (self.root / self.helpers.UPDATE_STATE_FILE).write_text(json.dumps(state))
        return state

    def test_fresh_download_resolves_and_pins_commit_and_skips_interpreter_recheck(self):
        responses = [self.commit_response(), io.BytesIO(archive_bytes(self.project_files()))]
        with patch.object(self.helpers, "urlopen", side_effect=responses) as fetch:
            self.assertTrue(self.helpers.ensure_project_files())
            self.assertFalse(self.helpers.ensure_project_files())
        self.assertEqual(fetch.call_count, 2)
        self.assertTrue(fetch.call_args_list[0].args[0].endswith("/commits/main"))
        self.assertTrue(fetch.call_args_list[1].args[0].endswith("/zipball/" + self.COMMIT))
        state = json.loads((self.root / self.helpers.UPDATE_STATE_FILE).read_text())
        self.assertEqual(state["commit"], self.COMMIT)

    def test_unchanged_commit_only_checks_github_and_does_not_download(self):
        self.create_cached_project()
        with patch.object(self.helpers, "urlopen", return_value=self.commit_response()) as fetch:
            self.assertFalse(self.helpers.ensure_project_files())
        fetch.assert_called_once()
        self.assertIn("/commits/main", fetch.call_args.args[0])
        self.assertEqual((self.root / "models.py").read_text(), "# local code")

    def test_changed_commit_downloads_exact_revision_and_replaces_both_launchers(self):
        self.create_cached_project()
        files = self.project_files()
        files["run.py"] = "# new launcher"
        files["run_experiments.py"] = "# new experiment runner"
        with patch.object(self.helpers, "urlopen", side_effect=[
            self.commit_response(self.NEXT_COMMIT), io.BytesIO(archive_bytes(files))
        ]) as fetch:
            self.assertTrue(self.helpers.ensure_project_files())
        self.assertTrue(fetch.call_args.args[0].endswith("/zipball/" + self.NEXT_COMMIT))
        self.assertEqual((self.root / "run.py").read_text(), "# new launcher")
        self.assertEqual((self.root / "run_experiments.py").read_text(), "# new experiment runner")
        self.assertEqual(json.loads((self.root / self.helpers.UPDATE_STATE_FILE).read_text())["commit"], self.NEXT_COMMIT)

    def test_repository_and_branch_are_part_of_the_cache_key(self):
        for environment in ({"code_base_link": "someone/fork"},
                            {"code_base_link": self.REPOSITORY, "code_base_branch": "other"}):
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                self.create_cached_project()
                with patch.object(self.helpers, "urlopen", side_effect=[
                    self.commit_response(), io.BytesIO(archive_bytes(self.project_files()))
                ]):
                    self.assertTrue(self.helpers.ensure_project_files())
                state = json.loads((self.root / self.helpers.UPDATE_STATE_FILE).read_text())
                self.assertEqual(state["repository"], environment["code_base_link"])
                self.assertEqual(state["branch"], environment.get("code_base_branch", "main"))

    def test_missing_or_invalid_record_downloads_even_when_project_files_exist(self):
        for content in (None, "invalid json", "null"):
            with self.subTest(content=content):
                self.create_cached_project()
                state = self.root / self.helpers.UPDATE_STATE_FILE
                if content is None:
                    state.unlink()
                else:
                    state.write_text(content)
                self.helpers._CHECKED_PROJECTS.clear()
                with patch.object(self.helpers, "urlopen", side_effect=[
                    self.commit_response(), io.BytesIO(archive_bytes(self.project_files()))
                ]):
                    self.assertTrue(self.helpers.ensure_project_files())

    def test_missing_required_file_is_repaired_even_if_commit_matches(self):
        self.create_cached_project()
        (self.root / "models.py").unlink()
        with patch.object(self.helpers, "urlopen", side_effect=[
            self.commit_response(), io.BytesIO(archive_bytes(self.project_files()))
        ]):
            self.assertTrue(self.helpers.ensure_project_files())
        self.assertTrue((self.root / "models.py").is_file())

    def test_skipupdate_and_disabled_repository_do_not_contact_github(self):
        self.create_cached_project()
        for arguments, environment in ((["run.py", "--skipupdate"], {}),
                                       (["run.py"], {"code_base_link": "."})):
            with patch.object(sys, "argv", arguments), patch.dict(os.environ, environment, clear=True), \
                    patch.object(self.helpers, "urlopen") as fetch:
                self.assertFalse(self.helpers.ensure_project_files())
                fetch.assert_not_called()

    def test_disabled_downloads_explain_missing_files(self):
        with patch.object(sys, "argv", ["run.py", "--skipupdate"]), patch.object(self.helpers, "urlopen") as fetch:
            with self.assertRaisesRegex(RuntimeError, "Project files are missing: bootstrap.py"):
                self.helpers.ensure_project_files()
        fetch.assert_not_called()

    def test_network_failure_and_invalid_commit_leave_record_unchanged(self):
        state = self.create_cached_project()
        for response in (OSError("network unavailable"), io.BytesIO(b'{"sha":"invalid"}')):
            self.helpers._CHECKED_PROJECTS.clear()
            with patch.object(self.helpers, "urlopen", side_effect=[response]):
                with self.assertRaises((OSError, ValueError)):
                    self.helpers.ensure_project_files()
            self.assertEqual(json.loads((self.root / self.helpers.UPDATE_STATE_FILE).read_text()), state)

    def test_incomplete_archive_does_not_replace_code_or_advance_commit(self):
        state = self.create_cached_project()
        files = {"train_PPO.py": "# old training code", "models.py": "# old models"}
        with patch.object(self.helpers, "urlopen", side_effect=[
            self.commit_response(self.NEXT_COMMIT), io.BytesIO(archive_bytes(files))
        ]):
            with self.assertRaisesRegex(RuntimeError, "Publish the matching project changes to GitHub"):
                self.helpers.ensure_project_files()
        self.assertEqual((self.root / "train_PPO.py").read_text(), "# local code")
        self.assertEqual(json.loads((self.root / self.helpers.UPDATE_STATE_FILE).read_text()), state)

    def test_failed_file_install_does_not_advance_commit(self):
        state = self.create_cached_project()
        with patch.object(self.helpers, "urlopen", side_effect=[
            self.commit_response(self.NEXT_COMMIT), io.BytesIO(archive_bytes(self.project_files()))
        ]), patch.object(self.helpers.shutil, "copyfileobj", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.helpers.ensure_project_files()
        self.assertEqual(json.loads((self.root / self.helpers.UPDATE_STATE_FILE).read_text()), state)

    def test_tracked_config_selected_on_command_line_is_preserved(self):
        self.create_cached_project()
        config = self.root / "confExamples/custom config.json"
        config.parent.mkdir()
        config.write_text('{"name":"local"}')
        files = self.project_files()
        files["confExamples/custom config.json"] = '{"name":"remote"}'
        with patch.object(sys, "argv", ["run_experiments.py", "--config", str(config)]), \
                patch.object(self.helpers, "urlopen", side_effect=[
                    self.commit_response(self.NEXT_COMMIT), io.BytesIO(archive_bytes(files))
                ]):
            self.assertTrue(self.helpers.ensure_project_files())
        self.assertEqual(json.loads(config.read_text()), {"name": "local"})

    def test_updated_launcher_restarts_original_entry_and_arguments(self):
        entry = self.root / "run_experiments.py"
        arguments = [str(entry), "--config", "config with spaces.json", "--forcenewrun"]
        with patch.object(self.helpers, "ensure_project_files", return_value=True), \
                patch.object(self.helpers.os, "execv", side_effect=SystemExit(0)) as restart, \
                patch.object(sys, "argv", arguments):
            with self.assertRaises(SystemExit):
                self.helpers.prepare_launcher(entry)
        restart.assert_called_once_with(sys.executable, [sys.executable, str(entry), *arguments[1:], "--skipupdate"])

    def test_update_records_commit_without_setting_environment_or_creating_configs(self):
        before = dict(os.environ)
        with patch.object(self.helpers, "urlopen", side_effect=[
            self.commit_response(), io.BytesIO(archive_bytes(self.project_files()))
        ]):
            self.assertTrue(self.helpers.ensure_project_files())
        self.assertEqual(dict(os.environ), before)
        for name in (".env", "conf.json", ".conf"):
            self.assertFalse((self.root / name).exists())
        self.assertTrue((self.root / self.helpers.UPDATE_STATE_FILE).is_file())

    def test_inline_config_is_kept_in_memory_and_dotenv_is_read_without_exporting(self):
        dotenv = types.ModuleType("dotenv")
        dotenv.dotenv_values = lambda path: {"session_name": "local session"}
        config = {"algorithm": "PPO", "train_max_time": 1, "max_run_time": 1, "finished": True}
        before = dict(os.environ)
        for existing in (False, True):
            with self.subTest(existing=existing):
                config_path = self.root / "conf.json"
                if existing:
                    config_path.write_text('{"name":"original config"}')
                with chdir(self.root), patch.dict(sys.modules, {"dotenv": dotenv}), \
                        patch.object(sys, "argv", ["run.py", "--forceconfig", "--config", json.dumps(config)]), \
                        patch.object(self.helpers, "countRunningInstances", return_value=0), \
                        patch.object(self.helpers, "sendTelegramMessage"), \
                        patch.object(self.helpers.time, "time", return_value=100):
                    self.helpers.main()
                self.assertEqual(dict(os.environ), before)
                if existing:
                    self.assertEqual(config_path.read_text(), '{"name":"original config"}')
                else:
                    self.assertFalse(config_path.exists())
                self.assertFalse((self.root / ".env").exists())

    def test_inline_training_uses_output_snapshot_for_completion_without_creating_input_config(self):
        dotenv = types.ModuleType("dotenv")
        dotenv.dotenv_values = lambda path: {}
        utilities = types.ModuleType("utils")
        utilities.get_next_run_number_and_create_folder = lambda resume, args: (1, "runs_data/1")
        config = json.loads((ROOT / "confExamples/DDQN_conf.json").read_text())
        config.update(train_max_time=1, max_run_time=1, finished=False, continue_run=False)
        before = dict(os.environ)

        def train(command, **kwargs):
            self.assertEqual(command[:3], [sys.executable, "-u", "./train_DDQN.py"])
            self.assertIn("--managed_experiment", command)
            self.assertNotIn("env", kwargs)
            snapshot = self.root / "runs_data/1/conf.json"
            snapshot.parent.mkdir(parents=True)
            snapshot.write_text('{"finished":true}')
            return types.SimpleNamespace(stdout=io.StringIO("done\\n"), returncode=0, wait=lambda: None)

        with chdir(self.root), patch.dict(sys.modules, {"dotenv": dotenv, "utils": utilities}), \
                patch.object(sys, "argv", ["run.py", "--forceconfig", "--config", json.dumps(config)]), \
                patch.object(self.helpers, "countRunningInstances", return_value=0), \
                patch.object(self.helpers, "sendTelegramMessage"), \
                patch.object(self.helpers.time, "time", side_effect=[100, 100, 100, 102]), \
                patch.object(self.helpers.subprocess, "Popen", side_effect=train) as process:
            self.helpers.main()
        process.assert_called_once()
        self.assertEqual(dict(os.environ), before)
        self.assertFalse((self.root / "conf.json").exists())
        self.assertFalse((self.root / ".env").exists())

    def launch_project(self, entry_name, only_update):
        shutil.copyfile(ROOT / "run.py", self.root / "run.py")
        if entry_name == "run_experiments.py":
            shutil.copyfile(ROOT / entry_name, self.root / entry_name)
        files = self.project_files()
        files["run.py"] = (ROOT / "run.py").read_text()
        files["bootstrap.py"] = (
            'from pathlib import Path\nimport sys, types\n'
            'def ensure_dependencies(entry, **kwargs):\n'
            '    Path(entry).with_name("installer-called").touch()\n'
            '    sys.modules["dotenv"] = types.ModuleType("dotenv")\n'
            '    sys.modules["dotenv"].dotenv_values = lambda path: {}\n'
        )
        files["run_experiments.py"] = (
            'import json\nfrom pathlib import Path\n'
            'def run_experiments(config, output_dir=None, force_new=False):\n'
            '    Path(__file__).with_name("observed.json").write_text(json.dumps(config))\n'
            'if __name__ == "__main__":\n'
            '    from run import prepare_launcher\n'
            '    prepare_launcher(__file__)\n'
            '    import argparse\n'
            '    parser = argparse.ArgumentParser()\n'
            '    parser.add_argument("--config", type=Path)\n'
            '    parser.add_argument("--skipupdate", action="store_true")\n'
            '    args = parser.parse_args()\n'
            '    run_experiments(json.loads(args.config.read_text()))\n'
        )
        archive = self.root / "repository.zip"
        archive.write_bytes(archive_bytes(files))
        config = {"experiments": {"seeds": [42]}, "name": "my server config"}
        config_path = self.root / "config with spaces.json"
        config_path.write_text(json.dumps(config))
        (self.root / "conf.json").write_text(json.dumps(config))
        wrapper = r'''
import io, json, runpy, sys, urllib.request
from pathlib import Path
root = Path(sys.argv[1])
entry, mode = sys.argv[2:4]
payload = (root / "repository.zip").read_bytes()
def fetch(url, timeout):
    print("GITHUB_REQUEST", url, flush=True)
    if "/commits/" in url:
        return io.BytesIO(json.dumps({"sha": "a" * 40}).encode())
    return io.BytesIO(payload)
urllib.request.urlopen = fetch
sys.path.insert(0, str(root))
if mode == "update":
    arguments = ["--onlyupdate"]
elif entry == "run_experiments.py":
    arguments = ["--config", str(root / "config with spaces.json")]
else:
    arguments = []
sys.argv = [str(root / entry), *arguments]
runpy.run_path(sys.argv[0], run_name="__main__")
'''
        result = subprocess.run([sys.executable, "-I", "-S", "-c", wrapper, str(self.root),
                                 entry_name, "update" if only_update else "train"],
                                cwd=self.root, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("GITHUB_REQUEST"), 2, result.stdout)
        self.assertEqual(json.loads((self.root / "conf.json").read_text()), config)
        self.assertEqual(json.loads((self.root / self.helpers.UPDATE_STATE_FILE).read_text())["commit"], self.COMMIT)
        return config

    def test_only_run_py_can_download_without_any_site_packages(self):
        self.launch_project("run.py", only_update=True)
        self.assertTrue((self.root / "bootstrap.py").is_file())
        self.assertFalse((self.root / "installer-called").exists())

    def test_both_launchers_check_updates_before_installing_or_training(self):
        self.launch_project("run_experiments.py", only_update=True)
        self.assertFalse((self.root / "installer-called").exists())

    def test_single_file_restarts_installs_and_dispatches_local_config(self):
        config = self.launch_project("run.py", only_update=False)
        self.assertTrue((self.root / "installer-called").exists())
        self.assertEqual(json.loads((self.root / "observed.json").read_text()), config)

    def test_experiment_entry_restarts_and_preserves_config_argument(self):
        config = self.launch_project("run_experiments.py", only_update=False)
        self.assertTrue((self.root / "installer-called").exists())
        self.assertEqual(json.loads((self.root / "observed.json").read_text()), config)


if __name__ == "__main__":
    unittest.main()
