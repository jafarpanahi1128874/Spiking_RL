"""Fresh-server downloads must work before any training packages are installed."""

import ast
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
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="spiking standalone ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.helpers = launcher_helpers()
        self.helpers.__file__ = str(self.root / "run.py")
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def test_dotenv_repository_and_branch_with_environment_override(self):
        (self.root / ".env").write_text(
            '  export code_base_link = "someone/fork" # custom repository\n'
            "code_base_branch='feature/server'\n"
        )
        self.assertEqual(self.helpers.repository_settings(self.root),
                         ("someone/fork", "feature/server"))
        os.environ["code_base_link"] = "another/repo"
        self.assertEqual(self.helpers.repository_settings(self.root),
                         ("another/repo", "feature/server"))

    def test_archive_keeps_launcher_and_local_settings_and_downloads_nested_assets(self):
        for name in ("run.py", "conf.json", ".env", "studios.json"):
            (self.root / name).write_text("local settings")
        files = {name: "remote settings" for name in ("run.py", "conf.json", ".env", "studios.json")}
        files["envs/elbow/assets/model.xml"] = "<model/>"
        with patch.object(self.helpers, "urlopen", return_value=io.BytesIO(archive_bytes(files))) as fetch:
            result = self.helpers.download_repo_files("owner/repo", "feature/server", local_dir=self.root)
        self.assertIn("feature%2Fserver", fetch.call_args.args[0])
        self.assertEqual(result["downloaded"], ["envs/elbow/assets/model.xml"])
        self.assertEqual((self.root / "envs/elbow/assets/model.xml").read_text(), "<model/>")
        for name in ("run.py", "conf.json", ".env", "studios.json"):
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

    def test_fresh_download_uses_main_and_is_not_repeated_after_exec(self):
        files = {name: "# downloaded" for name in self.helpers.BOOTSTRAP_FILES}
        with patch.object(self.helpers, "urlopen", return_value=io.BytesIO(archive_bytes(files))) as fetch:
            self.assertTrue(self.helpers.ensure_project_files())
            self.assertTrue(self.helpers.ensure_project_files())
        fetch.assert_called_once()
        self.assertIn("jafarpanahi1128874/Spiking_RL/zipball/main", fetch.call_args.args[0])

    def test_complete_project_needs_no_bootstrap_download(self):
        for name in self.helpers.BOOTSTRAP_FILES:
            (self.root / name).touch()
        with patch.object(self.helpers, "urlopen") as fetch:
            self.assertFalse(self.helpers.ensure_project_files())
        fetch.assert_not_called()

    def test_disabled_downloads_explain_missing_files(self):
        with patch.object(sys, "argv", ["run.py", "--skipupdate"]), patch.object(self.helpers, "urlopen") as fetch:
            with self.assertRaisesRegex(RuntimeError, "Project files are missing: bootstrap.py"):
                self.helpers.ensure_project_files()
        fetch.assert_not_called()

    def test_network_failure_and_incomplete_archive_stop_startup(self):
        with patch.object(self.helpers, "urlopen", side_effect=OSError("network unavailable")):
            with self.assertRaisesRegex(OSError, "network unavailable"):
                self.helpers.ensure_project_files()
        with patch.object(self.helpers, "urlopen", return_value=io.BytesIO(archive_bytes({"README.md": "incomplete"}))):
            with self.assertRaisesRegex(RuntimeError, "missing required project files"):
                self.helpers.ensure_project_files()

    def test_old_published_project_cannot_overwrite_current_training_code(self):
        (self.root / "train_PPO.py").write_text("# current training code")
        files = {"train_PPO.py": "# old training code", "models.py": "# old models"}
        with patch.object(self.helpers, "urlopen", return_value=io.BytesIO(archive_bytes(files))):
            with self.assertRaisesRegex(RuntimeError, "Publish the matching project changes to GitHub"):
                self.helpers.download_repo_files(
                    "owner/repo", local_dir=self.root, required_files=self.helpers.BOOTSTRAP_FILES
                )
        self.assertEqual((self.root / "train_PPO.py").read_text(), "# current training code")
        self.assertFalse((self.root / "models.py").exists())

    def test_unpublished_project_fails_even_if_missing_files_exist_locally(self):
        for name in self.helpers.BOOTSTRAP_FILES:
            (self.root / name).write_text("# current code")
        files = {"train_PPO.py": "# old training code", "models.py": "# old models"}
        with patch.object(self.helpers, "urlopen", return_value=io.BytesIO(archive_bytes(files))):
            with self.assertRaisesRegex(RuntimeError, "No local project files were replaced"):
                self.helpers.download_repo_files(
                    "owner/repo", local_dir=self.root, required_files=self.helpers.BOOTSTRAP_FILES
                )
        self.assertEqual((self.root / "train_PPO.py").read_text(), "# current code")

    def test_self_update_restarts_with_the_original_arguments(self):
        (self.root / "run.py").write_text("# old launcher\n")
        arguments = ["run.py", "--forceconfig", "--config", '{"name": "new config"}']
        with patch.object(self.helpers, "urlopen", return_value=io.BytesIO(b"# new launcher\n")), \
                patch.object(self.helpers.os, "execv") as restart, patch.object(sys, "argv", arguments):
            self.helpers.update_run_file("owner/repo")
        restart.assert_called_once_with(sys.executable,
                                       [sys.executable, str(self.root / "run.py"), *arguments[1:]])
        self.assertEqual((self.root / "run.py").read_text(), "# new launcher\n")

    def launch_single_file(self, only_update):
        shutil.copyfile(ROOT / "run.py", self.root / "run.py")
        files = {name: "# downloaded" for name in self.helpers.BOOTSTRAP_FILES}
        files["bootstrap.py"] = (
            'from pathlib import Path\n'
            'def ensure_dependencies(entry):\n'
            '    Path(entry).with_name("installer-called").touch()\n'
        )
        files["run_experiments.py"] = (
            'import json\nfrom pathlib import Path\n'
            'def run_experiments(config, force_new=False):\n'
            '    Path(__file__).with_name("observed.json").write_text(json.dumps(config))\n'
        )
        archive = self.root / "repository.zip"
        archive.write_bytes(archive_bytes(files))
        config = {"experiments": {"seeds": [42]}, "name": "my server config"}
        (self.root / "conf.json").write_text(json.dumps(config))
        # -I -S disables site packages. Only the actual installer/trainer are
        # stubbed; downloading, extraction and launcher dispatch execute normally.
        wrapper = '''
import io, runpy, sys, types, urllib.request
from pathlib import Path
root = Path(sys.argv[1])
payload = (root / "repository.zip").read_bytes()
def fetch(url, timeout):
    print("ARCHIVE_REQUEST", url)
    return io.BytesIO(payload)
urllib.request.urlopen = fetch
if sys.argv[2] == "train":
    for name in ("torch", "requests", "dotenv"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["dotenv"].load_dotenv = lambda: None
sys.path.insert(0, str(root))
sys.argv = [str(root / "run.py")] + (["--onlyupdate"] if sys.argv[2] == "update" else [])
runpy.run_path(sys.argv[0], run_name="__main__")
'''
        result = subprocess.run([sys.executable, "-I", "-S", "-c", wrapper, str(self.root),
                                 "update" if only_update else "train"],
                                cwd=self.root, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("ARCHIVE_REQUEST"), 1, result.stdout)
        self.assertEqual(json.loads((self.root / "conf.json").read_text()), config)
        return config

    def test_only_run_py_can_download_without_any_site_packages(self):
        self.launch_single_file(only_update=True)
        self.assertTrue((self.root / "bootstrap.py").is_file())
        self.assertFalse((self.root / "installer-called").exists())

    def test_single_file_installs_before_running_local_experiment_config(self):
        config = self.launch_single_file(only_update=False)
        self.assertTrue((self.root / "installer-called").exists())
        self.assertEqual(json.loads((self.root / "observed.json").read_text()), config)


if __name__ == "__main__":
    unittest.main()
