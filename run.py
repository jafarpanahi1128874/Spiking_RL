# Runs training and can provision a fresh server from this file alone.
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.parse import quote
from urllib.request import urlopen
import zipfile


DEFAULT_BRANCH = "main"
UPDATE_STATE_FILE = ".github-update.json"
UPDATE_LOCK_FILE = ".github-update.lock"
_CHECKED_PROJECTS = set()
BOOTSTRAP_FILES = (
    "bootstrap.py", "install_dependencies.sh", "requirements-training.txt",
    "run.py", "run_experiments.py", "train_PPO.py", "train_DDQN.py", "models.py",
)


def repository_settings(root):
    """Read download settings before python-dotenv or any packages exist."""
    settings = {}
    env_file = Path(root) / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            key, separator, value = line.strip().removeprefix("export ").partition("=")
            key = key.strip()
            if separator and key in ("code_base_link", "code_base_branch"):
                values = shlex.split(value, comments=True)
                settings[key] = os.path.expandvars(values[0]) if values else ""
    return (
        os.environ.get("code_base_link", settings.get("code_base_link", "")),
        os.environ.get("code_base_branch", settings.get("code_base_branch", DEFAULT_BRANCH)),
    )


def validate_repository(repo_name):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_name):
        raise ValueError("code_base_link must be a GitHub owner/repository")


def latest_commit(repo_name, branch):
    """Resolve the branch once, then use its immutable SHA for the archive."""
    validate_repository(repo_name)
    url = f"https://api.github.com/repos/{repo_name}/commits/{quote(branch, safe='')}"
    with urlopen(url, timeout=60) as response:
        commit = json.load(response).get("sha", "")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("GitHub did not return a valid commit ID")
    return commit


def download_repo_files(repo_name, branch=DEFAULT_BRANCH, exclude_files=None, local_dir=None,
                        required_files=()):
    """Stage a repository archive, validate it, then install its files."""
    validate_repository(repo_name)
    root = Path(local_dir or repo_name.split("/")[-1]).resolve()
    excluded = {"conf.json", ".env", "studios.json", UPDATE_STATE_FILE, UPDATE_LOCK_FILE}
    excluded.update(exclude_files or ())
    url = f"https://api.github.com/repos/{repo_name}/zipball/{quote(branch, safe='')}"
    print(f"Downloading {repo_name} ({branch})...", flush=True)
    with urlopen(url, timeout=60) as response:
        payload = response.read()
    results = {"downloaded": [], "skipped": [], "errors": [], "total_files": 0}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive, tempfile.TemporaryDirectory() as staging:
        files = []
        available = set()
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename:
                raise ValueError(f"Unsafe repository path: {member.filename}")
            if member.is_dir() or len(path.parts) < 2:
                continue
            relative = Path(*path.parts[1:])
            available.add(relative.as_posix())
            results["total_files"] += 1
            if (relative.name in excluded or relative.as_posix() in excluded or
                    any(part in (".git", ".venv") for part in relative.parts)):
                results["skipped"].append(relative.as_posix())
                continue
            destination = root / relative
            if not destination.resolve().is_relative_to(root):
                raise ValueError(f"Repository path escapes project: {relative}")
            staged = Path(staging) / relative
            staged.parent.mkdir(parents=True, exist_ok=True)
            content = archive.read(member)
            if relative.suffix == ".py":
                compile(content, str(relative), "exec")
            staged.write_bytes(content)
            files.append((relative, staged, destination))
        missing = [name for name in required_files if name not in available]
        if missing:
            raise RuntimeError(
                f"GitHub {repo_name} at {branch} is missing required project files: " +
                ", ".join(missing) + ". Publish the matching project changes to GitHub "
                "or set code_base_branch to a revision containing them. "
                "No local project files were replaced."
            )
        if not files:
            raise ValueError("Repository archive contains no project files")
        for relative, staged, destination in files:
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Replace each file atomically so a failed copy cannot truncate code.
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                try:
                    with staged.open("rb") as source:
                        shutil.copyfileobj(source, temporary)
                    temporary.close()
                    os.replace(temporary_path, destination)
                finally:
                    temporary_path.unlink(missing_ok=True)
            results["downloaded"].append(relative.as_posix())
    print(f"Downloaded {len(results['downloaded'])} project files.", flush=True)
    return results


@contextmanager
def project_update_lock(root):
    """Serialize launchers sharing this folder and its commit record."""
    with (root / UPDATE_LOCK_FILE).open("a") as lock:
        if os.name != "nt":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def selected_config(root):
    """Keep an existing --config file even when it is a tracked example."""
    if "--config" in sys.argv:
        index = sys.argv.index("--config") + 1
        if index < len(sys.argv):
            try:
                path = Path(sys.argv[index]).resolve()
                if path.is_file() and path.is_relative_to(root):
                    return [path.relative_to(root).as_posix()]
            except (OSError, ValueError):
                pass  # The legacy launcher also accepts inline JSON after --config.
    return []


def ensure_project_files(entry_file=None):
    """Update only when the saved repository/ref/SHA differs or files are missing."""
    root = Path(entry_file or __file__).resolve().parent
    repository, branch = repository_settings(root)
    key = (root, repository, branch)
    if key in _CHECKED_PROJECTS:
        return False
    missing = [name for name in BOOTSTRAP_FILES if not (root / name).is_file()]
    skip = any(flag in sys.argv for flag in ("--skipupdate", "--help", "-h", "--onlyshowrunninginstances"))
    if skip or repository in ("", "."):
        if missing:
            raise RuntimeError(
                "Project files are missing: " + ", ".join(missing) +
                ". Allow downloads and set code_base_link to a GitHub owner/repository."
            )
        if not skip and not repository:
            print("GitHub updates disabled: code_base_link is not set.", flush=True)
        return False
    with project_update_lock(root):
        commit = latest_commit(repository, branch)
        state = {"repository": repository, "branch": branch, "commit": commit}
        state_path = root / UPDATE_STATE_FILE
        try:
            saved = json.loads(state_path.read_text())
        except (OSError, ValueError):
            saved = None
        missing = [name for name in BOOTSTRAP_FILES if not (root / name).is_file()]
        if saved == state and not missing:
            print(f"Project is up to date ({commit[:12]}). Skipping download.", flush=True)
            updated = False
        else:
            download_repo_files(repository, commit, local_dir=root,
                                required_files=BOOTSTRAP_FILES, exclude_files=selected_config(root))
            temporary = state_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(state, indent=2) + "\n")
            os.replace(temporary, state_path)
            updated = True
    _CHECKED_PROJECTS.add(key)
    return updated


def prepare_launcher(entry_file):
    """Update before dependencies/imports and restart into the downloaded code."""
    try:
        updated = ensure_project_files(entry_file)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        sys.exit(f"Cannot prepare project: {error}")
    if "--onlyupdate" in sys.argv:
        print("Project update checked. Skipping training...")
        sys.exit(0)
    if updated:
        print("Restarting with the downloaded project...", flush=True)
        arguments = [sys.executable, str(Path(entry_file).resolve()), *sys.argv[1:]]
        if "--skipupdate" not in arguments:
            arguments.append("--skipupdate")
        os.execv(sys.executable, arguments)
    from bootstrap import ensure_dependencies
    ensure_dependencies(entry_file, project_checked=True)


def isValidPath(string):
    """
    Checks to see if a string is a valid file path

    Args: 
        string (str): The string to check
    Returns:
        bool: True if valid path, False otherwise
    """
    if not string:
        return False
    try:
        # Normalize the path to check its validity
        os.path.normpath(string)
        return True
    except (ValueError, OSError):
        return False

def sendTelegramMessage(bot_token, chat_id, message):
    import requests

    try:
        if bot_token and chat_id:
            """Send a message to a Telegram user/chat"""
            url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
            payload = {
                'chat_id': chat_id,
                'text': message
            }
            response = requests.post(url, data=payload)
            return response.json()
        else: return None
    except:
        print("ERROR: Couldn't send telegram message")

def countRunningInstances():
    try:
        if os.name == 'nt': # windows
            out = subprocess.check_output([
                'wmic', 'process', 'where',
                "CommandLine like '%python%' AND (CommandLine like '%train_DDQN.py%' OR CommandLine like '%train_PPO.py%')",
                'get', 'ProcessId,CommandLine'
            ], text=True)
            lines = [l for l in out.splitlines() if l.strip() and 'CommandLine' not in l]
            return len(lines)
        else: # linux
            out = subprocess.check_output(['ps', '-eo', 'pid,ppid,comm,args'], text=True)
            count = 0
            pids = []
            for l in out.splitlines():
                parts = l.strip().split(None, 3)
                if len(parts) < 4:
                    continue
                pid, ppid, comm, args = parts
                if (('train_DDQN.py' in args) or ('train_PPO.py' in args)) and (comm.endswith('python') or comm.endswith('python3')):
                    if ppid not in pids:
                        count += 1
                    pids.append(pid)
            return count
    except Exception:
        return 0

def main():
    from dotenv import dotenv_values

    settings = dotenv_values(Path(__file__).resolve().with_name(".env"))

    def setting(name):
        return os.environ.get(name, settings.get(name))

    if "--onlyshowrunninginstances" in sys.argv:
        print(f"Running instances for {setting('session_name')}: {countRunningInstances()}")
        sys.exit(0)

    if(0 < countRunningInstances() and "--forcemultipleruns" not in sys.argv):
        print("Another run is already in progress. Terminating this run.")
        sys.exit(0)

    # Check to see if any new arguments were passed
    forceNewRun = False
    if "--forcenewrun" in sys.argv:
        forceNewRun = True
        sys.argv.remove("--forcenewrun")

    monitorInstances = False
    if "--monitorinstances" in sys.argv:
        monitorInstances = True
        sys.argv.remove("--monitorinstances")

    # Check to see if new parameters are forced, if not, default to conf.json file
    if "--forceconfig" in sys.argv:
        print("Forcing new configuration...")

        if "--config" in sys.argv:
            configIndex = sys.argv.index("--config")
            configString = sys.argv[configIndex + 1]

            try:
                data = json.loads(configString)
            except Exception as e:
                raise Exception("Invalid JSON format in --config parameter. Configuration should be passed exactly after --config flag. Error: " + e.__str__())
        else:
            raise Exception("Expected --config when --forceconfig is passed")
    else:
        # Open and read run configuration
        assert os.path.exists("conf.json"), "conf.json file doesn't exist"
        try:
            with open('conf.json', 'r') as file:
                data = json.load(file)
        except Exception:
            raise Exception("Error reading conf.json file. Please check the file format.")
    # print(json.dumps(data))
    # exit()
    # Independent experiments use separate run folders and per-trial completion state.
    if data.get("experiments"):
        from run_experiments import run_experiments

        run_experiments(data, force_new=forceNewRun)
        sys.exit(0)

    # Choose script path based on algorithm
    if data["algorithm"] == "PPO":
        scriptPath = "./train_PPO.py"
    elif data["algorithm"] == "DDQN":
        scriptPath = "./train_DDQN.py"
    else:
        raise ValueError(f"Unknown algorithm specified in conf.json: {data['algorithm']}")

    startTime = time.time()
    endTime = startTime + data["train_max_time"]  # 3.5 hours
    maxRunTime = data["max_run_time"]

    if(setting("telegram_chat_id") and setting("telegram_bot_token") and setting("telegram_bot_token") != "."):
        _msg = f"Training started for session {setting('session_name')}"
        if monitorInstances:
            _cnt = countRunningInstances()
            _msg = _msg + f" | run.py instances: {_cnt}"
        sendTelegramMessage(setting("telegram_bot_token"), setting("telegram_chat_id"), _msg)

    argsDict = {} # Save the runs argument
    trainingEpoch = 1
    while time.time() < endTime:
        # Inline settings stay in memory; a supplied config remains read-only.
        if "--forceconfig" in sys.argv:
            _updatedJson = data
        else:
            with open('conf.json', 'r') as file:
                _updatedJson = json.load(file)
        if not "finished" in _updatedJson:
            print("Finished key not found in conf.json. Please check the file format.")
            break

        if _updatedJson["finished"]:
            print("The config has been marked as finished. Exiting...")
            sendTelegramMessage(setting("telegram_bot_token"), setting("telegram_chat_id"), f" {setting('session_name')} | The config has been marked as finished. Exiting...")
            break

        # Run parameters
        if monitorInstances:
            try:
                _cnt = countRunningInstances()
                print(f"[monitor] {setting('session_name')}: run.py instances: {_cnt}")
            except Exception:
                pass
        if data["algorithm"] == "DDQN":
            argsDict = {
                "name": data["name"],
                "env": data["env"],
                "env_options": data["env_options"],
                "algorithm": data["algorithm"],
                "algorithm_options": data["algorithm_options"],
                "network": data["network"],
                "network_options": data["network_options"],
                "continue_run": data["continue_run"], # If --forcenewrun was passed, override config
                "agents": data["agents"],
                "extra_info": data["extra_info"],
                "max_run_time": data["max_run_time"], # In seconds
                "stop_learning_at_win_percent": data["stop_learning_at_win_percent"],
                "upload_to_cloud": data["upload_to_cloud"],
                "local_backup": data["local_backup"],
                "debug": data["debug"],
                "train_finish_timestamp": endTime,
                "stop_condition": data["stop_condition"],
                "finished": data["finished"]
            }
        elif  data["algorithm"] == "PPO":
            argsDict = {
                "name": data["name"],
                "env": data["env"],
                "env_options": data["env_options"],
                "algorithm": data["algorithm"],
                "algorithm_options": data["algorithm_options"],
                "network_actor": data["network_actor"],
                "network_actor_options": data["network_actor_options"],
                "network_critic": data["network_critic"],
                "network_critic_options": data["network_critic_options"],
                "continue_run": data["continue_run"], # If --forcenewrun was passed, override config
                "agents": data["agents"],
                "extra_info": data["extra_info"],
                "max_run_time": data["max_run_time"], # In seconds
                "stop_learning_at_win_percent": data["stop_learning_at_win_percent"],
                "upload_to_cloud": data["upload_to_cloud"],
                "local_backup": data["local_backup"],
                "debug": data["debug"],
                "train_finish_timestamp": endTime,
                "stop_condition": data["stop_condition"],
                "finished": data["finished"]
            }
        else:
            raise ValueError(f"Unknown algorithm specified in conf.json: {data['algorithm']}")

        argsDict["seed"] = data.get("seed", 0)

        # Override continue_run if needed
        if forceNewRun:
            argsDict["continue_run"] = False

        # For passing the args to the script
        scriptArgs = []
        for name, value in argsDict.items():
            if name == "continue_run":
                scriptArgs.extend([f"--continue_run"]) if value else None
                continue
        
            if name == "upload_to_cloud":
                scriptArgs.extend([f"--upload_to_cloud"]) if value else None
                continue
        
            if name == "local_backup":
                scriptArgs.extend([f"--local_backup"]) if value else None
                continue
        
            if name == "debug":
                scriptArgs.extend([f"--debug"]) if value else None
                continue
        
            if name == "env_options":
                scriptArgs.extend([f"--env_options", json.dumps(value)])
                continue
        
            if name == "algorithm_options":
                scriptArgs.extend([f"--algorithm_options", json.dumps(value)])
                continue
        
            if name == "network_options":
                scriptArgs.extend([f"--network_options", json.dumps(value)])
                continue
        
            if name == "network_actor_options":
                scriptArgs.extend([f"--network_actor_options", json.dumps(value)])
                continue
        
            if name == "network_critic_options":
                scriptArgs.extend([f"--network_critic_options", json.dumps(value)])
                continue
        
            if name == "stop_condition":
                scriptArgs.extend([f"--stop_condition", json.dumps(value)])
                continue

            if name == "finished":
                scriptArgs.extend([f"--finished"]) if value else None
                continue
        
            scriptArgs.extend([f"--{name}", str(value)])

        inline_run_dir = None
        if "--forceconfig" in sys.argv:
            scriptArgs.extend([f"--forcedconfig", json.dumps(data)])
            from argparse import Namespace
            from utils import get_next_run_number_and_create_folder

            _, inline_run_dir = get_next_run_number_and_create_folder(
                argsDict["continue_run"], Namespace(**argsDict)
            )
            # Completion belongs to the output snapshot, not the input config.
            scriptArgs.extend(["--run_save_path", str(inline_run_dir), "--managed_experiment"])
    
        venvPath = sys.executable

        command = [venvPath, "-u", scriptPath] + scriptArgs
    
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,  # Merge stderr with stdout
                text=True,
                bufsize=0,
                universal_newlines=True
            )

            # Read output line by line in real-time
            for i, line in enumerate(iter(process.stdout.readline, '')):
                print(line, end='', flush=True)
            
            process.wait()
        
            if process.returncode != 0:
                print(f"Script failed with return code {process.returncode}")
            elif inline_run_dir is not None:
                snapshot = Path(inline_run_dir) / "conf.json"
                if snapshot.is_file():
                    data["finished"] = json.loads(snapshot.read_text()).get("finished", False)
        except FileNotFoundError:
            print(f"Virtual environment Python or script not found. Check paths: {venvPath}, {scriptPath}")
        except Exception as e:
            print(f"Error running script: {e}")
    
        trainingEpoch += 1

    if(setting("telegram_chat_id") and setting("telegram_bot_token") and setting("telegram_bot_token") != "."):
        _end_msg = f"Training finished for session {setting('session_name')}. Took {((time.time() - startTime)/3600):.2f} hours."
        if monitorInstances:
            _cnt = countRunningInstances()
            _end_msg = _end_msg + f" | run.py instances: {_cnt}"
        sendTelegramMessage(setting("telegram_bot_token"), setting("telegram_chat_id"), _end_msg)

    print(f"Reached the maximum run time. Trained {trainingEpoch} epochs")


if __name__ == "__main__":
    prepare_launcher(__file__)
    main()
