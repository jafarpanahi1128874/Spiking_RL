# Runs training and can provision a fresh server from this file alone.
import io
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import sys
import tempfile
from urllib.parse import quote
from urllib.request import urlopen
import zipfile


DEFAULT_REPOSITORY = "jafarpanahi1128874/Spiking_RL"
DEFAULT_BRANCH = "main"
BOOTSTRAP_FILES = (
    "bootstrap.py", "install_dependencies.sh", "requirements-training.txt",
    "run_experiments.py", "train_PPO.py", "train_DDQN.py", "models.py",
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
        os.environ.get("code_base_link", settings.get("code_base_link", DEFAULT_REPOSITORY)),
        os.environ.get("code_base_branch", settings.get("code_base_branch", DEFAULT_BRANCH)),
    )


def download_repo_files(repo_name, branch=DEFAULT_BRANCH, exclude_files=None, local_dir=None,
                        required_files=()):
    """Download one repository archive without Git or third-party packages.

    Keep local configuration and the launcher; reject paths outside the project.
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_name):
        raise ValueError("code_base_link must be a GitHub owner/repository")
    root = Path(local_dir or repo_name.split("/")[-1]).resolve()
    excluded = {"run.py", "conf.json", ".env", "studios.json"}
    excluded.update(exclude_files or ())
    url = f"https://api.github.com/repos/{repo_name}/zipball/{quote(branch, safe='')}"
    print(f"Downloading {repo_name} ({branch})...", flush=True)
    with urlopen(url, timeout=60) as response:
        payload = response.read()
    results = {"downloaded": [], "skipped": [], "errors": [], "total_files": 0}
    # Stage and validate the whole archive before replacing any project files.
    with zipfile.ZipFile(io.BytesIO(payload)) as archive, tempfile.TemporaryDirectory() as staging:
        files = []
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename:
                raise ValueError(f"Unsafe repository path: {member.filename}")
            if member.is_dir() or len(path.parts) < 2:
                continue
            relative = Path(*path.parts[1:])  # GitHub archives have one enclosing folder.
            results["total_files"] += 1
            if (relative.name in excluded or
                    any(part in (".git", ".venv") for part in relative.parts)):
                results["skipped"].append(relative.as_posix())
                continue
            destination = root / relative
            if not destination.resolve().is_relative_to(root):
                raise ValueError(f"Repository path escapes project: {relative}")
            staged = Path(staging) / relative
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(archive.read(member))
            files.append((relative, staged, destination))
        if not files:
            raise ValueError("Repository archive contains no project files")
        available = {relative.as_posix() for relative, _, _ in files}
        missing = [name for name in required_files if name not in available]
        if missing:
            raise RuntimeError(
                f"GitHub {repo_name} at {branch} is missing required project files: " +
                ", ".join(missing) + ". Publish the matching project changes to GitHub "
                "or set code_base_branch to a revision containing them. "
                "No local project files were replaced."
            )
        for relative, staged, destination in files:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(staged, destination)
            results["downloaded"].append(relative.as_posix())
    print(f"Downloaded {len(results['downloaded'])} project files.", flush=True)
    return results


def ensure_project_files():
    """Fetch the project before importing its installer on a fresh server."""
    root = Path(__file__).resolve().parent
    marker = f"{os.getpid()}:{root}"
    if os.environ.get("SPIKING_RL_PROJECT_DOWNLOADED") == marker:
        return True  # A dependency-setup exec keeps the same process ID.
    missing = [name for name in BOOTSTRAP_FILES if not (root / name).is_file()]
    if not missing:
        return False
    repository, branch = repository_settings(root)
    if "--skipupdate" in sys.argv or repository in ("", "."):
        raise RuntimeError(
            "Project files are missing: " + ", ".join(missing) +
            ". Allow downloads and set code_base_link to a GitHub owner/repository."
        )
    download_repo_files(repository, branch, local_dir=root, required_files=BOOTSTRAP_FILES)
    missing = [name for name in BOOTSTRAP_FILES if not (root / name).is_file()]
    if missing:
        raise RuntimeError("Downloaded repository is missing required files: " + ", ".join(missing))
    os.environ["SPIKING_RL_PROJECT_DOWNLOADED"] = marker
    return True


def update_run_file(repo_name, branch=DEFAULT_BRANCH):
    """Replace the launcher and restart once all other project files are ready."""
    current = Path(__file__).resolve()
    url = f"https://raw.githubusercontent.com/{repo_name}/{quote(branch, safe='')}/run.py"
    with urlopen(url, timeout=60) as response:
        content = response.read()
    if content == current.read_bytes():
        print("run.py is already up to date.")
        return False
    compile(content, str(current), "exec")
    temporary = current.with_suffix(".py.tmp")
    temporary.write_bytes(content)
    os.replace(temporary, current)
    print("run.py updated. Restarting...", flush=True)
    os.execv(sys.executable, [sys.executable, str(current), *sys.argv[1:]])


if __name__ == "__main__":
    try:
        _project_downloaded = ensure_project_files()
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as error:
        sys.exit(f"Cannot prepare project: {error}")
    if _project_downloaded and "--onlyupdate" in sys.argv:
        print("Only updated codebase. Skipping training...")
        sys.exit(0)
    from bootstrap import ensure_dependencies
    ensure_dependencies(__file__)
else:
    _project_downloaded = False

import subprocess, time, json, torch, requests
from dotenv import load_dotenv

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

load_dotenv()
if "--onlyshowrunninginstances" in sys.argv:
    print(f"Running instances for {os.getenv('session_name')}: {countRunningInstances()}")
    exit()

if(0 < countRunningInstances() and "--forcemultipleruns" not in sys.argv):
    print("Another run is already in progress. Terminating this run.")
    exit()

# Before everything, update to the latest codebase
if os.getenv("code_base_link") not in (".", "", None) and "--skipupdate" not in sys.argv and not _project_downloaded:
    try:
        print("Updating codebase...")
        repository, branch = repository_settings(Path(__file__).resolve().parent)
        download_repo_files(repository, branch, local_dir=Path(__file__).resolve().parent,
                            required_files=BOOTSTRAP_FILES)
        # Updated requirements must be installed before training imports them.
        os.environ["SPIKING_RL_PROJECT_DOWNLOADED"] = f"{os.getpid()}:{Path(__file__).resolve().parent}"
        if not update_run_file(repository, branch):
            os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]])
    except Exception as e:
        sys.exit(f"Error updating codebase: {e}")

if "--onlyupdate" in sys.argv:
    print("Only updated codebase. Skipping training...")
    exit()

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

if(os.getenv("telegram_chat_id") and os.getenv("telegram_bot_token") and os.getenv("telegram_bot_token") != "."):
    _msg = f"Training started for session {os.getenv('session_name')}"
    if monitorInstances:
        _cnt = countRunningInstances()
        _msg = _msg + f" | run.py instances: {_cnt}"
    sendTelegramMessage(os.getenv("telegram_bot_token"), os.getenv("telegram_chat_id"), _msg)

# Replace the conf.json contents with the new parameters
if "--forceconfig" in sys.argv:
    with open("conf.json", 'w') as f:
        json.dump(data, f, indent=4)

argsDict = {} # Save the runs argument
trainingEpoch = 1
while time.time() < endTime:
    # Check for "finished" value in the config file
    with open('conf.json', 'r') as file:
        _updatedJson = json.load(file)
        if not "finished" in _updatedJson:
            print("Finished key not found in conf.json. Please check the file format.")
            break

        if _updatedJson["finished"]:
            print("The config has been marked as finished. Exiting...")
            sendTelegramMessage(os.getenv("telegram_bot_token"), os.getenv("telegram_chat_id"), f" {os.getenv('session_name')} | The config has been marked as finished. Exiting...")
            break

    # Run parameters
    if monitorInstances:
        try:
            _cnt = countRunningInstances()
            print(f"[monitor] {os.getenv('session_name')}: run.py instances: {_cnt}")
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

    if "--forceconfig" in sys.argv:
        scriptArgs.extend([f"--forcedconfig", json.dumps(data)])
    
    venvPath = sys.executable

    command = [venvPath, scriptPath] + scriptArgs
    
    try:
        # Set environment to force unbuffered output
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'
        
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # Merge stderr with stdout
            text=True,
            bufsize=0,
            universal_newlines=True,
            env=env
        )

        # Read output line by line in real-time
        for i, line in enumerate(iter(process.stdout.readline, '')):
            print(line, end='', flush=True)
            
        process.wait()
        
        if process.returncode != 0:
            print(f"Script failed with return code {process.returncode}")
    except FileNotFoundError:
        print(f"Virtual environment Python or script not found. Check paths: {venvPath}, {scriptPath}")
    except Exception as e:
        print(f"Error running script: {e}")
    
    trainingEpoch += 1

if(os.getenv("telegram_chat_id") and os.getenv("telegram_bot_token") and os.getenv("telegram_bot_token") != "."):
    _end_msg = f"Training finished for session {os.getenv('session_name')}. Took {((time.time() - startTime)/3600):.2f} hours."
    if monitorInstances:
        _cnt = countRunningInstances()
        _end_msg = _end_msg + f" | run.py instances: {_cnt}"
    sendTelegramMessage(os.getenv("telegram_bot_token"), os.getenv("telegram_chat_id"), _end_msg)

print(f"Reached the maximum run time. Trained {trainingEpoch} epochs")
