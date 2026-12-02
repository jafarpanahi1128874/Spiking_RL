"""Standard-library-only setup before executable scripts import dependencies."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
READY_ENV = "SPIKING_RL_DEPENDENCIES_READY"


def ensure_dependencies(entry_file):
    """Run the Bash installer and restart this entry point in the project venv."""
    venv = ROOT / ".venv"
    digest = hashlib.sha256(str(ROOT).encode())
    for name in ("install_dependencies.sh", "requirements-training.txt", "bootstrap.py"):
        digest.update((ROOT / name).read_bytes())
    fingerprint = digest.hexdigest()
    in_venv = Path(sys.prefix).resolve() == venv.resolve()
    if in_venv and os.environ.get(READY_ENV) == fingerprint:
        return

    subprocess.run(["bash", str(ROOT / "install_dependencies.sh")], check=True)
    os.environ[READY_ENV] = fingerprint
    os.environ["VIRTUAL_ENV"] = str(venv)
    os.environ["PATH"] = str(venv / "bin") + os.pathsep + os.environ.get("PATH", "")
    if not in_venv:
        python = str(venv / "bin" / "python")
        os.execv(python, [python, str(Path(entry_file).resolve()), *sys.argv[1:]])
