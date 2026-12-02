"""Standard-library-only setup before executable scripts import dependencies."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
READY_ARGUMENT = "--_spiking-dependencies-ready="
_READY_FINGERPRINT = None


def ensure_dependencies(entry_file, project_checked=False):
    """Run the Bash installer and restart this entry point in the project venv."""
    global _READY_FINGERPRINT
    venv = ROOT / ".venv"
    digest = hashlib.sha256(str(ROOT).encode())
    for name in ("install_dependencies.sh", "requirements-training.txt", "bootstrap.py"):
        digest.update((ROOT / name).read_bytes())
    fingerprint = digest.hexdigest()
    in_venv = Path(sys.prefix).resolve() == venv.resolve()
    restarted_ready = False
    for argument in sys.argv[1:]:
        if argument.startswith(READY_ARGUMENT):
            sys.argv.remove(argument)
            restarted_ready |= argument == READY_ARGUMENT + fingerprint
    if in_venv and (restarted_ready or _READY_FINGERPRINT == fingerprint):
        _READY_FINGERPRINT = fingerprint
        return

    subprocess.run(["bash", str(ROOT / "install_dependencies.sh")], check=True)
    _READY_FINGERPRINT = fingerprint
    if not in_venv:
        python = str(venv / "bin" / "python")
        arguments = [python, str(Path(entry_file).resolve()), *sys.argv[1:]]
        if project_checked and "--skipupdate" not in arguments:
            arguments.append("--skipupdate")
        arguments.append(READY_ARGUMENT + fingerprint)
        os.execv(python, arguments)
