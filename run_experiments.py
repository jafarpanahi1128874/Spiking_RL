"""Run independent ANN/SNN trials in separate processes and checkpoint directories."""

if __name__ == "__main__":
    from run import prepare_launcher
    prepare_launcher(__file__)

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parent


def architecture_variants(config, options):
    """Accept matching ANN/SNN names or explicit PPO actor/critic pairs."""
    architectures = options.get("architectures", ["ann", "snn"])
    if not isinstance(architectures, list) or not architectures:
        raise ValueError("experiments.architectures must be a nonempty list")
    variants = []
    seen = set()
    for architecture in architectures:
        if isinstance(architecture, str) and architecture in ("ann", "snn"):
            actor = critic = architecture
        elif (config["algorithm"] == "PPO" and isinstance(architecture, dict)
              and set(architecture) == {"actor", "critic"}
              and architecture["actor"] in ("ann", "snn")
              and architecture["critic"] in ("ann", "snn")):
            actor, critic = architecture["actor"], architecture["critic"]
        else:
            raise ValueError(
                "experiments.architectures entries must be ann/snn names or, for PPO, "
                "objects with actor and critic set to ann/snn"
            )
        if (actor, critic) in seen:
            raise ValueError("experiments.architectures must contain unique architectures")
        seen.add((actor, critic))
        name = actor if actor == critic else f"{actor}_actor_{critic}_critic"
        networks = ({"network_actor": actor, "network_critic": critic}
                    if config["algorithm"] == "PPO" else {"network": actor})
        variants.append((name, networks))
    return variants


def trial_configs(config):
    options = config.get("experiments") or {}
    count = options.get("numRuns", 10)
    if isinstance(count, bool) or not isinstance(count, int) or count < 10:
        raise ValueError("experiments.numRuns must be an integer of at least 10")
    seeds = options.get("seeds", list(range(count)))
    if (len(seeds) != count or len(set(seeds)) != count or
            any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < 2**32 for s in seeds)):
        raise ValueError("Provide one distinct integer seed in [0, 2**32) per trial")
    if config["algorithm"] not in ("PPO", "DDQN"):
        raise ValueError("Only PPO and DDQN are supported")
    for architecture, networks in architecture_variants(config, options):
        for seed in seeds:
            trial = copy.deepcopy(config)
            trial.pop("experiments", None)
            trial.update(seed=seed, continue_run=False, finished=False, local_backup=True,
                         upload_to_cloud=False, managed_experiment=True)
            trial.update(networks)
            trial["stop_condition"] = {"maxTimesteps": 1_000_000}
            # Keep training throughout the budget, including after strong evaluations.
            trial["stop_learning_at_win_percent"] = 1.1
            if trial["algorithm"] == "PPO":
                trial["algorithm_options"]["maxEpisodesCount"] = 1_000_000
            else:
                trial["algorithm_options"]["nEpisodes"] = 1_000_000
            evaluation = trial["algorithm_options"].setdefault("evaluation", {})
            if not any(key in evaluation for key in ("intervalTimesteps", "intervalEpisodes")):
                evaluation["intervalTimesteps"] = 100_000
            evaluation.setdefault("evaluateAtEnd", True)
            evaluation.setdefault("numEpisodes", 100)
            evaluation.setdefault("maxNumTimeSteps", trial["algorithm_options"]["maxNumTimeSteps"])
            evaluation.setdefault("initialAnglesRad", [0.1 + 2.1 * i / 99 for i in range(100)])
            evaluation.setdefault("initialVelocityRadPerSec", 0.0)
            evaluation.setdefault("initialMuscleActivation", 0.0)
            evaluation.setdefault("successThresholdPercent", 95.0)
            evaluation.setdefault("consecutiveEvaluations", 3)
            trial["name"] = f"{architecture.upper()}_{trial['algorithm']}"
            yield f"{architecture}_seed_{seed}", trial


def training_command(config, run_dir, resume=False):
    keys = (
        "name", "env", "env_options", "algorithm", "algorithm_options", "network",
        "network_options", "network_actor", "network_actor_options", "network_critic",
        "network_critic_options", "agents", "extra_info", "max_run_time",
        "stop_learning_at_win_percent", "stop_condition", "seed",
    )
    command = [sys.executable, str(ROOT / f"train_{config['algorithm']}.py")]
    for key in keys:
        if key in config:
            value = config[key]
            command.extend([f"--{key}", json.dumps(value) if isinstance(value, (dict, list)) else str(value)])
    command.extend(["--run_save_path", str(run_dir), "--managed_experiment", "--local_backup"])
    if config.get("debug", False):
        command.append("--debug")
    if resume:
        command.append("--continue_run")
    command.extend(["--forcedconfig", json.dumps(config)])
    return command


def checkpoint_steps(run_dir):
    checkpoints = list(run_dir.glob("*.pth"))
    if not checkpoints:
        return 0
    if len(checkpoints) != 1:
        raise ValueError(f"Expected one checkpoint in {run_dir}")
    import torch

    checkpoint = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
    return int(checkpoint.get("overallTimestep", checkpoint.get("hyperparameters", {}).get("overallTimestep", 0)))


def experiment_config(config):
    """The resume switch may change without changing the experiment itself."""
    return {key: value for key, value in config.items() if key != "continue_run"}


def latest_matching_experiment(config, trials):
    """Find the newest compatible experiment, including pre-snapshot runs."""
    candidates = sorted(
        (ROOT / "runs_data").glob("experiment_*/experiment.json"),
        key=lambda path: (path.stat().st_mtime_ns, path.parent.name),
        reverse=True,
    )
    for manifest in candidates:
        try:
            if json.loads(manifest.read_text()) != trials:
                continue
            snapshot = manifest.parent / "experiment_config.json"
            if snapshot.exists() and experiment_config(json.loads(snapshot.read_text())) != experiment_config(config):
                continue
        except (OSError, ValueError):
            print(f"Skipping unreadable experiment metadata: {manifest.parent}", flush=True)
            continue
        return manifest.parent
    return None


def run_experiments(config, output_dir=None, force_new=False):
    trials = dict(trial_configs(config))
    if output_dir is None and config.get("continue_run", False) and not force_new:
        output_dir = latest_matching_experiment(config, trials)
        if output_dir is not None:
            print(f"Continuing experiment: {output_dir}", flush=True)
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        output_dir = ROOT / "runs_data" / f"experiment_{stamp}_{uuid.uuid4().hex[:8]}"
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "experiment.json"
    snapshot = output_dir / "experiment_config.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != trials:
            raise ValueError("Existing experiment configuration differs; choose a new output directory")
        if snapshot.exists() and experiment_config(json.loads(snapshot.read_text())) != experiment_config(config):
            raise ValueError("Existing experiment configuration differs; choose a new output directory")
    else:
        if any(output_dir.iterdir()):
            raise ValueError("Choose an empty output directory for a new experiment")
        manifest.write_text(json.dumps(trials, indent=2) + "\n")
    if not snapshot.exists():
        snapshot.write_text(json.dumps(config, indent=2) + "\n")
    # Persist the complete design before starting: every planned seed is reviewable.
    for name, trial in trials.items():
        run_dir = output_dir / name
        run_dir.mkdir(exist_ok=True)
        if not (run_dir / "conf.json").exists():
            (run_dir / "conf.json").write_text(json.dumps(trial, indent=2) + "\n")
    for name, trial in trials.items():
        run_dir = output_dir / name
        steps = checkpoint_steps(run_dir)
        while steps < trial["stop_condition"]["maxTimesteps"]:
            print(f"Training {name}: {steps:,} / 1,000,000 timesteps", flush=True)
            subprocess.run(training_command(trial, run_dir, resume=steps > 0), cwd=ROOT, check=True)
            new_steps = checkpoint_steps(run_dir)
            if new_steps <= steps:
                raise RuntimeError(f"{name} made no checkpoint progress; see the training output")
            steps = new_steps
        from evaluation_report import create_report

        create_report(output_dir, output_dir / "figures")
    print(f"Completed {len(trials)} independent trials. Results: {output_dir}")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "conf.json")
    parser.add_argument("--output-dir", type=Path, help="Reuse this directory to resume the same experiment")
    parser.add_argument("--forcenewrun", action="store_true", help="Start a new experiment instead of automatically resuming")
    parser.add_argument("--skipupdate", action="store_true", help="Run local project files without checking GitHub")
    parser.add_argument("--onlyupdate", action="store_true", help="Check/download project updates without training")
    args = parser.parse_args()
    run_experiments(json.loads(args.config.read_text()), args.output_dir, force_new=args.forcenewrun)
