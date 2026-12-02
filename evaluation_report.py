"""Plot held-out evaluation metrics and time to sustained success for every seed."""

if __name__ == "__main__":
    from bootstrap import ensure_dependencies
    ensure_dependencies(__file__)

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def validate_target(threshold, consecutive):
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 100:
        raise ValueError("successThresholdPercent must be between 0 and 100")
    if isinstance(consecutive, bool) or not isinstance(consecutive, int) or consecutive <= 0:
        raise ValueError("consecutiveEvaluations must be a positive integer")


def sustained_success(results, threshold=95.0, consecutive=3, interval=10_000, *, interval_timesteps=None):
    """Confirmation is the final evaluation of the first qualifying consecutive streak."""
    validate_target(threshold, consecutive)
    streak = []
    previous = None
    for result in sorted(results, key=lambda r: r["trainingEpisode"]):
        episode = result["trainingEpisode"]
        steps = result.get("trainingTimesteps")
        if interval_timesteps is not None:
            if steps is None:
                streak, previous = [], None
                continue
            milestone = int(steps) // interval_timesteps
            # An extra final evaluation in the same interval is shown in plots,
            # but cannot shorten the fixed-interval success criterion.
            if milestone == 0 or milestone == previous:
                continue
            expected_gap = 1
        else:
            milestone, expected_gap = episode, interval
        if previous is not None and milestone - previous != expected_gap:
            streak = []
        previous = milestone
        rate = result["summary"]["successRatePercent"]
        if rate is None or rate < threshold or steps is None:
            streak = []
            continue
        streak.append(result)
        if len(streak) == consecutive:
            return {
                "timestepsToThreshold": int(steps),
                "confirmationEpisode": episode,
                "streakStartTimesteps": int(streak[0]["trainingTimesteps"]),
            }
    return {"timestepsToThreshold": None, "confirmationEpisode": None, "streakStartTimesteps": None}


def collect_runs(root):
    runs = []
    for path in sorted(Path(root).rglob("conf.json")):
        config = json.loads(path.read_text())
        if config.get("algorithm") not in ("PPO", "DDQN") or config.get("experiments"):
            continue
        results = [json.loads(p.read_text()) for p in sorted((path.parent / "evaluation").glob("episode_*.json"))]
        if config["algorithm"] == "PPO":
            actor = config.get("network_actor", "unknown").upper()
            critic = config.get("network_critic", actor).upper()
            architecture = actor if actor == critic else f"{actor} actor / {critic} critic"
        else:
            architecture = config.get("network", "unknown").upper()
        runs.append({"path": path.parent, "config": config, "results": results,
                     "architecture": architecture, "algorithm": config["algorithm"],
                     "seed": config.get("seed")})
    return runs


def create_report(root, output_dir, threshold=None, consecutive=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = collect_runs(root)
    if not runs:
        raise ValueError(f"No training runs found under {root}")
    targets = {
        (r["config"].get("algorithm_options", {}).get("evaluation", {}).get("successThresholdPercent", 95.0),
         r["config"].get("algorithm_options", {}).get("evaluation", {}).get("consecutiveEvaluations", 3))
        for r in runs
    }
    if len(targets) > 1 and (threshold is None or consecutive is None):
        raise ValueError("Runs have different targets; specify --success-threshold and --consecutive-evaluations")
    default_threshold, default_consecutive = sorted(targets)[0]
    threshold = default_threshold if threshold is None else threshold
    consecutive = default_consecutive if consecutive is None else consecutive
    validate_target(threshold, consecutive)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in runs:
        options = run["config"].get("algorithm_options", {}).get("evaluation", {})
        milestone = sustained_success(run["results"], threshold, consecutive,
                                      options.get("intervalEpisodes", 10_000),
                                      interval_timesteps=options.get("intervalTimesteps"))
        usable = [r for r in run["results"] if r.get("trainingTimesteps") is not None]
        status = "reached" if milestone["timestepsToThreshold"] is not None else (
            "missing timestep metadata" if run["results"] and not usable else
            "insufficient evaluations" if len(usable) < consecutive else "not reached"
        )
        rows.append(dict(
            run=str(run["path"]), architecture=run["architecture"], algorithm=run["algorithm"],
            seed=run["seed"], successThresholdPercent=threshold, consecutiveEvaluations=consecutive,
            numEvaluations=len(run["results"]), status=status, **milestone,
        ))
    with (output_dir / "timesteps_to_success.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    groups = sorted({f"{r['architecture']} {r['algorithm']}" for r in runs})
    palette = plt.get_cmap("tab10")
    colors = {group: palette(i) for i, group in enumerate(groups)}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    metrics = (
        ("successRatePercent", "Success rate (%)"), ("meanReturn", "Episode return (mean)"),
        ("meanCompletionTimeSeconds", "Completion time, successes only (s)"),
        ("meanFinalAngularErrorRad", "Final absolute angular error (rad)"),
        ("meanFinalAngularSpeedRadPerSec", "Final absolute angular speed (rad/s)"),
    )
    for ax, (metric, title) in zip(axes.flat, metrics):
        seen = set()
        for run in runs:
            group = f"{run['architecture']} {run['algorithm']}"
            values = [r for r in run["results"] if r.get("trainingTimesteps") is not None
                      and r["summary"].get(metric) is not None]
            if not values:
                continue
            ax.plot([r["trainingTimesteps"] for r in values], [r["summary"][metric] for r in values],
                    color=colors[group], alpha=0.55, marker=".", label=group if group not in seen else None)
            seen.add(group)
        ax.set_title(title)
        ax.set_xlabel("Training timesteps (evaluation excluded)")
        ax.grid(alpha=0.2)
        if seen:
            ax.legend(fontsize=8)
    axes[0, 0].axhline(threshold, color="black", linestyle="--", label=f"{threshold:g}% target")
    axes[0, 0].set_ylim(0, 102)
    ax = axes[1, 2]
    seen = set()
    for run in runs:
        group = f"{run['architecture']} {run['algorithm']}"
        values = [r for r in run["results"] if r.get("trainingTimesteps") is not None]
        if not values:
            continue
        for key, style, label in (("timeouts", "-", "timeouts"), ("jointLimitViolations", "--", "joint limits")):
            ax.plot([r["trainingTimesteps"] for r in values],
                    [r["summary"]["failureBreakdown"][key] for r in values],
                    style, color=colors[group], alpha=0.55, marker=".",
                    label=f"{group}: {label}" if group not in seen else None)
        seen.add(group)
    ax.set_title("Failure counts per evaluation")
    ax.set_xlabel("Training timesteps (evaluation excluded)")
    ax.grid(alpha=0.2)
    if seen:
        ax.legend(fontsize=8)
    if not any(run["results"] for run in runs):
        fig.suptitle("No evaluation results yet")
    fig.tight_layout()
    fig.savefig(output_dir / "evaluation_metrics.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, max(4, 0.35 * len(rows))))
    labels = []
    for i, row in enumerate(rows):
        group = f"{row['architecture']} {row['algorithm']}"
        labels.append(f"{group}, seed {row['seed']}")
        steps = row["timestepsToThreshold"]
        if steps is not None:
            ax.scatter(steps, i, color=colors[group])
            ax.annotate(f" {steps:,}", (steps, i), va="center", fontsize=8)
        else:
            ax.text(0.02, i, row["status"], transform=ax.get_yaxis_transform(), va="center", fontsize=8)
    ax.set_yticks(range(len(rows)), labels)
    ax.invert_yaxis()
    ax.set_xlim(left=0, right=max(1_000_000, max((r["timestepsToThreshold"] or 0 for r in rows), default=0) * 1.2))
    ax.set_xlabel("Training timesteps at confirming evaluation")
    ax.set_title(f"Time to ≥{threshold:g}% success on {consecutive} consecutive evaluations")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "timesteps_to_success.png", dpi=160)
    plt.close(fig)

    summary = []
    for group in groups:
        subset = [r for r in rows if f"{r['architecture']} {r['algorithm']}" == group]
        reached = [r["timestepsToThreshold"] for r in subset if r["timestepsToThreshold"] is not None]
        summary.append({"architecture": group, "numRuns": len(subset), "numReached": len(reached),
                        "medianTimestepsAmongReachedRuns": statistics.median(reached) if reached else None})
    (output_dir / "success_summary.json").write_text(json.dumps({
        "successThresholdPercent": threshold, "consecutiveEvaluations": consecutive,
        "definition": "Timesteps at the last evaluation of the first qualifying streak; evaluation steps excluded.",
        "architectures": summary, "runs": rows,
    }, indent=2) + "\n")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/evaluation"))
    parser.add_argument("--success-threshold", type=float, help="Override percentage, e.g. 90")
    parser.add_argument("--consecutive-evaluations", type=int, help="Override streak length")
    args = parser.parse_args()
    create_report(args.runs_root, args.output_dir, args.success_threshold, args.consecutive_evaluations)
