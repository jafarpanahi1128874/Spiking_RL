"""Run seeding and physical initial-condition records shared by both trainers."""

import json
from pathlib import Path
import random

import numpy as np


def seed_training(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def initial_condition(env, info):
    """Use physical state, before policy observation normalization."""
    angle = info.get("angleRad")
    velocity = info.get("angularVelocityRadPerSec")
    if angle is None:
        state = getattr(getattr(env, "unwrapped", env), "state", None)
        if state is not None and np.asarray(state).shape == (2,):
            angle, velocity = state
    return {
        "initialAngleRad": float(angle) if angle is not None else None,
        "initialAngularVelocityRadPerSec": float(velocity) if velocity is not None else None,
    }


def episode_seed(run_seed, episode):
    # Separate generator: resuming an episode never reuses earlier episode seeds.
    return int(np.random.SeedSequence([run_seed, episode]).generate_state(1)[0])


def write_episode_start(output_dir, episode, seed, run_seed, initial, *, history=None):
    """Rebuild from the checkpoint on resume, then append once per training episode."""
    path = Path(output_dir) / "episode_initial_conditions.jsonl"
    rows = history if history is not None else [dict(
        initial, episode=episode, seed=seed, runSeed=run_seed,
    )]
    with path.open("w" if history is not None else "a") as stream:
        for row in rows:
            record = {key: row.get(key) for key in (
                "episode", "seed", "runSeed", "initialAngleRad", "initialAngularVelocityRadPerSec",
            )}
            stream.write(json.dumps(record, allow_nan=False) + "\n")
