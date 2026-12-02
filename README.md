# Spiking RL

Train PPO and DDQN controllers with spiking neural networks (SNNs), artificial
neural networks (ANNs), or mixed PPO actor/critic architectures. The elbow
experiments measure both reaching the target and settling within its velocity
tolerance across independent training seeds.

The training launchers automatically run `install_dependencies.sh` before importing
training packages, then use the project-local Python 3.12 environment. Start the
experiment directly from a normal terminal:

```bash
python3 run_experiments.py --config confExamples/elbow_snn_actor_ann_critic.json
```

Automatic setup covers `run_experiments.py`, `run.py`, `train.py`, `train_PPO.py`,
`train_DDQN.py`, `evaluation_report.py`, `resultAggregator.py`, and both environment
replay scripts (`visualizeRun.py` and `renderEpisode.py`). It preserves command-line
arguments and the current working directory. `run.py` also uses this interpreter
for its training subprocesses; the old `python_venv_path` environment setting is
no longer needed.

The installer creates `.venv` if needed and installs the versions in
`requirements-training.txt`. Repeated launches verify the installed versions and
dependency graph locally. They install packages only when something is missing,
incompatible, or newly added to the requirements. The launcher invokes the venv's
Python directly without setting `VIRTUAL_ENV` or changing `PATH`. Installation
errors stop the launcher before training begins.

You can also prepare the environment separately:

```bash
bash install_dependencies.sh
```

Setup needs Bash, Python 3.12, and either `uv` or a working `pip`. Set
`SPIKING_RL_PYTHON=/path/to/python3.12` to select a Python 3.12 executable for a new
environment. `requirements-training.txt` selects CPU PyTorch, matching the current
PPO trainer, and MyoSuite 2.x with its compatible Gymnasium and MuJoCo versions.
These replace the older full-machine `requirements.txt` export for this experiment.

To start on another server without cloning, copy `run.py`, your `conf.json`, and
your existing `.env` with an explicit `code_base_link` into an empty folder, then
run `python3 run.py` there. The launcher downloads the configured GitHub project
using only Python's standard library, then installs dependencies and starts your
config. There is no built-in repository fallback: without an explicit
`code_base_link`, neither launcher contacts GitHub. An already downloaded project
can run locally; missing required files cause a clear error instead of a download.
Local `conf.json`, `.env`, and `studios.json` files are preserved during downloads.
The server still needs the setup prerequisites listed above.
Publish the matching project changes to the selected GitHub repository and branch
before copying the launcher. The archive must include `bootstrap.py`,
`install_dependencies.sh`, `requirements-training.txt`, and `run_experiments.py`;
the launcher rejects an incomplete version before replacing any local files.

Configure the repository in your existing `.env` beside `run.py`. The branch is
optional and defaults to `main`; explicitly supplied environment variables take
precedence over the file:

```dotenv
code_base_link=owner/repository
code_base_branch=main
```

When `code_base_link` is configured, both `run.py` and `run_experiments.py` check
GitHub before dependency setup and training. They share a local
`.github-update.json` file containing the repository, branch, and last successfully
downloaded commit ID. If that ID still matches GitHub and the required project
files exist, they skip downloading the archive. Otherwise they download the exact
commit, update both launchers, save the new ID after a successful installation,
and restart the selected launcher with its original arguments. The record is
ignored by Git. Changing repository/branch or deleting the record forces a new
download; missing required files are repaired even if the commit is unchanged.

Local `conf.json`, `.env`, and `studios.json` files, plus an existing file selected
with `--config`, are preserved. The launchers do not create environment/config
files or export settings into the process environment. Existing `.env` values are
read into a local dictionary; inline `--forceconfig --config '<JSON>'` settings
remain in memory and do not create or replace the input `conf.json`. The commit-ID
cache and experiment output snapshots are still written as run records.
Set `code_base_link=.` to disable GitHub updates,
or pass `--skipupdate` to either launcher to run the local project without a
GitHub check. Both also accept `--onlyupdate` to check/download without installing
dependencies or training; help and instance-status commands skip GitHub checks.
For example:

```bash
python3 run_experiments.py --onlyupdate
python3 run_experiments.py --skipupdate --config conf.json
```

Launches with GitHub updates enabled require network access for the small commit
check, even when the archive download is skipped. Dependency installation
requires package index access when packages need installing.

The elbow comparison configuration is in `confExamples/elbow_comparison.json`.
Run the experiment with:

```bash
python run_experiments.py --config confExamples/elbow_comparison.json
```

This trains **10 independent seeds per architecture** (10 ANN and 10 SNN trials),
each for exactly **1,000,000 training environment timesteps**. Each trial creates
fresh networks, optimizers, and replay buffers in a separate process and directory.
PPO supports matching and mixed actor/critic architectures. Seeds are paired across
architectures for comparison, while each trial trains independently. Increase `experiments.numRuns`
and provide the same number of distinct `experiments.seeds` to run more trials.
The existing `agents` setting is not the number of independent sessions.

For **10 independent runs with an SNN actor and ANN critic**, use:

```bash
python3 run_experiments.py --config confExamples/elbow_snn_actor_ann_critic.json
```

To customize this setup locally, copy the example to `conf.json` and edit it:

```bash
cp confExamples/elbow_snn_actor_ann_critic.json conf.json
python3 run_experiments.py --config conf.json
```

`conf.json` is ignored by Git; the versioned examples contain the shared settings.
The batch configuration is:

```json
"experiments": {
    "numRuns": 10,
    "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    "architectures": [{"actor": "snn", "critic": "ann"}]
}
```

The current elbow PPO examples use these settings:

| Setting | Value |
| --- | --- |
| Actor / critic | SNN / ANN in the mixed example |
| Hidden layers | 64, 64 for each network |
| SNN simulation steps / beta | 15 / 0.95 |
| Learning rate | 0.0003 |
| Actor and critic gradient norm limit | 0.5 each |
| Position-only bonus (`inRangeTheta`) | 0 |
| Joint position-and-speed bonus / success bonus | 1 / 50 |
| Target angle / position tolerance | 100 degrees / approximately ±5 degrees |
| Velocity tolerance / consecutive suitable steps | ±0.01 rad/s / 10 |
| Evaluation interval | 100,000 training steps, plus at completion |
| Evaluation cases | 100 fixed initial angles from 0.1 to 2.2 rad |

Each PPO pair sets `network_actor` and `network_critic` independently, retaining
their respective `network_actor_options` and `network_critic_options`. Configure
the SNN timestep count and beta in the options for whichever network uses an SNN.
To compare multiple combinations, list them together, for example
`["ann", "snn", {"actor": "snn", "critic": "ann"}]`. Strings select matching
architectures; explicit objects select actor/critic pairs. Each entry receives
10 independent runs. DDQN continues to accept ANN/SNN strings only.
Mixed trial directories include both architectures, such as
`snn_actor_ann_critic_seed_0`, and figures label them as `SNN actor / ANN critic`.

Results go to `runs_data/experiment_<timestamp>_<id>/`. Set `"continue_run": true`
in `conf.json` to automatically resume the newest matching experiment when running
`python3 run_experiments.py` or `python3 run.py --skipupdate`. The runner defaults
to `conf.json` and compares saved configuration values, ignoring JSON formatting,
key order, and the `continue_run` switch itself. A changed configuration or
`"continue_run": false` starts a new experiment. `--forcenewrun` also forces a new
experiment. Completed experiments are reused without retraining their trials.
Each experiment saves its input configuration in `experiment_config.json`.
Older experiments without this snapshot are matched using their trial manifest;
the input configuration is recorded on their next resume.

You can also select an experiment explicitly with `--output-dir`, regardless of
`continue_run`; its configuration must match. Completed trials are skipped, and
unfinished trials resume their own checkpoints. `max_run_time` limits each training process;
the runner resumes successive processes until each trial reaches its timestep
budget. The batch is not limited by `train_max_time`. A failed process stops the
runner so its error can be inspected. This runner does not update repository files
or send notifications. If `conf.json` contains the same `experiments` block,
`python run.py --skipupdate` also starts the experiment.

By default, every **100,000 training timesteps**, learning pauses and the frozen,
greedy controller runs **100 evaluation episodes** using the predefined physical
elbow angles in `algorithm_options.evaluation.initialAnglesRad`, zero initial speed,
and the configured muscle activation. Evaluation uses a separate environment and
copies of the policy and observation normalizer, with gradients disabled. It
preserves training RNG state and does not add replay samples, update normalization
statistics, or increment the training timestep count. Learning resumes afterward.
Evaluations run at the first completed-episode boundary at or after each step
milestone, so the saved timestep may exceed the milestone by up to one episode.
Set `algorithm_options.evaluation.intervalTimesteps` to change the interval;
legacy `intervalEpisodes` schedules remain supported. Specify exactly one interval.
With `evaluateAtEnd: true`, the final training budget or episode limit also
triggers an evaluation, including when it precedes the first milestone. Restarting
a time-limited process preserves the schedule and does not repeat saved evaluations.

Each `evaluation/episode_<number>.json` saves the training timestep, all test
episodes, and aggregate metrics: success percentage over all 100 episodes, episode
return, completion time for successes only, final absolute angular error (rad),
final absolute angular speed (rad/s), and counts of timeouts and joint-limit
violations, plus timeout percentage. The checkpoint in `best/checkpoint.pth` stores
the policy with the highest evaluation success rate, its optimizer state and its
evaluation result. Ties preserve the earlier policy. The regular checkpoint still
tracks the latest training state for resuming. Success uses the environment's
reaching-and-stabilization criterion:
both angle and speed must stay within their configured suitable ranges for
`targetStepsInRange` consecutive steps (default 10). Missing physical metadata is
reported as `null` for other environments.

Every training episode's seed, physical initial angle, and angular velocity are
saved in `episode_initial_conditions.jsonl` and checkpoint history, including
when debug logging is disabled. Evaluation records also save each test seed,
initial angle, and full initial state. Angles are captured before observation
normalization. `seed` identifies a training session; the saved per-episode seed
determines that episode's reset. Replaying a trajectory also requires the saved
policy and actions.

Training PNGs in each trial directory refresh after every completed PPO batch,
including the final batch, with updated actor/critic losses and all completed
episodes in that batch. The displayed loss averages update after each batch too.
PPO clips actor and critic gradients separately using
`algorithm_options.maxGradNorm` (default `0.5`). Its gradient plot reports both
networks' mean norms before clipping for each updated batch; layer norms in history
are measured after clipping. Spike averages use each episode's step count.
Checkpoint history and `training_details.json` also report rolling success,
timeout percentage, final absolute angle error and final absolute speed over the
last 100 episodes (or all available episodes during startup).
DDQN and the legacy trainer refresh their training plots after each completed
episode. A currently running episode appears in training plots after its batch
finishes for PPO, or after the episode finishes for DDQN.

Aggregate evaluation figures are refreshed after each completed trial, and can also be generated during
training or for an existing collection of runs:

```bash
python evaluation_report.py runs_data/experiment_<timestamp>_<id> --output-dir analysis/evaluation
python evaluation_report.py runs_data/experiment_<timestamp>_<id> --success-threshold 90 --consecutive-evaluations 3
```

`evaluation_metrics.png` shows held-out metrics for all seeds; each line is one
trial. `timesteps_to_success.png` shows every ANN/SNN trial's training timesteps
needed to confirm **at least 95% success on three consecutive evaluations**.
Change `algorithm_options.evaluation.successThresholdPercent` (percentage, default
95) or `consecutiveEvaluations` (default 3), or use the reporting overrides above.
Confirmation is recorded at the **third qualifying evaluation**, with the start
of that streak also saved in `timesteps_to_success.csv`. Gaps in scheduled
evaluations break a streak. Runs that do not qualify remain visible; they are not
assigned a fabricated timestep or included in the median for reached runs.
`success_summary.json` includes each architecture's reached/total counts and
median among reached runs, plus all individual results.

Step-based streaks use consecutive scheduled milestones, allowing episode-boundary
overshoot. An extra final evaluation within the same step interval cannot shorten
the three-evaluation confirmation requirement. Legacy runs scheduled by episodes
may finish before their first evaluation. Figures explicitly mark runs with
insufficient evaluations. Historical evaluation files without a training timestep
cannot establish a timestep-to-success result.

The elbow PPO configurations use a `0.0003` learning rate and disable the
position-only reward (`inRangeTheta: 0`). The joint position-and-speed reward and
success bonus remain enabled, so lingering in the angle band alone no longer
earns a positive per-step bonus. These reward changes require a new experiment;
the runner's configuration matching keeps earlier experiment results separate.

Saved outputs have this layout:

```text
runs_data/experiment_<timestamp>_<id>/
  experiment_config.json          # Original input settings
  experiment.json                 # Full trial manifest
  snn_actor_ann_critic_seed_0/     # One directory per architecture and seed
    conf.json
    <model>.pth                   # Latest resumable checkpoint
    best/checkpoint.pth           # Highest evaluation success rate
    evaluation/episode_*.json     # Fixed-case evaluation records and summaries
    episode_initial_conditions.jsonl
    training_details.json         # Lightweight training progress
    episode_rewards.png
    training_process.png
    actor_critic_loss.png
    gradient_norms.png
  figures/
    evaluation_metrics.png
    timesteps_to_success.png
    timesteps_to_success.csv
    success_summary.json
```

After preparing dependencies, run the test suite with:

```bash
MPLCONFIGDIR=/tmp/spiking-rl-matplotlib .venv/bin/python -m unittest discover -s tests -q
```

The suite checks evaluation scheduling, exact training step limits, checkpoint
resume behavior, best-policy retention, gradient clipping, spike statistics,
physical elbow metrics and rewards, experiment isolation, and dependency setup.

---
 
Direct local experiments use the selected JSON configuration. The legacy launcher
and optional upload, notification, and Studio workflows can also use these local
files, which are ignored by Git:

1. *.env*  
    ```
    session_name = <name of the session>
    huggingface_read = <read token for huggingFace>
    huggingface_write = <write token for huggingFace>
    repo_ID = <huggingFace repo ID>
    code_base_link = <github repo ID to update the files to the latest version before training>
    telegram_bot_token = <Token of the telegram bot which the user will receive messages from>
    telegram_chat_id = <Telegram chat id to send update messages to>
    ```
2. *conf.json*: Different algorithms have different config file architectures. Please refer to `confExamples` folder for examples.
3. *studios.json*
    ```
    {
        "studio_1": {
            "user": "testName", <-- Session name>
            "apiKey": "...", <-- lightning ai api key
            "userID": "...", <-- lightning ai user ID
            "teamspaceName": "Vision-model", <-- lightning ai api teamspace name
            "studioName": "paper_no.6", <-- lightning ai api studio name
            "commandToRun": "python /teamspace/studios/this_studio/run.py" <-- Command to run
        },
    }
    ```
  
---
  
# Custom environments

The scripts support custom environments as well; however, there are couple of points to note before you start constructing your environment:

1. In most of the code, we have assumed that the user is using a gymnasium (introduced by OpenAI) environment to train on. So if you want to make your own environment, it is best to write it as a custom gymnasium environment.

2. The environment should have a `reset(seed)` command in which by giving a certain seed, it resets the environment to the initial conditions generated by that seed only. For custom gymnasium environments, there should be a `registerEnv()` function in the environment's file that registers it.

3. It should have a `step(action)` function that takes a single step in the environment using this action. This function should return following variables respectively:

    - environment state (observation): The state of the environment after the step is taken, should be an array.

    - reward: The reward that the agent acquired after taking the step, should be float or int.

    - terminated: If the episode is terminated, returns true, else it returns false.

    - truncated: If the episode is truncated, returns true, else it returns false.

    - info: Any extra information that you may need to be returned after taking a step should be returned here. Can be a dictionary. The info dictionary should have  akey called `isWon` which returns true if the episode is won, else it returns false. 

4. Should have two properties: `nObservationSpace` and `nActionSpace` which are the number of variables in the observation space and number of actions respectively.

5. Optionally, you can add a `plotProgress` function which plots the training progress of the environment' this function will be ran periodically, so it is best you implement saving of the figures, etc.

6. If you want to save something at the end of each episode, so you could access it later when training finishes, save it in the `envSave` property of the environment.



---

# Description of the files and folders

1. *serverRunner/:* A directory for running the automated training runs. This folder requires node.js to be installed on machine. Run the file *trainingRunner.js* to start the training which will get all provided **lightning AI** studios (located in *studios.json*) to run, run them with a pre-defined delay with a 4 hour delay between each batch of run. This will help with staying in the free hours of the platform (First 4 hours are free). The javascript file runs *sendReq.py* to run the studios which sends a command to run the `commandToRun` key in studios.json. The script is coded so to work in the scheme of *fire and forget* and after making a request to run the command in the studio, nothing else is checked with it and after a set amount of time has passed, *trainingRunner.js* will kill the child process. So NO feedback is given to the user and the training is done in the background. This should be done seperately on the train.py file.

2. *models.py:* A file containing necessary calsses to define the network architectures. Currently SNNs (Spiking Neural Networks) and classic ANNs are supported.

3. *run.py:* Launches the selected PPO/DDQN trainer or experiment runner using *.env* and *conf.json*. Both launchers check GitHub's latest commit against `.github-update.json`, download changed project files before dependency setup, and restart to use the downloaded code. Local settings are preserved. Pass `--forcenewrun` to start a new run regardless of the config's resume setting. There are multiple ways to use this file:
    * Run the file stand alone using `python run.py`. This results in applying the latest version of the code to the repository and then running *train.py* with the arguments provided in *.env* and *conf.json* files.  
    Running the file with a `--forcenewrun` flag will force the training to start from scratch and not contunue the latest run (If "continue_run" is set to true in *conf.json* file), regardless of *conf.json* file.
    * Run the file with a `--forceconfig` flag which with doing so, the app will disregard all of the configs present  in the *conf.json* file. With passing the `--forceconfig` flag, the app expects you to pass the entire configuration as a JSON string with `--config <JSON string>` argument.
    * Run with `--skipupdate` flag to skip updating the code base and directly start training.
    * Run with `--onlyupdate` flag to only update the code base and not start training.
    * Add `--monitorinstances` flag when running the file to monitor the instances running in the background.
    * Run with `--onlyshowrunninginstances` flag to only show the instances running in the background and not start training.
    * Run with `--forcemultipleruns` flag if you want to have multiple instances of run.py running in the background. By default, the app will have only one instance of run.py running in the background.

4. *train.py:* Performs the training process. Shouldn't be ran stand-alone.

5. *utils.py:* Houses the utility functions necessary to keep the entire repo working.

6. *resultAggregator.py:* Aggregates all training runs' results and processes them. 
    * Run with `--check_duplicate_config` flag followed by `--config <JSON string>` argument to check for duplicate configurations in all the previous runs. This helps us avoid running the same configuration twice.
    * Run with `--upload_to_telegram` flag to upload all the results ina zip file to a telegram bot and send it to a specified chatID (*Bot's key and the chatID should be denoted in .env file*)

---
  
# Supported algorithms

1. *DDQN*:  
    The algorithm uses two networks, *Q_Network* and *Target Q-Network* for getting the actions for each timestep. Initially, both networks should have the same weights. Its important to know that both networks should have identical structures, therefore they should both be ANN or SNN networks.
2. *PPO*:
    The algorithm uses two networks, *Actor Network* and *Critic Network* for getting the actions for each timestep. It is not necessary for both networks to be identical, therefore a mixture of ANN and SNN networks can be used in this algorithm.


