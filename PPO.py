import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal, Categorical
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from models import *
import time, os, random
import json
from utils import plotEpisodeReward, plotTrainingProcess, plotGradientNorms, loadNetwork, saveModel, checkWinCondition
from evaluation import PeriodicEvaluation, terminal_metrics, summarize_training
from experiment_utils import initial_condition, episode_seed, write_episode_start

class PPO:
    def __init__(self, sessionName, args, networks):
        """
        Initializes the PPO agent with the given environment.

        Args:
            sessionName (str): The name of the session, mostly the server's given name in which we are training
            
            args (dict): A dictionary containing hyperparameters and configurations. Must include:
                - General parameters:
                - name: Project name (Different from session name)
                - hidden_layers: List of integers defining the number of nodes in each hidden layer
                - learning_rate: Learning rate for the optimizer
                - extra_info: Additional information as a string
                - continue_run: Boolean flag to continue from last checkpoint
                - debug: Boolean flag for debug mode, in which, extra data is saved in a directory for debugging purposes
                - stop_learning_at_win_percent: Percentage threshold of latest 100 won episodes where we stop updating networks
                - upload_to_cloud: Boolean flag to upload the model and training data to the cloud
                - local_backup: Boolean flag to save a local backup of the model and training data
                - agents: Number of parallel agents/environments to run (Defaults to 1)
                - maxNumTimeSteps: Maximum number of time steps per episode
                - max_run_time: Maximum run time for this training session (in seconds)
                - run_save_path: The path to save the training data and model
                - action_space: List of available actions to take in the environment
                - env: The environment object
                - stateSize: The size of the state space
                
                - PPO specific parameters:
                - timeStepsPerBatch: Number of time steps to collect per batch
                - gamma: Discount factor for future rewards
                - nUpdatesPerIteration: Number of update iterations per batch
                - clip: Clipping parameter for PPO

            networks (dict): A dictionary containing the neural network object's to be used in training. Must include:
                - architecture: Network architecture type (e.g., 'ann' or 'snn')
                - qNetwork_model: The main Q-network model (PyTorch nn.Module)
                - targetNetwork_model: The target Q-network model (PyTorch nn.Module)
                - optimizer_main: The optimizer for the main Q-network (PyTorch optimizer)
                - optimizer_target: The optimizer for the target Q-network (PyTorch optimizer)
        """

        # Check if all required arguments are present
        # args - General parameters for training
        assert "name" in args, "Project name is required in args"
        assert "extra_info" in args, "Extra info flag is required in args"
        assert "continue_run" in args, "Continue run flag is required in args"
        assert "debug" in args, "Debug mode flag is required in args"
        assert "stop_learning_at_win_percent" in args, "Stop learning percent is required in args"
        assert "upload_to_cloud" in args, "Upload to cloud flag is required in args"
        assert "local_backup" in args, "Local backup flag is required in args"
        assert "max_run_time" in args, "Maximum run time for this training session is required in args"
        assert "run_save_path" in args, "The path to save the training data and model is required in args"
        assert "action_space" in args, "Action space is required in args (Should be a list of available actions)"
        assert "env" in args, "The environment object is required in args"
        assert "env_options" in args, "The environment options is required in args"
        assert "stateSize" in args, "The size of the state space is required in args"
        assert "stop_condition" in args, "Stop conditions should be emphasized in stop_condition"

        # args - Specific parameters for PPO
        assert "timeStepsPerBatch" in args["algorithm_options"], "Number of time steps per batch is required in args"
        assert "learning_rate" in args["algorithm_options"], "Learning rate is required in args"
        assert "gamma" in args["algorithm_options"], "Discount factor (gamma) is required in args"
        assert "nUpdatesPerIteration" in args["algorithm_options"], "Number of updates per iteration is required in args"
        assert "clip" in args["algorithm_options"], "Clipping parameter is required in args"
        assert "maxNumTimeSteps" in args["algorithm_options"], "Maximum number of time steps per episode is required in args"
        assert "entropyCoef" in args["algorithm_options"],  "For PPO, entropy is necessary. If you want to disregard adding enthropy, pass 0"
        assert "advantage_method" in args["algorithm_options"], "Advantage method is required in args (e.g., monte_carlo, gae)"
        assert "maxEpisodesCount" in args["algorithm_options"], "Maximum number of episodes to train is required in args"

        # networks
        assert "network_actor" in args, "actor network type is required in args (e.g., ann or snn)"
        assert "network_actor_options" in args, "actor network options is required in args (e.g., ann or snn)"
        assert "network_critic" in args, "critic network type is required in args (e.g., ann or snn)"
        assert "network_critic_options" in args, "critic network options is required in args (e.g., ann or snn)"
        assert "hidden_layers" in args["network_critic_options"], "Hidden layers for critic network is required in args"
        if args["network_actor"] == "snn":
            assert "snn_beta" in args["network_actor_options"], "SNN beta parameter is required in args for SNN"
            assert "snn_tSteps" in args["network_actor_options"], "SNN time steps parameter is required in args for SNN"
        if args["network_critic"] == "snn":
            assert "snn_beta" in args["network_critic_options"], "SNN beta parameter is required in args for SNN"
            assert "snn_tSteps" in args["network_critic_options"], "SNN time steps parameter is required in args for SNN"
        assert "actorNetwork" in networks, "actorNetwork model is required in networks dictionary"
        assert "criticNetwork" in networks, "criticNetwork model is required in networks dictionary"
        assert "optimActor" in networks, "Actor network's optimizer is required in networks dictionary"
        assert "optimCritic" in networks, "Critic network's optimizer is required in networks dictionary"

        if "agents" in args: 
            if 1 < args["agents"]: raise Exception("For now, only 1 agent is supported. Setting agents to 1.") #TODO: Add support for parallel agents

        if args["algorithm_options"]["advantage_method"] == "gae":
            assert "gae_lambda" in args["algorithm_options"], "GAE lambda parameter is required in args for GAE advantage method"
        
        for name in ("maxEpisodes", "maxAvgPoint", "maxTimesteps"):
            limit = args["stop_condition"].get(name)
            if limit is None:
                continue
            if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not np.isfinite(limit):
                raise ValueError(f"stop_condition.{name} must be a finite number or null")
            if name != "maxAvgPoint" and (limit < 0 or int(limit) != limit):
                raise ValueError(f"stop_condition.{name} must be a nonnegative integer")

        # Set pytorch parameters: The device (CPU or GPU) and data types
        self.device = torch.device("cpu") # Force CPU for now. TODO: Add support for GPU => torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        self.dtype = torch.float

        # Set training hyperparameters
        self.sessionName = sessionName
        self.projectName = args["name"]
        self.extraInfo = args["extra_info"] if 'extra_info' in args else ""
        self.continueLastRun = args["continue_run"]
        self.debugMode = args["debug"]
        self.stopLearningPercent = args["stop_learning_at_win_percent"]
        self.uploadToCloud = args["upload_to_cloud"]
        self.localBackup = args["local_backup"]
        self.NUM_ENVS = args["agents"] if 'agents' in args else 1
        self.maxRunTime = args["max_run_time"]
        self.uploadInfo = args["uploadInfo"] if self.uploadToCloud else {}
        self.runSavePath = args["run_save_path"]
        self.actionSpace = args["action_space"]
        self.nActions = len(self.actionSpace)
        self.env = args["env"]
        self.envName = args["envName"]
        self.envOptions = args["env_options"]
        self.stateSize = args["stateSize"]
        self.stop_condition = args["stop_condition"]
        self.runSeed = args.get("seed", 0)
        self.managedExperiment = args.get("managed_experiment", False)
        self.evaluation = PeriodicEvaluation(
            args["algorithm_options"].get("evaluation"), self.env, self.envOptions,
            output_dir=os.path.join(self.runSavePath, "evaluation"),
        )

        # Normalizer functions (if any)
        self.normalizer = None
        self.normalizeObservations = False
        if args["env_options"].get("observationNormalization", False):
            if not hasattr(args["env_options"].get("obsNormalizer", None), "normalize"):
                raise ValueError("The obsNormalizer function must have a 'normalize' method")
            
            if(args["customEnvironment"]):
                # If a custom environment is used, it should have a normalize() method itself 
                self.normalizer = self.env
            else: 
                self.normalizer = args["env_options"].get("obsNormalizer", None)
            self.normalizeObservations = True

        # PPO parameters
        self.learningRate = args["algorithm_options"]["learning_rate"]
        self.maxGradNorm = args["algorithm_options"].get("maxGradNorm", 0.5)
        if (isinstance(self.maxGradNorm, bool) or not isinstance(self.maxGradNorm, (int, float))
                or not np.isfinite(self.maxGradNorm) or self.maxGradNorm <= 0):
            raise ValueError("maxGradNorm must be a finite positive number")
        self.timeStepsPerBatch = args["algorithm_options"]["timeStepsPerBatch"]
        self.gamma = args["algorithm_options"]["gamma"]
        self.nUpdatesPerIteration = args["algorithm_options"]["nUpdatesPerIteration"]
        self.clip = args["algorithm_options"]["clip"]
        self.maxNumTimeSteps = args["algorithm_options"]["maxNumTimeSteps"]
        self.entropyCoef = args["algorithm_options"]["entropyCoef"] # Increases the exploration by adding to loss.
        self.advantageMethod = args["algorithm_options"]["advantage_method"]
        self.gaeLambda = args["algorithm_options"]["gae_lambda"] if self.advantageMethod == "gae" else None
        self.totalEpisodes = args["algorithm_options"]["maxEpisodesCount"] # Total number of episodes to train

        self.avgWindow = 100 # The number of previous episodes for calculating the average episode reward

        # Handle the online/offline model saving parameters
        self.backUpData = {}
        self.modelDetails = f"{self.learningRate}_{self.clip}_{self.nUpdatesPerIteration}_{self.gamma}_{self.NUM_ENVS}_{self.extraInfo}"
        if self.uploadToCloud:
            self.uploadInfo["dirName"] = f"./{sessionName}-{self.projectName}_{self.modelDetails}"
        self.saveFileName = f"{self.projectName}_{self.modelDetails}.pth"

        # Neural network models and optimizers
        self.networkArchitecture = args["network_actor"]
        self.actorNetwork = networks['actorNetwork'].to(self.device, dtype = self.dtype)
        self.criticNetwork = networks['criticNetwork'].to(self.device, dtype = self.dtype)
        self.optimActor = networks['optimActor']
        self.optimCritic = networks['optimCritic']
        
        # Create our variable for the matrix.
        # Note that I chose 0.5 for stdev arbitrarily.
        self.cov_var = torch.full(size=(self.nActions,), fill_value=0.5)
        self.cov_mat = torch.diag(self.cov_var)

        # Necessary data to be collected during training
        self._last100WinPercentage = 0.0
        self.overallTimestep = 0
        self.startEpisode = 0
        self.lstHistory = None # A list of dictionaries for storing episode history
        self.lstActions = [] # Fills only if debugMode is active
        self.rewardsMem = [0] # Stores the reward of each episode
        self.actorLossMem = [0] # Stores the actor loss of each update
        self.criticLossMem = [0] # Stores the critic loss of each update
        self.avgReward = -999999 # The average reward of the last avgWindow episodes

        if self.continueLastRun:
            try:
                # Load necessary parameters to resume the training from most recent run 
                load_params = {
                    "evaluation": self.evaluation,
                    "normalizer": self.normalizer,
                    "critic_network": self.criticNetwork,
                    "actor_network": self.actorNetwork,
                    "optimizer_critic": self.optimCritic,
                    "optimizer_actor": self.optimActor,
                    "trainingParams": [
                        self.startEpisode, 
                        self.lstHistory, 
                        self.overallTimestep
                    ]
                }

                # NUM_ENVS is a constant and is defined when running the script for the first time, So we disregard re-loading it
                self.actorNetwork, self.criticNetwork, self.optimActor, self.optimCritic, self.startEpisode, self.lstHistory, self.overallTimestep = loadNetwork(os.path.join(self.runSavePath, self.saveFileName), "PPO", **load_params)
                
                self.actorNetwork = self.actorNetwork.to(self.device, dtype = self.dtype)
                self.criticNetwork = self.criticNetwork.to(self.device, dtype = self.dtype)

                print("Continuing from episode:", self.startEpisode)
            except Exception as e:
                print("Could not continue from the last run. Starting a new session. Error:", e)
                self.startEpisode = 0
                self.lstHistory = []
                self.overallTimestep = 0

        print(f"Device is: {self.device}")

        # Counters
        self._lastPrintTime = None
        self._trainingStartTime = None
        self._latestCheckpoint = None
        self.avgCriticLoss = 0.0
        self.avgActorLoss = 0.0

    def getActions(self, obs):
        """
        Note: actions will be deterministic when testing, meaning that the "mean" 
        action will be our actual action during testing. However, during training 
        we need an exploratory factor, which this distribution can help us with.
        """
        obs = torch.tensor(obs, dtype=torch.float32)
        # # For continuous action spaces, choose below:
        # mean, _ = self.actorNetwork(obs)  # Unpack the tuple to get only the tensor
        # dist = MultivariateNormal(mean, self.cov_mat)
        # action = dist.sample()
        logits, networkInfo = self.actorNetwork(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()  
        logProb = dist.log_prob(action)
        
        # Works only for discrete action spaces
        return int(action.item()), float(logProb.item()), networkInfo

    def rollout(self, episodeNumber):
        """
        Collect the data for each batch. Collected data are as follows:

        1. observations: (number of timesteps per batch, dimension of observation)
        2. actions: (number of timesteps per batch, dimension of action)
        3. log probabilities: (number of timesteps per batch)
        4. rewards: (number of episodes, number of timesteps per episode)
        5. reward-to-go's: (number of timesteps per batch)
        6. batch lengths: (number of episodes)

        Args:
            episodeNumber (int): The current episode number. Each rollot can 
            run multiple episodes until the timeStepsPerBatch is reached.
        
        """
        # The data collector
        batchObs = []
        batchActions = []
        batchLogProbs = []
        cumEpisodeRewards = []
        batchRewards = []
        batchRewardsToGo = []
        batchEpisodeLengths = []
        _stopTraining = False
        
        t = 0
        while t < self.timeStepsPerBatch:
            # Rewards per episode
            episodeRewards = []
            
            randomSeed = episode_seed(self.runSeed, episodeNumber + 1)
            startTimestep = t
            startTimestamp = time.time()
            obs, info = self.env.reset(seed = randomSeed)
            initial = initial_condition(self.env, info)
            write_episode_start(self.runSavePath, episodeNumber + 1, randomSeed, self.runSeed, initial)

            # Normalize observation
            if self.normalizeObservations:
                obs = self.normalizer.normalize(obs, update = True)

            initialObservation = np.copy(obs)
            
            _nActionInEpisode = np.zeros(self.nActions, dtype=int)
            # Debug info
            if self.debugMode:

                if self.networkArchitecture == "snn":
                    _totalSpikes = 0
                    _spikesPerLayer = [0 for _ in range(len(self.actorNetwork.layers))]

            terminated, truncated = False, False
            episodeActions = []
            for tEpisode in range(self.maxNumTimeSteps):
                t += 1
                
                # Collect observations
                batchObs.append(obs)
                action, logProb, networkInfo = self.getActions(obs)
                
                _nActionInEpisode[action] += 1
                if self.debugMode:
                    if self.networkArchitecture == "snn":
                        _totalSpikes += networkInfo["totalSpikes"]
                        _spikesPerLayer = [spikes + newFeedForwardSpikes for spikes, newFeedForwardSpikes in zip(_spikesPerLayer, networkInfo["spikesPerLayer"])]
                
                obs, reward, terminated, truncated, info = self.env.step(action)

                # Normalize observation
                if self.normalizeObservations:
                    obs = self.normalizer.normalize(obs, update = True)

                episodeRewards.append(reward)
                # Ensure we append a plain Python int
                batchActions.append(int(action))
                batchLogProbs.append(logProb)

                # Save actions if in debugMode
                if self.debugMode:
                    episodeActions.append(action)

                # Refresh during long episodes, using the shared one-second timer.
                self._lastPrintTime = self._printProgress(
                    1, self._lastPrintTime, self._trainingStartTime,
                    t=tEpisode + 1, episode=episodeNumber + 1,
                    finishTime=self._finishTime, latestCheckpoint=self._latestCheckpoint,
                    episodeStartTime=startTimestamp,
                    avgActorLoss=self.avgActorLoss,
                    avgCriticLoss=self.avgCriticLoss,
                    avgReward=self.avgReward,
                )
                
                if (terminated or truncated or self._finishTime < time.time()
                        or self._stopTraining_maxTimesteps(t)):
                    break
            
            episodeNumber += 1

            # Save the episode history
            self.lstHistory.append({
                "episode": episodeNumber,
                "seed": randomSeed,
                "runSeed": self.runSeed,
                **initial,
                "initialcondition": initialObservation, # Kept for backward compatibility
                "initialObservation": initialObservation,
                "points": sum(episodeRewards),
                "timesteps": t - startTimestep,
                "overallTimestep": int(self.overallTimestep + t),
                "duration": time.time() - startTimestamp,
                "finalEpisodeReward": reward, # For deducting if termination is for winning or losing
                "state": "terminated" if terminated else "truncated" if truncated else "none", # terminated or truncated or none
                "totalSpikes": _totalSpikes if self.networkArchitecture == "snn" and self.debugMode else None,
                "avgSpikes": _totalSpikes/(t - startTimestep) if self.networkArchitecture == "snn" and self.debugMode else None,
                "spikesPerLayer": _spikesPerLayer if self.networkArchitecture == "snn" and self.debugMode else None,
                "avgSpikesPerLayer": [spikes/(t - startTimestep) for spikes in _spikesPerLayer] if self.networkArchitecture == "snn" and self.debugMode else None,
                "nActionInEpisode": _nActionInEpisode,
                "totalGradientNorms": None,
                "layerWiseNorms": {},
                **terminal_metrics(info, truncated=truncated),
                "actions": episodeActions,
                "envSave": self.env.envSave if hasattr(self.env, "envSave") else None,
                "isWon": info["isWon"] if "isWon" in info else checkWinCondition(self.envName, lastEpisodeReward = reward)
            })
            
            self._last100WinPercentage = np.sum([1 if exp["isWon"] else 0 for exp in self.lstHistory[-100:]]) / 100

            # Store actions for this episode (only in debug mode)
            if self.debugMode:
                self.lstActions.append({
                    "episode": episodeNumber,
                    "initialcondition": initialObservation,  # Kept for backward compatibility
                    "initialObservation": initialObservation,
                    "seed": randomSeed,
                    "actions": episodeActions  # list of ints
                })


            # Upload the lightweight progress data to cloud
            if self.uploadToCloud:
                raise Exception("Upload to cloud not implemented for PPO yet")
            
            # Save progress info (with higher frequency)
            if (episodeNumber + 1) % 5 == 0 or episodeNumber == 2:
                # Save the details
                episodeData = {
                    "session_name": self.sessionName,
                    "episode": episodeNumber,
                    "reward": float(reward),
                    "avg_reward": float(self.avgReward),
                    "Win Percentage (last 100)": float(self._last100WinPercentage),
                    **summarize_training(self.lstHistory[-self.avgWindow:]),
                }
                
                with open(os.path.join(self.runSavePath, f"training_details.json"), 'w') as f:
                    json.dump(episodeData, f, indent=2)
                
            batchEpisodeLengths.append(tEpisode + 1)
            batchRewards.append(episodeRewards)
            cumEpisodeRewards.append(np.array(episodeRewards).sum())
                        
            self.avgReward = float(np.mean([row["points"] for row in self.lstHistory[-self.avgWindow:]]))

            # Include the current batch, which learn() has not counted yet.
            if self._finishIfLimitReached(episodeNumber, t):
                _stopTraining = True
                break
            # Update before evaluating at the first episode boundary past a milestone.
            if (self.evaluation.is_due(episodeNumber, self.overallTimestep + t) or episodeNumber >= self.totalEpisodes
                    or self._finishTime < time.time()):
                break

        batchObs = torch.from_numpy(np.asarray(batchObs, dtype=np.float32))
        # Use torch.long for Categorical distribution actions | torch.float32 for MultivariateNormal distribution actions
        # Robustly convert actions to a 1D int64 tensor to avoid 'len() of unsized object'
        actions_array = np.asarray(batchActions)
        if actions_array.ndim == 0:
            actions_array = actions_array[None]
        batchActions = torch.from_numpy(actions_array.astype(np.int64))
        batchLogProbs = torch.tensor(batchLogProbs, dtype=torch.float32)
        batchRewardsToGo = self.computeRewardsToGo(batchRewards)
        return batchObs, batchActions, batchLogProbs, batchRewardsToGo, batchEpisodeLengths, batchRewards, cumEpisodeRewards, _stopTraining
    
    def computeRewardsToGo(self, batchRewards):
        """
        Calculates cumulative future rewards for each time step.
        In each timestep, calculates the total discounted sum of future rewards 
        until the episode ends.
        """
        # The rewards-to-go per episode in each batch
        batchRewardsToGo = []
        
        for episodeRewards in reversed(batchRewards):
            discountedReward = 0
            
            for rew in reversed(episodeRewards):
                discountedReward = rew + discountedReward * self.gamma
                batchRewardsToGo.insert(0, discountedReward)
        
        batchRewardsToGo = torch.tensor(batchRewardsToGo, dtype=torch.float32)
        
        return batchRewardsToGo
    
    def learn(self):
        self.lstHistory = [] if self.lstHistory == None else self.lstHistory
        _stopTraining = False
        write_episode_start(self.runSavePath, None, None, self.runSeed, {}, history=self.lstHistory)

        t = self.overallTimestep
        episode = self.startEpisode
        self._lastPrintTime = time.time()
        self._trainingStartTime = time.time()
        _finishTime = self._trainingStartTime + self.maxRunTime
        self._finishTime = _finishTime

        if self.lstHistory:
            self.avgReward = float(np.mean([row["points"] for row in self.lstHistory[-self.avgWindow:]]))
        final = (episode >= self.totalEpisodes or self._stopTraining_maxTimesteps()
                 or self._stopTraining_maxEpisodes(episode) or self._stopTraining_maxAvgPoint(self.avgReward))
        if self._evaluate(episode, final=final) is not None and self.localBackup:
            self._saveCheckpoint(episode)
        if self._finishIfLimitReached(episode):
            return self.rewardsMem, self.actorLossMem, self.criticLossMem

        while episode < self.totalEpisodes:
            batch_start_episode = episode
            # Collect data for each batch
            batchObs, batchActions, batchLogProbs, batchRewardsToGo, batchEpisodeLengths, batchRewards, cumEpisodeRewards, _stopTraining = self.rollout(episode)
            episode += len(batchEpisodeLengths)
            self.rewardsMem.extend(cumEpisodeRewards)
            
            # Increment time step
            t += np.sum(batchEpisodeLengths)
            self.overallTimestep = t

            # Calculate V_{phi,k}
            V, _, _ = self.evaluate(batchObs, batchActions)

            # Calculate A_{phi,k}
            # advantage = self.calculateAdvantage(methods='monte_carlo', batchRewardsToGo = batchRewardsToGo, V = V)
            advantage = self.calculateAdvantage(methods = 'gae', batchRewards = batchRewards, V = V, batchEpisodeLengths = batchEpisodeLengths)
            advantage = self.noramlizeAdvantage(advantage).detach()
            
            if self._last100WinPercentage < self.stopLearningPercent:
                # Aggregate losses for this batch (to map them to episodes)
                batchActorLosses = []
                batchCriticLosses = []
                actorNorms, criticNorms = [], []
                for i in range(self.nUpdatesPerIteration):
                    V, currentLogProbs, entropy = self.evaluate(batchObs, batchActions)
                    ratio = torch.exp(currentLogProbs - batchLogProbs)
                    surr1 = ratio * advantage
                    surr2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * advantage
                    # Actor loss with entropy bonus
                    actorLoss = -torch.min(surr1, surr2).mean() - self.entropyCoef * entropy.mean()
                    criticLoss = nn.MSELoss()(V, batchRewardsToGo)
                    self.actorLossMem.append(actorLoss.item())
                    self.criticLossMem.append(criticLoss.item())

                    # Per-batch aggregation, keeping them to add their average amount to self.lstHistory
                    batchActorLosses.append(actorLoss.item())
                    batchCriticLosses.append(criticLoss.item())
                    
                    # Calculate gradients and perform backward propagation for actor network
                    self.optimActor.zero_grad()
                    actorLoss.backward()
                    actorNorms.append(float(torch.nn.utils.clip_grad_norm_(self.actorNetwork.parameters(), self.maxGradNorm)))
                    self.optimActor.step()
                    
                    # Calculate gradients and perform backward propagation for critic network
                    self.optimCritic.zero_grad()
                    criticLoss.backward()
                    criticNorms.append(float(torch.nn.utils.clip_grad_norm_(self.criticNetwork.parameters(), self.maxGradNorm)))
                    if self.debugMode:
                        _, actorLayers = computeGradientNorms(self.actorNetwork)
                        _, criticLayers = computeGradientNorms(self.criticNetwork)
                    self.optimCritic.step()
                
                # Map the average losses of this batch to its episodes
                avgActorLossBatch = float(np.mean(batchActorLosses)) if len(batchActorLosses) > 0 else None
                avgCriticLossBatch = float(np.mean(batchCriticLosses)) if len(batchCriticLosses) > 0 else None
                nEpisodesInBatch = len(batchEpisodeLengths)
                for hist in self.lstHistory[-nEpisodesInBatch:]:
                    hist["avgActorLoss"] = avgActorLossBatch
                    hist["avgCriticLoss"] = avgCriticLossBatch
                    hist["actorGradientNorm"] = float(np.mean(actorNorms))
                    hist["criticGradientNorm"] = float(np.mean(criticNorms))
                    if self.debugMode:
                        # Legacy fields remain critic-only, now measured after clipping.
                        hist["totalGradientNorms"], hist["layerWiseNorms"] = computeGradientNorms(self.criticNetwork)
                        hist["actorLayerWiseNorms"] = actorLayers
                        hist["criticLayerWiseNorms"] = criticLayers
            else:
                print(f"The network update as the last 100 episodes win percentage is {self._last100WinPercentage:.2f}% which is above the threshold of {self.stopLearningPercent:.2f}%")
                # Still set None to make plotting easier
                nEpisodesInBatch = len(batchEpisodeLengths)
                for hist in self.lstHistory[-nEpisodesInBatch:]:
                    hist["avgActorLoss"] = None
                    hist["avgCriticLoss"] = None

            # Keep terminal loss averages current after every completed update.
            self.avgActorLoss = float(np.mean(self.actorLossMem[-self.avgWindow:]))
            self.avgCriticLoss = float(np.mean(self.criticLossMem[-self.avgWindow:]))
            
            evaluated = self._evaluate(episode, final=_stopTraining or episode >= self.totalEpisodes)
            # Save only after the batch update, with its completed evaluation marker.
            if self.localBackup and (
                evaluated is not None or episode // 100 > batch_start_episode // 100
                or batch_start_episode < 2 <= episode or _stopTraining
                or episode >= self.totalEpisodes or _finishTime < time.time()
            ):
                self._saveCheckpoint(episode)

            # Render complete batch history after losses have been attached to it.
            # This also refreshes figures for the final or time-limited batch.
            self.plotProgress()
            if hasattr(self.env, "plotProgress"):
                self.env.plotProgress([item["envSave"] for item in self.lstHistory], self.runSavePath)

            if _finishTime < time.time(): break
            if _stopTraining: break

        return self.rewardsMem, self.actorLossMem, self.criticLossMem

    def _evaluate(self, completed_episodes, *, final=False):
        result = self.evaluation.run_if_due(
            completed_episodes, self.actorNetwork, self.normalizer,
            training_timesteps=self.overallTimestep, final=final,
        )
        if result is not None and self.evaluation.best_improved and self.localBackup:
            self._saveCheckpoint(completed_episodes, best=True)
        return result

    def _saveCheckpoint(self, completed_episodes, *, best=False):
        backUpData = {
            "episode": completed_episodes,
            "overallTimestep": self.overallTimestep,
            "actor_network_state_dict": self.actorNetwork.state_dict(),
            "critic_network_state_dict": self.criticNetwork.state_dict(),
            "optimizer_actor_state_dict": self.optimActor.state_dict(),
            "optimizer_critic_state_dict": self.optimCritic.state_dict(),
            "elapsedTime": int(time.time() - self._trainingStartTime),
            "train_history": self.lstHistory,
            "evaluation_state": self.evaluation.state_dict(),
            "normalizer_state": self.normalizer.state_dict() if hasattr(self.normalizer, "state_dict") else None,
            "evaluation_result": self.evaluation.latest_result,
        }
        if best:
            directory = os.path.join(self.runSavePath, "best")
            os.makedirs(directory, exist_ok=True)
            saveModel(backUpData, os.path.join(directory, "checkpoint.pth"), backup=False)
            return
        saveModel(backUpData, os.path.join(self.runSavePath, self.saveFileName))
        self._latestCheckpoint = completed_episodes

    def plotProgress(self):
        """
        Plots the training progress including:
            - Episode rewards
            - Training process
        """
        # Plot the progress
        histDf = pd.DataFrame(self.lstHistory)

        plotEpisodeReward(histDf, os.path.join(self.runSavePath, f"episode_rewards.png"))

        plotTrainingProcess(histDf, os.path.join(self.runSavePath, f"training_process.png"))

        self.plotActorCriticLoss(histDf, os.path.join(self.runSavePath, f"actor_critic_loss.png"))

        try:
            plotGradientNorms(histDf, os.path.join(self.runSavePath, f"gradient_norms.png"))
        except Exception as e:
            print("Could not plot the gradient norms. Error:", e)

        # Save actions to a pickle file periodically
        try:
            actions_pickle_path = os.path.join(self.runSavePath, "actions.pkl")
            self.saveActionsToPickle(actions_pickle_path)
        except Exception as e:
            print("Could not save actions.pkl. Error:", e)

    def plotActorCriticLoss(self, histDf, savePath):
        """
        Plots the actor and critic loss over episodes.
        Args:
            histDf (pd.DataFrame): DataFrame containing the training history with columns 'episode', 'avgActorLoss', and 'avgCriticLoss'.
            savePath (str): The path to save the generated plot.
        """
        if not {'episode', 'avgActorLoss', 'avgCriticLoss'}.issubset(histDf.columns):
            print("Required columns for plotting actor and critic loss are missing.")
            return

        dfNew = histDf[['episode', 'avgActorLoss', 'avgCriticLoss']]
        dfNew = dfNew.dropna(subset=['avgActorLoss', 'avgCriticLoss'])
        if dfNew.empty:
            print("No valid data for plotting actor and critic loss.")
            return

        fig, (ax_actor, ax_critic) = plt.subplots(2, 1, sharex=True, figsize=(12, 8))

        # Actor loss subplot
        ax_actor.plot(dfNew['episode'], dfNew['avgActorLoss'], label='Avg Actor Loss', color='blue')
        ax_actor.set_ylabel('Actor Loss')
        ax_actor.set_title('Actor Loss Over Episodes')
        ax_actor.grid(True)
        ax_actor.legend()

        # Critic loss subplot
        ax_critic.plot(dfNew['episode'], dfNew['avgCriticLoss'], label='Avg Critic Loss', color='red')
        ax_critic.set_xlabel('Episode')
        ax_critic.set_ylabel('Critic Loss')
        ax_critic.set_title('Critic Loss Over Episodes')
        ax_critic.grid(True)
        ax_critic.legend()

        plt.tight_layout()
        plt.savefig(savePath)
        plt.close()

    def _printProgress(self, delay, lastPrintTime, trainingStartTime, **kwargs):
        """
        Prints the training progress in a manner that doesn't flood the terminal.
        The print happens in delay second intervals to avoid jitters.

        Args:
            delay (int): The minimum time (in seconds) between two prints (In seconds)
            lastPrintTime (int): The time the last print happened
            trainingStartTime (int): The timestamp when the training started
            **kwargs: Should have following keys
                - t (int): The current timestep in the episode
                - episode (int): The current episode number
                - finishTime (int): The finish timestamp of the current run
                - latestCheckpoint (int): The latest checkpoint episode number
                - episodeStartTime (int): The timestamp when the current episode started
                - avgActorLoss (float): The average actor loss of the last {numP_Average} episodes
                - avgCriticLoss (float): The average critic loss of the last {numP_Average} episodes
                - avgReward (float): The average reward of the last {numP_Average} episodes
        Returns:
            lastPrintTime (int): The updated time the last print happened
        """
        now = time.time()
        if lastPrintTime is None or now - lastPrintTime >= delay:
            os.system('cls' if os.name == 'nt' else 'clear')
            lastPrintTime = now
            print(f"ElapsedTime: {int(now - trainingStartTime): <5}s | Episode: {kwargs['episode']: <5} | Timestep: {kwargs['t']: <5} | The average of the {self.avgWindow: <5} episodes is: {int(kwargs['avgReward']): <5}")
            print(f"Latest chekpoint: {kwargs['latestCheckpoint']} | Speed {kwargs['t']/(now-kwargs['episodeStartTime']+1e-9):.1f} tps")
            print(f"AVG Actor Loss: {kwargs['avgActorLoss']:.5f} | AVG Critic Loss: {kwargs['avgCriticLoss']:.2f} | AVG EP Reward: {kwargs['avgReward']:.2f}")
            if self.lstHistory:
                metrics = summarize_training(self.lstHistory[-self.avgWindow:])
                print(f"Last {min(len(self.lstHistory), self.avgWindow)} episodes: "
                      f"success {metrics['successRatePercent']:.1f}% | timeouts {metrics['timeoutRatePercent']:.1f}% | "
                      f"final angle error {metrics['meanFinalAngularErrorRad']} rad | "
                      f"final speed {metrics['meanFinalAngularSpeedRadPerSec']} rad/s")
            print(f"Remaining time of this run: {kwargs['finishTime'] - now:.1f}s", flush=True)
            
        return lastPrintTime

    def noramlizeAdvantage(self, advantage):
        """
        Noramlizes the advantage
        """
        # A rollout ending at an evaluation boundary may contain only one step.
        if advantage.numel() == 1:
            return advantage - advantage.mean()
        return (advantage - advantage.mean()) / (advantage.std() + 1e-10)

    def calculateAdvantage(self, methods, **kwargs):
        """
        Calculates the advantage A_{phi,k} based on the selected method.
        Args:
            methods (str): The method to calculate the advantage. Options are:
                - 'monte_carlo': calculates the montecarlo advantage.
                    A_{phi,k} = R_k - V_{phi,k} where  R_k is the reward-to-go. and V_{phi,k} is the value estimated by the critic network.
                - 'gae': calculates the generalized advantage estimation (GAE).
                - 'td': calculates the temporal difference (TD) advantage. #TODO
            kwargs: additional arguments required for specific methods.
        """
        if methods == 'monte_carlo':
            return self.calculateAdvantage_MC(**kwargs)
        elif methods == 'gae':
            return self.calculateAdvantage_GAE(kwargs['batchRewards'], kwargs['V'], kwargs['batchEpisodeLengths'])
        # elif methods == 'td':
        #     return self.calculateAdvantage_TD(**kwargs)
        else:
            raise Exception("The method is not implemented.")

    def evaluate(self, batchObs, batchActs):
        # Query critic network for a value V for each obs in batchObs
        V, _ = self.criticNetwork(batchObs)
        V = V.squeeze(-1)
        
        # # For continuous action spaces, choose below:
        # distMean = self.actorNetwork(batchObs)
        # actionDist = MultivariateNormal(distMean, self.cov_mat)
        # <Add enthropy for this as well if needed>
        # logProbs = actionDist.log_prob(batchActs)

        # For discrete action spaces, choose below:
        logits, _ = self.actorNetwork(batchObs)
        actionDist = Categorical(logits=logits)
        logProbs = actionDist.log_prob(batchActs)
        entropy = actionDist.entropy() if self.entropyCoef > 0 else torch.zeros_like(logProbs)
        return V, logProbs, entropy

    def calculateAdvantage_MC(self, batchRewardsToGo, V):
        """
        Calculates the simplest form of advantage using Monte Carlo estimation.
        A_{phi,k} = R_k - V_{phi,k} where  R_k is the reward-to-go. 
        and V_{phi,k} is the value estimated by the critic network.
        Args:
            batchRewardsToGo (torch.Tensor): The the full discounted return (from time t until episode end).
            baseline (torch.Tensor): The value estimates from the critic network for each time step in the batch.
        Returns:
            advantage (torch.Tensor): The calculated advantage for each time step in the batch.
        """
        # A_{phi,k} = R_k - V_{phi,k}
        return batchRewardsToGo - V.detach()

    def calculateAdvantage_GAE(self, batchRewards, V, batchEpisodeLengths):
        """
        Generalized Advantage Estimation (GAE).
        Args:
            batchRewards (list[list[float]]): Rewards per episode in the batch.
            V (torch.Tensor): Values for each timestep in the batch, flattened across episodes.
            batchEpisodeLengths (list[int]): Length of each episode.
        Returns:
            advantages (torch.Tensor): Advantage per timestep, flattened.
        """
        advantages = torch.zeros_like(V)
        idx = 0
        for ep_len, rewards in zip(batchEpisodeLengths, batchRewards):
            # Process one episode
            for t in reversed(range(ep_len)):
                v_t = V[idx + t]
                if t == ep_len - 1:
                    v_next = torch.tensor(0.0, dtype=V.dtype, device=V.device)
                    adv_next = torch.tensor(0.0, dtype=V.dtype, device=V.device)
                else:
                    v_next = V[idx + t + 1]
                    adv_next = advantages[idx + t + 1]
                delta = torch.tensor(rewards[t], dtype=V.dtype, device=V.device) + self.gamma * v_next - v_t
                advantages[idx + t] = delta + self.gamma * self.gaeLambda * adv_next
            idx += ep_len
        return advantages

    def saveActionsToPickle(self, savePath):
        """
        Saves self.lstActions to a pickle file at the given path.
        """
        import pickle  # local import to avoid modifying global importss
        os.makedirs(os.path.dirname(savePath), exist_ok=True)
        with open(savePath, "wb") as f:
            pickle.dump(self.lstActions, f)
    
    def _stopTraining_maxTimesteps(self, pendingSteps=0):
        """Include steps collected in the current PPO batch, if any."""
        limit = self.stop_condition.get("maxTimesteps")
        return limit is not None and self.overallTimestep + pendingSteps >= limit

    def _finishIfLimitReached(self, episode, pendingSteps=0):
        reasons = []
        if self._stopTraining_maxAvgPoint(self.avgReward):
            reasons.append("maxAvgPoint")
        if self._stopTraining_maxEpisodes(episode):
            reasons.append("maxEpisodes")
        if self._stopTraining_maxTimesteps(pendingSteps):
            reasons.append("maxTimesteps")
        if not reasons:
            return False

        # Build fresh details even when stopping before the first periodic save.
        details = {
            "session_name": self.sessionName,
            "episode": episode,
            "avg_reward": float(self.avgReward),
            "overallTimestep": int(self.overallTimestep + pendingSteps),
            "stopReason": " and ".join(reasons),
            **(summarize_training(self.lstHistory[-self.avgWindow:]) if getattr(self, "lstHistory", None) else {}),
        }
        with open(os.path.join(self.runSavePath, "training_details.json"), "w") as f:
            json.dump(details, f, indent=2)
        paths = [os.path.join(self.runSavePath, "conf.json")]
        if not getattr(self, "managedExperiment", False):
            paths.append("conf.json")
        for path in paths:
            with open(path, "r+") as f:
                config = json.load(f)
                config["finished"] = True
                f.seek(0)
                f.truncate()
                json.dump(config, f, indent=4)
        return True

    def _stopTraining_maxEpisodes(self, episode):
        """
        Returns True if maxEpisodes is reached. The 
        """
        limit = self.stop_condition.get("maxEpisodes")
        return limit is not None and episode >= limit

    def _stopTraining_maxAvgPoint(self, epPointAvg):
        """
        Returns True if maxAvgPoint is reached
        """
        limit = self.stop_condition.get("maxAvgPoint")
        return limit is not None and epPointAvg >= limit
