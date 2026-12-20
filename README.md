# Offline-to-Online Reinforcement Learning for Excavator Control

An applied robotics project using **AGX Dynamics / AGXCave** to train an excavator to approach, capture, lift, and stably hold a rock. The project compares offline-to-online reinforcement-learning algorithms, reward formulations, demonstration efficiency, and state- versus vision-based policies.

<p align="center">
  <img src="README/output_full_3x.gif" alt="Excavator lifting a rock — three-camera demonstration" width="720">
  <br>
  <em>Vision-based policy completing the rock-lifting task</em>
</p>

## Key Results

- **110 demonstrations:** 89 successful and 21 failed teleoperated trajectories
- **Four O2O algorithms compared:** RLPD, QC, QC-FQL, and CQN-AS
- **Vision-based result:** a learned RLPD/DrQ-style representation reached **96% success** using only **25% of the demonstrations** (28 demonstrations)
- **State-based result:** sparse-reward policies reached approximately **70% success** in the reported experiments
- **Sparse rewards** were the most practical reward setting overall; dense shaping was not consistently better
- The best state-based methods reached near-top performance after roughly **150k–200k online steps**

> These results come from simulation experiments in AGXCave and are not a claim about real-world excavator performance.

**Full report:** [Deep Learning for Robotics Internship Report](Deep_Learning_for_Robotics_Internship__Copy_.pdf)

## Task

The agent controls the boom, arm, and bucket curl of an excavator while the bucket rotation and tilt remain fixed.

An episode is successful when the rock is:

1. lifted above **1.5 m**,
2. held stably at the end of the task,
3. and kept within the safety limits for cabin pitch, digging depth, stone distance, and episode length.

The environment allows 600 simulation steps per episode, corresponding to approximately 10 seconds. A Gymnasium wrapper adapts the environment and action spaces to the evaluated learning algorithms.

## Experiment Design

| Dimension | Configurations |
| --- | --- |
| Observation | Explicit state (rock position + joint positions) or 100 × 100 RGB images + joint positions |
| Action | 3 continuous control dimensions: boom, arm, bucket curl |
| Demonstrations | 110 trajectories; stratified dataset fractions of 100%, 50%, and 25% |
| Rewards | Sparse, intermediate, and dense |
| Algorithms | RLPD, QC, QC-FQL, CQN-AS |
| Evaluation | 25 episodes at regular intervals across five seeds where feasible |

### Reward Design

Three reward functions were compared:

- **Sparse:** reward is given only on task success.
- **Intermediate:** includes normalized rock height, a height threshold bonus, and the final success reward.
- **Dense:** additionally includes bucket-to-rock proximity and rock-height shaping.

This makes reward sparsity a core experimental variable rather than only an implementation detail.

## Algorithm and Perception Comparison

### Offline-to-Online Algorithms

- **RLPD:** trains a Gaussian policy that predicts a single action at each environment step. Demonstrations and online experience are sampled symmetrically from one replay setup. An ensemble critic, layer normalization, and high update-to-data ratios stabilize learning.
- **QC:** keeps the policy separate from the critic and uses an implicit behavior-cloning policy based on flow matching. It does not learn the action-generating policy directly by actor-gradient updates. Instead, the critic is trained over action chunks, and the flow policy proposes multiple chunk candidates; the critic selects the candidate with the highest Q-value. This combines chunking with a behavioral constraint.
- **QC-FQL:** follows the chunking idea of QC, but applies it to Flow Q-Learning. It additionally trains the actor while constraining it to remain close to the flow-matching behavior-cloning policy, for example through a Wasserstein-based distributional constraint. The resulting policy outputs action chunks instead of independent actions at every step.
- **CQN-AS:** is a critic-only, value-based method. It has no separately parameterized actor: the learned hierarchical critic defines the policy by selecting high-value action chunks. For that purpose, the continuous action space is discretized in multiple coarse-to-fine levels. At each level, the critic's highest-valued bin is selected and refined further.

The main difference is therefore not only whether a method uses chunks, but **how the final action is selected**:

| Method | Action generation | Action horizon | Behavioral constraint |
| --- | --- | --- | --- |
| RLPD | Gaussian actor predicts one action | Single action | Symmetric demo replay / critic regularization |
| QC | Flow-matching BC policy proposes chunks; critic ranks them | Action chunk | Implicit flow-based BC policy |
| QC-FQL | Trained actor emits chunks | Action chunk | Explicit constraint toward the flow-matching BC policy |
| CQN-AS | Hierarchical critic discretizes and selects chunks | Action chunk | Demonstration data in the replay/value-learning setup |

### State-Based Policies

The state-based policies receive the rock position and boom, arm, and bucket positions. RLPD and QC showed the strongest practical sample efficiency: RLPD reached near-top performance after about 150k steps, while QC benefited from a short offline phase and roughly 200k additional online steps.

### Vision-Based Policies

Two RLPD perception pipelines were tested:

1. **Task-specific learned encoder:** a lightweight CNN trained end-to-end with random-shift data augmentation.
2. **Pretrained encoder:** frozen ResNet18 features.

The learned encoder performed substantially better under the available memory and resolution constraints. An empirical feature-map comparison found a **13 × 13 × 32** representation to offer the best balance between spatial localization and semantic capacity.

With only 25% of the demonstrations, the best learned vision policy reached **96% success** over 800k environment steps. Smaller datasets produced more variable outcomes, especially across random seeds.

Pretrained ResNet18 features were limited by the 100 × 100 input downscaling, memory-heavy feature maps, and replay-buffer constraints. They did not provide a competitive result in this setup.

## Findings

- **Limited demonstrations can still be sufficient:** QC and CQN-AS remained effective with 25–50% of the collected dataset.
- **Sparse rewards are the most practical:** QC achieved strong sparse-reward performance, while RLPD performed best with the intermediate reward.
- **Dense shaping was not consistently superior:** reward engineering and task-specific structure strongly affect final performance.
- **Vision is viable:** task-specific pixel features achieved high success despite lower sample efficiency than explicit state input.
- **Post-peak degradation is a research limitation:** several state-based runs showed a drop in success after reaching an early peak, and the exact cause was not fully resolved.
- **Small objects are challenging from pixels:** the rock occupies only roughly 5 × 5 pixels in the downscaled 100 × 100 camera image.

## Repository Overview

- `train_excuvator.py` / `train_finetuning*.py` — training entry points
- `eval_policy.py` — policy checkpoint evaluation
- `agx_utils.py` — observation conversion, datasets, environment setup
- `rewards.py` — dense, intermediate, and sparse reward implementations
- `rlpd/` — RLPD agents, replay buffers, networks, wrappers, and evaluation utilities
- `configs/` — algorithm-specific configurations
- `stratified_sampling.py` — demonstration sampling for data-efficiency experiments
- `Deep_Learning_for_Robotics_Internship__Copy_.pdf` — full technical report

## Relevance

This repository demonstrates:

- the design of a complete offline-to-online RL evaluation,
- adaptation of state-of-the-art algorithms to a custom physics-based environment,
- benchmark-style comparison across algorithms, observations, rewards, and data scales,
- robustness analysis beyond a single success metric,
- implementation of vision encoders and memory-efficient replay handling,
- and a practical evaluation of the trade-offs behind deploying RL on heavy-machinery tasks.
