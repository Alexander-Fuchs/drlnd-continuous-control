# Project 2: Continuous Control

DDPG agent solving the 20-agent Unity ML-Agents *Reacher* environment (v2).
Submission for project 2 of the Udacity Deep RL Nanodegree.

![Trained Agent](https://user-images.githubusercontent.com/10624937/43851024-320ba930-9aff-11e8-8493-ee547c6af349.gif)

## Project details

- 20 double-jointed arms running in parallel, each tracking its own moving target.
- **State:** 33-dim continuous (position, rotation, velocity, angular velocity).
- **Action:** 4-dim continuous in `[-1, 1]` (torques on the two joints).
- **Reward:** `+0.1` per step the hand is inside the target sphere.
- **Solved:** average score over 100 episodes (avg over the 20 agents) ≥ +30.

## Getting started

1. Install the Udacity DRLND Python environment (pinned older PyTorch +
   `unityagents`):

   ```bash
   git clone https://github.com/udacity/deep-reinforcement-learning.git
   cd deep-reinforcement-learning/python
   pip install .
   ```

2. Download the **20-agent (v2)** Reacher build for your OS and unzip it
   inside `p2_continuous-control/`. The macOS build (`Reacher.app`) is
   already in this folder.

   - Mac OSX: [Reacher.app.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher.app.zip)
   - Linux: [Reacher_Linux.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher_Linux.zip)
   - Windows (32-bit): [Reacher_Windows_x86.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher_Windows_x86.zip)
   - Windows (64-bit): [Reacher_Windows_x86_64.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P2/Reacher/Reacher_Windows_x86_64.zip)

## Files

- `Continuous_Control.ipynb` — env setup, training, plot, watch trained agent.
- `model.py` — Actor and Critic networks.
- `ddpg_agent.py` — DDPG agent (replay buffer, OU noise, learning step).
- `checkpoint_actor.pth`, `checkpoint_critic.pth` — saved weights.
- `Report.md` — algorithm, hyperparameters, results.

## How to run

```bash
jupyter notebook Continuous_Control.ipynb
```

Run the cells top to bottom. Training calls `ddpg(...)` and saves weights to
`checkpoint_actor.pth` / `checkpoint_critic.pth` once the +30 target is hit.
To replay the trained agent without retraining, just skip the training cell
and run the load + rollout cell at the bottom.
