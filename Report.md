# Report — Continuous Control

## Environment

20-agent Reacher (v2). Each env step yields 20 transitions that share the
same replay buffer. Solved when the 100-episode rolling mean of the
per-episode score (averaged over the 20 agents) reaches +30.

## Algorithm

DDPG (Lillicrap et al. 2016, [arXiv:1509.02971](https://arxiv.org/abs/1509.02971)).
Off-policy actor-critic with a deterministic policy.

- `model.py` — Actor and Critic networks.
- `ddpg_agent.py` — replay buffer, OU noise, learning step (target nets,
  soft updates, gradient clipping).

Per env step: actor picks 20 actions (with OU noise), env returns 20 next
states / rewards / dones, all 20 transitions go into the buffer. Every 20 env
steps, sample 10 minibatches and run one update each on critic and actor.

Modifications vs. the Udacity DDPG reference:

- BatchNorm after the first layer of both networks.
- OU noise innovation switched from `random.random()` (biased to ±0.5) to
  `np.random.randn()` (zero-mean Gaussian).
- Gradient clipping on the critic (norm 1.0).
- `LEARN_EVERY=20`, `LEARN_PASSES=10` instead of learning every step.

## Architecture

**Actor** (state → action):

| Layer | Size | Activation |
| ----- | ---- | ---------- |
| Linear | 33 → 256 | ReLU + BatchNorm1d |
| Linear | 256 → 128 | ReLU |
| Linear | 128 → 4 | Tanh |

**Critic** (state, action → Q):

| Layer | Size | Activation |
| ----- | ---- | ---------- |
| Linear | 33 → 256 | ReLU + BatchNorm1d |
| Concat action |  +4 |  |
| Linear | 260 → 128 | ReLU |
| Linear | 128 → 1 | linear |

Hidden layers: fan-in init. Final layer: `U(-3e-3, 3e-3)`.

## Hyperparameters

| Parameter | Value |
| --------- | ----- |
| Replay buffer size | 1,000,000 |
| Minibatch size | 128 |
| Discount γ | 0.99 |
| Soft-update τ | 1e-3 |
| Actor LR | 1e-4 |
| Critic LR | 1e-3 |
| Critic L2 weight decay | 0 |
| Learn every N steps | 20 |
| Updates per learn step | 10 |
| Critic grad clip (norm) | 1.0 |
| OU noise (μ, θ, σ) | (0, 0.15, 0.2) |
| Max steps per episode | 1000 |
| Random seed | 2 |

## Plot of rewards

**Solved in 158 episodes**, average score 30.12.

![Training scores](scores.png)

Blue: per-episode score (mean over 20 agents). Orange: 100-episode rolling
mean. Red dashed line: +30 target.

## Future work

- **PPO / A2C**: better fit for the parallel v2 setup, less hyperparameter-sensitive.
- **D4PG**: distributional critic + n-step returns + PER on top of DDPG.
- **Prioritized experience replay** as a smaller change.
- **Parameter-space noise** instead of OU action noise.
- **Hyperparameter sweep** over `LEARN_EVERY`, `LEARN_PASSES`, network widths, OU σ.
