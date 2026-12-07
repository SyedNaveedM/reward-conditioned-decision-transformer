<!-- BEFORE PUBLISHING (delete this block):
1. Confirm which trajectory file trained final_model.pth. Its config says max_timestep = 1000, which means the longest
   training trajectory was <= 900 steps, but the 42k files in TRAINING_TRAJECTORIES contain episodes up to 1001 steps.
   Either point to the right file, or retrain with `python train.py --data <42k file>` and re-run evaluate.py.
2. Fill in the Acknowledgements placeholders.
3. Upload final_model.pth (and, if you can, the dataset) as Release assets.
-->
# Reward-Conditioned Decision Transformer on Mixed-Quality Offline Data

A GPT-style **Decision Transformer** trained **offline** on **42,000 LunarLander-v3 trajectories of mixed quality**. The trajectories come from four behaviour policies and span returns from −293 to +328, with exactly 6,000 trajectories in each of seven return bands. At test time the policy is prompted with a **target return**.

The question this repo studies: **does the agent's behaviour follow the return you ask for?**

![target vs achieved return](results/target_vs_achieved.png)

---

## Why this version exists

My first Decision Transformer ([Lunar_Lander_DT](https://github.com/SyedNaveedM/Lunar_Lander_DT)) was trained only on near-expert trajectories (return ≥ 250) from a single PPO policy. It landed reliably, but it **ignored the target return completely**. Asked for 0, 100, 200 or 300, it scored about 289 every time (orange line above). With only one behaviour in the data, the model reduced to behaviour cloning, and the return token carried no information.

This version changes the data and the model:
- The dataset covers the full range of returns, from crashing (−300) to expert (+300).
- The model is closer to the original Decision Transformer: learned timestep embeddings, a loss on every position, pre-norm GPT blocks, and undiscounted returns-to-go fed through a plain linear embedding.

---

## Results

`python evaluate.py --checkpoint final_model.pth --targets -100,0,100,200,250,300 --episodes 10`

Greedy actions. Episode *i* of every target uses seed 1000 + *i*, so every target is tested on the same ten starting conditions.

| Target return | Achieved return (mean ± std) | Success (return ≥ 200) | Mean episode length |
|---:|---:|---:|---:|
| −100 | −15.3 ± 127.4 | 0% | 800 |
| 0 | 78.4 ± 90.4 | 0% | 914 |
| 100 | 66.5 ± 101.5 | 0% | 925 |
| 200 | 97.0 ± 127.9 | 20% | 797 |
| 250 | 262.9 ± 10.9 | **100%** | 306 |
| 300 | 265.4 ± 22.1 | **100%** | 264 |

Raw per-episode results: [`results/rtg_sweep.json`](results/rtg_sweep.json).

**What the results show**
- **Conditioning works at the extremes.** High targets (≥ 250) give fast, reliable landings (100% success, about 270–300 steps). Low targets give slow, hovering, low-return episodes (about 800–900 steps).
- **It doesn't track targets in between.** Targets from 0 to 200 give roughly the same mean return (about 70–100) with high variance. The policy behaves as if it has two modes, "land" and "hover", rather than a smooth scale.
- **A likely cause: the training sampler (see Limitations, point 1).** Trajectories are sampled with weight ∝ exp((G − G_max)/50). On this dataset that sends **94% of training windows to trajectories with return > 200**, and **under 0.1% to trajectories with negative return**. The model barely sees the low-return behaviour it's being asked to reproduce.

---

## Dataset

The PPO behaviour policies were trained to land in particular return ranges. A policy was kept only if its 100-episode evaluation fell in the intended range. Trajectories were then collected with stochastic actions and binned by episode return until every band held 6,000 trajectories.

| Return band | Trajectories | Behaviour policy | Mean return | Mean length | Share of training samples* |
|---|---:|---|---:|---:|---:|
| (−300, −200] | 6,000 | "bad" PPO | −147 (whole policy) | 740 | 0.002% |
| (−200, −100] | 6,000 | "bad" PPO | | | 0.013% |
| (−100, 0] | 6,000 | "bad" PPO | | | 0.073% |
| (0, 100] | 6,000 | medium policy | 101 (whole policy) | 902 | 0.67% |
| (100, 200] | 6,000 | medium policy | | | 5.5% |
| (200, 250] | 6,000 | PPO trained for 201–250 | 236 | 298 | 25.1% |
| (250, +) | 6,000 | expert PPO | 285 | 194 | 68.6% |
| **Total** | **42,000** | | | | |

\* Share of windows drawn by the return-weighted sampler in `dt/data.py` (temperature 50), computed from the actual trajectory returns.

Each trajectory is a dict with `states`, `actions`, `rewards`, `next_states`, `dones`, `total_reward` and `category`. The dataset is about 2.2 GB, so it isn't in git (see Reproduce).

---

## Model and training

| | |
|---|---|
| Architecture | Decision Transformer, tokens (R̂ₜ, sₜ, aₜ), 6 pre-norm transformer blocks, 8 heads, 256-d, GELU MLP (4×) |
| Context | 50 timesteps (150 tokens), causal attention mask |
| Embeddings | linear for state and return-to-go, lookup table for the 4 discrete actions, learned timestep embedding (absolute step in the episode) plus learned positional embedding |
| Parameters | 5.04 M |
| Loss | cross-entropy on the action at **every** position of the window |
| Returns-to-go | undiscounted, unscaled |
| Sampling | trajectories weighted by exp((G − G_max)/50); window end drawn uniformly 40% of the time, otherwise from the last two-thirds of the episode |
| Optimiser | AdamW (lr 3e-4, weight decay 1e-4, β = (0.9, 0.95)), cosine decay to 3e-5, gradient clipping at 1.0 |
| Split / stopping | 90/10 trajectory split, early stopping on validation loss (patience 10) |
| Training time | about 7.7 h |

---

## Repository layout

```
dt/model.py                              Decision Transformer (class names match the checkpoint)
dt/data.py                               returns-to-go, return-weighted sampling, context windows
train.py                                 training (the code that produced the checkpoint; paths and hyperparameters are now flags)
evaluate.py                              target-return sweep -> results/*.json and a plot
data_generation/train_behavior_policies.py   PPO behaviour policies trained into return ranges
data_generation/collect_trajectories.py      parallel collection of trajectories binned by return
analysis/dataset_stats.py                dataset statistics and plots
results/                                 sweep results and the figure above
```

## Reproduce

```bash
pip install -r requirements.txt
# 1. behaviour policies and data (or download trajectories.pkl from the Release)
python data_generation/train_behavior_policies.py
python data_generation/collect_trajectories.py
# 2. train
python train.py --data data/trajectories.pkl --out-dir checkpoints
# 3. evaluate across target returns
python evaluate.py --checkpoint checkpoints/final_model.pth --targets -100,0,100,200,250,300 --episodes 10
```

The trained checkpoint (`final_model.pth`, 20 MB) is attached to the GitHub Release.

---

## Limitations and next steps

1. **The sampler starves low-return data.** The temperature-50 return weighting almost never samples negative-return trajectories (see the dataset table). Next: uniform or band-balanced sampling, then the same sweep. This is the most direct test of whether the flat middle section of the curve comes from the data or from the model.
2. **Padding mismatch.** Short training windows are padded at the *end*, and the padded actions (0) are included in the loss. At evaluation the context is padded at the *start*. Next: mask padded positions in the loss and use the same padding side in both.
3. **Validation loss isn't a control metric.** The validation split shares behaviour policies with training. The target-return sweep is what actually measures the policy.
4. **Small evaluation and discrete actions.** Each target was tested on 10 seeds, and LunarLander has 4 discrete actions. Next: more seeds, and continuous control (MuJoCo, e.g. HalfCheetah) with a tanh-Gaussian or deterministic action head.

## Acknowledgements

Built in the Stochastic Control Lab, IIIT Bangalore (summer 2025), under the supervision of [[supervisor name]]. [[Credit lab-mates who contributed to the behaviour policies, the FlatLander environment or data collection, if applicable.]]

Reference: L. Chen et al., *Decision Transformer: Reinforcement Learning via Sequence Modeling*, NeurIPS 2021.
