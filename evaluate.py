"""Evaluate a trained Decision Transformer on LunarLander-v3 across several target returns.

This is the test that matters for a return-conditioned policy: does the achieved
return follow the target return you prompt it with?

Usage:
    python evaluate.py --checkpoint checkpoints/final_model.pth \
        --targets -100,0,100,200,300 --episodes 20 --out results/rtg_sweep

Writes <out>.json (every episode's return and length) and <out>.png
(target vs. achieved return). Episode i of every target uses seed base_seed + i,
so all targets are tested on the same set of starting conditions.
"""
import argparse
import json

import gymnasium as gym
import numpy as np
import torch

from dt import DecisionTransformer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(path):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    c = ckpt["config"]
    model = DecisionTransformer(
        state_dim=c["state_dim"], action_dim=int(c["action_dim"]), embed_dim=c["embed_dim"],
        num_layers=c["num_layers"], num_heads=c["num_heads"], dropout=c["dropout"],
        max_len=c["context_len"], max_timestep=c["max_timestep"],
    ).to(DEVICE)
    state_dict = {k.replace("module.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt["state_mean"], ckpt["state_std"], c


@torch.no_grad()
def run_episode(model, env, mean, std, cfg, target_return, seed, max_steps=1000):
    K = cfg["context_len"]
    state, _ = env.reset(seed=seed)
    state = (state - mean) / std
    states = torch.zeros(1, K, model.state_dim, device=DEVICE)
    actions = torch.zeros(1, K, dtype=torch.long, device=DEVICE)
    rtgs = torch.zeros(1, K, device=DEVICE)
    timesteps = torch.zeros(1, K, dtype=torch.long, device=DEVICE)
    rtgs[0, -1] = target_return
    episode_return, length = 0.0, 0
    for t in range(max_steps):
        states = torch.roll(states, -1, dims=1)
        states[0, -1] = torch.as_tensor(state, dtype=torch.float32, device=DEVICE)
        timesteps = torch.roll(timesteps, -1, dims=1)
        timesteps[0, -1] = min(t, cfg["max_timestep"] - 1)

        action = int(model(states, actions, rtgs, timesteps)[0, -1].argmax())
        actions = torch.roll(actions, -1, dims=1)
        actions[0, -1] = action

        state, reward, terminated, truncated, _ = env.step(action)
        state = (state - mean) / std
        episode_return += reward
        length += 1
        rtgs = torch.roll(rtgs, -1, dims=1)
        rtgs[0, -1] = rtgs[0, -2] - reward  # remaining return to collect
        if terminated or truncated:
            break
    return episode_return, length


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    targets = sorted(results, key=float)
    x = np.array([float(t) for t in targets])
    means = np.array([np.mean([r for r, _ in results[t]]) for t in targets])
    stds = np.array([np.std([r for r, _ in results[t]]) for t in targets])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    lo, hi = min(x.min(), means.min()) - 30, max(x.max(), means.max()) + 30
    ax.plot([lo, hi], [lo, hi], "--", color="gray", label="achieved = target")
    ax.errorbar(x, means, yerr=stds, fmt="o-", capsize=4, label="Decision Transformer (mean ± std)")
    ax.set_xlabel("Target return (prompt)")
    ax.set_ylabel("Achieved return")
    ax.set_title("LunarLander-v3: does the policy follow the target return?")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--targets", default="-100,0,100,200,300")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--base-seed", type=int, default=1000)
    p.add_argument("--out", default="results/rtg_sweep")
    args = p.parse_args()

    model, mean, std, cfg = load_model(args.checkpoint)
    env = gym.make("LunarLander-v3")
    results = {}
    for target in [float(t) for t in args.targets.split(",")]:
        runs = [run_episode(model, env, mean, std, cfg, target, args.base_seed + i) for i in range(args.episodes)]
        results[str(target)] = runs
        returns = np.array([r for r, _ in runs])
        print(f"target {target:7.1f} | achieved {returns.mean():7.1f} ± {returns.std():5.1f} | "
              f"success (>=200) {np.mean(returns >= 200) * 100:5.1f}% | "
              f"mean length {np.mean([l for _, l in runs]):6.1f}", flush=True)
        json.dump(results, open(args.out + ".json", "w"), indent=1)
    plot(results, args.out + ".png")
    print(f"Saved {args.out}.json and {args.out}.png")


if __name__ == "__main__":
    main()
