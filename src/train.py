"""Module 4: training loop (REINFORCE over many simulated campaigns).

Usage (from the repo root):   python -m src.train
Saves: results/policy.pt, results/training_log.csv, results/training_reward.png
"""
import os
import time

import numpy as np
import pandas as pd
import torch

from config import CFG
from src.auction_environment import AuctionEnvironment
from src.bidding_agent import BiddingAgent
from src.evaluate import run_campaign, tune_baselines, tuning_starts
from src.impression_generator import generate_impressions
from src.reward import pacing_penalty

RESULTS_DIR = "results"


def run_training_episode(env: AuctionEnvironment, agent: BiddingAgent, start: int, cfg):
    """Play one campaign with the stochastic policy. Returns the training batch + stats."""
    obs = env.reset(start)
    done = False
    train_rewards, plain_reward, clicks, convs = [], 0.0, 0, 0
    while not done:
        bid = agent.bid(obs, record=True)
        obs, reward, done, info = env.step(bid)
        shaped = reward - pacing_penalty(info["cost"], env.spend, env.budget_total,
                                         env.t, env.T, cfg.pacing_coef)
        train_rewards.append(shaped)     # what the agent LEARNS from
        plain_reward += reward           # what we REPORT (no pacing term)
        clicks += info["click"]
        convs += info["conversion"]
    states, actions = agent.pop_episode()
    return (states, actions, np.asarray(train_rewards)), {
        "reward": plain_reward, "spend": env.spend, "clicks": clicks, "conversions": convs}


def plot_training(log: pd.DataFrame, baseline_refs: dict, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(log["update"], log["reward"], alpha=0.30, label="RL reward (mean of batch)")
    ax.plot(log["update"], log["reward"].rolling(20, min_periods=1).mean(), lw=2.2,
            label="RL reward (20-update moving average)")
    for (name, val), c in zip(baseline_refs.items(), ["#9aa5b1", "#f0a04b", "#6bbf8a"]):
        ax.axhline(val, ls="--", color=c, label=f"{name} (tuned, train campaigns)")
    ax.set_xlabel("Training update (each = %d campaigns)" % CFG.episodes_per_update)
    ax.set_ylabel("Campaign reward (₹ value - λ·cost)")
    ax.set_title("REINFORCE training progress (exploration noise ON during training)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    cfg = CFG
    torch.set_num_threads(1)               # tiny networks: single thread is fastest
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_df = generate_impressions(cfg.n_train_impressions, cfg, cfg.seed)
    env = AuctionEnvironment(train_df, cfg)
    agent = BiddingAgent(cfg)
    rng = np.random.default_rng(cfg.seed)

    rows, t0 = [], time.time()
    for u in range(cfg.n_updates):
        batch, stats = [], []
        for _ in range(cfg.episodes_per_update):
            start = int(rng.integers(0, env.n - cfg.campaign_length + 1))
            ep, st = run_training_episode(env, agent, start, cfg)
            batch.append(ep)
            stats.append(st)
        info = agent.update(batch)
        row = {"update": u, **{k: float(np.mean([s[k] for s in stats])) for k in stats[0]}, **info}
        rows.append(row)
        if u % 10 == 0 or u == cfg.n_updates - 1:
            print(f"update {u:3d}/{cfg.n_updates}  reward {row['reward']:8.1f}  spend {row['spend']:7.0f}  "
                  f"clicks {row['clicks']:5.1f}  conv {row['conversions']:4.2f}  "
                  f"std {row['policy_std']:.3f}  [{time.time() - t0:5.0f}s]", flush=True)

    agent.save(os.path.join(RESULTS_DIR, "policy.pt"))
    log = pd.DataFrame(rows)
    log.to_csv(os.path.join(RESULTS_DIR, "training_log.csv"), index=False)

    # reference lines: baselines tuned on training campaigns
    baselines = tune_baselines(cfg, env)
    starts = tuning_starts(cfg, env.n)
    refs = {b.name: float(np.mean([run_campaign(env, b.bid, st)["reward"] for st in starts]))
            for b in baselines}
    plot_training(log, refs, os.path.join(RESULTS_DIR, "training_reward.png"))
    print("Saved results/policy.pt, training_log.csv, training_reward.png")


if __name__ == "__main__":
    main()
