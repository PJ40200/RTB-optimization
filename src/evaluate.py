"""Module 5: evaluation on the held-out stream + comparison plots.

Usage (from the repo root):
    python -m src.evaluate               # baselines + trained RL agent
    python -m src.evaluate --skip-rl     # baselines only
"""
import argparse
import os

import numpy as np
import pandas as pd

from config import CFG, Config
from src.auction_environment import AuctionEnvironment
from src.baselines import CTRBasedBid, FixedBid, ValueBasedBid, tune_parameter
from src.impression_generator import generate_impressions

RESULTS_DIR = "results"


def run_campaign(env: AuctionEnvironment, bid_fn, start: int) -> dict:
    """Run one campaign with `bid_fn(obs) -> bid` and return its metrics."""
    obs = env.reset(start)
    done = False
    wins = clicks = convs = 0
    total_reward = 0.0
    exhausted_at = 1.0  # fraction of the campaign elapsed when <1% of budget was left
    exhausted = False
    while not done:
        bid = bid_fn(obs)
        obs, reward, done, info = env.step(bid)
        total_reward += reward
        wins += info["won"]
        clicks += info["click"]
        convs += info["conversion"]
        if not exhausted and env.budget < 0.01 * env.budget_total:
            exhausted, exhausted_at = True, env.t / env.T
    spend = env.spend
    return {
        "reward": total_reward,
        "spend": spend,
        "wins": wins,
        "clicks": clicks,
        "conversions": convs,
        "ctr": clicks / wins if wins else 0.0,
        "conv_rate": convs / wins if wins else 0.0,
        "cpc": spend / clicks if clicks else np.nan,
        "cpa": spend / convs if convs else np.nan,
        "budget_util": spend / env.budget_total,
        "budget_exhausted_at": exhausted_at,
        "budget_violation": float(spend > env.budget_total + 1e-9),
    }


def make_data(cfg: Config):
    train = generate_impressions(cfg.n_train_impressions, cfg, cfg.seed)
    test = generate_impressions(cfg.n_test_impressions, cfg, cfg.seed + 1)
    return train, test


def tuning_starts(cfg: Config, n_train: int):
    rng = np.random.default_rng(cfg.seed + 123)
    return rng.integers(0, n_train - cfg.campaign_length, cfg.n_tuning_campaigns).tolist()


def test_starts(cfg: Config):
    return [k * cfg.campaign_length for k in range(cfg.n_test_impressions // cfg.campaign_length)]


def tune_baselines(cfg: Config, train_env: AuctionEnvironment):
    starts = tuning_starts(cfg, train_env.n)
    fixed_grid = np.round(np.linspace(1, 40, 40), 2)
    ctr_grid = np.round(np.linspace(0.1, 3.0, 30), 2)
    best_fixed, _ = tune_parameter(FixedBid, fixed_grid, train_env, starts, run_campaign)
    best_k, _ = tune_parameter(lambda k: CTRBasedBid(k, cfg), ctr_grid, train_env, starts, run_campaign)
    val_grid = np.round(np.linspace(0.05, 1.5, 30), 3)
    best_v, _ = tune_parameter(ValueBasedBid, val_grid, train_env, starts, run_campaign)
    return [FixedBid(best_fixed), CTRBasedBid(best_k, cfg), ValueBasedBid(best_v)]


def load_agent(cfg: Config, path: str):
    from src.bidding_agent import BiddingAgent  # lazy import: torch only needed for RL
    agent = BiddingAgent(cfg)
    agent.load(path)
    return agent


def evaluate_strategies(cfg: Config, strategies: dict, test_env: AuctionEnvironment) -> pd.DataFrame:
    rows = []
    for name, bid_fn in strategies.items():
        for k, s in enumerate(test_starts(cfg)):
            m = run_campaign(test_env, bid_fn, s)
            m.update(strategy=name, campaign=k)
            rows.append(m)
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["reward", "spend", "wins", "clicks", "conversions", "ctr", "conv_rate",
            "cpc", "cpa", "budget_util", "budget_exhausted_at", "budget_violation"]
    g = df.groupby("strategy", sort=False)
    out = g[cols].mean().round(4)
    out["reward_std"] = g["reward"].std().round(2)
    out["n_campaigns"] = g["reward"].count()
    return out


def paired_comparison(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Per-campaign paired difference (a - b). All strategies face the identical impression
    stream and click/conversion luck, so the paired s.e.m. is the right yardstick."""
    rows = []
    for col in ["reward", "clicks", "conversions", "spend"]:
        pa = df[df.strategy == a].set_index("campaign")[col]
        pb = df[df.strategy == b].set_index("campaign")[col]
        d = (pa - pb).dropna()
        rows.append({"comparison": f"{a} - {b}", "metric": col, "mean_diff": d.mean(),
                     "sem": d.std() / np.sqrt(len(d)), "n_campaigns": len(d),
                     "z": d.mean() / (d.std() / np.sqrt(len(d))) if d.std() > 0 else np.nan})
    return pd.DataFrame(rows).round(3)


def plot_comparison(df: pd.DataFrame, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("clicks", "Clicks / campaign"), ("conversions", "Conversions / campaign"),
              ("reward", "Total reward"), ("cpc", "CPC (₹)"),
              ("budget_util", "Budget utilisation"), ("budget_exhausted_at", "Campaign fraction elapsed\nwhen budget ran out")]
    names = list(df["strategy"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (col, title) in zip(axes.ravel(), panels):
        means = [df[df.strategy == n][col].mean() for n in names]
        sems = [df[df.strategy == n][col].std() / np.sqrt(df[df.strategy == n][col].count()) for n in names]
        ax.bar(names, means, yerr=sems, capsize=4, color=["#9aa5b1", "#f0a04b", "#6bbf8a", "#3b82c4"][:len(names)])
        ax.set_title(title)
        ax.tick_params(axis="x", labelrotation=15)
    fig.suptitle("Bidding strategies on held-out campaigns (mean ± s.e.m.)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(skip_rl: bool = False, model_path: str = "results/policy.pt"):
    cfg = CFG
    os.makedirs(RESULTS_DIR, exist_ok=True)
    train, test = make_data(cfg)
    train_env, test_env = AuctionEnvironment(train, cfg), AuctionEnvironment(test, cfg)

    baselines = tune_baselines(cfg, train_env)
    print("Tuned on TRAIN campaigns -> " + ", ".join(f"{b.name}: {b.param}" for b in baselines))
    strategies = {b.name: b.bid for b in baselines}

    if not skip_rl:
        if not os.path.exists(model_path):
            raise SystemExit(f"{model_path} not found - run `python -m src.train` first "
                             f"(or use --skip-rl).")
        agent = load_agent(cfg, model_path)
        strategies["RL (REINFORCE)"] = lambda obs: agent.bid(obs, deterministic=True)

    df = evaluate_strategies(cfg, strategies, test_env)
    summary = summarise(df)
    summary.to_csv(os.path.join(RESULTS_DIR, "metrics.csv"))
    df.to_csv(os.path.join(RESULTS_DIR, "per_campaign_metrics.csv"), index=False)
    plot_comparison(df, os.path.join(RESULTS_DIR, "bidding_comparison.png"))

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print(summary.T)

    if "RL (REINFORCE)" in strategies:
        paired = pd.concat([paired_comparison(df, "RL (REINFORCE)", b.name) for b in baselines])
        paired.to_csv(os.path.join(RESULTS_DIR, "paired_comparison.csv"), index=False)
        print("\nPaired differences on identical held-out campaigns (|z| > 2 ~ clearly different):")
        print(paired.to_string(index=False))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-rl", action="store_true")
    ap.add_argument("--model", default="results/policy.pt")
    a = ap.parse_args()
    main(skip_rl=a.skip_rl, model_path=a.model)
