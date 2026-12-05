"""Module 5 (part 1): non-RL baselines.

Every strategy exposes `bid(obs) -> bid in ₹`. Each baseline has ONE parameter which is
tuned on training campaigns (never on the held-out test stream) with the same objective
the RL agent optimises, so the comparison is fair.
"""
import numpy as np

from config import Config


class FixedBid:
    """Strategy A: same bid for every impression."""
    name = "Fixed bid"

    def __init__(self, bid: float):
        self.param = bid

    def bid(self, obs):
        return self.param


class CTRBasedBid:
    """Strategy B: bid proportional to predicted CTR  (bid = k * click_value * pCTR)."""
    name = "CTR-based"

    def __init__(self, k: float, cfg: Config):
        self.param = k
        self.cfg = cfg

    def bid(self, obs):
        return self.param * self.cfg.click_value * obs["pred_ctr"]


class ValueBasedBid:
    """Extra (stronger) baseline: bid = k * base_bid, i.e. proportional to the full expected
    value (CTR *and* CVR). RL must beat THIS to claim it learned more than 'use pCVR'."""
    name = "Value-based"

    def __init__(self, k: float):
        self.param = k

    def bid(self, obs):
        return self.param * obs["base_bid"]


def tune_parameter(make_strategy, grid, env, starts, run_campaign_fn):
    """Grid-search one parameter on training campaigns; returns (best_param, table)."""
    table = []
    for p in grid:
        strat = make_strategy(p)
        rewards = [run_campaign_fn(env, strat.bid, s)["reward"] for s in starts]
        table.append((p, float(np.mean(rewards))))
    best = max(table, key=lambda x: x[1])[0]
    return best, table
