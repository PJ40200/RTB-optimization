"""Module 2: RTB auction environment (first-price, budget-constrained).

One episode = one campaign = `campaign_length` consecutive impressions from a stream.
"""
import numpy as np
import pandas as pd

from config import Config
from src.impression_generator import base_bid_from_prediction
from src.reward import compute_reward


def run_auction(bid: float, market_price: float, budget_remaining: float):
    """First-price auction against the highest competing bid.

    Returns (effective_bid, won, price_paid).
      * the bid is clipped to [0, budget_remaining]  -> strict budget enforcement
      * the agent wins only if its bid is STRICTLY higher than the best competing bid
      * the winner pays its own bid (first-price)
    """
    effective_bid = float(min(max(bid, 0.0), budget_remaining))
    won = effective_bid > market_price
    price = effective_bid if won else 0.0
    return effective_bid, won, price


class AuctionEnvironment:
    def __init__(self, impressions: pd.DataFrame, cfg: Config, budget: float = None):
        self.cfg = cfg
        self.budget_total = float(cfg.budget if budget is None else budget)
        self.T = cfg.campaign_length
        self.n = len(impressions)

        self.segment = impressions["segment"].to_numpy()
        self.quality = impressions["quality"].to_numpy()
        self.pred_ctr = impressions["pred_ctr"].to_numpy()
        self.pred_cvr = impressions["pred_cvr"].to_numpy()
        self.true_ctr = impressions["true_ctr"].to_numpy()
        self.true_cvr = impressions["true_cvr"].to_numpy()
        self.market_price = impressions["market_price"].to_numpy()
        self.u_click = impressions["u_click"].to_numpy()
        self.u_conv = impressions["u_conv"].to_numpy()
        self.base_bid = base_bid_from_prediction(self.pred_ctr, self.pred_cvr, cfg)

    # ------------------------------------------------------------------
    def reset(self, start: int):
        if start < 0 or start + self.T > self.n:
            raise ValueError("Campaign window falls outside the impression stream.")
        self.start = start
        self.t = 0
        self.budget = self.budget_total
        self.spend = 0.0
        return self._obs()

    def _obs(self):
        i = self.start + self.t
        return {
            "pred_ctr": self.pred_ctr[i],
            "pred_cvr": self.pred_cvr[i],
            "quality": self.quality[i],
            "segment": int(self.segment[i]),
            "base_bid": self.base_bid[i],
            "budget_remaining": self.budget,
            "budget_frac": self.budget / self.budget_total,
            "time_frac": 1.0 - self.t / self.T,       # fraction of campaign remaining
        }

    def step(self, bid: float):
        cfg = self.cfg
        i = self.start + self.t
        effective_bid, won, cost = run_auction(bid, self.market_price[i], self.budget)

        click = bool(won and self.u_click[i] < self.true_ctr[i])
        conversion = bool(click and self.u_conv[i] < self.true_cvr[i])   # needs a click
        reward = compute_reward(click, conversion, cost,
                                cfg.click_value, cfg.conversion_value, cfg.cost_penalty)

        self.budget -= cost
        self.spend += cost
        self.t += 1
        done = self.t >= self.T
        info = {"bid": effective_bid, "won": won, "cost": cost,
                "click": click, "conversion": conversion}
        return (None if done else self._obs()), reward, done, info
