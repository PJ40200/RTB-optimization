"""Module 1: synthetic impression generator.

Every impression carries
  * features the agent can SEE   : pred_ctr, pred_cvr, quality, segment
  * hidden ground truth          : true_ctr, true_cvr, true_value
  * market information           : market_price (highest competing bid)
  * pre-drawn random numbers     : u_click, u_conv

The uniforms u_click / u_conv are drawn once at generation time so that every strategy
evaluated on the same stream sees exactly the same click/conversion luck ("common random
numbers"), which makes the comparison between strategies much fairer.
"""
import numpy as np
import pandas as pd

from config import Config


def generate_impressions(n: int, cfg: Config, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    S = cfg.n_segments

    segment = rng.integers(0, S, n)
    quality = rng.beta(5, 2, n)  # mean ~0.71

    # Segment-level base rates (different segments are good at different things).
    seg_ctr = np.array([0.02, 0.04, 0.06, 0.09])[:S]
    seg_cvr = np.array([0.10, 0.06, 0.08, 0.04])[:S]

    true_ctr = np.clip(seg_ctr[segment] * (0.5 + quality) * rng.lognormal(0, 0.3, n), 0.001, 0.5)
    true_cvr = np.clip(seg_cvr[segment] * (0.5 + quality) * rng.lognormal(0, 0.3, n), 0.001, 0.8)

    # What the advertiser's (imperfect) prediction models report.
    pred_ctr = np.clip(true_ctr * rng.lognormal(0, 0.15, n), 0.001, 0.5)
    pred_cvr = np.clip(true_cvr * rng.lognormal(0, 0.25, n), 0.001, 0.8)

    true_value = cfg.click_value * true_ctr + cfg.conversion_value * true_ctr * true_cvr

    # Competitors bid proportionally to the (true) value with multiplicative noise.
    comp = (cfg.competitor_bid_scale * true_value[:, None]
            * rng.lognormal(0, cfg.competitor_bid_sigma, (n, cfg.n_competitors)))
    market_price = comp.max(axis=1)

    return pd.DataFrame({
        "segment": segment,
        "quality": quality,
        "pred_ctr": pred_ctr,
        "pred_cvr": pred_cvr,
        "true_ctr": true_ctr,
        "true_cvr": true_cvr,
        "true_value": true_value,
        "market_price": market_price,
        "u_click": rng.random(n),
        "u_conv": rng.random(n),
    })


def base_bid_from_prediction(pred_ctr, pred_cvr, cfg: Config):
    """Reference bid = the impression's *estimated* expected value (₹)."""
    return cfg.click_value * pred_ctr + cfg.conversion_value * pred_ctr * pred_cvr
