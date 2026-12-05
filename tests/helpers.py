"""Helpers for building tiny, fully controlled auction streams."""
import numpy as np
import pandas as pd

from config import Config


def make_stream(market_prices, true_ctr=1.0, true_cvr=1.0, pred_ctr=0.1, pred_cvr=0.1,
                u_click=0.0, u_conv=0.0):
    """Deterministic impressions: with u_click = u_conv = 0 and true_ctr = true_cvr = 1,
    every won impression produces a click AND a conversion."""
    n = len(market_prices)
    return pd.DataFrame({
        "segment": np.zeros(n, dtype=int),
        "quality": np.full(n, 0.8),
        "pred_ctr": np.full(n, pred_ctr),
        "pred_cvr": np.full(n, pred_cvr),
        "true_ctr": np.full(n, true_ctr),
        "true_cvr": np.full(n, true_cvr),
        "true_value": np.full(n, 10.0),
        "market_price": np.asarray(market_prices, dtype=float),
        "u_click": np.full(n, u_click),
        "u_conv": np.full(n, u_conv),
    })


def make_cfg(n_impressions, **kw):
    return Config(campaign_length=n_impressions, **kw)
