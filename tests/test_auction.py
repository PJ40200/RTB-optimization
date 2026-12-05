import numpy as np

from config import Config
from src.auction_environment import AuctionEnvironment, run_auction
from src.impression_generator import generate_impressions
from tests.helpers import make_cfg, make_stream


def test_winning_bid_pays_own_bid_first_price():
    # Blueprint example: competitors bid 3.80 and 5.00 -> highest competing bid = 5.00
    market = max(3.80, 5.00)
    bid, won, price = run_auction(5.50, market, budget_remaining=100.0)
    assert won and price == 5.50          # first price: winner pays ITS OWN bid, not 5.00


def test_losing_bid_pays_nothing():
    bid, won, price = run_auction(4.50, 5.00, budget_remaining=100.0)
    assert not won and price == 0.0


def test_tie_is_not_a_win():
    _, won, price = run_auction(5.00, 5.00, budget_remaining=100.0)
    assert not won and price == 0.0


def test_environment_step_matches_auction_rules():
    cfg = make_cfg(2)
    env = AuctionEnvironment(make_stream([5.0, 5.0]), cfg)
    env.reset(0)
    _, _, done, info = env.step(4.5)       # loses
    assert not info["won"] and info["cost"] == 0.0 and not info["click"] and not done
    _, _, done, info = env.step(5.5)       # wins, pays 5.5
    assert info["won"] and info["cost"] == 5.5 and info["click"] and info["conversion"] and done


def test_no_click_means_no_conversion():
    cfg = make_cfg(1)
    # u_click = 0.99 > true_ctr = 0.5 -> no click, so conversion must be impossible
    env = AuctionEnvironment(make_stream([1.0], true_ctr=0.5, u_click=0.99, u_conv=0.0), cfg)
    env.reset(0)
    _, _, _, info = env.step(10.0)
    assert info["won"] and not info["click"] and not info["conversion"]


def test_generator_output_is_valid_and_reproducible():
    cfg = Config()
    a = generate_impressions(2000, cfg, seed=7)
    b = generate_impressions(2000, cfg, seed=7)
    assert a.equals(b)
    assert (a["pred_ctr"].between(0, 1)).all() and (a["pred_cvr"].between(0, 1)).all()
    assert (a["market_price"] > 0).all()
    assert set(a["segment"].unique()) <= set(range(cfg.n_segments))
