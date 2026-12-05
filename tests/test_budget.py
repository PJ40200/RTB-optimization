import numpy as np

from src.auction_environment import AuctionEnvironment, run_auction
from src.impression_generator import generate_impressions
from tests.helpers import make_cfg, make_stream
from config import Config


def test_bid_is_clipped_to_remaining_budget():
    bid, won, price = run_auction(50.0, 1.0, budget_remaining=10.0)
    assert bid == 10.0 and won and price == 10.0     # can never pay more than what is left


def test_negative_bid_is_treated_as_zero():
    bid, won, price = run_auction(-3.0, 1.0, budget_remaining=10.0)
    assert bid == 0.0 and not won and price == 0.0


def test_empty_budget_cannot_win():
    _, won, price = run_auction(100.0, 0.5, budget_remaining=0.0)
    assert not won and price == 0.0


def test_spend_never_exceeds_budget_even_with_absurd_bids():
    cfg = make_cfg(50, budget=25.0)
    env = AuctionEnvironment(make_stream([2.0] * 50), cfg, budget=25.0)
    env.reset(0)
    done = False
    while not done:
        _, _, done, _ = env.step(1e9)                 # wildly over-bid every time
        assert env.budget >= 0.0
    assert env.spend <= 25.0 + 1e-9


def test_budget_accounting_is_consistent_on_a_random_stream():
    cfg = Config(campaign_length=500)
    df = generate_impressions(2000, cfg, seed=3)
    env = AuctionEnvironment(df, cfg)
    rng = np.random.default_rng(0)
    for start in (0, 500, 1000):
        env.reset(start)
        done = False
        while not done:
            _, _, done, _ = env.step(rng.uniform(0, 60))
            assert 0.0 <= env.budget <= env.budget_total
        assert abs((env.budget_total - env.budget) - env.spend) < 1e-6
        assert env.spend <= env.budget_total + 1e-9
