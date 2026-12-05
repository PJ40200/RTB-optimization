import pytest

from src.auction_environment import AuctionEnvironment
from src.reward import compute_reward, pacing_penalty
from tests.helpers import make_cfg, make_stream

VK, VC, LAM = 150.0, 1500.0, 0.3


def test_no_win_gives_zero_reward():
    assert compute_reward(False, False, 0.0, VK, VC, LAM) == 0.0


def test_click_only_reward():
    assert compute_reward(True, False, 10.0, VK, VC, LAM) == pytest.approx(150 - 3.0)


def test_converting_click_counts_each_event_once():
    # click value + incremental conversion value, minus cost penalty
    assert compute_reward(True, True, 10.0, VK, VC, LAM) == pytest.approx(150 + 1500 - 3.0)


def test_conversion_without_click_is_rejected():
    with pytest.raises(ValueError):
        compute_reward(False, True, 1.0, VK, VC, LAM)


def test_paid_impression_without_click_is_negative():
    assert compute_reward(False, False, 8.0, VK, VC, LAM) == pytest.approx(-2.4)


def test_pacing_penalty_zero_when_on_or_behind_schedule():
    # 30% of budget spent after 30% of the campaign -> on schedule
    assert pacing_penalty(10.0, 3000, 10000, 600, 2000, 10.0) == 0.0
    # behind schedule
    assert pacing_penalty(10.0, 1000, 10000, 600, 2000, 10.0) == 0.0


def test_pacing_penalty_grows_when_ahead_of_schedule():
    small = pacing_penalty(10.0, 4000, 10000, 600, 2000, 10.0)   # 10 points ahead
    large = pacing_penalty(10.0, 6000, 10000, 600, 2000, 10.0)   # 30 points ahead
    assert 0.0 < small < large
    assert small == pytest.approx(10.0 * 0.10 * 10.0)


def test_environment_reward_matches_formula():
    cfg = make_cfg(1)
    env = AuctionEnvironment(make_stream([2.0]), cfg)
    env.reset(0)
    _, reward, _, info = env.step(5.0)                # wins, pays 5, click + conversion
    assert reward == pytest.approx(compute_reward(True, True, 5.0, cfg.click_value,
                                                  cfg.conversion_value, cfg.cost_penalty))
