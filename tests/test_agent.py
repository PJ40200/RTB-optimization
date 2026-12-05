"""Agent smoke tests. Skipped automatically if PyTorch is not installed."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from config import Config
from src.bidding_agent import STATE_DIM, BiddingAgent


def _obs(cfg):
    base = cfg.click_value * 0.06 + cfg.conversion_value * 0.06 * 0.08
    return {"pred_ctr": 0.06, "pred_cvr": 0.08, "quality": 0.7, "segment": 2, "base_bid": base,
            "budget_remaining": 5000.0, "budget_frac": 0.5, "time_frac": 0.5}


def test_bid_is_positive_and_bounded_by_max_multiplier():
    cfg = Config()
    agent = BiddingAgent(cfg)
    obs = _obs(cfg)
    for deterministic in (True, False):
        for _ in range(50):
            bid = agent.bid(obs, deterministic=deterministic)
            assert 0.0 < bid < obs["base_bid"] * cfg.max_multiplier


def test_initial_deterministic_multiplier_is_about_one():
    cfg = Config()
    obs = _obs(cfg)
    m = BiddingAgent(cfg).bid(obs, deterministic=True) / obs["base_bid"]
    assert 0.9 < m < 1.1          # mu ~ 0 at init -> multiplier = 2*sigmoid(0) = 1


def test_record_and_update_changes_policy_and_stays_finite():
    cfg = Config()
    agent = BiddingAgent(cfg)
    obs = _obs(cfg)
    for _ in range(64):
        agent.bid(obs, record=True)
    states, actions = agent.pop_episode()
    assert states.shape == (64, STATE_DIM) and actions.shape == (64,)
    assert agent.pop_episode()[0].size == 0          # buffer was cleared

    before = [p.detach().clone() for p in agent.policy.parameters()]
    rewards = np.random.default_rng(0).normal(0, 50, 64)
    info = agent.update([(states, actions, rewards)])
    after = list(agent.policy.parameters())
    assert all(np.isfinite(v) for v in info.values())
    assert any(not torch.equal(b, a.detach()) for b, a in zip(before, after))


def test_save_and_load_roundtrip(tmp_path):
    cfg = Config()
    a, b = BiddingAgent(cfg), BiddingAgent(cfg)
    path = str(tmp_path / "policy.pt")
    a.save(path)
    b.load(path)
    obs = _obs(cfg)
    assert a.bid(obs, deterministic=True) == pytest.approx(b.bid(obs, deterministic=True), rel=1e-5)
