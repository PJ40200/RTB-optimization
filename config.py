"""Central configuration for the RTB simulation, rewards, baselines and RL agent.

All monetary values are in rupees (₹). Everything is synthetic.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # ---------------- reproducibility ----------------
    seed: int = 42

    # ---------------- impression generator ----------------
    n_train_impressions: int = 80_000
    n_test_impressions: int = 40_000      # held-out stream, never used for training/tuning
    n_segments: int = 4
    n_competitors: int = 3
    competitor_bid_scale: float = 0.45    # competitors bid ~0.45 x true value x lognormal noise
    competitor_bid_sigma: float = 0.5

    # ---------------- campaign / environment ----------------
    campaign_length: int = 2_000          # impressions per campaign (= one RL episode)
    budget: float = 10_000.0              # ₹ per campaign (binding: ~1/3 of "win everything")

    # ---------------- reward ----------------
    click_value: float = 150.0            # Vk: ₹ value of a click
    conversion_value: float = 1_500.0     # Vc: ADDITIONAL ₹ value if the click converts
    cost_penalty: float = 0.3             # lambda: weight on auction payment
    pacing_coef: float = 10.0             # rho: extra penalty on spend that runs AHEAD of schedule
                                          #      (training signal only; metrics use the plain reward)

    # ---------------- RL agent ----------------
    max_multiplier: float = 2.0           # bid = base_bid * max_multiplier * sigmoid(a)
    hidden_dim: int = 64
    lr: float = 3e-3
    gamma: float = 0.98
    entropy_coef: float = 0.001
    reward_scale: float = 1_000.0         # rewards are divided by this inside the learner
    episodes_per_update: int = 4
    n_updates: int = 400                  # total training episodes = 4 * 400 = 1600
    bid_ref: float = 15.0                 # normalising constant for base_bid in the state

    # ---------------- baseline tuning / evaluation ----------------
    n_tuning_campaigns: int = 20          # sampled from the TRAIN pool
    # number of test campaigns = n_test_impressions // campaign_length (non-overlapping)


CFG = Config()
