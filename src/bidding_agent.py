"""Module 3: REINFORCE bidding agent (PyTorch).

Policy   : Gaussian over a raw action a ~ N(mu(s), sigma^2), mu(s) from a small tanh MLP.
Bid      : bid = base_bid * max_multiplier * sigmoid(a)      (multiplier in (0, max_multiplier))
           -> at initialisation (mu ~ 0) the multiplier is ~1.0, i.e. "normal bidding".
Learning : REINFORCE (policy gradient) with discounted reward-to-go. A learned state-value
           function is used ONLY as a variance-reducing baseline (advantage = G - V(s)).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from config import Config

STATE_DIM = 8


def obs_to_state(obs: dict, cfg: Config) -> np.ndarray:
    """[pCTR, pCVR, quality, segment, base_bid, budget left, time left, pacing ratio]"""
    pacing = min(obs["budget_frac"] / max(obs["time_frac"], 0.02), 3.0)  # 1.0 = on schedule
    return np.array([
        obs["pred_ctr"] * 10.0,
        obs["pred_cvr"] * 10.0,
        obs["quality"],
        obs["segment"] / (cfg.n_segments - 1),
        obs["base_bid"] / cfg.bid_ref,
        obs["budget_frac"],
        obs["time_frac"],
        pacing,
    ], dtype=np.float32)


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim: int, hidden: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.mu_head = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.tensor([-0.5]))
        nn.init.normal_(self.mu_head.weight, std=0.01)   # start close to multiplier = 1
        nn.init.zeros_(self.mu_head.bias)

    def forward(self, state: torch.Tensor) -> Normal:
        mu = self.mu_head(self.body(state)).squeeze(-1)
        return Normal(mu, self.log_std.exp())


class ValueNetwork(nn.Module):
    """Baseline for variance reduction only (not an actor-critic bootstrap)."""

    def __init__(self, state_dim: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class BiddingAgent:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.policy = PolicyNetwork(STATE_DIM, cfg.hidden_dim)
        self.value = ValueNetwork(STATE_DIM, cfg.hidden_dim)
        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)
        self.value_opt = torch.optim.Adam(self.value.parameters(), lr=cfg.lr)
        self._states, self._actions = [], []

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def bid(self, obs: dict, deterministic: bool = False, record: bool = False) -> float:
        state = torch.from_numpy(obs_to_state(obs, self.cfg)).unsqueeze(0)
        dist = self.policy(state)
        action = dist.mean if deterministic else dist.sample()
        multiplier = self.cfg.max_multiplier * torch.sigmoid(action).item()
        if record:
            self._states.append(state.squeeze(0).numpy())
            self._actions.append(action.item())
        return float(obs["base_bid"] * multiplier)

    def pop_episode(self):
        """Return (states, actions) recorded since the last call and clear the buffer."""
        states = np.asarray(self._states, dtype=np.float32)
        actions = np.asarray(self._actions, dtype=np.float32)
        self._states, self._actions = [], []
        return states, actions

    # ---------------------------------------------------------------- learning
    def update(self, episodes):
        """One REINFORCE update from a batch of episodes.

        episodes: list of (states [T, d], actions [T], rewards [T]) with the TRAINING rewards.
        """
        cfg = self.cfg
        S, A, G = [], [], []
        for states, actions, rewards in episodes:
            r = np.asarray(rewards, dtype=np.float64) / cfg.reward_scale
            returns = np.zeros_like(r)
            running = 0.0
            for i in reversed(range(len(r))):          # discounted reward-to-go
                running = r[i] + cfg.gamma * running
                returns[i] = running
            S.append(states); A.append(actions); G.append(returns)

        S = torch.as_tensor(np.concatenate(S), dtype=torch.float32)
        A = torch.as_tensor(np.concatenate(A), dtype=torch.float32)
        G = torch.as_tensor(np.concatenate(G), dtype=torch.float32)

        # --- baseline (critic) --------------------------------------------------
        values = self.value(S)
        advantage = (G - values.detach())
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        value_loss = F.mse_loss(values, G)
        self.value_opt.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(self.value.parameters(), 1.0)
        self.value_opt.step()

        # --- REINFORCE policy-gradient step ------------------------------------------
        dist = self.policy(S)
        log_prob = dist.log_prob(A)
        entropy = dist.entropy().mean()
        policy_loss = -(log_prob * advantage).mean() - cfg.entropy_coef * entropy
        self.policy_opt.zero_grad()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.policy_opt.step()

        return {"policy_loss": policy_loss.item(), "value_loss": value_loss.item(),
                "policy_std": self.policy.log_std.exp().item()}

    # ------------------------------------------------------------- persistence
    def save(self, path: str):
        torch.save({"policy": self.policy.state_dict(), "value": self.value.state_dict()}, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location="cpu")
        self.policy.load_state_dict(ckpt["policy"])
        self.value.load_state_dict(ckpt["value"])
        self.policy.eval()
