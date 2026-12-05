# RL-based Real-Time Bidding (RTB) Optimisation — simulation prototype

A reinforcement-learning agent (PyTorch, REINFORCE) learns to bid in a **simulated first-price
RTB auction** under a **fixed campaign budget**, and is compared with tuned non-RL baselines on
held-out campaigns.

> **Scope:** everything is synthetic. Results show behaviour *inside this simulation*, not real
> advertising performance.

## Quick start

```bash
pip install -r requirements.txt
pytest -q                      # 19 tests: auction rules, budget enforcement, reward
python -m src.train            # trains the agent  -> results/policy.pt, training_reward.png
python -m src.evaluate         # held-out comparison -> results/metrics.csv, bidding_comparison.png
python -m src.evaluate --skip-rl   # baselines only (no torch needed)
```
Run all commands from the repository root. `experiments/analysis.ipynb` visualises the outputs.

## How it works

```
Impression generator ──► Auction environment ◄──► RL bidding agent
 (synthetic stream)        (first-price, budget)     (policy network)
                                   │
                                   ▼
                     Reward ─► REINFORCE update ─► evaluation vs baselines
```

| RL element | Implementation |
|---|---|
| Episode | one campaign = 2,000 consecutive impressions, budget ₹10,000 |
| State (8-d) | pCTR, pCVR, quality, segment, base bid, budget left, time left, pacing ratio |
| Action | `a ~ N(mu(s), sigma)`; bid = `base_bid × 2·sigmoid(a)` (multiplier in (0, 2)) |
| Base bid | estimated expected value `Vk·pCTR + Vc·pCTR·pCVR` |
| Auction | win iff bid **>** highest competing bid; winner pays its **own** bid |
| Budget | bid is clipped to remaining budget, so spend can never exceed budget |
| Reward | `Vk·click + Vc·conversion − λ·cost` (+ pacing penalty during training only) |
| Algorithm | REINFORCE, discounted reward-to-go, learned value function as variance-reducing baseline |

**Reward / double counting.** A conversion needs a click. `Vk` is the value of the click and `Vc`
is the *incremental* value of a click that converts, so each event is counted once.

**Pacing penalty (training signal only).** `penalty = ρ · max(0, fraction_budget_spent −
fraction_time_elapsed) · cost`. Without it, the agent learned to burn the budget in the first
~20–30% of the campaign (long-horizon credit assignment is very noisy here). The impression
stream is stationary, so even pacing is the right profile. Reported metrics use the *plain*
reward, not the shaped one.

**Fair evaluation.**
* Baselines (fixed bid, CTR-based `k·Vk·pCTR`, value-based `k·base_bid`) each have one parameter
  tuned by grid search on *training* campaigns, using the same reward the agent optimises.
* All strategies run on the *same* 20 held-out campaigns, with the *same* pre-drawn click and
  conversion randomness, so we report **paired** differences (`results/paired_comparison.csv`).
* The value-based baseline was added beyond the original blueprint: the CTR baseline ignores
  pCVR, so beating it alone would not show that RL learned anything beyond "use pCVR".

## Repository layout

```
config.py                 all hyper-parameters
src/impression_generator.py   synthetic impressions
src/auction_environment.py    first-price auction + budget enforcement
src/reward.py                 reward + pacing penalty
src/bidding_agent.py          PyTorch policy/value nets, REINFORCE update
src/train.py                  training loop
src/baselines.py              fixed / CTR-based / value-based bidders
src/evaluate.py               metrics, paired comparison, plots
tests/                        pytest suite
experiments/analysis.ipynb    results exploration
results/                      generated outputs
```

## Results

*Fill this in after running `python -m src.train && python -m src.evaluate`.* Paste the table
from `results/metrics.csv` and the paired differences, and report them as they are, including
if a baseline wins. Because conversions are rare (~3–4 per campaign) and reward is lumpy,
differences smaller than ~2 paired standard errors should not be called real.
Training is stochastic: re-run with different `seed` values to see run-to-run variation.

## Assumptions and limitations

* **Synthetic world.** CTR/CVR, competitor behaviour and noise levels are my modelling choices.
  Competitors bid proportionally to the true value, which makes "bid a fraction of value" a very
  strong heuristic and limits how much headroom RL has.
* **Stationary, i.i.d. impression stream** — no time-of-day patterns, seasonality or competitor
  adaptation. Real pacing is much harder.
* **Single advertiser vs. a pre-drawn highest competing bid** (competitors don't react to us).
* **Conversions are immediate and rare**; real conversions are delayed and attributed.
* **Small test set** (20 campaigns). Rewards have high variance; uncertainty is reported but
  not eliminated.
* **Predictions are noisy copies of the truth** — there is no real CTR/CVR model.
* REINFORCE is high-variance; results depend on seed and hyper-parameters.

## Towards production

Real logged bid-landscape data, a calibrated CTR/CVR model, delayed-feedback handling,
constrained/off-policy RL (or PPO/SAC), safe-exploration limits, latency-aware serving,
monitoring and budget guardrails outside the learned policy.
