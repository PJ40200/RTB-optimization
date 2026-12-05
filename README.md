# RL-based Real-Time Bidding (RTB) Optimisation — simulation prototype

A reinforcement-learning agent (PyTorch, REINFORCE) learns to bid in a **simulated first-price
RTB auction** under a **fixed campaign budget**, and is compared with tuned non-RL baselines on
held-out campaigns.

> **Scope:** everything is synthetic. Results show behaviour *inside this simulation*, not real
> advertising performance.

## Quick start

```bash
pip install -r requirements.txt
pytest -q                      # 23 tests: auction rules, budget enforcement, reward, agent
python -m src.train            # trains the agent  -> results/policy.pt, training_reward.png
python -m src.evaluate         # held-out comparison -> results/metrics.csv, bidding_comparison.png
python -m src.evaluate --skip-rl   # baselines only (no torch needed)
```
Run all commands from the repository root. `experiments/analysis.ipynb` visualises the outputs.
Training takes roughly 10 minutes on a single CPU thread.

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
fraction_time_elapsed) · cost`. In early prototype experiments, without it the agent tended to
burn the budget in the first ~20–30% of the campaign (long-horizon credit assignment is very
noisy here). The impression stream is stationary, so even pacing is the right profile. Reported
metrics use the *plain* reward, not the shaped one.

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

Setup: one training run (`seed = 42`, 400 updates × 4 campaigns = 1,600 training campaigns),
evaluated deterministically (no exploration noise) on 20 held-out campaigns of 2,000 impressions
each, ₹10,000 budget. Baseline parameters were tuned on training campaigns only.

### Mean per campaign (held-out)

| Metric | Fixed bid | CTR-based | Value-based | **RL (REINFORCE)** |
|---|---:|---:|---:|---:|
| Reward (₹ value − λ·cost) | 6,833 | 9,940 | **10,897** | 9,424 |
| Spend (₹) | 9,999 | 9,891 | 9,277 | 9,962 |
| Impressions won | 909 | 759 | 772 | 900 |
| Clicks | 35.1 | **54.6** | 51.7 | 50.8 |
| Conversions | 3.05 | 3.15 | **3.95** | 3.20 |
| CTR | 3.9% | **7.2%** | 6.7% | 5.6% |
| Conversion rate | 0.34% | 0.42% | **0.51%** | 0.36% |
| CPC (₹) | 299 | 184 | **182** | 201 |
| CPA (₹) | 4,236 | 4,491 | **2,903** | 3,546 |
| Budget utilisation | 100% | 98.9% | 92.8% | 99.6% |
| Campaign fraction elapsed when budget ran out | 0.87 | 0.98 | 1.00 | 0.98 |
| Budget violations | 0 | 0 | 0 | 0 |

Baseline tuning chose: fixed bid ₹11.0, CTR multiplier k = 1.1, value multiplier k = 0.6.

### Paired differences: RL minus baseline (same campaigns, same click luck)

| vs. | Reward | Clicks | Conversions |
|---|---|---|---|
| Fixed bid | **+2,591 ± 472** (z = 5.5) | **+15.7 ± 1.1** (z = 14.0) | +0.15 ± 0.26 (z = 0.6) |
| CTR-based | −516 ± 504 (z = −1.0) | **−3.8 ± 0.9** (z = −4.2) | +0.05 ± 0.30 (z = 0.2) |
| Value-based | **−1,473 ± 580** (z = −2.5) | −0.95 ± 0.94 (z = −1.0) | **−0.75 ± 0.34** (z = −2.2) |

Values are mean ± standard error over the 20 campaigns; |z| above about 2 is treated as a
real difference (bold).

### What the results say

* **RL clearly beats naive fixed bidding.** Reward is higher in a statistically clear way
  (+2,591, z = 5.5), and it gets about 16 more clicks per campaign for the same spend. Its
  conversion count is not distinguishable from the fixed bid's, so the gain is in clicks.
* **RL is roughly tied with the tuned CTR-based baseline on reward** (−516 ± 504, not
  significant). It gets fewer clicks (−3.8, z = −4.2) but a better CPA (₹3,546 vs ₹4,491), so
  the trade-off is mixed rather than a win or a loss.
* **RL does not beat the tuned value-based baseline; it is worse.** Reward is lower by
  1,473 ± 580 (z = −2.5) and it gets fewer conversions. It spends about ₹685 *more* per campaign
  than the value-based bidder yet earns less, so it is less cost-efficient (CPC ₹201 vs ₹182,
  CPA ₹3,546 vs ₹2,903).
* **Budget handling works.** The agent uses 99.6% of the budget, paces it so it runs out near
  the end of the campaign (0.98) rather than early, and never exceeded the budget (0 violations).
  The fixed bid, by contrast, runs out at 87% of the campaign.
* **Training is noisy.** Reward per update (`results/training_reward.png`) fluctuates widely
  because conversions are rare and worth ₹1,500 each. There is an upward drift in the second
  half of training and the exploration noise shrinks (σ: 0.605 → 0.501), but the curve is far
  from converged or smooth.

**Why a simple rule is hard to beat here:** in this simulation, competitors bid in proportion to
the true value of each impression, so "bid a constant fraction of estimated value" (the
value-based baseline) is already close to optimal. That leaves little headroom for RL, which has
to learn the same structure from noisy, high-variance REINFORCE gradients.



## Assumptions and limitations

* **Synthetic world.** CTR/CVR, competitor behaviour and noise levels are my modelling choices.
  Competitors bid proportionally to the true value, which makes "bid a fraction of value" a very
  strong heuristic and limits how much headroom RL has.
* **Single training run.** The results above come from one seed. REINFORCE is high-variance, and
  a different seed could land above or below these numbers; run-to-run variation was not measured
  here. Re-run with different `seed` values before drawing firm conclusions.
* **Stationary, i.i.d. impression stream** — no time-of-day patterns, seasonality or competitor
  adaptation. Real pacing is much harder.
* **Single advertiser vs. a pre-drawn highest competing bid** (competitors don't react to us).
* **Conversions are immediate and rare**; real conversions are delayed and attributed.
* **Small test set** (20 campaigns). Rewards have high variance; uncertainty is reported but
  not eliminated.
* **Predictions are noisy copies of the truth** — there is no real CTR/CVR model.
* **Training reward includes a pacing penalty and the agent explores**, so the training curve is
  not directly comparable with the held-out numbers, which use the plain reward and a
  deterministic policy.

## Towards production

Real logged bid-landscape data, a calibrated CTR/CVR model, delayed-feedback handling,
constrained/off-policy RL (or PPO/SAC), safe-exploration limits, latency-aware serving,
monitoring and budget guardrails outside the learned policy.
