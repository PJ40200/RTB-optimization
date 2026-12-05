"""Reward function.

R_t = Vk * click + Vc * conversion - lambda * cost

A conversion can only happen after a click. To avoid double counting, Vk is the value of
the click itself and Vc is the *incremental* value of a click that converts, so each
event is counted exactly once (a converting click is worth Vk + Vc in total).
"""


def compute_reward(click, conversion, cost, click_value, conversion_value, cost_penalty):
    click = bool(click)
    conversion = bool(conversion)
    if conversion and not click:
        raise ValueError("A conversion cannot occur without a click.")
    if cost < 0:
        raise ValueError("Cost cannot be negative.")
    return click_value * click + conversion_value * conversion - cost_penalty * cost


def pacing_penalty(cost, total_spend, budget_total, step, horizon, pacing_coef):
    """Budget-related penalty used as a *training* signal.

    overspend = max(0, fraction of budget already spent - fraction of campaign elapsed)
    penalty   = rho * overspend * cost

    This makes the effective cost weight  lambda + rho * overspend : spending is cheap while
    the campaign is on (or behind) schedule and gets progressively more expensive when the
    agent is burning budget faster than time passes. Because the simulated impression stream
    is stationary, even pacing is the right budget profile.
    The reported evaluation reward does NOT include this term.
    """
    overspend = max(0.0, total_spend / budget_total - step / horizon)
    return pacing_coef * overspend * cost
