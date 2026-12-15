"""Budget allocation optimizer.

Given a total budget and per-channel min/max bounds, finds the
allocation that maximizes expected incremental revenue, using each
channel's fitted saturation-adstock response curve (via the trained
Ridge MMM's coefficients) as the response function.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from src.config import CHANNELS, SPEND_CHANNELS
from src.features import DEFAULT_DECAY, DEFAULT_SATURATION_ALPHA


def _steady_state_adstock(weekly_spend: float, decay: float) -> float:
    """Adstock level reached if `weekly_spend` were sustained every week:
    the geometric series x * (1 + d + d^2 + ...) = x / (1 - d). The model
    was trained on adstocked spend, so a weekly budget has to be put on
    the same scale before it goes through the saturation curve."""
    return weekly_spend / (1.0 - decay)


def _channel_response(spend: float, coef: float, max_hist_adstock: float,
                      decay: float = 0.0, alpha: float = DEFAULT_SATURATION_ALPHA) -> float:
    """Approximate response for a given weekly spend level: convert to
    steady-state adstock, normalize by the historical max adstock (as the
    model was trained on), apply the saturation curve, scale by the
    fitted coefficient.
    """
    if max_hist_adstock <= 0:
        return 0.0
    x_norm = min(_steady_state_adstock(spend, decay) / max_hist_adstock, 3.0)  # cap extrapolation
    return coef * (x_norm ** alpha)


def optimize_budget(total_budget: float, channel_coefs: dict, channel_max_adstock: dict,
                     current_spend: dict, bounds_pct: tuple = (0.3, 2.0)) -> dict:
    """channel_coefs: {channel_code: ridge coefficient for that channel's _sat feature}
    channel_max_adstock: {channel_code: historical max adstocked spend} (normalization base)
    current_spend: {channel_code: current average weekly spend}
    bounds_pct: allowed range as a fraction of current spend, e.g. (0.3, 2.0) = 30%-200%
    """
    channels = [c for c in SPEND_CHANNELS if c in channel_coefs and channel_max_adstock.get(c, 0) > 0]
    if not channels:
        return {}

    x0 = np.array([max(current_spend.get(c, 1.0), 1.0) for c in channels])
    lb = np.array([current_spend.get(c, 1.0) * bounds_pct[0] for c in channels])
    ub = np.array([current_spend.get(c, 1.0) * bounds_pct[1] for c in channels])
    x0 = np.clip(x0, lb, ub)

    def response(c: str, spend: float) -> float:
        return _channel_response(spend, channel_coefs[c], channel_max_adstock[c], DEFAULT_DECAY.get(c, 0.3))

    def neg_total_response(x):
        return -sum(response(c, xi) for xi, c in zip(x, channels))

    constraints = [{"type": "eq", "fun": lambda x: x.sum() - total_budget}]
    bounds_list = list(zip(lb, ub))

    result = minimize(
        neg_total_response, x0, method="SLSQP",
        bounds=bounds_list, constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-9},
    )

    recommended = result.x if result.success else x0
    # normalize to hit the budget exactly (SLSQP can drift slightly)
    recommended = recommended * (total_budget / recommended.sum())

    out = {}
    for c, spend in zip(channels, recommended):
        cur = current_spend.get(c, 0.0)
        cur_resp = response(c, cur)
        new_resp = response(c, spend)
        out[c] = {
            "channel_label": CHANNELS.get(c, c),
            "current_budget": round(cur, 2),
            "recommended_budget": round(float(spend), 2),
            "expected_incremental_revenue": round(float(new_resp - cur_resp), 2),
            "expected_roas": round(float(new_resp / spend), 4) if spend > 0 else 0.0,
        }
    return out
