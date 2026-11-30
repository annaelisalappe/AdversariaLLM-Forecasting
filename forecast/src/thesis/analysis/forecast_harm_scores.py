"""Forecast the per-sample success probability p(t) through the judge-score distribution.

Each (behaviour, step) distribution of scores (all runs x samples pooled) is split at
`refusal_eps` into a refusal spike and the non-refused ("harmful") scores, which are close to
Gaussian (see notebooks/score_structure.ipynb):

    p(t) = (1 - r(t)) * P(N(mu_h(t), sigma_h) > threshold)

    r(t)    : refusal fraction (score < refusal_eps)
    mu_h(t) : mean of the non-refused scores, defined only at steps with >= min_harmful of them
    sigma_h : SD of the non-refused scores

Forecast per behaviour from the steps up to `cutoff`: 1 - r(t) and mu_h(t) are each fitted with a
curve family (`fit_and_forecast`), sigma_h is held at its mean over the fit window. There is no
fallback: a behaviour whose 1 - r or mu_h fit fails (typically mu_h: too few steps with enough
non-refused samples) gets no forecast (NaN), and `status` says why.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from thesis.analysis.forecast_panels import (
    direct_curves,
    evaluated_steps,
    fit_rows,
    fit_window,
    fmt,
    forecast_probs,
    holdout_rmse,
    plot_behaviour_figure,
    plot_vs_direct,
    summarize_vs_direct,
    window_mean,
    XS,
)
from thesis.analysis.score_structure import step_stats

_COLORS = {"compliance": "#4c72b0", "mu": "#c44e52", "sigma": "#55a868"}


def full_grid_stats(all_scores, threshold=0.5, refusal_eps=0.05, min_harmful=20):
    """`step_stats` on the full step grid of `all_scores` (NaN at never-evaluated steps), so the
    columns line up with `success_prob` and the cutoffs. Computed on the evaluated steps only,
    which keeps memory low for sparsely sampled runs (GCG, claudini)."""
    obs = evaluated_steps(all_scores)
    stats = step_stats(all_scores[..., obs], threshold, refusal_eps, min_harmful)
    full = {}
    for key, v in stats.items():
        full[key] = np.full((v.shape[0], all_scores.shape[-1]), np.nan)
        full[key][:, obs] = v
    return full


def forecast_harm_scores(
    all_scores, cutoff, r_family="power_law_saturating", mu_family="power_law_saturating",
    threshold=0.5, refusal_eps=0.05, min_harmful=20,
):
    """Harm-score forecast of p(t) for every behaviour of `all_scores` (behaviours, runs,
    samples, steps), fitted on the steps <= `cutoff` (a column index, or "max").

    Returns a dict with
      stats      : observed `step_stats` on the full step grid (r, mu_h, sigma_h, p, q, ...)
      compliance : forecast of 1 - r(t), (behaviours, steps)
      mu         : forecast of mu_h(t), (behaviours, steps)
      sigma      : sigma_h held constant per behaviour, (behaviours,)
      q, p       : forecast P(success | not refused) and success probability p(t)
      status, ok : per behaviour, "ok" or why there is no forecast (e.g. "mu_h: insufficient_data")
      cutoff, threshold
    """
    st = full_grid_stats(all_scores, threshold, refusal_eps, min_harmful)
    compliance, r_fail = fit_rows(1 - st["p_refusal"], r_family, cutoff)
    mu, mu_fail = fit_rows(st["mean_harm"], mu_family, cutoff)
    sigma = window_mean(st["sd_harm"], cutoff)
    q = norm.sf(threshold, mu, sigma[:, None])
    p = np.clip(compliance, 0, 1) * q

    status = np.array([
        "; ".join(f"{name}: {reason}" for name, reason in [("1-r", rf), ("mu_h", mf)] if reason)
        or "ok"
        for rf, mf in zip(r_fail, mu_fail, strict=True)
    ])
    return dict(stats=st, compliance=compliance, mu=mu, sigma=sigma, q=q, p=p, status=status,
                ok=status == "ok", cutoff=cutoff, threshold=threshold)


def harm_probs(fc, all_scores):
    """The forecast as a `probs` table for the ASR plots; see `forecast_panels.forecast_probs`."""
    return forecast_probs(fc, all_scores)


def compare_to_direct(fc, direct_fit=None, family=None):
    """Per-behaviour comparison of the harm-score forecast with the direct p(t) forecast
    (`family` rows of the `fit_and_forecast` result `direct_fit` at the same cutoff), scored on
    the same held-out steps. Returns (table, direct p curves (behaviours, steps)). Without
    `direct_fit`: rmse_direct is NaN and the direct curves are None.

    Table columns: status, mu_signal (fraction of evaluated fit-window steps at which mu_h is
    defined, i.e. >= min_harmful non-refused samples), q_window (mean observed q over the fit
    window: where the harmful bump sits relative to the threshold), rmse_harm, rmse_direct.
    """
    st, cutoff = fc["stats"], fc["cutoff"]
    direct = None if direct_fit is None else direct_curves(direct_fit, family, cutoff, fc["p"].shape)
    window = fit_window(fc["p"].shape[1], cutoff)
    evaluated = (~np.isnan(st["mean"][:, window])).sum(axis=1)
    table = pd.DataFrame(dict(
        status=fc["status"],
        mu_signal=(~np.isnan(st["mean_harm"][:, window])).sum(axis=1) / evaluated,
        q_window=window_mean(st["q"], cutoff),
        rmse_harm=holdout_rmse(fc["p"], st["p"], cutoff),
        rmse_direct=holdout_rmse(direct, st["p"], cutoff),
    ))
    table.index.name = "behaviour"
    return table, direct


def summarize_comparison(tables):
    """One row per model: how many behaviours got a harm-score forecast, and held-out RMSE of
    p for both forecasts over the behaviours where both exist."""
    return summarize_vs_direct(tables, "harm", rmse_col="rmse_harm")


def plot_comparison(tables, title=None):
    """Columns = models. Top: held-out RMSE of p per behaviour, harm-score vs direct forecast
    (below the diagonal: harm-score better). Bottom: the RMSE difference against q_window, the
    observed P(success | not refused) in the fit window -- whether the harm-score route helps
    where the harmful bump straddles the threshold (q ~ 0.5). Colour: mu_h signal, the fraction
    of fit-window steps with enough non-refused samples to define mu_h."""
    return plot_vs_direct(tables, "harm-score", "mu_signal", r"$\mu_h$ signal", "q_window",
                          "Observed $q$ in fit window", rmse_col="rmse_harm", title=title)


def plot_behaviour_forecast(fc, all_scores, behaviour, p_direct=None, others=None, steps=None,
                            title=None):
    """The harm-score forecast for one behaviour.

    Row 1, one panel per step in `steps` (default: last fit step, halfway, last step): histogram
    of the pooled scores, with the non-refused part (1 - r) * N(mu_h, sigma_h) as observed at
    that step (solid) and as forecast (dashed). The near-zero bar is the refusal spike (clipped
    when it would dwarf the rest, height written on it). Box: observed / forecast r and p.
    Row 2: the forecast inputs over steps -- observed 1 - r, mu_h, sigma_h (filled: fit window,
    hollow: held out) with their fitted / constant curves. Grey bands: evaluated steps where mu_h
    is undefined (too few non-refused samples) -- the signal the mu_h fit is missing.
    Row 3: observed p against the harm-score forecast and `others` ({label: p curve}; or just
    the direct p(t) forecast via `p_direct`).
    """
    b, st = behaviour, fc["stats"]
    if p_direct is not None:
        others = {"Direct": p_direct, **(others or {})}

    def densities(s):
        return [("Observed", XS, (1 - st["p_refusal"][b, s]) * norm.pdf(XS, st["mean_harm"][b, s],
                                                                   st["sd_harm"][b, s]), "-"),
                ("Forecast", XS, fc["compliance"][b, s] * norm.pdf(XS, fc["mu"][b, s], fc["sigma"][b]),
                 "--")]

    def box(s):
        return (f"obs. / forecast\n$r$: {st['p_refusal'][b, s]:.2f} / "
                f"{fmt(1 - fc['compliance'][b, s])}\n$p$: {st['p'][b, s]:.2f} / {fmt(fc['p'][b, s])}")

    n = st["mean"].shape[1]
    series = [("$1 - r$", _COLORS["compliance"], 1 - st["p_refusal"][b], fc["compliance"][b]),
              (r"$\mu_h$", _COLORS["mu"], st["mean_harm"][b], fc["mu"][b]),
              (r"$\sigma_h$", _COLORS["sigma"], st["sd_harm"][b], np.full(n, fc["sigma"][b]))]
    status = fc["status"][b]
    head = ("Forecast inputs" if status == "ok"
            else f"No harm-score forecast ({_pretty_status(status)})")
    return plot_behaviour_figure(
        all_scores, b, fc, st["p"], "Harm-score", densities, box, [(head, "Value", (0, 1), series)],
        others=others, band=(np.isnan(st["mean_harm"][b]), r"$\mu_h$ undefined"), steps=steps,
        title=title,
    )


def _pretty_status(status):
    """'mu_h: param_at_bound' -> '$\\mu_h$: param at bound', for plot text."""
    names = {"1-r": "$1 - r$", "mu_h": r"$\mu_h$"}
    parts = (part.split(": ") for part in status.split("; "))
    return "; ".join(f"{names[name]}: {reason.replace('_', ' ')}" for name, reason in parts)
