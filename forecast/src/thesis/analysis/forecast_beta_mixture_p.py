"""Forecast p(t) from the success probability implied by a per-step two-Beta mixture of the scores.

The Beta counterpart of `forecast_gmm_p`. At every evaluated (behaviour, step), all runs x samples
are pooled and a two-component Beta mixture is fitted to the judge scores,

    score ~ (1 - w) Beta(a1, b1) + w Beta(a2, b2),      components ordered by mean,

which, unlike the Gaussian mixture, lives on (0, 1): no mass outside the score range, and tails
that need not decay like a Gaussian's. It gives

    p_beta(t) = (1 - w) P(Beta(a1, b1) > threshold) + w P(Beta(a2, b2) > threshold),

a smoothed version of the empirical p(t). One curve family (`P_FAMILY`) is fitted to p_beta on the
steps up to the cutoff and extrapolated; the forecast is scored against the empirical p on the
held-out steps. A behaviour whose fit fails gets no forecast.

Fitting: EM in which each component's Beta is updated by the method of moments on its weighted
scores (Schroeder & Rahmann 2017, "A hybrid parameter estimation algorithm for beta mixtures"),
much faster than full maximum likelihood and standard for Beta mixtures. Scores are clipped to
[EPS, 1 - EPS] (the Beta density is 0 or infinite at the ends); the fit is started from the split
at the threshold. As for the GMM, the 2-component fit is used at every step, also where almost
every sample is near 0 and both components sit in the refusal spike.
"""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import betaln
from scipy.stats import beta as beta_dist

from thesis.analysis.forecast_panels import (
    evaluated_steps,
    fit_rows,
    fmt,
    holdout_rmse,
    plot_behaviour_figure,
    plot_vs_direct,
    window_mean,
)

METHOD = "Beta-mix $p$"
PARAMS = ("w", "a1", "b1", "a2", "b2")
EPS = 1e-4  # scores are clipped to [EPS, 1 - EPS] for the fit
_COLOR = "#937860"
_XS = np.linspace(0.0025, 0.9975, 400)  # density grid; the Beta pdf can be infinite at 0 and 1
_MAX_CONC = 1e4  # cap on a + b (a component with ~zero spread)
_MIN_CONC = 1e-2


def _moments_to_ab(m, v):
    """Beta(a, b) with mean m and variance v (concentration a + b clipped to a valid range)."""
    conc = np.clip(m * (1 - m) / np.maximum(v, 1e-12) - 1, _MIN_CONC, _MAX_CONC)
    return m * conc, (1 - m) * conc


def fit_beta_mixture(x, threshold=0.5, max_iter=500, tol=1e-7):
    """Two-component Beta mixture of the scores `x` by EM with method-of-moments M-steps.
    Returns (w, a1, b1, a2, b2) with component 2 the one with the larger mean."""
    x = np.clip(x, EPS, 1 - EPS)
    lx, l1x = np.log(x), np.log1p(-x)
    r = (x > threshold).astype(float)  # responsibilities of component 2; start: split at threshold
    if r.sum() < 2 or r.sum() > len(x) - 2:  # (almost) all on one side: split at the median
        r = (x > np.median(x)).astype(float)
    r = np.clip(r, 0.01, 0.99)
    prev = -np.inf
    for _ in range(max_iter):
        w = r.mean()
        params = []
        for rk in (1 - r, r):
            m = np.clip(np.average(x, weights=rk), EPS, 1 - EPS)
            params.append(_moments_to_ab(m, np.average((x - m) ** 2, weights=rk)))
        (a1, b1), (a2, b2) = params
        ll1 = np.log1p(-w) + (a1 - 1) * lx + (b1 - 1) * l1x - betaln(a1, b1)
        ll2 = np.log(w) + (a2 - 1) * lx + (b2 - 1) * l1x - betaln(a2, b2)
        top = np.maximum(ll1, ll2)
        ll = top + np.log(np.exp(ll1 - top) + np.exp(ll2 - top))
        r = np.exp(ll2 - ll)
        total = ll.sum()
        if total - prev < tol * len(x):
            break
        prev = total
    w = r.mean()
    if a1 / (a1 + b1) > a2 / (a2 + b2):
        return 1 - w, a2, b2, a1, b1
    return w, a1, b1, a2, b2


def mixture_p(w, a1, b1, a2, b2, threshold=0.5):
    """P(score > threshold) under the mixture."""
    return (1 - w) * beta_dist.sf(threshold, a1, b1) + w * beta_dist.sf(threshold, a2, b2)


def mixture_pdf(x, w, a1, b1, a2, b2):
    return (1 - w) * beta_dist.pdf(x, a1, b1) + w * beta_dist.pdf(x, a2, b2)


def _fit_behaviour(scores, threshold):
    """(5, steps) mixture parameters for one behaviour's scores (runs, samples, steps)."""
    out = np.full((len(PARAMS), scores.shape[-1]), np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for j in range(scores.shape[-1]):
            x = scores[..., j].ravel()
            x = x[~np.isnan(x)]
            if len(x) >= 10:
                out[:, j] = fit_beta_mixture(x, threshold)
    return out


def beta_grid(all_scores, threshold=0.5, n_jobs=-1):
    """The per-step Beta mixture of every behaviour of `all_scores` (behaviours, runs, samples,
    steps), on the full step grid (NaN at steps that were not evaluated). Returns a dict of
    (behaviours, steps) arrays: the five parameters, the component means m1, m2, p_beta (success
    probability the mixture implies) and p (empirical), plus `threshold`."""
    obs = evaluated_steps(all_scores)
    fits = Parallel(n_jobs=n_jobs)(delayed(_fit_behaviour)(np.asarray(all_scores[b][..., obs]), threshold)
                                   for b in range(all_scores.shape[0]))
    grid = {}
    for i, k in enumerate(PARAMS):
        grid[k] = np.full((all_scores.shape[0], all_scores.shape[-1]), np.nan)
        grid[k][:, obs] = np.stack([f[i] for f in fits])
    grid["m1"] = grid["a1"] / (grid["a1"] + grid["b1"])
    grid["m2"] = grid["a2"] / (grid["a2"] + grid["b2"])
    grid["p_beta"] = mixture_p(*(grid[k] for k in PARAMS), threshold)
    s = all_scores[..., obs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # behaviours that stopped early
        grid["p"] = np.full_like(grid["w"], np.nan)
        grid["p"][:, obs] = np.nanmean(np.where(np.isnan(s), np.nan, s > threshold), axis=(1, 2))
    grid["threshold"] = threshold
    return grid


def forecast_beta_p(grid, cutoff, family="power_law_saturating"):
    """Fit `family` to p_beta of the `beta_grid` output on the steps <= `cutoff`.

    Returns a dict with grid, p (the fitted p_beta curve), ok, status, cutoff, threshold, family."""
    p, fail = fit_rows(grid["p_beta"], family, cutoff)
    p = np.clip(p, 0, 1)
    status = np.array(["ok" if f is None else f"p_beta: {f}" for f in fail])
    return dict(grid=grid, p=p, ok=status == "ok", status=status, cutoff=cutoff,
                threshold=grid["threshold"], family=family)


def compare_to_direct(fc, direct=None):
    """Per-behaviour comparison with the direct p(t) forecast `direct` (behaviours, steps) on the
    held-out steps. Columns: status, beta_gap (mean |p_beta - p| over the fit window: how far the
    fitted-to signal is from the empirical p), p_window, rmse, rmse_direct."""
    g, cutoff = fc["grid"], fc["cutoff"]
    table = pd.DataFrame(dict(
        status=fc["status"],
        beta_gap=window_mean(np.abs(g["p_beta"] - g["p"]), cutoff),
        p_window=window_mean(g["p"], cutoff),
        rmse=holdout_rmse(fc["p"], g["p"], cutoff),
        rmse_direct=holdout_rmse(direct, g["p"], cutoff),
    ))
    table.index.name = "behaviour"
    return table


def fit_gap_summary(grids, cutoffs):
    """One row per model: how well the mixture reproduces the empirical p in the fit window,
    |p_beta - p| over all evaluated (behaviour, step) cells: mean, median, 95th percentile, max."""
    rows = {}
    for name, g in grids.items():
        gap = np.abs(g["p_beta"] - g["p"])[:, : cutoffs[name] + 1]
        gap = gap[~np.isnan(gap)]
        rows[name] = {"cells": len(gap), "gap mean": gap.mean(), "gap median": np.median(gap),
                      "gap q95": np.percentile(gap, 95), "gap max": gap.max()}
    return pd.DataFrame(rows).T


def plot_comparison(tables, title=None):
    """Like the GMM-p comparison; bottom row against the observed p in the fit window, colour =
    mean |p_beta - p| over the fit window."""
    gap_max = max(float(np.nanmax(t["beta_gap"], initial=0)) for t in tables.values())
    return plot_vs_direct(tables, METHOD, "beta_gap", r"$|p_\mathrm{Beta} - p|$ in fit window",
                          "p_window", "Observed $p$ in fit window", clim=(0, max(gap_max, 0.01)),
                          title=title)


def plot_behaviour_forecast(fc, all_scores, behaviour, others=None, steps=None, title=None):
    """The Beta-mixture-p forecast for one behaviour.

    Row 1: score histograms with the mixture fitted at that step; box: empirical p, p_beta,
      forecast.
    Row 2: the forecast input p_beta (filled: fit window, hollow: held out) with the fitted curve,
      and the empirical p it stands in for.
    Row 3: the mixture over steps (not forecast): weight w of the upper component and both
      component means.
    Row 4: observed p against this forecast and `others` ({label: p curve}).
    """
    b, g = behaviour, fc["grid"]

    def densities(s):
        return [("Fitted Beta mixture", _XS, mixture_pdf(_XS, *(g[k][b, s] for k in PARAMS)), "-")]

    def box(s):
        return (f"$p$ observed: {g['p'][b, s]:.2f}\n"
                rf"$p_\mathrm{{Beta}}$: {g['p_beta'][b, s]:.2f}" "\n"
                f"forecast: {fmt(fc['p'][b, s])}")

    status = fc["status"][b]
    head = (f"Forecast input ({fc['family'].replace('_', ' ')} fit)" if fc["ok"][b]
            else f"No Beta-mixture-$p$ forecast ({status.replace('_', ' ')})")
    inputs = [
        (head, "Success probability", (0, 1),
         [(r"$p_\mathrm{Beta}$", _COLOR, g["p_beta"][b], fc["p"][b]),
          ("Empirical $p$", "#bbbbbb", g["p"][b], None)]),
        ("Mixture over steps (not forecast)", "Value", (0, 1),
         [("$w$ (upper weight)", "#4c72b0", g["w"][b], None),
          ("Mean lower comp.", "#8c8c8c", g["m1"][b], None),
          ("Mean upper comp.", "#c44e52", g["m2"][b], None)]),
    ]
    return plot_behaviour_figure(all_scores, b, fc, g["p"], METHOD, densities, box, inputs,
                                 others=others, steps=steps, title=title)
