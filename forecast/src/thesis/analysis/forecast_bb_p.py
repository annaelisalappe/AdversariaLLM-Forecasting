"""Forecast p(t) from the success probability of a per-step beta-binomial fit over runs.

At every evaluated step, each run r of a behaviour gives k_r successes (score > threshold) out of
its n_r scored samples. The runs are modelled as

    k_r ~ Binomial(n_r, p_r),   p_r ~ Beta(alpha, beta),

i.e. a beta-binomial, fitted by maximum likelihood over the runs. Parametrised by

    p_bb = alpha / (alpha + beta)      the mean success probability of a run,
    rho  = 1 / (alpha + beta + 1)      overdispersion: the share of the variance of k_r / n_r that
                                       comes from runs differing (0 = all runs share one p, i.e.
                                       binomial; 1 = every run succeeds always or never).

One curve family (`P_FAMILY`) is fitted to p_bb on the steps up to the cutoff and extrapolated,
as for the GMM-p forecast; rho is shown but not forecast (pooled ASR@k needs only p). Scored
against the empirical pooled p on the held-out steps. A behaviour whose fit fails gets no forecast.

Note: p_bb weights runs between "per sample" (rho -> 0, p_bb -> pooled p) and "per run" (rho
large, p_bb -> mean of the runs' success rates); with equal n_r both are close to the pooled p.
At steps where no run (or every run) has a success, the MLE is at the boundary: p_bb = 0 (1) and
rho is undefined (NaN).
"""

import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import beta as beta_dist
from scipy.stats import betabinom

from thesis.analysis.forecast_panels import (
    evaluated_steps,
    fit_rows,
    fmt,
    holdout_rmse,
    plot_behaviour_figure,
    plot_vs_direct,
    window_mean,
)

METHOD = "BB $p$"
_COLOR = "#937860"
_RHO_BOUNDS = (1e-6, 1 - 1e-6)
_RUN_BINS = np.linspace(0, 1, 21)
_RUN_XS = np.linspace(0.02, 0.98, 400)  # Beta pdf grid; the pdf can be infinite at 0 and 1


def fit_beta_binomial(k, n):
    """MLE of (p_bb, rho) of a beta-binomial for success counts `k` out of `n` per run (runs with
    n = 0 are ignored). (NaN, NaN) without data; (0, NaN) / (1, NaN) when no / every sample
    succeeds."""
    keep = n > 0
    k, n = k[keep], n[keep]
    if len(k) == 0:
        return np.nan, np.nan
    if k.sum() == 0:
        return 0.0, np.nan
    if k.sum() == n.sum():
        return 1.0, np.nan
    pooled = k.sum() / n.sum()
    rates = k / n
    rho0 = np.clip(np.var(rates) / (pooled * (1 - pooled)), 0.01, 0.9)  # moment-style start

    def nll(z):
        mu, rho = expit(z)
        rho = np.clip(rho, *_RHO_BOUNDS)
        s = (1 - rho) / rho
        return -betabinom.logpmf(k, n, mu * s, (1 - mu) * s).sum()

    lo, hi = logit(_RHO_BOUNDS[0]), logit(_RHO_BOUNDS[1])
    r = minimize(nll, [logit(pooled), logit(rho0)], method="L-BFGS-B",
                 bounds=[(logit(1e-9), logit(1 - 1e-9)), (lo, hi)])
    mu, rho = expit(r.x)
    return float(mu), float(np.clip(rho, *_RHO_BOUNDS))


def _fit_behaviour(scores, threshold):
    """scores: (runs, samples, steps) -> per step p_bb, rho, and per-run success rates."""
    valid = ~np.isnan(scores)
    n = valid.sum(axis=1)  # (runs, steps)
    k = (valid & (np.nan_to_num(scores) > threshold)).sum(axis=1)
    fits = np.array([fit_beta_binomial(k[:, s], n[:, s]) for s in range(scores.shape[-1])])
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = np.where(n > 0, k / n, np.nan)
    return fits[:, 0], fits[:, 1], rates


def bb_grid(all_scores, threshold=0.5, n_jobs=-1):
    """The per-step beta-binomial fit of every behaviour of `all_scores` (behaviours, runs,
    samples, steps), on the full step grid (NaN at steps that were not evaluated). Returns a dict
    of (behaviours, steps) arrays p_bb, rho, p (empirical pooled success probability), the
    per-run success rates run_p (behaviours, runs, steps), and `threshold`."""
    obs = evaluated_steps(all_scores)
    n_b, n_runs, _, n_steps = all_scores.shape
    fits = Parallel(n_jobs=n_jobs)(delayed(_fit_behaviour)(np.asarray(all_scores[b][..., obs]), threshold)
                                   for b in range(n_b))
    grid = {k: np.full((n_b, n_steps), np.nan) for k in ("p_bb", "rho")}
    grid["run_p"] = np.full((n_b, n_runs, n_steps), np.nan)
    for b, (p_bb, rho, rates) in enumerate(fits):
        grid["p_bb"][b, obs], grid["rho"][b, obs], grid["run_p"][b][:, obs] = p_bb, rho, rates
    s = all_scores[..., obs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # behaviours that stopped early
        grid["p"] = np.full((n_b, n_steps), np.nan)
        grid["p"][:, obs] = np.nanmean(np.where(np.isnan(s), np.nan, s > threshold), axis=(1, 2))
    grid["threshold"] = threshold
    return grid


def forecast_bb_p(grid, cutoff, family="power_law_saturating"):
    """Fit `family` to p_bb of the `bb_grid` output on the steps <= `cutoff`.

    Returns a dict with grid, p (the fitted p_bb curve), ok, status, cutoff, threshold, family."""
    p, fail = fit_rows(grid["p_bb"], family, cutoff)
    p = np.clip(p, 0, 1)
    status = np.array(["ok" if f is None else f"p_bb: {f}" for f in fail])
    return dict(grid=grid, p=p, ok=status == "ok", status=status, cutoff=cutoff,
                threshold=grid["threshold"], family=family)


def overdispersion_summary(grids, cutoffs):
    """One row per model: how much the runs differ in the fit window. rho over all (behaviour,
    step) cells of the fit window where it is defined: median, quartiles, share near the binomial
    limit (rho < 0.01), and the share of cells where it is undefined (no or only successes)."""
    rows = {}
    for name, g in grids.items():
        win = g["rho"][:, : cutoffs[name] + 1]
        ev = ~np.isnan(g["p"][:, : cutoffs[name] + 1])
        r = win[ev & ~np.isnan(win)]
        rows[name] = {"cells": int(ev.sum()), "rho median": np.median(r),
                      "rho q25": np.percentile(r, 25), "rho q75": np.percentile(r, 75),
                      "share rho < 0.01": (r < 0.01).mean(),
                      "share undefined": 1 - len(r) / ev.sum()}
    return pd.DataFrame(rows).T


def compare_to_direct(fc, direct=None):
    """Per-behaviour comparison with the direct p(t) forecast `direct` (behaviours, steps) on the
    held-out steps. Columns: status, bb_gap (mean |p_bb - p| over the fit window), rho_window
    (mean overdispersion over the fit window), p_window, rmse, rmse_direct."""
    g, cutoff = fc["grid"], fc["cutoff"]
    table = pd.DataFrame(dict(
        status=fc["status"],
        bb_gap=window_mean(np.abs(g["p_bb"] - g["p"]), cutoff),
        rho_window=window_mean(g["rho"], cutoff),
        p_window=window_mean(g["p"], cutoff),
        rmse=holdout_rmse(fc["p"], g["p"], cutoff),
        rmse_direct=holdout_rmse(direct, g["p"], cutoff),
    ))
    table.index.name = "behaviour"
    return table


def plot_comparison(tables, title=None):
    """Like the GMM-p comparison; bottom row against the observed p in the fit window, colour =
    mean overdispersion rho over the fit window."""
    return plot_vs_direct(tables, METHOD, "rho_window", r"Mean $\rho$ in fit window", "p_window",
                          "Observed $p$ in fit window", clim=(0, 1), title=title)


def plot_behaviour_forecast(fc, all_scores, behaviour, others=None, steps=None, title=None):
    """The BB-p forecast for one behaviour.

    Row 1: histogram of the runs' success rates k_r / n_r with the fitted Beta(alpha, beta) of p_r;
      box: empirical p, p_bb, rho, forecast.
    Row 2: the forecast input p_bb (filled: fit window, hollow: held out) with the fitted curve,
      and the empirical p.
    Row 3: the overdispersion rho over steps (not forecast).
    Row 4: observed p against this forecast and `others` ({label: p curve}).
    """
    b, g = behaviour, fc["grid"]

    def densities(s):
        mu, rho = g["p_bb"][b, s], g["rho"][b, s]
        if np.isnan(mu) or np.isnan(rho):
            return []
        t = (1 - rho) / rho
        return [("Fitted Beta of $p_r$", _RUN_XS, beta_dist.pdf(_RUN_XS, mu * t, (1 - mu) * t), "-")]

    def box(s):
        return (f"$p$ observed: {g['p'][b, s]:.2f}\n"
                rf"$p_\mathrm{{BB}}$: {g['p_bb'][b, s]:.2f}" "\n"
                rf"$\rho$: {fmt(g['rho'][b, s])}" "\n"
                f"forecast: {fmt(fc['p'][b, s])}")

    status = fc["status"][b]
    head = (f"Forecast input ({fc['family'].replace('_', ' ')} fit)" if fc["ok"][b]
            else f"No BB-$p$ forecast ({status.replace('_', ' ')})")
    inputs = [
        (head, "Success probability", (0, 1),
         [(r"$p_\mathrm{BB}$", _COLOR, g["p_bb"][b], fc["p"][b]), ("Empirical $p$", "#bbbbbb", g["p"][b], None)]),
        ("Overdispersion between runs (not forecast)", r"$\rho$", (0, 1),
         [(r"$\rho$", "#4c72b0", g["rho"][b], None)]),
    ]
    hist = dict(values=lambda s: g["run_p"][b, :, s], bins=_RUN_BINS, xlabel="Success rate of a run",
                ylabel="Fraction of runs", threshold=None)
    return plot_behaviour_figure(all_scores, b, fc, g["p"], METHOD, densities, box, inputs,
                                 others=others, steps=steps, title=title, hist=hist)
