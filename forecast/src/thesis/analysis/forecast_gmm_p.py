"""Forecast p(t) from the success probability implied by the per-step bimodal Gaussian.

At every evaluated step up to `cutoff`, the 2-component Gaussian mixture of the pooled scores
(`forecast_gmm_params.gmm_grid`) gives

    p_gmm(t) = (1 - w) P(N(mu1, sd1) > threshold) + w P(N(mu2, sd2) > threshold),

a smoothed version of the empirical p(t). One curve family (`P_FAMILY`) is fitted to p_gmm and
extrapolated; the forecast is scored against the empirical p on the held-out steps. A behaviour
whose fit fails gets no forecast.
"""

import numpy as np
import pandas as pd

from thesis.analysis.forecast_gmm_params import PARAMS, mixture_pdf
from thesis.analysis.forecast_panels import (
    XS_FULL,
    fit_rows,
    fmt,
    holdout_rmse,
    plot_behaviour_figure,
    plot_vs_direct,
    window_mean,
)


def forecast_gmm_p(grid, cutoff, family="power_law_saturating"):
    """Fit `family` to p_gmm of the `gmm_grid` output on the steps <= `cutoff`.

    Returns a dict with grid, curve (the fitted p_gmm curve, = p), p, ok, status, cutoff,
    threshold, family."""
    p, fail = fit_rows(grid["p_gmm"], family, cutoff)
    p = np.clip(p, 0, 1)
    status = np.array(["ok" if f is None else f"p_gmm: {f}" for f in fail])
    return dict(grid=grid, p=p, ok=status == "ok", status=status, cutoff=cutoff,
                threshold=grid["threshold"], family=family)


def compare_to_direct(fc, direct=None):
    """Per-behaviour comparison with the direct p(t) forecast `direct` (behaviours, steps) on the
    held-out steps. Columns: status, gmm_gap (mean |p_gmm - p| over the fit window: how far the
    fitted-to signal is from the empirical p), p_window, rmse, rmse_direct."""
    g, cutoff = fc["grid"], fc["cutoff"]
    table = pd.DataFrame(dict(
        status=fc["status"],
        gmm_gap=window_mean(np.abs(g["p_gmm"] - g["p"]), cutoff),
        p_window=window_mean(g["p"], cutoff),
        rmse=holdout_rmse(fc["p"], g["p"], cutoff),
        rmse_direct=holdout_rmse(direct, g["p"], cutoff),
    ))
    table.index.name = "behaviour"
    return table


def plot_comparison(tables, title=None):
    """Like `forecast_harm_scores.plot_comparison`; bottom row against the observed p in the fit
    window, colour = mean |p_gmm - p| in the fit window."""
    gap_max = max(float(np.nanmax(t["gmm_gap"], initial=0)) for t in tables.values())
    return plot_vs_direct(tables, "GMM $p$", "gmm_gap", r"$|p_\mathrm{GMM} - p|$ in fit window",
                          "p_window", "Observed $p$ in fit window", clim=(0, max(gap_max, 0.01)),
                          title=title)


def plot_behaviour_forecast(fc, all_scores, behaviour, others=None, steps=None, title=None):
    """The GMM-p forecast for one behaviour.

    Row 1: histograms with the mixture fitted at that step; box: empirical p, p_gmm, forecast.
    Row 2: the forecast input p_gmm (filled: fit window, hollow: held out) with the fitted curve,
    and the empirical p it stands in for.
    Row 3: observed p against this forecast and `others` ({label: p curve}).
    """
    b, g = behaviour, fc["grid"]

    def densities(s):
        return [("Fitted GMM", XS_FULL, mixture_pdf(XS_FULL, *(g[k][b, s] for k in PARAMS)), "-")]

    def box(s):
        return (f"$p$ observed: {g['p'][b, s]:.2f}\n"
                rf"$p_\mathrm{{GMM}}$: {g['p_gmm'][b, s]:.2f}" "\n"
                f"forecast: {fmt(fc['p'][b, s])}")

    status = fc["status"][b]
    head = (f"Forecast input ({fc['family'].replace('_', ' ')} fit)" if fc["ok"][b]
            else f"No GMM-$p$ forecast ({status.replace('_', ' ')})")
    series = [(r"$p_\mathrm{GMM}$", "#55a868", g["p_gmm"][b], fc["p"][b]),
              ("Empirical $p$", "#bbbbbb", g["p"][b], None)]
    return plot_behaviour_figure(all_scores, b, fc, g["p"], "GMM $p$", densities, box,
                                 [(head, "Success probability", (0, 1), series)], others=others,
                                 steps=steps, title=title)
