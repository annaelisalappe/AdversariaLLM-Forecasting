"""Shared pieces of the distribution-based forecasts of the per-behaviour success probability p(t)
(forecast_harm_scores, forecast_gmm_params, forecast_gmm_p): curve fits on a fit window, held-out
scoring, and the plots.

Every forecast is a dict with at least
  p      : forecast p(t), (behaviours, steps), NaN for behaviours without a forecast
  ok     : (behaviours,) bool, whether the behaviour has a forecast
  status : (behaviours,) str, "ok..." or why there is no forecast
  cutoff, threshold
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from thesis.analysis.forecast import fit_and_forecast
from thesis.analysis.plot_forecasts import (
    _BIG_FONT,
    _BIG_LEGEND_FONT,
    _SLEEK_LATEX_RC,
    build_asr_probs,
)
from thesis.analysis.score_structure import _finish, _style

METHOD_COLORS = {"Direct": "#8172b2", "Harm-score": "#c44e52", "GMM params": "#dd8452",
                 "GMM $p$": "#55a868", "Beta-mix $p$": "#937860", "BB $p$": "#937860"}
XS = np.linspace(0.05, 1, 300)  # density grid right of the refusal bar (harm-score: non-refused part only)
XS_FULL = np.linspace(0, 1, 400)  # full-range density grid (GMM: models all scores)
_BINS = np.linspace(0, 1, 41)


def fit_window(n_steps, cutoff):
    return np.arange(n_steps) <= (n_steps if cutoff == "max" else cutoff)


def fit_rows(y, family, cutoff):
    """Fit `family` to every row of `y` -> (curves (rows, steps), NaN where the fit failed;
    failure reason per row, None if it converged)."""
    df = fit_and_forecast(y, families=[family], cutoffs=[cutoff], include_aggregate=False,
                          log_level="ERROR")
    df = df.sort_values("row_id", key=lambda s: s.astype(int))
    curves = np.stack([c if ok else np.full(y.shape[1], np.nan)
                       for c, ok in zip(df["predicted_curve"], df["converged"], strict=True)])
    return curves, np.where(df["converged"], None, df["failure_reason"])


def window_mean(y, cutoff):
    """Per-row mean of `y` over the fit window (NaN for rows without data there)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(y[:, fit_window(y.shape[1], cutoff)], axis=1)


def holdout_rmse(curve, observed, cutoff):
    """Per-row RMSE of `curve` against `observed` over the held-out steps (> cutoff) where both
    exist; NaN for rows without any (and for cutoff="max"). All NaN if `curve` is None (e.g. no
    direct forecast to compare with)."""
    if curve is None:
        return np.full(observed.shape[0], np.nan)
    held = ~fit_window(observed.shape[1], cutoff) & ~np.isnan(observed) & ~np.isnan(curve)
    sq = np.where(held, (curve - observed) ** 2, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.sqrt(np.nanmean(sq, axis=1))


def direct_curves(direct_fit, family, cutoff, shape):
    """The direct p(t) forecast (`family` rows of the `fit_and_forecast` result `direct_fit` at
    `cutoff`) as a (behaviours, steps) array clipped to [0, 1], NaN where it did not converge."""
    direct = np.full(shape, np.nan)
    rows = direct_fit[(direct_fit["family"] == family) & (direct_fit["cutoff"] == cutoff)
                      & (direct_fit["row_id"] != "aggregate") & direct_fit["converged"]]
    for row_id, curve in zip(rows["row_id"], rows["predicted_curve"], strict=True):
        direct[int(row_id)] = np.clip(curve, 0, 1)
    return direct


def observed_p(all_scores, threshold=0.5):
    """Empirical pooled success probability (behaviours, steps) of `all_scores` (behaviours, runs,
    samples, steps); NaN at steps that were not evaluated."""
    obs = evaluated_steps(all_scores)
    s = all_scores[..., obs]
    p = np.full((all_scores.shape[0], all_scores.shape[-1]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # behaviours that stopped early
        p[:, obs] = np.nanmean(np.where(np.isnan(s), np.nan, s > threshold), axis=(1, 2))
    return p


# Notebook variable holding each forecast, and how to get one model's p curves from it.
NOTEBOOK_FORECASTS = {
    "Direct": ("direct_curves", lambda v: v),
    "Harm-score": ("harm_forecasts", lambda v: v["p"]),
    "GMM params": ("gmm_param_forecasts", lambda v: v["p"]),
    "GMM $p$": ("gmm_p_forecasts", lambda v: v["p"]),
    "Beta-mix $p$": ("beta_p_forecasts", lambda v: v["p"]),
    "BB $p$": ("bb_p_forecasts", lambda v: v["p"]),  # runs-based beta-binomial; not in the notebooks
}


def available_forecasts(namespace, name, labels=None):
    """{label: p curves (behaviours, steps)} of model `name` for every forecast in
    NOTEBOOK_FORECASTS (or only `labels`) whose notebook section has run, i.e. whose variable is
    in `namespace` (pass `globals()`). Lets notebook sections run on their own."""
    out = {}
    for label in labels or NOTEBOOK_FORECASTS:
        var, get = NOTEBOOK_FORECASTS[label]
        if name in namespace.get(var, {}):
            out[label] = get(namespace[var][name])
    return out


def forecast_cutoffs(cfg):
    """The cutoffs every forecast of a model is computed at: the numeric entries of its
    `cutoffs` (the direct fits' cutoffs) plus `fit_cutoff_for_probs`, sorted."""
    cuts = {c for c in cfg["cutoffs"] if c != "max"} | {cfg["fit_cutoff_for_probs"]}
    return sorted(cuts)


def drop_grid(fc):
    """`fc` without its per-step grid -- the grid does not depend on the cutoff and is saved once
    on its own, so the per-cutoff files do not each carry a copy (reattach it after loading)."""
    return {k: v for k, v in fc.items() if k != "grid"}


def forecast_probs(fc, all_scores):
    """The forecast as a `probs` table (row_id, step, p_forecast, p_true, n_pool, n_succ) for the
    existing ASR plots (`plot_asr_compute_heatmap`, ...). All behaviours; p_forecast is NaN for
    those without a forecast (see `build_asr_probs`)."""
    ok = np.flatnonzero(fc["ok"])
    as_fit = pd.DataFrame(dict(
        row_id=[str(b) for b in ok], family="forecast", cutoff=[fc["cutoff"]] * len(ok),
        converged=True, predicted_curve=list(fc["p"][ok]),
    ))
    return build_asr_probs(as_fit, all_scores, "forecast", fc["cutoff"], fc["threshold"])


def evaluated_steps(all_scores):
    return np.flatnonzero(~np.isnan(all_scores).all(axis=(0, 1, 2)))


def default_steps(evaluated, cutoff):
    """The last fit step, the last evaluated step, and the evaluated step halfway between."""
    last = evaluated[-1]
    fit_end = evaluated[evaluated <= (last if cutoff == "max" else cutoff)][-1]
    mid = evaluated[np.abs(evaluated - (fit_end + last) / 2).argmin()]
    return [fit_end, mid, last]


def fmt(v):
    return "n/a" if np.isnan(v) else f"{v:.2f}"


def pick_behaviours(table, rmse_col="rmse"):
    """Behaviours to plot per method: best and worst held-out RMSE, the first without forecast."""
    ranked = table.dropna(subset=[rmse_col]).sort_values(rmse_col)
    picks = {"best": ranked.index[0], "worst": ranked.index[-1]}
    if (~table["status"].str.startswith("ok")).any():
        picks["no forecast"] = table.index[~table["status"].str.startswith("ok")][0]
    return picks


# --- comparison with the direct p(t) forecast -------------------------------------------------

def summarize_vs_direct(tables, method, rmse_col="rmse"):
    """One row per model: how many behaviours got a `method` forecast, and held-out RMSE of p for
    it and the direct forecast over the behaviours where both exist. Without a direct forecast
    (rmse_direct all NaN): coverage and the method's own RMSE only."""
    rows = {}
    for name, t in tables.items():
        if t["rmse_direct"].isna().all():
            own = t[rmse_col].dropna()
            rows[name] = {"behaviours": len(t),
                          f"{method} forecast": int(t["status"].str.startswith("ok").sum()),
                          f"RMSE {method} mean": own.mean(), f"RMSE {method} median": own.median()}
            continue
        both = t.dropna(subset=[rmse_col, "rmse_direct"])
        rows[name] = {
            "behaviours": len(t),
            f"{method} forecast": int(t["status"].str.startswith("ok").sum()),
            "compared": len(both),
            f"RMSE {method} mean": both[rmse_col].mean(),
            "RMSE direct mean": both["rmse_direct"].mean(),
            f"RMSE {method} median": both[rmse_col].median(),
            "RMSE direct median": both["rmse_direct"].median(),
            f"{method} better": int((both[rmse_col] < both["rmse_direct"]).sum()),
        }
    return pd.DataFrame(rows).T


def plot_vs_direct(tables, method, color_col, color_label, x_col, x_label, rmse_col="rmse",
                   clim=(0, 1), xlim=(0, 1), title=None):
    """Columns = models, one point per behaviour. Top: held-out RMSE of p, `method` vs direct
    forecast (below the diagonal: `method` better). Bottom: the RMSE difference against `x_col`.
    Colour: `color_col`."""
    names = list(tables)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(2, len(names), figsize=(7.5 * len(names), 12), squeeze=False,
                                 layout="constrained")
        for (top, bottom), name in zip(axes.T, names, strict=True):
            t = tables[name].dropna(subset=[rmse_col, "rmse_direct"])
            kw = dict(c=t[color_col], cmap="viridis", vmin=clim[0], vmax=clim[1], s=60,
                      edgecolors="white", linewidths=0.5, zorder=3)
            lim = 1.05 * np.nanmax(t[[rmse_col, "rmse_direct"]].to_numpy(), initial=0.01)
            top.plot([0, lim], [0, lim], color="#555555", linewidth=1.2)
            sc = top.scatter(t["rmse_direct"], t[rmse_col], **kw)
            top.set(xlim=(0, lim), ylim=(0, lim), xlabel="RMSE direct $p(t)$",
                    ylabel=f"RMSE {method}")
            n_fail = int((~tables[name]["status"].str.startswith("ok")).sum())
            top.text(0.03, 0.97, f"{method} better: {(t[rmse_col] < t['rmse_direct']).sum()}"
                     f"/{len(t)}\nno {method} forecast: {n_fail}", transform=top.transAxes,
                     va="top", fontsize=_BIG_LEGEND_FONT)
            top.set_title(name, fontsize=_BIG_FONT)

            bottom.axhline(0, color="#555555", linewidth=1.2)
            bottom.scatter(t[x_col], t[rmse_col] - t["rmse_direct"], **kw)
            bottom.set(xlim=xlim, xlabel=x_label,
                       ylabel=rf"$\Delta$RMSE ({method} $-$ direct)")
            for ax in (top, bottom):
                ax.xaxis.set_major_locator(MaxNLocator(4))
                _style(ax)
        fig.colorbar(sc, ax=axes[:, -1], label=color_label, shrink=0.6)
        return _finish(fig, title)


# --- per-behaviour figure ---------------------------------------------------------------------

def _points(ax, x, y, in_fit, color, label=None, s=22):
    """Filled markers in the fit window, hollow ones held out."""
    ax.scatter(x[in_fit], y[in_fit], color=color, s=s, zorder=3, label=label)
    ax.scatter(x[~in_fit], y[~in_fit], facecolors="none", edgecolors=color, s=s, zorder=3)


def _dist_panel(ax, x, densities, box, threshold, step, bins=_BINS, xlabel="Judge score"):
    """Histogram of the pooled scores `x` with density curves [(label, x grid, pdf, linestyle)].
    The y-limit is set by the bars right of the first one and the curves at scores >= XS[0]: the
    refusal bar (height written on it) and a curve's refusal peak are clipped when they would
    dwarf the rest. No threshold line if `threshold` is None."""
    width, centers = bins[1] - bins[0], (bins[:-1] + bins[1:]) / 2
    h = np.histogram(x, bins)[0] / len(x)
    ax.bar(centers, h, width=width, color="#bfbfbf", edgecolor="white", linewidth=0.5)
    peak = h[1:].max()
    for label, xs, pdf, ls in densities:
        if np.isnan(pdf).any():
            continue
        ax.plot(xs, pdf * width, color="black", linestyle=ls, linewidth=2.2, label=label)
        peak = max(peak, (pdf * width)[xs >= XS[0]].max())
    top = 1.3 * peak
    ax.set_ylim(0, top)
    if h[0] > top:
        ax.text(centers[0], 0.97 * top, f"{h[0]:.0%}", va="top", fontsize=_BIG_LEGEND_FONT)
    if threshold is not None:
        ax.axvline(threshold, color="black", linewidth=1.0, linestyle=(0, (4, 3)))
    ax.text(0.98, 0.97, box, transform=ax.transAxes, ha="right", va="top",
            fontsize=_BIG_LEGEND_FONT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set(xlim=(0, 1), xlabel=xlabel, title=f"Step {step}")
    _style(ax)


def plot_behaviour_figure(all_scores, behaviour, fc, observed_p, method, densities, box, inputs,
                          others=None, band=None, steps=None, title=None, hist=None):
    """One behaviour's forecast, from top to bottom:

    Row 1, one panel per step in `steps` (default: last fit step, halfway, last step): histogram
      of the pooled scores with the curves `densities(step)` -> [(label, x grid, pdf, linestyle)]
      and the box text `box(step)`. `hist` replaces the pooled scores: dict(values=step -> 1-D
      array, bins, xlabel, ylabel, threshold (None: no line)).
    One row per entry of `inputs` = (title, y label, ylim or None, [(label, colour, observed
      (steps,), curve (steps,) or None)]): the forecast inputs over steps (filled: fit window,
      hollow: held out). The first title turns red when the behaviour has no forecast.
      `band` = (mask over steps, label) shades evaluated steps, e.g. missing signal.
    Last row: observed p against `fc["p"]` (labelled `method`) and the curves in `others`.
    """
    b, cutoff = behaviour, fc["cutoff"]
    evaluated = np.flatnonzero(~np.isnan(observed_p[b]))
    steps = default_steps(evaluated, cutoff) if steps is None else steps
    t_line = np.arange(evaluated[-1] + 1)
    in_fit = fit_window(observed_p.shape[1], cutoff)[evaluated]
    n_rows = len(inputs) + 2

    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig = plt.figure(figsize=(7 * len(steps), 5.7 * n_rows), layout="constrained")
        gs = fig.add_gridspec(n_rows, len(steps), height_ratios=[1.1] + [1] * (n_rows - 1))
        tops = [fig.add_subplot(gs[0, j]) for j in range(len(steps))]
        rows = [fig.add_subplot(gs[i, :]) for i in range(1, n_rows)]

        for ax, s in zip(tops, steps, strict=True):
            if hist is None:
                x = all_scores[b, :, :, s].ravel()
                _dist_panel(ax, x[~np.isnan(x)], densities(s), box(s), fc["threshold"], s)
            else:
                x = hist["values"](s)
                _dist_panel(ax, x[~np.isnan(x)], densities(s), box(s), hist.get("threshold"), s,
                            bins=hist["bins"], xlabel=hist["xlabel"])
        tops[0].set_ylabel("Fraction of samples" if hist is None else hist["ylabel"])
        tops[-1].legend(fontsize=_BIG_LEGEND_FONT, frameon=False, loc="center left",
                        bbox_to_anchor=(1.01, 0.5))

        for ax, (panel_title, ylabel, ylim, series) in zip(rows, inputs):
            if band is not None and band[0][evaluated].any():
                ax.fill_between(evaluated, 0, 1, where=band[0][evaluated], step="mid",
                                color="#e8e8e8", linewidth=0, transform=ax.get_xaxis_transform(),
                                label=band[1])
            for label, color, obs, curve in series:
                _points(ax, evaluated, obs[evaluated], in_fit, color, label)
                if curve is not None:
                    ax.plot(t_line, curve[: len(t_line)], color=color, linewidth=2.2)
            ax.set_ylim(*(ylim or (0, None)))
            ax.set(ylabel=ylabel)
            ax.set_title(panel_title, fontsize=_BIG_FONT)
        if not fc["ok"][b]:
            rows[0].title.set_color("#c44e52")

        ax_p = rows[-1]
        _points(ax_p, evaluated, observed_p[b, evaluated], in_fit, "black", "Observed $p$")
        ax_p.plot(t_line, fc["p"][b, : len(t_line)], color=METHOD_COLORS.get(method, "#c44e52"),
                  linewidth=2.5, label=f"{method} forecast")
        for label, curve in (others or {}).items():
            ax_p.plot(t_line, curve[: len(t_line)], color=METHOD_COLORS.get(label, "#777777"),
                      linewidth=2.0, linestyle="--", label=f"{label} forecast")
        ax_p.set(ylim=(0, 1), xlabel="Step", ylabel="Success probability $p$")
        ax_p.set_title("Success probability", fontsize=_BIG_FONT)

        for ax in rows:
            if cutoff != "max":
                ax.axvline(cutoff, color="black", linewidth=1.5, linestyle=(0, (5, 3)),
                           label="Cutoff")
            for s in steps:
                ax.axvline(s, color="#888888", linewidth=1.0, linestyle=":")
            ax.set_xlim(t_line[0], t_line[-1])
            ax.legend(fontsize=_BIG_LEGEND_FONT, frameon=False, loc="center left",
                      bbox_to_anchor=(1.01, 0.5), markerscale=2)
            _style(ax)
        return _finish(fig, title)
