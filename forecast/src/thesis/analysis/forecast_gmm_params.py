"""Forecast p(t) through the full two-component Gaussian mixture (GMM) of the judge scores.

At every evaluated (behaviour, step), all runs x samples are pooled and a 2-component Gaussian
mixture is fitted (`score_structure.fit_bimodal`, components ordered by mean). Its five parameters

    w        : weight of the upper ("harmful") component; the lower one has 1 - w
    mu1, sd1 : lower (refusal) component
    mu2, sd2 : upper (harmful) component

are each forecast from the steps up to `cutoff` with a curve family, and

    p(t) = (1 - w) P(N(mu1, sd1) > threshold) + w P(N(mu2, sd2) > threshold).

The 2-component fit is used at every step, also where (almost) every sample is a refusal and both
components sit inside the refusal spike.

Fallback: if the curve fit fails for mu1, sd1 or sd2, that parameter is held at its mean over the
fit window ("const"); if it fails for w or mu2, the behaviour gets no forecast ("failed").
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning

from thesis.analysis.forecast_panels import (
    XS_FULL,
    evaluated_steps,
    fit_rows,
    fmt,
    holdout_rmse,
    plot_behaviour_figure,
    plot_vs_direct,
    window_mean,
)
from thesis.analysis.plot_forecasts import _BIG_FONT, _BIG_LEGEND_FONT, _SLEEK_LATEX_RC
from thesis.analysis.score_structure import _finish, fit_bimodal

PARAMS = ("w", "mu1", "sd1", "mu2", "sd2")
REQUIRED = ("w", "mu2")  # no constant fallback for these: they carry the dynamics of p
LABELS = {"w": "$w$", "mu1": r"$\mu_1$", "sd1": r"$\sigma_1$", "mu2": r"$\mu_2$",
          "sd2": r"$\sigma_2$"}
_COLORS = {"w": "#4c72b0", "mu1": "#8c8c8c", "sd1": "#8c8c8c", "mu2": "#c44e52", "sd2": "#c44e52"}
_KIND_COLORS = {"curve": "#55a868", "const": "#f2a71b", "failed": "#c44e52"}


def mixture_p(w, mu1, sd1, mu2, sd2, threshold=0.5):
    """P(score > threshold) under the mixture."""
    return (1 - w) * norm.sf(threshold, mu1, sd1) + w * norm.sf(threshold, mu2, sd2)


def mixture_pdf(x, w, mu1, sd1, mu2, sd2):
    return (1 - w) * norm.pdf(x, mu1, sd1) + w * norm.pdf(x, mu2, sd2)


def _fit_behaviour(scores, seed):
    """(5, steps) GMM parameters for one behaviour's scores (runs, samples, steps)."""
    out = np.full((len(PARAMS), scores.shape[-1]), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for j in range(scores.shape[-1]):
            x = scores[..., j].ravel()
            x = x[~np.isnan(x)]
            if len(x) < 10:
                continue
            w, m, s = fit_bimodal(x, seed)
            lo, hi = np.argsort(m)
            out[:, j] = w[hi], m[lo], s[lo], m[hi], s[hi]
    return out


def gmm_grid(all_scores, threshold=0.5, seed=0, n_jobs=-1):
    """The per-step GMM of every behaviour of `all_scores` (behaviours, runs, samples, steps), on
    the full step grid (NaN at steps that were not evaluated). Returns a dict of (behaviours,
    steps) arrays: the five parameters, p_gmm (success probability the mixture implies) and p (the
    empirical success probability), plus `threshold`."""
    obs = evaluated_steps(all_scores)
    fits = Parallel(n_jobs=n_jobs)(delayed(_fit_behaviour)(all_scores[b][..., obs], seed)
                                   for b in range(all_scores.shape[0]))
    grid = {}
    for i, k in enumerate(PARAMS):
        grid[k] = np.full((all_scores.shape[0], all_scores.shape[-1]), np.nan)
        grid[k][:, obs] = np.stack([f[i] for f in fits])
    grid["p_gmm"] = mixture_p(*(grid[k] for k in PARAMS), threshold)
    s = all_scores[..., obs]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # behaviours that stopped early
        grid["p"] = np.full_like(grid["w"], np.nan)
        grid["p"][:, obs] = np.nanmean(np.where(np.isnan(s), np.nan, s > threshold), axis=(1, 2))
    grid["threshold"] = threshold
    return grid


def forecast_gmm_params(grid, cutoff, families=None):
    """Forecast the five GMM parameters (`gmm_grid` output) from the steps <= `cutoff`, each with
    its family in `families` ({param: family}, default power_law_saturating for all), and p(t)
    from them.

    Returns a dict with
      grid       : the observed per-step GMM
      curves     : {param: forecast (behaviours, steps)}; constant rows where the fit fell back
      fit_kind   : DataFrame behaviour x param, "curve" / "const" / "failed"
      reasons    : DataFrame behaviour x param, the curve-fit failure reason (None if it converged)
      p, ok, status, cutoff, threshold
    """
    families = {k: "power_law_saturating" for k in PARAMS} | (families or {})
    n_steps = grid["w"].shape[1]
    curves, kind, reasons = {}, {}, {}
    for k in PARAMS:
        c, fail = fit_rows(grid[k], families[k], cutoff)
        converged = np.array([f is None for f in fail])
        fallback = "failed" if k in REQUIRED else "const"
        kind[k] = np.where(converged, "curve", fallback)
        if fallback == "const":
            c[~converged] = np.repeat(window_mean(grid[k], cutoff)[~converged, None], n_steps, 1)
        curves[k], reasons[k] = c, fail
    curves["w"] = np.clip(curves["w"], 0, 1)
    for k in ("sd1", "sd2"):
        curves[k] = np.maximum(curves[k], 1e-3)

    kind, reasons = pd.DataFrame(kind), pd.DataFrame(reasons)
    kind.index.name = reasons.index.name = "behaviour"
    ok = ~(kind == "failed").any(axis=1).to_numpy()
    status = []
    for b in range(len(kind)):
        if ok[b]:
            const = [k for k in PARAMS if kind.loc[b, k] == "const"]
            status.append("ok" + (f" (const: {', '.join(const)})" if const else ""))
        else:
            status.append("; ".join(f"{k}: {reasons.loc[b, k]}" for k in REQUIRED
                                    if kind.loc[b, k] == "failed"))
    p = mixture_p(*(curves[k] for k in PARAMS), grid["threshold"])
    p[~ok] = np.nan
    return dict(grid=grid, curves=curves, fit_kind=kind, reasons=reasons, p=p, ok=ok,
                status=np.array(status), cutoff=cutoff, threshold=grid["threshold"])


def summarize_fallback(forecasts):
    """One row per model: behaviours with a forecast, without one (w or mu2 failed), and how many
    behaviours held each of mu1, sd1, sd2 constant."""
    rows = {}
    for name, fc in forecasts.items():
        kind = fc["fit_kind"]
        const = kind == "const"
        rows[name] = {"behaviours": len(kind), "forecast": int(fc["ok"].sum()),
                      "no forecast": int((~fc["ok"]).sum()),
                      **{f"const {k}": int(const[k].sum()) for k in PARAMS if k not in REQUIRED},
                      "any const": int(const.any(axis=1).sum())}
    return pd.DataFrame(rows).T


def plot_fit_kinds(forecasts, title=None):
    """One panel per model: behaviours (columns) x parameters (rows), coloured by whether the
    parameter was forecast with a fitted curve, held constant (fallback), or failed (no forecast
    for the behaviour)."""
    names = list(forecasts)
    order = list(_KIND_COLORS)
    cmap = ListedColormap([_KIND_COLORS[k] for k in order])
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        n_b = len(forecasts[names[0]]["fit_kind"])
        fig, axes = plt.subplots(len(names), 1, figsize=(max(12, 0.4 * n_b), 2.9 * len(names)),
                                 squeeze=False, layout="constrained")
        for ax, name in zip(axes[:, 0], names, strict=True):
            kind = forecasts[name]["fit_kind"]
            codes = kind.T.replace({k: i for i, k in enumerate(order)}).to_numpy(dtype=float)
            ax.imshow(codes, cmap=cmap, vmin=-0.5, vmax=len(order) - 0.5, aspect="auto",
                      interpolation="none")
            ax.set_yticks(range(len(PARAMS)), [LABELS[k] for k in PARAMS])
            ax.set_xticks(range(0, len(kind), 5))
            ax.set_xticks(np.arange(-0.5, len(kind)), minor=True)
            ax.grid(which="minor", axis="x", color="white", linewidth=1)
            ax.tick_params(which="minor", length=0)
            ax.set_title(name, fontsize=_BIG_FONT)
        axes[-1, 0].set_xlabel("Behaviour")
        fig.legend(handles=[Patch(color=_KIND_COLORS[k], label=k) for k in order],
                   loc="outside lower center", ncols=len(order), frameon=False,
                   fontsize=_BIG_LEGEND_FONT)
        return _finish(fig, title)


def compare_to_direct(fc, direct=None):
    """Per-behaviour comparison with the direct p(t) forecast `direct` (behaviours, steps) on
    the held-out steps. Columns: status, n_const (parameters held constant), p_window (mean
    observed p over the fit window), rmse, rmse_direct."""
    g, cutoff = fc["grid"], fc["cutoff"]
    table = pd.DataFrame(dict(
        status=fc["status"],
        n_const=(fc["fit_kind"] == "const").sum(axis=1).to_numpy(),
        p_window=window_mean(g["p"], cutoff),
        rmse=holdout_rmse(fc["p"], g["p"], cutoff),
        rmse_direct=holdout_rmse(direct, g["p"], cutoff),
    ))
    table.index.name = "behaviour"
    return table


def plot_comparison(tables, title=None):
    """Like `forecast_harm_scores.plot_comparison`; bottom row against the observed p in the
    fit window, colour = number of parameters held constant."""
    return plot_vs_direct(tables, "GMM params", "n_const", "Parameters held constant", "p_window",
                          "Observed $p$ in fit window", clim=(0, 3), title=title)


def plot_behaviour_forecast(fc, all_scores, behaviour, others=None, steps=None, title=None):
    """The GMM-parameter forecast for one behaviour.

    Row 1: histograms with the mixture as fitted at that step (solid) and as forecast (dashed);
    box: observed / forecast w, mu2, p (observed p: empirical).
    Rows 2-3: the five parameters over steps with their forecast curves -- weight and means, then
    the SDs. A parameter held constant (fallback) or failed is marked in the legend.
    Row 4: observed p against this forecast and `others` ({label: p curve}).
    """
    b, g = behaviour, fc["grid"]

    def params(src, s):
        return [src[k][b, s] for k in PARAMS]

    def densities(s):
        return [("Fitted GMM", XS_FULL, mixture_pdf(XS_FULL, *params(g, s)), "-"),
                ("Forecast GMM", XS_FULL, mixture_pdf(XS_FULL, *params(fc["curves"], s)), "--")]

    def box(s):
        c = fc["curves"]
        return (f"obs. / forecast\n$w$: {g['w'][b, s]:.2f} / {fmt(c['w'][b, s])}\n"
                rf"$\mu_2$: {g['mu2'][b, s]:.2f} / {fmt(c['mu2'][b, s])}" "\n"
                f"$p$: {g['p'][b, s]:.2f} / {fmt(fc['p'][b, s])}")

    def series(keys):
        out = []
        for k in keys:
            kind = fc["fit_kind"].loc[b, k]
            label = LABELS[k] + ("" if kind == "curve" else f" ({kind})")
            out.append((label, _COLORS[k], g[k][b], fc["curves"][k][b]))
        return out

    status = fc["status"][b]
    head = ("Weight and means" + ("" if status == "ok" else f" -- {_pretty_status(status)}")
            if fc["ok"][b] else f"No GMM-parameter forecast ({_pretty_status(status)})")
    sd_top = 1.15 * np.nanmax([g["sd1"][b], g["sd2"][b]])
    inputs = [(head, "Value", (0, 1), series(("w", "mu1", "mu2"))),
              ("Standard deviations", "SD", (0, sd_top), series(("sd1", "sd2")))]
    return plot_behaviour_figure(all_scores, b, fc, g["p"], "GMM params", densities, box, inputs,
                                 others=others, steps=steps, title=title)


def _pretty_status(status):
    """'ok (const: sd1, mu1)' / 'mu2: param_at_bound' -> mathtext for plot titles."""
    status = status.replace("_", " ").replace("ok (", "").rstrip(")")
    for k in PARAMS:
        status = status.replace(k, LABELS[k])
    return status
