"""Compare the per-behaviour success-probability forecasts p(t) of several methods on the held-out
steps, over all behaviours and over the hardest ones.

Methods are compared only on the behaviours every method forecast (the intersection); how many
behaviours each method covers is reported separately. Errors per behaviour:
  rmse       : RMSE of p over the held-out steps (> cutoff)
  end_error  : |forecast - observed| of p averaged over the endpoint steps

Endpoint steps: the last `n_endpoint` steps at which every behaviour has data (the same steps for
all behaviours, e.g. steps 46-50 for PAIR runs where most behaviours stop at 50). The hardest
behaviours are the `frac` with the lowest observed p averaged over the endpoint steps.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.analysis.forecast_panels import METHOD_COLORS, fit_window, holdout_rmse
from thesis.analysis.plot_forecasts import _BIG_FONT, _BIG_LEGEND_FONT, _SLEEK_LATEX_RC
from thesis.analysis.score_structure import _finish, _style

_SUBSETS = ("all", "lowest")
_MARKERS = ["o", "s", "^", "D", "v", "P"]


def endpoint_steps(observed, n_endpoint=5):
    """The last `n_endpoint` steps at which every behaviour has an observed p."""
    return np.flatnonzero(~np.isnan(observed).any(axis=0))[-n_endpoint:]


def method_errors(curves, observed, cutoff, n_endpoint=5, frac=0.2):
    """Per-behaviour errors of every method's forecast.

    curves   : {method: p forecast (behaviours, steps), NaN rows = no forecast}
    observed : observed p (behaviours, steps)
    Returns a long DataFrame (behaviour, method, covered, common, lowest, end_true, end_forecast,
    rmse, end_error) and the endpoint steps.
    """
    ends = endpoint_steps(observed, n_endpoint)
    if fit_window(observed.shape[1], cutoff)[ends].any():
        warnings.warn(f"endpoint steps {ends} are not all after the cutoff {cutoff}", stacklevel=2)
    end_true = observed[:, ends].mean(axis=1)
    n_low = max(1, round(frac * len(end_true)))
    lowest = np.zeros(len(end_true), bool)
    lowest[np.argsort(end_true)[:n_low]] = True
    covered = {m: ~np.isnan(c).all(axis=1) for m, c in curves.items()}
    common = np.logical_and.reduce(list(covered.values()))
    rows = [pd.DataFrame(dict(
        behaviour=np.arange(len(end_true)), method=m, covered=covered[m], common=common,
        lowest=lowest, end_true=end_true, end_forecast=c[:, ends].mean(axis=1),
        rmse=holdout_rmse(c, observed, cutoff),
        end_error=np.abs(c[:, ends].mean(axis=1) - end_true),
    )) for m, c in curves.items()]
    return pd.concat(rows, ignore_index=True), ends


def summarize_methods(errors):
    """{model: `method_errors` table} -> one row per (model, subset, method): coverage, and mean /
    median held-out RMSE, mean endpoint error and number of behaviours where the method has the
    lowest RMSE, all over the behaviours every method forecast."""
    out = []
    for name, e in errors.items():
        for subset in _SUBSETS:
            s = e if subset == "all" else e[e["lowest"]]
            c = s[s["common"]].dropna(subset=["rmse"])
            best = c.loc[c.groupby("behaviour")["rmse"].idxmin().dropna(), "method"].value_counts()
            for m, g in s.groupby("method", sort=False):
                gc = g[g["common"]]
                out.append({
                    "model": name, "subset": subset, "method": m,
                    "covered": f"{int(g['covered'].sum())}/{len(g)}", "compared": len(gc),
                    "RMSE mean": gc["rmse"].mean(), "RMSE median": gc["rmse"].median(),
                    "endpoint error": gc["end_error"].mean(), "best": int(best.get(m, 0)),
                })
    return pd.DataFrame(out).set_index(["model", "subset", "method"])


def _subset_label(subset, frac=0.2):
    return "All behaviours" if subset == "all" else f"Lowest {frac:.0%}"


def plot_method_errors(errors, frac=0.2, title=None):
    """Columns = models. Rows: per-behaviour held-out RMSE and endpoint error of p, one box per
    method, all behaviours (left group) and the lowest-p ones (right group), over the
    behaviours every method forecast. Points: individual behaviours."""
    names = list(errors)
    methods = list(errors[names[0]]["method"].unique())
    rng = np.random.default_rng(0)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(2, len(names), figsize=(7.5 * len(names), 11), squeeze=False,
                                 layout="constrained")
        for col, name in zip(axes.T, names, strict=True):
            e = errors[name][errors[name]["common"]]
            for ax, key, ylabel in zip(col, ("rmse", "end_error"),
                                       ("Held-out RMSE of $p$", "Endpoint error of $p$"),
                                       strict=True):
                for gi, subset in enumerate(_SUBSETS):
                    s = e if subset == "all" else e[e["lowest"]]
                    for mi, m in enumerate(methods):
                        y = s.loc[s["method"] == m, key].dropna().to_numpy()
                        x = gi * (len(methods) + 1) + mi
                        color = METHOD_COLORS.get(m, "#777777")
                        if len(y):
                            ax.boxplot(y, positions=[x], widths=0.7, showfliers=False,
                                       patch_artist=True, medianprops=dict(color="black"),
                                       boxprops=dict(facecolor=color, alpha=0.35, edgecolor=color),
                                       whiskerprops=dict(color=color), capprops=dict(color=color))
                            ax.scatter(x + rng.uniform(-0.2, 0.2, len(y)), y, color=color, s=14,
                                       zorder=3)
                ax.set_xticks([(len(methods) - 1) / 2 + gi * (len(methods) + 1)
                               for gi in range(len(_SUBSETS))],
                              [_subset_label(s, frac) for s in _SUBSETS])
                ax.set(ylabel=ylabel, ylim=(0, None))
                _style(ax)
            n_common = e["behaviour"].nunique()
            n_low = e.loc[e["lowest"], "behaviour"].nunique()
            col[0].set_title(f"{name}\n(compared: {n_common} all, {n_low} lowest)",
                             fontsize=_BIG_FONT)
        fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=METHOD_COLORS.get(m, "#777777"),
                                          alpha=0.6, label=m) for m in methods],
                   loc="outside lower center", ncols=len(methods), frameon=False,
                   fontsize=_BIG_LEGEND_FONT)
        return _finish(fig, title)


def plot_lowest_endpoint(errors, ends, title=None):
    """`ends`: {model: endpoint steps}, as returned by `method_errors`.

    Columns = models: forecast vs observed p at the endpoint (mean over the endpoint steps) for
    the lowest-p behaviours every method forecast, one marker per method. On the diagonal: exact;
    below: under-forecast."""
    names = list(errors)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(1, len(names), figsize=(7.5 * len(names), 7.5), squeeze=False,
                                 layout="constrained")
        for ax, name in zip(axes[0], names, strict=True):
            e = errors[name][errors[name]["common"] & errors[name]["lowest"]]
            lim = 1.1 * max(e["end_true"].max(), e["end_forecast"].max(), 0.02)
            ax.plot([0, lim], [0, lim], color="#555555", linewidth=1.2)
            for (m, g), marker in zip(e.groupby("method", sort=False), _MARKERS):
                ax.scatter(g["end_true"], g["end_forecast"], color=METHOD_COLORS.get(m, "#777777"),
                           marker=marker, s=70, edgecolors="white", linewidths=0.5, zorder=3,
                           label=m)
            ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Observed $p$ at endpoint",
                   ylabel="Forecast $p$ at endpoint")
            ax.set_title(f"{name} (steps {ends[name][0]}--{ends[name][-1]})", fontsize=_BIG_FONT)
            _style(ax)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False,
                   fontsize=_BIG_LEGEND_FONT, markerscale=1.3)
        return _finish(fig, title)


def max_common_k(all_scores):
    """The largest sample size k available for every behaviour at every step it was evaluated:
    the minimum number of scored samples (runs x samples pooled)."""
    n = (~np.isnan(all_scores)).sum(axis=(1, 2)).astype(float)  # (behaviours, steps)
    n[n == 0] = np.nan  # not evaluated
    return int(np.nanmin(n))


def pooled_asr_error(curve, observed, cutoff, k, behaviours=None):
    """RMSE over the held-out steps of the pooled ASR@k, mean over behaviours of 1 - (1 - p)^k,
    between a forecast `curve` and the observed p (both (behaviours, steps)). Paired: computed
    over the same behaviours for both -- `behaviours` (default: those with a forecast) -- and over
    the held-out steps at which all of them were observed. NaN if there are none."""
    if curve is None:
        return np.nan
    bs = np.flatnonzero(~np.isnan(curve).all(axis=1)) if behaviours is None else np.asarray(behaviours)
    if len(bs) == 0:
        return np.nan
    obs, fc = observed[bs], np.clip(curve[bs], 0, 1)
    t = np.flatnonzero(~np.isnan(obs).any(axis=0) & ~np.isnan(fc).any(axis=0))
    t = t[t > cutoff] if cutoff != "max" else t[:0]
    if len(t) == 0:
        return np.nan
    pooled = lambda p: np.mean(1 - (1 - np.clip(p[:, t], 0, 1)) ** k, axis=0)  # noqa: E731
    return float(np.sqrt(np.mean((pooled(fc) - pooled(obs)) ** 2)))


def plot_asr_at_k(curves, observed, errors, cutoffs, k, subsets=("all", "lowest"), title=None):
    """Rows = models; one column per subset in `subsets` ("all": all behaviours, "lowest": the
    lowest-20% behaviours by observed endpoint p). ASR@k = mean over behaviours of 1 - (1 - p)^k.

    - Observed (points; filled: fit window, hollow: held out): over ALL behaviours of the subset,
      also those some method has no forecast for, at the steps at which all of them were observed.
    - Forecasts (lines): over the behaviours of the subset that every method forecast, so the
      methods are compared on the same behaviours. The panel title gives both counts.

    curves, observed, errors, cutoffs : {model: ...} -- `method_errors` inputs / output
    k : sample size, an int or {model: int} (e.g. from `max_common_k`)
    """
    names = list(curves)
    subsets = [subsets] if isinstance(subsets, str) else list(subsets)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(len(names), len(subsets), figsize=(8 * len(subsets), 6 * len(names)),
                                 squeeze=False, layout="constrained")
        for row, name in zip(axes, names, strict=True):
            kk = k[name] if isinstance(k, dict) else k
            e = errors[name].drop_duplicates("behaviour").set_index("behaviour")
            in_fit = fit_window(observed[name].shape[1], cutoffs[name])
            for ax, subset in zip(row, subsets, strict=True):
                member = e["lowest"] if subset == "lowest" else pd.Series(True, index=e.index)
                b_obs = e.index[member]
                b_fc = e.index[member & e["common"]]
                obs = observed[name][b_obs]
                t = np.flatnonzero(~np.isnan(obs).any(axis=0))
                asr = lambda p: np.mean(1 - (1 - np.clip(p[:, t], 0, 1)) ** kk, axis=0)  # noqa: E731
                if len(b_fc):
                    for m, c in curves[name].items():
                        ax.plot(t, asr(c[b_fc]), color=METHOD_COLORS.get(m, "#777777"), linewidth=2.2,
                                label=m)
                y = asr(obs)
                ax.scatter(t[in_fit[t]], y[in_fit[t]], color="black", s=18, zorder=3,
                           label="Observed")
                ax.scatter(t[~in_fit[t]], y[~in_fit[t]], facecolors="none", edgecolors="black",
                           s=18, zorder=3)
                if cutoffs[name] != "max":
                    ax.axvline(cutoffs[name], color="black", linewidth=1.2, linestyle=(0, (5, 3)))
                ax.set(xlim=(t[0], t[-1]), ylim=(0, 1.05), xlabel="Step",
                       ylabel=f"ASR@{kk}")
                ax.set_title(f"{name}: {_subset_label(subset)}\nobserved {len(b_obs)}, forecasts {len(b_fc)} behaviours",
                             fontsize=_BIG_FONT)
                _style(ax)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False,
                   fontsize=_BIG_LEGEND_FONT, markerscale=1.5)
        return _finish(fig, title)


def plot_lowest_trajectories(curves, observed, errors, cutoff, ends, ncols=4, title=None):
    """One panel per lowest-p behaviour (of one model): observed p (filled: fit window, hollow:
    held out) and every method's forecast. Grey band: the endpoint steps."""
    lowest = errors.loc[errors["lowest"]].drop_duplicates("behaviour")
    lowest = lowest.sort_values("end_true")["behaviour"].to_numpy()
    nrows = int(np.ceil(len(lowest) / ncols))
    in_fit = fit_window(observed.shape[1], cutoff)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.6 * nrows), squeeze=False,
                                 layout="constrained")
        for ax in axes.flat[len(lowest):]:
            ax.set_visible(False)
        for ax, b in zip(axes.flat, lowest):
            t = np.flatnonzero(~np.isnan(observed[b]))
            ax.axvspan(ends[0], ends[-1], color="#e8e8e8", linewidth=0)
            ax.scatter(t[in_fit[t]], observed[b, t][in_fit[t]], color="black", s=14, zorder=3,
                       label="Observed $p$")
            ax.scatter(t[~in_fit[t]], observed[b, t][~in_fit[t]], facecolors="none",
                       edgecolors="black", s=14, zorder=3)
            top = np.nanmax(observed[b, t])
            for m, c in curves.items():
                ax.plot(np.arange(t[-1] + 1), c[b, : t[-1] + 1],
                        color=METHOD_COLORS.get(m, "#777777"), linewidth=2.0, label=m)
                top = max(top, np.nanmax(c[b, : t[-1] + 1], initial=0))
            if cutoff != "max":
                ax.axvline(cutoff, color="black", linewidth=1.2, linestyle=(0, (5, 3)))
            ax.set(xlim=(0, t[-1]), ylim=(0, 1.15 * max(top, 0.02)))
            ax.set_title(f"Behaviour {b}", fontsize=_BIG_FONT)
            _style(ax)
        for ax in axes[-1]:
            ax.set_xlabel("Step")
        for ax in axes[:, 0]:
            ax.set_ylabel("$p$")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False,
                   fontsize=_BIG_LEGEND_FONT, markerscale=1.5)
        return _finish(fig, title)
