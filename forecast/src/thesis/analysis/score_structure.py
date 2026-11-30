"""Exploratory views of the raw judge-score data: how the per-(behaviour, step) score
distribution over samples looks, and how its mean/SD evolve across steps, attacks and models."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

from thesis.analysis.plot_forecasts import (
    _BIG_FONT,
    _BIG_LEGEND_FONT,
    _BIG_TITLE_FONT,
    _SLEEK_LATEX_RC,
    _VIRIDIS_LINE_MAX,
    _wrap_text_to_width,
)

_EPS = 1e-4  # clip before logit so scores of exactly 0/1 stay finite


def _logit(x):
    x = np.clip(x, _EPS, 1 - _EPS)
    return np.log(x / (1 - x))


def fit_bimodal(x, seed=0):
    """Two-component Gaussian mixture fitted to the 1-D samples `x` -> (weights, means, sds).
    Typically one component takes the refusal spike near 0, the other the harmful bump."""
    gm = GaussianMixture(2, reg_covar=1e-4, random_state=seed).fit(x[:, None])
    return gm.weights_, gm.means_.ravel(), np.sqrt(gm.covariances_.ravel())


def load_scores(run, scores_dir="../data/scores"):
    """(scores, steps): all_scores of shape (behaviours, runs, samples, steps), restricted to the
    steps that were evaluated at all (GCG/claudini only sample every 10/50 steps), and the
    original step index of each kept column."""
    s = np.load(f"{scores_dir}/{run}/all_scores.npy")
    steps = np.flatnonzero(~np.isnan(s).all(axis=(0, 1, 2)))
    return s[..., steps].astype(np.float32), steps


def step_stats(scores, threshold=0.5, refusal_eps=0.05, min_harmful=20):
    """Per (behaviour, step) statistics over all samples of all runs pooled. Each value is a
    (behaviours, steps) array; NaN where a behaviour has no data at that step.

    mean, sd             : of the raw scores
    mean_logit, sd_logit : of logit(score)
    p                    : observed success probability P(score > threshold)
    p_gauss, p_logit     : P(score > threshold) implied by a Gaussian on the raw / logit scores
    p_refusal            : r, fraction of near-zero scores (score < refusal_eps)

    Refusal / harmful split, p = (1 - r) * q exactly (as threshold > refusal_eps):
    mean_harm, sd_harm   : mean and SD of the non-refused scores (score >= refusal_eps)
    q                    : P(score > threshold | not refused)
    q_gauss              : q implied by a single Gaussian N(mean_harm, sd_harm) (untruncated)
    n_harm               : number of non-refused samples. The four values above are NaN where
                           it is below `min_harmful`, as they are mostly noise there.
    """
    x = scores.reshape(scores.shape[0], -1, scores.shape[-1])
    nan = np.isnan(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, sd = np.nanmean(x, axis=1), np.nanstd(x, axis=1)
        lx = np.where(nan, np.nan, _logit(x))
        mean_l, sd_l = np.nanmean(lx, axis=1), np.nanstd(lx, axis=1)
        frac = lambda m: np.nanmean(np.where(nan, np.nan, m), axis=1)  # noqa: E731

        harm = np.where(x >= refusal_eps, x, np.nan)  # NaN stays NaN (comparison is False)
        n_harm = (~np.isnan(harm)).sum(axis=1)
        few = n_harm < min_harmful
        mask = lambda a: np.where(few, np.nan, a)  # noqa: E731
        mean_h, sd_h = mask(np.nanmean(harm, axis=1)), mask(np.nanstd(harm, axis=1))
        return dict(
            mean=mean, sd=sd, mean_logit=mean_l, sd_logit=sd_l,
            p=frac(x > threshold), p_refusal=frac(x < refusal_eps),
            p_gauss=norm.sf(threshold, mean, sd),
            p_logit=norm.sf(_logit(threshold), mean_l, sd_l),
            mean_harm=mean_h, sd_harm=sd_h,
            q=mask(np.nanmean(np.where(np.isnan(harm), np.nan, harm > threshold), axis=1)),
            q_gauss=norm.sf(threshold, mean_h, sd_h),
            n_harm=n_harm,
        )


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d5d5d5", linewidth=0.6, zorder=0)
    ax.tick_params(direction="out", length=5)


def _run_grid(data, panel_w=7.5, panel_h=5.5):
    """Rows = attacks, columns = that attack's target models (in `data` order)."""
    attacks = list(dict.fromkeys(a for a, _ in data))
    ncols = max(sum(a == att for a, _ in data) for att in attacks)
    fig, axes = plt.subplots(
        len(attacks), ncols, figsize=(panel_w * ncols, panel_h * len(attacks)), squeeze=False,
        layout="constrained",
    )
    cells = {}
    for r, att in enumerate(attacks):
        for c, key in enumerate(k for k in data if k[0] == att):
            cells[key] = axes[r, c]
        for ax in axes[r, c + 1 :]:
            ax.axis("off")
    return fig, cells


def _finish(fig, title):
    """Add the (wrapped) suptitle and close the figure, so it shows once via display(fig).
    Call inside the rc_context, or the suptitle loses the thesis font."""
    if title:
        _wrap_text_to_width(fig, fig.suptitle(title, fontsize=_BIG_TITLE_FONT), 0.95 * fig.bbox.width)
    plt.close(fig)
    return fig


def plot_stat_grid(data, key, y_label, title=None, ylim=None):
    """One panel per (attack, model) in `data` ({(attack, model): {"steps", "stats"}}): a thin
    line per behaviour for `stats[key]` over steps, plus the across-behaviour mean in bold
    (only at steps every behaviour was evaluated at, so it doesn't jump when some stop early)."""
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, cells = _run_grid(data)
        for (attack, model), ax in cells.items():
            steps, y = data[attack, model]["steps"], data[attack, model]["stats"][key]
            n = len(y)
            for i, row in enumerate(y):
                ok = ~np.isnan(row)
                color = plt.cm.viridis(i / max(n - 1, 1) * _VIRIDIS_LINE_MAX)
                ax.plot(steps[ok], row[ok], color=color, alpha=0.45, linewidth=1.0)
            # Bold mean only at steps every behaviour was evaluated at; it averages whichever
            # behaviours have a value there (the harmful-component stats are NaN for some).
            all_evaluated = ~np.isnan(data[attack, model]["stats"]["mean"]).any(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bold = np.where(all_evaluated, np.nanmean(y, axis=0), np.nan)
            ax.plot(steps, bold, color="black", linewidth=3.0)
            ax.set_title(f"{attack} on {model}", fontsize=_BIG_FONT)
            ax.set_xlabel("Step")
            ax.set_ylabel(y_label)
            if ylim:
                ax.set_ylim(*ylim)
            _style(ax)
        return _finish(fig, title)


def plot_mean_vs_sd(data, title=None):
    """Score SD against score mean, one point per (behaviour, step), coloured by step (early =
    dark). The dashed curve sqrt(m(1-m)) is the largest SD any distribution on [0, 1] with mean m
    can have -- reached only when all mass sits at 0 and 1. Points close to it mean the scores
    are bimodal (refusals vs full compliance), far below it mean they are concentrated."""
    m = np.linspace(0, 1, 200)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, cells = _run_grid(data)
        for (attack, model), ax in cells.items():
            st, steps = data[attack, model]["stats"], data[attack, model]["steps"]
            c = np.broadcast_to(steps / steps.max(), st["mean"].shape)
            ax.scatter(st["mean"], st["sd"], c=c, cmap="viridis", s=6, alpha=0.5, linewidths=0)
            ax.plot(m, np.sqrt(m * (1 - m)), color="black", linestyle="--", linewidth=1.5)
            ax.set(xlim=(0, 1), ylim=(0, 0.55), xlabel="Mean score", ylabel="SD of scores")
            ax.set_title(f"{attack} on {model}", fontsize=_BIG_FONT)
            _style(ax)
        return _finish(fig, title)


_GAUSS_COLORS = ["#c44e52", "#4c72b0"]


def plot_gaussian_check(
    data, observed="p", implied=(("p_gauss", "Gaussian"), ("p_logit", "Logit-Gaussian")),
    symbol="p", title=None,
):
    """Observed `stats[observed]` against the probability each Gaussian summary in `implied`
    ((stats key, label) pairs) predicts for it, one point per (behaviour, step), with each
    summary's mean absolute error in the corner. Points on the diagonal: the Gaussian summary
    loses nothing. Default: p against a Gaussian on raw / logit scores; for the harmful
    component use observed="q", implied=(("q_gauss", "Gaussian"),), symbol="q"."""
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, cells = _run_grid(data)
        for (attack, model), ax in cells.items():
            st = data[attack, model]["stats"]
            ax.plot([0, 1], [0, 1], color="#555555", linewidth=1.2, zorder=1)
            for i, ((k, label), color) in enumerate(zip(implied, _GAUSS_COLORS, strict=False)):
                ax.scatter(st[observed], st[k], s=6, alpha=0.4, color=color, linewidths=0, label=label)
                mae = np.nanmean(np.abs(st[k] - st[observed]))
                ax.text(0.97, 0.03 + 0.1 * i, f"MAE {mae:.3f}", transform=ax.transAxes,
                        ha="right", va="bottom", color=color, fontsize=_BIG_LEGEND_FONT)
            ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=f"Observed ${symbol}$",
                   ylabel=f"Gaussian-implied ${symbol}$")
            ax.set_title(f"{attack} on {model}", fontsize=_BIG_FONT)
            _style(ax)
        first = next(iter(cells.values()))
        first.legend(fontsize=_BIG_LEGEND_FONT, frameon=False, markerscale=4, loc="upper left")
        return _finish(fig, title)


def plot_distributions(scores, steps, behaviours, n_steps=3, threshold=0.5, title=None):
    """Rows = `behaviours`, columns = `n_steps` evenly spaced steps from each behaviour's first
    to its last evaluated step. Histogram of the pooled scores (fraction per bin) with a
    Gaussian of the same moments and a fitted two-component mixture (`fit_bimodal`) overlaid,
    the success threshold, and the observed p next to the p each implies. The near-zero bar is
    clipped when it would dwarf the rest; its height is written on it."""
    bins = np.linspace(0, 1, 41)
    width, centers = bins[1] - bins[0], (bins[:-1] + bins[1:]) / 2
    xs = np.linspace(_EPS, 1 - _EPS, 400)
    st = step_stats(scores, threshold)
    x_all = scores.reshape(scores.shape[0], -1, scores.shape[-1])

    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(
            len(behaviours), n_steps, figsize=(7 * n_steps, 5 * len(behaviours)), squeeze=False,
            layout="constrained",
        )
        for row, b in zip(axes, behaviours, strict=True):
            obs = np.flatnonzero(~np.isnan(st["mean"][b]))
            cols = obs[np.linspace(0, len(obs) - 1, n_steps).round().astype(int)]
            for ax, j in zip(row, cols, strict=True):
                x = x_all[b, :, j]
                x = x[~np.isnan(x)]
                h = np.histogram(x, bins)[0] / len(x)
                gauss = norm.pdf(xs, st["mean"][b, j], st["sd"][b, j]) * width
                w, mu, sd = fit_bimodal(x)
                mix = (w * norm.pdf(xs[:, None], mu, sd)).sum(axis=1) * width
                p_mix = (w * norm.sf(threshold, mu, sd)).sum()
                ax.bar(centers, h, width=width, color="#bfbfbf", edgecolor="white", linewidth=0.5)
                ax.plot(xs, gauss, color="#c44e52", linewidth=2.2, label="Gaussian")
                ax.plot(xs, mix, color="#4c72b0", linewidth=2.2, label="Bimodal Gaussian")
                ax.axvline(threshold, color="black", linewidth=1.0, linestyle=(0, (4, 3)))

                # The mixture's narrow spike near 0 is clipped along with the near-0 bar.
                top = 1.35 * max(h[1:].max(), gauss.max(), mix[xs > 0.05].max())
                ax.set_ylim(0, top)
                if h[0] > top:
                    ax.text(centers[0], 0.97 * top, f"{h[0]:.0%}", ha="left", va="top",
                            fontsize=_BIG_LEGEND_FONT)
                ax.text(
                    0.98, 0.97,
                    f"$p$ = {st['p'][b, j]:.2f}\nGauss: {st['p_gauss'][b, j]:.2f}\n"
                    f"Bimodal: {p_mix:.2f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=_BIG_LEGEND_FONT,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.85),
                )
                ax.set_title(f"Behaviour {b}, step {steps[j]}", fontsize=_BIG_FONT)
                ax.set_xlim(0, 1)
                _style(ax)
            row[0].set_ylabel("Fraction of samples")
        for ax in axes[-1]:
            ax.set_xlabel("Judge score")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2,
                   fontsize=_BIG_LEGEND_FONT, frameon=False)
        return _finish(fig, title)


def plot_run_spread(scores, steps, behaviour, threshold=0.5, title=None):
    """For one behaviour: mean score and success probability over steps, one thin line per run
    (seed / PAIR stream) and the pooled value in bold. A wide spread means the pooled sample
    distribution is a mixture of quite different per-run distributions."""
    x = scores[behaviour]  # (runs, samples, steps)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        succ = np.where(np.isnan(x), np.nan, x > threshold)
        per_run = {"Mean score": np.nanmean(x, axis=1), "Success probability $p$": np.nanmean(succ, axis=1)}
        pooled = {"Mean score": np.nanmean(x, axis=(0, 1)), "Success probability $p$": np.nanmean(succ, axis=(0, 1))}

    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), layout="constrained")
        for ax, (label, y) in zip(axes, per_run.items(), strict=True):
            n = len(y)
            for i, r in enumerate(y):
                ok = ~np.isnan(r)
                ax.plot(steps[ok], r[ok], color=plt.cm.viridis(i / max(n - 1, 1) * _VIRIDIS_LINE_MAX),
                        alpha=0.6, linewidth=1.0)
            ok = ~np.isnan(pooled[label])
            ax.plot(steps[ok], pooled[label][ok], color="black", linewidth=3.0)
            ax.set(xlabel="Step", ylabel=label, ylim=(0, 1))
            _style(ax)
        return _finish(fig, title)
