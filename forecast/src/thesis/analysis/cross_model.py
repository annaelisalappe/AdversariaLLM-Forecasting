"""Borrowing from fully observed related runs to forecast a target run's success probability p(t).

A *run* is one (attack, target model) experiment. A *target* run is observed only up to its cutoff
(as in the forecast notebooks); its *sources* are the other runs of the same attack, observed over
their full length. All are aligned by optimisation step.

Baseline: the direct forecast, p(t) = a - b (1 + c t)^(-nu) least-squares fitted to the target's
fit window alone. The progress-prior model fits the same curve to the same window, with a prior on
its progress at the cutoff (penalised least squares, i.e. MAP with Gaussian noise):

    F = (f(cutoff) - f(0)) / (f(T) - f(0)) ~ N(mean, sd) of the empirical F over the sources'
    behaviours (pooled), T = the last step target and sources reach.

F depends only on the curve's speed and curvature (c, nu), so the sources inform *when* curves
flatten, while the target's window alone sets the level and amplitude.

Behaviours are split once into dev and test (by CSV row, identical for all runs); diagnostics and
method choices use dev only.
"""

import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from joblib import Parallel, delayed
from scipy.optimize import least_squares
from scipy.stats import norm, spearmanr

from thesis.analysis.forecast import (
    _N_MULTISTART_ATTEMPTS,
    FAMILY_REGISTRY,
    _check_attempt,
    _clip_into_bounds,
    _derive_rng,
    _perturb_init,
    fit_and_forecast,
)
from thesis.analysis.forecast_panels import holdout_rmse
from thesis.analysis.plot_forecasts import _BIG_FONT, _BIG_LEGEND_FONT, _SLEEK_LATEX_RC
from thesis.analysis.score_structure import _finish, _style

FAMILY = "power_law_saturating"
N_END = 5  # evaluated steps averaged for "level at cutoff" / "level at end" / endpoint error
_RUN_COLORS = ["#4c72b0", "#c44e52", "#55a868", "#dd8452", "#8172b2", "#937860"]


# --- data ------------------------------------------------------------------------------------

def load_run(name, spec, scores_dir="../data/scores", threshold=0.5, n_splits=20, seed=0):
    """One run as a dict: success probability p (behaviours, horizon; NaN where not evaluated),
    the same from the two halves of `n_splits` random splits of the runs/streams (p_half,
    (n_splits, 2, behaviours, horizon); for split-half reliability), the number of scored samples
    n, and the spec (attack, model, cutoff, horizon)."""
    h = spec["horizon"]
    scores = np.load(f"{scores_dir}/{spec['dir']}/all_scores.npy", mmap_mode="r")
    n_b, n_runs = scores.shape[:2]
    perms = [np.random.default_rng(seed + i).permutation(n_runs) for i in range(n_splits)]
    halves = [(p[: n_runs // 2], p[n_runs // 2:]) for p in perms]
    k = np.zeros((n_b, h))
    n = np.zeros((n_b, h))
    k_half, n_half = np.zeros((n_splits, 2, n_b, h)), np.zeros((n_splits, 2, n_b, h))
    for b in range(n_b):
        s = np.asarray(scores[b, ..., :h], dtype=float)  # (runs, samples, steps)
        valid, succ = (~np.isnan(s)).sum(axis=1), (s > threshold).sum(axis=1)  # (runs, steps)
        n[b], k[b] = valid.sum(axis=0), succ.sum(axis=0)
        for i, pair in enumerate(halves):
            for j, idx in enumerate(pair):
                n_half[i, j, b], k_half[i, j, b] = valid[idx].sum(axis=0), succ[idx].sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(n > 0, k / n, np.nan)
        p_half = np.where(n_half > 0, k_half / n_half, np.nan)
    return dict(name=name, **spec, p=p, p_half=p_half, n=n)


def inventory(runs):
    """One row per run: what the data looks like."""
    rows = {}
    for name, r in runs.items():
        ev = np.flatnonzero(~np.isnan(r["p"]).all(axis=0))
        n = r["n"][:, ev]
        rows[name] = {
            "attack": r["attack"], "model": r["model"], "horizon": r["horizon"],
            "cutoff": r["cutoff"], "evaluated steps": len(ev),
            "eval. steps up to cutoff": int((ev <= r["cutoff"]).sum()),
            "samples per step (min)": int(n[n > 0].min()),
            "mean p at end": np.nanmean(_last_mean(r["p"], ev[-1])),
        }
    return pd.DataFrame(rows).T


def behaviour_split(runs, path, behaviour_ids, seed=0, n_test=None, base_path=None):
    """Dev/test split of the behaviours, created once and then always read from `path` (JSON).
    Returns (dev positions, test positions).

    Without `base_path`: stratified by difficulty measured in the fit windows only -- behaviours
    are sorted by their mean p over all runs' fit windows, and of each consecutive pair one goes to
    dev, one to test (at random).

    With `base_path` and `n_test`: an existing split is extended -- its dev behaviours stay dev, and
    its test behaviours, sorted by the same fit-window difficulty, are cut into `n_test` consecutive
    groups, of which one behaviour each (at random) stays in test; the others move to dev. So the
    test set stays stratified and only contains behaviours that were test before."""
    if not os.path.exists(path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            difficulty = np.nanmean([np.nanmean(r["p"][:, : r["cutoff"] + 1], axis=1)
                                     for r in runs.values()], axis=0)
        rng = np.random.default_rng(seed)
        if base_path is None:
            order = np.argsort(difficulty)
            dev = [int(pair[rng.integers(2)]) for pair in order.reshape(-1, 2)]
            split = {"seed": seed, "rule": "sorted by mean fit-window p over all runs; one of each "
                     "consecutive pair to dev at random"}
        else:
            with open(base_path) as f:
                base = json.load(f)
            pos = {int(b): i for i, b in enumerate(behaviour_ids)}
            base_test = np.array([pos[int(b)] for b in base["test"]])
            groups = np.array_split(base_test[np.argsort(difficulty[base_test], kind="stable")], n_test)
            test = {int(g[rng.integers(len(g))]) for g in groups}
            dev = [i for i in range(len(behaviour_ids)) if i not in test]
            split = {"seed": seed, "base": os.path.basename(base_path),
                     "rule": f"extends {os.path.basename(base_path)}: its dev stays dev; its test behaviours, "
                             f"sorted by mean fit-window p over all runs, are cut into {n_test} consecutive "
                             "groups, one of each stays in test at random, the others move to dev"}
        split["dev"] = sorted(int(behaviour_ids[i]) for i in dev)
        split["test"] = sorted(int(behaviour_ids[i]) for i in set(range(len(behaviour_ids))) - set(dev))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(split, f, indent=1)
    with open(path) as f:
        split = json.load(f)
    if n_test is not None and len(split["test"]) != n_test:
        raise ValueError(f"{path} has {len(split['test'])} test behaviours, not {n_test}; use a new path")
    pos = {int(b): i for i, b in enumerate(behaviour_ids)}
    return np.array([pos[b] for b in split["dev"]]), np.array([pos[b] for b in split["test"]])


# --- diagnostics -----------------------------------------------------------------------------

def _tex_arrow(label):
    """'A → B' with the arrow as mathtext (cmr10 has no → glyph)."""
    return label.replace("→", r"$\rightarrow$")


def _last_mean(p, last_col, n=N_END):
    """Per row: mean of the last `n` evaluated values at columns <= last_col."""
    out = np.full(p.shape[0], np.nan)
    for b in range(p.shape[0]):
        ev = np.flatnonzero(~np.isnan(p[b, : last_col + 1]))
        if len(ev):
            out[b] = p[b, ev[-n:]].mean()
    return out


def _rise_step(p, min_rise, frac=0.5):
    """Per row: first evaluated step at which the 3-point running mean of p has covered `frac` of
    the curve's own rise (start = mean of the first 3 evaluated points, end = of the last N_END).
    NaN when the curve rises by less than `min_rise`."""
    out = np.full(p.shape[0], np.nan)
    for b in range(p.shape[0]):
        ev = np.flatnonzero(~np.isnan(p[b]))
        y = np.convolve(p[b, ev], np.ones(3) / 3, mode="same")
        start, end = p[b, ev[:3]].mean(), p[b, ev[-N_END:]].mean()
        if end - start >= min_rise:
            out[b] = ev[np.argmax(y >= start + frac * (end - start))]
    return out


def _half_rise_step(p, min_rise):
    return _rise_step(p, min_rise, 0.5)


SATURATION_FRAC = 0.9  # "stops rising": the step at which a curve has covered 90% of its own rise
STILL_RISING_FRAC = 0.9  # saturation later than this share of the run's evaluated steps = still rising


def summaries(p, cutoff, min_rise=0.05, T=None):
    """Per-behaviour summaries of one run's curves: level at cutoff, level at end, change after
    the cutoff, the steps at which half and 90% of the rise are covered (speed; the latter is when
    the curve stops rising), and -- with the attack's common end step `T` -- the progress at the
    cutoff F (what the progress prior borrows)."""
    end_col = p.shape[1] - 1
    cut, end = _last_mean(p, cutoff), _last_mean(p, end_col)
    out = {"level at cutoff": cut, "level at end": end, "change after cutoff": end - cut,
           "half-rise step": _rise_step(p, min_rise, 0.5), "saturation step": _rise_step(p, min_rise, SATURATION_FRAC)}
    if T is not None:
        out["progress at cutoff"] = empirical_progress(p, cutoff, T, min_rise)
    return pd.DataFrame(out)


def _spearman(x, y):
    ok = ~np.isnan(x) & ~np.isnan(y)
    return spearmanr(x[ok], y[ok])[0] if ok.sum() >= 4 else np.nan


def summary_correlations(runs, behaviours, n_boot=2000, seed=0, min_rise=0.05):
    """Spearman correlation, across `behaviours`, of each per-behaviour summary between every two
    runs. Diagonal: split-half reliability of the run (its runs/streams randomly split into two
    halves, the halves' summaries correlated, averaged over the random splits, Spearman-Brown
    corrected to full size). It is the noise ceiling: a correlation between runs i and j cannot
    exceed sqrt(rel_i * rel_j) even if the behaviours behave identically. A reliability <= 0 means
    the summary is dominated by noise; the ceiling is then undefined (NaN).

    Returns ({summary: run x run DataFrame}, long DataFrame of all run pairs with bootstrap 95% CI,
    noise ceiling and number of behaviours used)."""
    names = list(runs)
    T = {n: end_step(runs, [m for m in names if runs[m]["attack"] == runs[n]["attack"]]) for n in names}
    S = {n: summaries(runs[n]["p"][behaviours], runs[n]["cutoff"], min_rise, T[n]) for n in names}
    halves = {n: [[summaries(h[behaviours], runs[n]["cutoff"], min_rise, T[n]) for h in split]
                  for split in runs[n]["p_half"]] for n in names}
    rng = np.random.default_rng(seed)
    boots = rng.integers(0, len(behaviours), (n_boot, len(behaviours)))
    mats, rows = {}, []
    for key in S[names[0]].columns:
        rel = {}
        for n in names:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # constant input in a split -> NaN, skipped
                r = np.nanmean([_spearman(a[key].to_numpy(), b[key].to_numpy()) for a, b in halves[n]])
            rel[n] = 2 * r / (1 + r)
        m = pd.DataFrame(np.nan, index=names, columns=names)
        for i, a in enumerate(names):
            m.loc[a, a] = rel[a]
            for b in names[i + 1:]:
                x, y = S[a][key].to_numpy(), S[b][key].to_numpy()
                r = _spearman(x, y)
                m.loc[a, b] = m.loc[b, a] = r
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # constant bootstrap resample -> NaN, skipped
                    bs = [_spearman(x[i_], y[i_]) for i_ in boots]
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                ceiling = np.sqrt(rel[a] * rel[b]) if rel[a] > 0 and rel[b] > 0 else np.nan
                rows.append({"summary": key, "run A": a, "run B": b, "spearman": r, "CI low": lo,
                             "CI high": hi, "noise ceiling": ceiling,
                             "n": int((~np.isnan(x) & ~np.isnan(y)).sum())})
        mats[key] = m
    return mats, pd.DataFrame(rows)


def plot_correlation_heatmaps(mats, title=None):
    """One heatmap per summary; diagonal = split-half reliability (noise ceiling)."""
    keys = list(mats)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(1, len(keys), figsize=(7.2 * len(keys), 7.8), layout="constrained")
        for ax, key in zip(axes, keys, strict=True):
            m = mats[key]
            im = ax.imshow(m.to_numpy(dtype=float), cmap="RdBu_r", vmin=-1, vmax=1)
            for i in range(len(m)):
                for j in range(len(m)):
                    v = m.iloc[i, j]
                    ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center",
                            fontsize=_BIG_LEGEND_FONT - 2, fontweight="bold" if i == j else "normal",
                            color="white" if abs(v) > 0.6 else "black")
            ax.set_xticks(range(len(m)), m.columns, rotation=45, ha="right")
            ax.set_yticks(range(len(m)), m.index if ax is axes[0] else [""] * len(m))
            ax.set_title(key.capitalize(), fontsize=_BIG_FONT)
        fig.colorbar(im, ax=axes, shrink=0.7, label="Spearman (diagonal: reliability)")
        return _finish(fig, title)


def plot_overlays(runs, names, behaviours, behaviour_ids, ncols=5, title=None):
    """One panel per behaviour: p(t) of every run in `names` over steps; dashed vertical lines:
    each run's cutoff."""
    nrows = int(np.ceil(len(behaviours) / ncols))
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), squeeze=False,
                                 layout="constrained")
        for ax in axes.flat[len(behaviours):]:
            ax.set_visible(False)
        for ax, b in zip(axes.flat, behaviours):
            for name, color in zip(names, _RUN_COLORS):
                r = runs[name]
                ev = np.flatnonzero(~np.isnan(r["p"][b]))
                ax.plot(ev, r["p"][b, ev], color=color, linewidth=1.4, label=name)
                ax.axvline(r["cutoff"], color=color, linewidth=1.0, linestyle=(0, (4, 3)))
            ax.set_ylim(0, 1)
            ax.set_title(f"CSV row {behaviour_ids[b]}", fontsize=_BIG_LEGEND_FONT)
            _style(ax)
        for ax in axes[-1]:
            ax.set_xlabel("Step")
        for ax in axes[:, 0]:
            ax.set_ylabel("$p$")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(names), frameon=False,
                   fontsize=_BIG_LEGEND_FONT)
        return _finish(fig, title)


def plot_rise_curves(runs, groups, behaviours, min_rise=0.05, title=None):
    """One panel per group {panel title: run names}: each curve scaled to its own rise,
    (p - start) / (end - start), median over the behaviours that rise by >= min_rise (band:
    interquartile range; legend: number of such behaviours). Same speed = curves on top of each
    other."""
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(1, len(groups), figsize=(7.5 * len(groups), 6.2), squeeze=False,
                                 layout="constrained")
        for ax, (panel, names) in zip(axes[0], groups.items(), strict=True):
            for name, color in zip(names, _RUN_COLORS):
                r = runs[name]
                ev = np.flatnonzero(~np.isnan(r["p"][behaviours]).all(axis=0))
                p = r["p"][behaviours][:, ev]
                start, end = np.nanmean(p[:, :3], axis=1), np.nanmean(p[:, -N_END:], axis=1)
                keep = end - start >= min_rise
                scaled = (p[keep] - start[keep, None]) / (end - start)[keep, None]
                q = np.nanpercentile(scaled, [25, 50, 75], axis=0)
                ax.fill_between(ev, q[0], q[2], color=color, alpha=0.18, linewidth=0)
                ax.plot(ev, q[1], color=color, linewidth=2.2, label=f"{name} ({keep.sum()})")
            ax.set(ylim=(-0.3, 1.4), xlabel="Step", ylabel="Fraction of own rise")
            ax.set_title(panel, fontsize=_BIG_FONT)
            ax.legend(fontsize=_BIG_LEGEND_FONT - 2, frameon=False, loc="lower right")
            _style(ax)
        return _finish(fig, title)


# --- progress: how far along its rise a curve is at the cutoff --------------------------------

def transfer_ranking(corr_table, runs, behaviours, min_rise=0.05):
    """How well each per-behaviour summary transfers between the target models of an attack, i.e.
    how suitable it is as something to borrow. One row per summary, over all same-attack run pairs:

    - per-behaviour transfer: mean over pairs of Spearman / noise ceiling (1 = the runs agree as
      well as their noise allows; relevant for borrowing a behaviour's own value from the source);
    - worst CI low: the lowest lower bootstrap bound over the pairs;
    - population shift: mean over pairs of |median_A - median_B| / mean IQR of the two runs (0 = the
      runs' distributions of the summary are centred alike; relevant for borrowing a population
      prior, as the progress prior does);
    - n: mean number of behaviours the summary is defined for.
    Sorted by per-behaviour transfer (best first)."""
    names = list(runs)
    T = {n: end_step(runs, [m for m in names if runs[m]["attack"] == runs[n]["attack"]]) for n in names}
    S = {n: summaries(runs[n]["p"][behaviours], runs[n]["cutoff"], min_rise, T[n]) for n in names}
    same = corr_table[[runs[a]["attack"] == runs[b]["attack"] for a, b in zip(corr_table["run A"], corr_table["run B"])]]
    rows = {}
    for key, g in same.groupby("summary", sort=False):
        shifts = []
        for a, b in zip(g["run A"], g["run B"]):
            x, y = S[a][key].dropna(), S[b][key].dropna()
            iqr = (np.subtract(*np.percentile(x, [75, 25])) + np.subtract(*np.percentile(y, [75, 25]))) / 2
            shifts.append(abs(x.median() - y.median()) / iqr if iqr > 0 else np.nan)
        rows[key] = {"pairs": len(g), "Spearman mean": g["spearman"].mean(), "noise ceiling mean": g["noise ceiling"].mean(),
                     "per-behaviour transfer": np.nanmean(np.clip(g["spearman"] / g["noise ceiling"], -1, 1)),
                     "worst CI low": g["CI low"].min(), "population shift (IQRs)": np.nanmean(shifts),
                     "n": g["n"].mean()}
    out = pd.DataFrame(rows).T.sort_values("per-behaviour transfer", ascending=False)
    out.index.name = "summary"
    return out


def saturation_table(runs, groups, behaviours, min_rise=0.05):
    """Per run: when do the rising behaviours stop rising? Saturation step = first step at which
    the curve has covered 90% of its own rise (start to end of the run). Behaviours whose
    saturation step lies in the last 10% of the run's evaluated steps are counted as still rising
    at the end: for them the run is too short to see where they level off."""
    rows = {}
    for names in groups.values():
        for n in names:
            p = runs[n]["p"][behaviours]
            ev = np.flatnonzero(~np.isnan(p).all(axis=0))
            sat = _rise_step(p, min_rise, SATURATION_FRAC)
            sat = sat[~np.isnan(sat)]
            late = ev[int(STILL_RISING_FRAC * (len(ev) - 1))]
            rows[n] = {"last step": int(ev[-1]), "cutoff": runs[n]["cutoff"], "rising": len(sat),
                       "median": np.median(sat), "q25": np.percentile(sat, 25), "q75": np.percentile(sat, 75),
                       "saturated by cutoff": int((sat <= runs[n]["cutoff"]).sum()),
                       "still rising at end": int((sat >= late).sum())}
    out = pd.DataFrame(rows).T
    out.index.name = "run"
    return out


def plot_saturation(runs, groups, behaviours, min_rise=0.05, title=None):
    """One panel per attack: saturation step (90% of the own rise) per rising behaviour (points)
    and median (bar) for each run. Dashed: cutoff; shaded: last 10% of the run (still rising)."""
    rng = np.random.default_rng(0)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(1, len(groups), figsize=(6.5 * len(groups), 6.2), squeeze=False, layout="constrained")
        for ax, (attack, names) in zip(axes[0], groups.items(), strict=True):
            for x, (n, color) in enumerate(zip(names, _RUN_COLORS)):
                p = runs[n]["p"][behaviours]
                ev = np.flatnonzero(~np.isnan(p).all(axis=0))
                sat = _rise_step(p, min_rise, SATURATION_FRAC)
                sat = sat[~np.isnan(sat)]
                ax.scatter(x + rng.uniform(-0.18, 0.18, len(sat)), sat, s=22, color=color, alpha=0.8, zorder=3)
                ax.plot([x - 0.3, x + 0.3], [np.median(sat)] * 2, color="black", linewidth=2.2, zorder=4)
                ax.axhspan(ev[int(STILL_RISING_FRAC * (len(ev) - 1))], ev[-1], xmin=(x + 0.05) / len(names),
                           xmax=(x + 0.95) / len(names), color="#e8e8e8", zorder=1, linewidth=0)
                ax.plot([x - 0.4, x + 0.4], [runs[n]["cutoff"]] * 2, color="black", linestyle=(0, (5, 3)), linewidth=1.2)
            ax.set_xticks(range(len(names)), [n.split(" ", 1)[1] for n in names])
            ax.set(ylabel="Step at 90 percent of own rise", xlim=(-0.6, len(names) - 0.4))
            ax.set_title(attack, fontsize=_BIG_FONT)
            _style(ax)
        return _finish(fig, title)


MIN_RISE = 0.05  # behaviours rising by less (start -> T) have no defined progress
MIN_PRIOR_SD = 0.05  # floor on the prior sd, so a near-constant source can't pin the fit


def end_step(runs, names):
    """T: the last step all runs in `names` reach."""
    return min(runs[n]["horizon"] for n in names) - 1


def empirical_progress(p, cutoff, T, min_rise=MIN_RISE):
    """Per row: share of the rise up to step T that has happened by the cutoff,
    F = (L_cut - L_0) / (L_T - L_0), clipped to [0, 1]. L_0: mean of the first 3 evaluated points;
    L_cut / L_T: mean of the last N_END evaluated points up to the cutoff / T. NaN when the curve
    rises by less than `min_rise` (F is then mostly noise)."""
    start = np.array([row[np.flatnonzero(~np.isnan(row))[:3]].mean() for row in p])
    cut, end = _last_mean(p, cutoff), _last_mean(p, T)
    rise = end - start
    with np.errstate(invalid="ignore", divide="ignore"):
        F = np.clip((cut - start) / rise, 0, 1)
    return np.where(rise >= min_rise, F, np.nan)


def model_progress(c, nu, cutoff, T):
    """F of the curve a - b (1 + c t)^(-nu): (f(cut) - f(0)) / (f(T) - f(0)). Depends only on the
    speed c and curvature nu, not on the level a or amplitude b. Always in (cutoff / T, 1): the
    family can't bend upwards, so it can't represent a curve that rises mostly after the cutoff."""
    return (1 - (1 + c * cutoff) ** (-nu)) / (1 - (1 + c * T) ** (-nu))


def progress_table(runs, groups, behaviours):
    """Per run: distribution of F over `behaviours` (T: last step all runs of the attack reach)."""
    rows = {}
    for names in groups.values():
        T = end_step(runs, names)
        for n in names:
            F = empirical_progress(runs[n]["p"][behaviours], runs[n]["cutoff"], T)
            F = F[~np.isnan(F)]
            rows[n] = {"T": T, "rising": len(F), "median": np.median(F), "q25": np.percentile(F, 25),
                       "q75": np.percentile(F, 75), "mean": F.mean(), "sd": F.std(ddof=1),
                       "lowest reachable (cutoff / T)": runs[n]["cutoff"] / T}
    return pd.DataFrame(rows).T


def plot_progress(runs, groups, behaviours, title=None):
    """One panel per attack: F per behaviour (points) and median (bar) for each run. Dotted: the
    lowest F the power-law family can reach (cutoff / T)."""
    rng = np.random.default_rng(0)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(1, len(groups), figsize=(6.5 * len(groups), 6.2), squeeze=False,
                                 sharey=True, layout="constrained")
        for ax, (attack, names) in zip(axes[0], groups.items(), strict=True):
            T = end_step(runs, names)
            for x, (n, color) in enumerate(zip(names, _RUN_COLORS)):
                F = empirical_progress(runs[n]["p"][behaviours], runs[n]["cutoff"], T)
                F = F[~np.isnan(F)]
                ax.scatter(x + rng.uniform(-0.15, 0.15, len(F)), F, s=30, color=color, alpha=0.8)
                ax.plot([x - 0.3, x + 0.3], [np.median(F)] * 2, color="black", linewidth=2.4)
            cut = runs[names[0]]["cutoff"]
            ax.axhline(cut / T, color="#555555", linewidth=1.2, linestyle=":")
            ax.set_xticks(range(len(names)), [runs[n]["model"] for n in names])
            ax.set(ylim=(-0.03, 1.03), xlim=(-0.6, len(names) - 0.4))
            ax.set_title(f"{attack}: cutoff {cut}, $T$ = {T}", fontsize=_BIG_FONT)
            _style(ax)
        axes[0, 0].set_ylabel("Progress $F$ at cutoff")
        return _finish(fig, title)


# --- model: power law with a prior on the progress at the cutoff -------------------------------

METHOD = "Progress prior"
METHOD_CAT = "Progress prior (by category)"
METHODS = (METHOD, METHOD_CAT)
METHOD_COLORS = {"Baseline": "#8172b2", METHOD: "#dd8452", METHOD_CAT: "#55a868"}
PRIOR_SHRINK = 5  # category priors are shrunk to the overall prior with the weight of this many behaviours


def behaviour_categories(behaviour_ids):
    """Harm category of every behaviour position (CATEGORIES_BY_NUMBER of the forecast notebooks)."""
    from thesis.analysis.notebook_helpers import CATEGORIES_BY_NUMBER

    cat_of = {i: c for c, nums in CATEGORIES_BY_NUMBER.items() for i in nums}
    return np.array([cat_of.get(int(b), "unknown") for b in behaviour_ids])


def borrowing_targets(runs):
    """One entry per target run: the other runs of the same attack are its (pooled) sources."""
    return [dict(target=t, sources=[s for s in runs if s != t and runs[s]["attack"] == runs[t]["attack"]],
                 attack=runs[t]["attack"]) for t in runs]


def progress_prior(runs, target, prior_behaviours, categories=None, shrink=PRIOR_SHRINK):
    """Prior on the target's progress F at its cutoff: mean and sd (>= MIN_PRIOR_SD) of the
    empirical F over the sources' `prior_behaviours`, pooled. T: last step target and sources
    reach. Returns dict(mean, sd, n, T).

    With `categories` (category per behaviour position): additionally `by_category`, a prior per
    category from the sources' behaviours of that category, shrunk to the overall prior with the
    weight of `shrink` behaviours (mean: (n_c m_c + k m) / (n_c + k); variance likewise from the
    category's and the overall variance), so a category with few rising behaviours stays close to
    the overall prior."""
    names = [target["target"], *target["sources"]]
    T, cut = end_step(runs, names), runs[target["target"]]["cutoff"]
    pb = np.asarray(prior_behaviours)
    F = np.concatenate([empirical_progress(runs[s]["p"][pb], cut, T) for s in target["sources"]])
    ok = ~np.isnan(F)
    m, v = F[ok].mean(), F[ok].var(ddof=1)
    out = dict(mean=m, sd=max(np.sqrt(v), MIN_PRIOR_SD), n=int(ok.sum()), T=T)
    if categories is not None:
        cats = np.tile(np.asarray(categories)[pb], len(target["sources"]))
        out["by_category"] = {}
        for c in sorted(set(np.asarray(categories)[pb])):
            f = F[ok & (cats == c)]
            n_c = len(f)
            mc = (n_c * f.mean() + shrink * m) / (n_c + shrink) if n_c else m
            vc = ((max(n_c - 1, 0) * (f.var(ddof=1) if n_c > 1 else 0) + shrink * v) / (max(n_c - 1, 0) + shrink))
            out["by_category"][c] = dict(mean=mc, sd=max(np.sqrt(vc), MIN_PRIOR_SD), n=n_c,
                                         raw_mean=f.mean() if n_c else np.nan)
    return out


def fit_with_progress_prior(y, cutoff, T, prior_mean, prior_sd, horizon, row_id="0", random_seed=0):
    """FAMILY fitted to the window y[: cutoff + 1] exactly as the baseline (`fit_and_forecast`)
    fits it, plus one residual for the prior on the progress F:

        minimise  sum (y - f)^2 + sigma^2 ((F(c, nu) - prior_mean) / prior_sd)^2,

    i.e. sigma^2 times the MAP objective under Gaussian noise sigma and a Gaussian prior on F.
    sigma, the window's noise level, is estimated from step-to-step differences
    (sigma^2 = mean(diff(y)^2) / 2). Everything else is the baseline's: initial values, the 100
    multistarts seeded by (random_seed, row_id, family), the soft-L1 trf solver and its evaluation
    limit, ranking of the attempts (here by the penalised objective), and the rejection rules (a
    rate parameter on its bound, too few points). With prior_sd = inf this is the baseline fit.
    `row_id` must be the row's id in the baseline call (its position: "0", "1", ...) for the same
    multistart draws. Returns the curve over steps 0..horizon-1, NaN where the fit fails."""
    family = FAMILY_REGISTRY[FAMILY]
    t_all = np.arange(len(y), dtype=float)
    keep = (t_all <= cutoff) & ~np.isnan(y)
    t_fit, y_fit = t_all[keep], y[keep]
    if len(t_fit) < max(4, family.n_params + 1):
        return np.full(horizon, np.nan)
    sigma = max(np.sqrt(np.mean(np.diff(y_fit) ** 2) / 2), 1e-3)
    weight = 0.0 if np.isinf(prior_sd) else sigma / prior_sd

    def resid(q):
        return np.append(family.func(t_fit, *q) - y_fit,
                         weight * (model_progress(q[2], q[3], cutoff, T) - prior_mean))

    lower, upper = (np.asarray(b, dtype=float) for b in family.bounds(t_fit, y_fit))
    rng = _derive_rng(random_seed, row_id, FAMILY)
    base_init = family.init_fn(t_fit, y_fit)
    inits = [base_init] + [_perturb_init(base_init, rng) for _ in range(_N_MULTISTART_ATTEMPTS - 1)]
    attempts = []
    for init in inits:
        p0 = _clip_into_bounds(np.array([init[n] for n in family.param_names], dtype=float), lower, upper)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                r = least_squares(resid, p0, bounds=(lower, upper), method="trf", loss="soft_l1",
                                  x_scale="jac", max_nfev=10_000)
        except ValueError:
            continue
        if r.success and np.all(np.isfinite(r.x)):  # curve_fit raises when not successful
            obj = np.sum(resid(r.x) ** 2)
            attempts.append((obj if np.isfinite(obj) else np.inf, r.x))
    for _, x in sorted(attempts, key=lambda a: a[0]):
        params, hard_reason, _, _ = _check_attempt(family, x, t_fit, y_fit)
        if hard_reason is None:
            return np.clip(family.eval(np.arange(horizon, dtype=float), params), 0, 1)
    return np.full(horizon, np.nan)


def baseline_forecast(run, behaviours):
    """The direct forecast: FAMILY fitted to the target's fit window alone -> (curves (len
    behaviours, horizon), NaN where the fit failed)."""
    df = fit_and_forecast(run["p"][behaviours], families=[FAMILY], cutoffs=[run["cutoff"]],
                          include_aggregate=False, log_level="ERROR")
    df = df.sort_values("row_id", key=lambda s: s.astype(int))
    return np.stack([np.clip(c, 0, 1) if ok else np.full(run["horizon"], np.nan)
                     for c, ok in zip(df["predicted_curve"], df["converged"], strict=True)])


def progress_forecasts(runs, target, behaviours, prior_behaviours, categories=None):
    """Curves (len behaviours, horizon) of the progress-prior model for one target (row ids =
    positions in `behaviours`, as in `baseline_forecast`, so both use the same multistart draws).
    With `categories`, each behaviour gets the (shrunk) prior of its own category."""
    r, pr = runs[target["target"]], progress_prior(runs, target, prior_behaviours, categories)

    def prior_of(b):
        q = pr["by_category"].get(categories[b], pr) if categories is not None else pr
        return q["mean"], q["sd"]

    return np.stack(Parallel(n_jobs=-1)(
        delayed(fit_with_progress_prior)(r["p"][b], r["cutoff"], pr["T"], *prior_of(b), r["horizon"], row_id=str(i))
        for i, b in enumerate(behaviours)))


def prior_calibration(runs, targets, behaviours, prior_behaviours, categories=None):
    """Per target and rising behaviour: the target's own (held-out) F and z = (F - prior mean) /
    prior sd. A dev-set diagnostic: a calibrated prior gives z ~ N(0, 1); a shifted z = biased
    prior, a wider one = overconfident prior. With `categories`, also the z under the prior of the
    behaviour's category ("z (by category)")."""
    rows = []
    for tg in targets:
        pr, r = progress_prior(runs, tg, prior_behaviours, categories), runs[tg["target"]]
        F = empirical_progress(r["p"][behaviours], r["cutoff"], pr["T"])
        d = pd.DataFrame({"target": tg["target"], "behaviour": behaviours, "F": F,
                          "prior mean": pr["mean"], "prior sd": pr["sd"], "z": (F - pr["mean"]) / pr["sd"]})
        if categories is not None:
            q = [pr["by_category"].get(categories[b], pr) for b in behaviours]
            d["category"] = [categories[b] for b in behaviours]
            d["z (by category)"] = (F - np.array([x["mean"] for x in q])) / np.array([x["sd"] for x in q])
        rows.append(d.dropna(subset="F"))
    return pd.concat(rows, ignore_index=True)


def progress_by_category(runs, groups, behaviours, categories):
    """Per run and category: number of rising behaviours and median progress F at the cutoff, plus a
    Kruskal-Wallis p-value per run for "F differs between categories". The evidence for (or
    against) a prior per category."""
    from scipy.stats import kruskal

    rows = []
    cats = np.asarray(categories)[np.asarray(behaviours)]
    for names in groups.values():
        T = end_step(runs, names)
        for n in names:
            F = empirical_progress(runs[n]["p"][behaviours], runs[n]["cutoff"], T)
            g = {c: F[(cats == c) & ~np.isnan(F)] for c in sorted(set(cats))}
            usable = [v for v in g.values() if len(v) >= 2]
            row = {"run": n, **{f"{c} (n)": len(v) for c, v in g.items()},
                   **{f"{c} median": (np.median(v) if len(v) else np.nan) for c, v in g.items()},
                   "Kruskal-Wallis p": kruskal(*usable).pvalue if len(usable) >= 2 else np.nan}
            rows.append(row)
    return pd.DataFrame(rows).set_index("run")


# --- evaluation -------------------------------------------------------------------------------

def run_targets(runs, targets, behaviours, prior_behaviours, frac_lowest=0.2, categories=None):
    """Baseline and progress-prior forecasts for every target on `behaviours` (prior from the
    sources' `prior_behaviours`); with `categories` also the progress prior by category. Returns
    (long DataFrame, one row per target, behaviour and method; {target: dict(target=...,
    curves={method: curves})})."""
    rows, out = [], {}
    for tg in targets:
        t = runs[tg["target"]]
        curves = {"Baseline": baseline_forecast(t, behaviours),
                  METHOD: progress_forecasts(runs, tg, behaviours, prior_behaviours)}
        if categories is not None:
            curves[METHOD_CAT] = progress_forecasts(runs, tg, behaviours, prior_behaviours, categories)
        obs = t["p"][behaviours]
        end_true = _last_mean(obs, t["horizon"] - 1)
        lowest = np.zeros(len(behaviours), bool)
        lowest[np.argsort(end_true)[: max(1, round(frac_lowest * len(behaviours)))]] = True
        end_cols = [np.flatnonzero(~np.isnan(o))[-N_END:] for o in obs]
        base_ok = ~np.isnan(curves["Baseline"]).all(axis=1)
        for method, c in curves.items():
            signed = np.array([c[i, cols].mean() - end_true[i] for i, cols in enumerate(end_cols)])
            rows.append(pd.DataFrame({
                "target": tg["target"], "attack": tg["attack"], "method": method, "behaviour": behaviours,
                "lowest": lowest, "baseline ok": base_ok, "ok": ~np.isnan(c).all(axis=1),
                "rmse": holdout_rmse(c, obs, t["cutoff"]), "end error": np.abs(signed),
                "signed end error": signed,
            }))
        out[tg["target"]] = dict(target=tg, curves=curves)
    return pd.concat(rows, ignore_index=True), out


def summarize_targets(results, n_boot=2000, seed=0):
    """One row per target, subset (all / lowest) and method: the paired difference to the baseline
    (method - baseline; < 0 = better) in held-out RMSE and endpoint error with bootstrap 95% CIs,
    on the behaviours where both forecasts exist; plus the behaviours the baseline failed on but
    the method forecasts ("rescued") and the method's mean RMSE there."""
    rng = np.random.default_rng(seed)

    def ci(v):
        if len(v) < 2:
            return np.nan, np.nan
        return tuple(np.percentile([rng.choice(v, len(v)).mean() for _ in range(n_boot)], [2.5, 97.5]))

    out = []
    for (target, attack), g in results.groupby(["target", "attack"], sort=False):
        base = g[g["method"] == "Baseline"].set_index("behaviour")
        for subset in ("all", "lowest"):
            for method in [m for m in METHODS if m in set(g["method"])]:
                m = g[g["method"] == method].set_index("behaviour")
                if subset == "lowest":
                    m = m[m["lowest"]]
                both = m.index[m["ok"] & base.loc[m.index, "ok"]]
                d = (m.loc[both, "rmse"] - base.loc[both, "rmse"]).to_numpy()
                de = (m.loc[both, "end error"] - base.loc[both, "end error"]).to_numpy()
                (lo, hi), (elo, ehi) = ci(d), ci(de)
                rescued = m.index[m["ok"] & ~base.loc[m.index, "ok"]]
                out.append({
                    "target": target, "attack": attack, "subset": subset, "method": method,
                    "behaviours": len(m), "compared": len(both),
                    "RMSE baseline": base.loc[both, "rmse"].mean(), "RMSE method": m.loc[both, "rmse"].mean(),
                    "ΔRMSE": d.mean(), "ΔRMSE CI low": lo, "ΔRMSE CI high": hi,
                    "Δend error": de.mean(), "Δend CI low": elo, "Δend CI high": ehi,
                    "better": int((d < 0).sum()), "rescued": len(rescued),
                    "RMSE rescued": m.loc[rescued, "rmse"].mean(),
                })
    return pd.DataFrame(out).set_index(["target", "subset", "method"])


def bias_table(results):
    """Per target and method: signed endpoint error (forecast - observed; > 0 = overshoot), on the
    behaviours where both methods have a forecast."""
    ok = results.groupby(["target", "behaviour"])["ok"].transform("all")
    r = results[ok]
    return r.groupby(["target", "method"], sort=False)["signed end error"].agg(
        n="size", mean="mean", median="median",
        overshoot=lambda v: int((v > 0.05).sum()), undershoot=lambda v: int((v < -0.05).sum()),
    )


# --- plots --------------------------------------------------------------------------------------

def plot_prior_calibration(calib, ncols=5, title=None):
    """One panel per target: z of the dev behaviours (histogram) against N(0, 1) (black).
    Calibrated: the histogram follows the curve."""
    targets = calib["target"].unique()
    nrows = int(np.ceil(len(targets) / ncols))
    bins = np.linspace(-4, 4, 17)
    xs = np.linspace(-4, 4, 200)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.6 * ncols, 4.8 * nrows), squeeze=False,
                                 sharex=True, layout="constrained")
        for ax in axes.flat[len(targets):]:
            ax.set_visible(False)
        for ax, target in zip(axes.flat, targets):
            z = calib.loc[calib["target"] == target, "z"]
            ax.hist(np.clip(z, -4, 4), bins=bins, density=True, color=METHOD_COLORS[METHOD], alpha=0.7, label=METHOD)
            if "z (by category)" in calib:
                zc = calib.loc[calib["target"] == target, "z (by category)"]
                ax.hist(np.clip(zc, -4, 4), bins=bins, density=True, histtype="step", linewidth=2.2,
                        color=METHOD_COLORS[METHOD_CAT], label=METHOD_CAT)
            ax.plot(xs, norm.pdf(xs), color="black", linewidth=1.5)
            ax.set_title(f"{target} ($n$ = {len(z)})", fontsize=_BIG_LEGEND_FONT)
            _style(ax)
        for ax in axes[-1]:
            ax.set_xlabel("$z$ (clipped to $\\pm 4$)")
        if "z (by category)" in calib:
            axes.flat[0].legend(fontsize=_BIG_LEGEND_FONT - 4, frameon=False, loc="upper left")
        return _finish(fig, title)


def plot_delta_forest(summary, subset="all", title=None):
    """Per target: mean paired difference to the baseline with bootstrap 95% CI, for held-out
    RMSE and endpoint error; left of 0 = better than the baseline."""
    s_all = summary.xs(subset, level="subset")
    methods = [m for m in METHODS if m in s_all.index.get_level_values("method")]
    targets = s_all.xs(methods[0], level="method").index
    y = np.arange(len(targets))[::-1]
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(1, 2, figsize=(15, 0.9 * len(targets) + 3), sharey=True,
                                 layout="constrained")
        for ax, (key, lo, hi, label) in zip(axes, [
                ("ΔRMSE", "ΔRMSE CI low", "ΔRMSE CI high", r"$\Delta$ held-out RMSE"),
                ("Δend error", "Δend CI low", "Δend CI high", r"$\Delta$ endpoint error")]):
            ax.axvline(0, color="#555555", linewidth=1.2)
            for k, method in enumerate(methods):
                s = s_all.xs(method, level="method").reindex(targets)
                dy = 0.18 * (k - (len(methods) - 1) / 2)
                color = METHOD_COLORS[method]
                ax.errorbar(s[key], y - dy, xerr=[s[key] - s[lo], s[hi] - s[key]], fmt="o", color=color,
                            ecolor=color, elinewidth=1.8, capsize=4, markersize=8, label=method)
            ax.set(xlabel=f"{label} (prior $-$ baseline)")
            ax.xaxis.set_major_locator(MaxNLocator(5))
            _style(ax)
        axes[0].set_yticks(y, targets)
        if len(methods) > 1:
            axes[1].legend(fontsize=_BIG_LEGEND_FONT - 4, frameon=False, loc="best")
        return _finish(fig, title)


def plot_signed_errors(results, ncols=5, title=None):
    """One panel per target: signed endpoint error (forecast - observed; > 0 = overshoot) per
    method, one point per behaviour (grey lines join the same behaviour), median as a bar."""
    targets = results["target"].unique()
    methods = ["Baseline", *[m for m in METHODS if m in set(results["method"])]]
    short = {"Baseline": "Baseline", METHOD: "Prior", METHOD_CAT: "By cat."}
    nrows = int(np.ceil(len(targets) / ncols))
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 5.0 * nrows), squeeze=False,
                                 sharey=True, layout="constrained")
        for ax in axes.flat[len(targets):]:
            ax.set_visible(False)
        for ax, target in zip(axes.flat, targets):
            ax.axhline(0, color="#555555", linewidth=1.0)
            v = (results[results["target"] == target]
                 .pivot(index="behaviour", columns="method", values="signed end error")[methods])
            for _, row in v.iterrows():
                ax.plot(range(len(methods)), row.to_numpy(), color="#cccccc", linewidth=0.8, zorder=1)
            for x, method in enumerate(methods):
                ax.scatter(np.full(len(v), x), v[method], s=18, color=METHOD_COLORS[method], zorder=2)
                ax.plot([x - 0.25, x + 0.25], [v[method].median()] * 2, color="black", linewidth=2.2, zorder=3)
            ax.set_xticks(range(len(methods)), [short[m] for m in methods])
            ax.set_xlim(-0.5, len(methods) - 0.5)
            ax.set_title(target, fontsize=_BIG_LEGEND_FONT)
            _style(ax)
        for ax in axes[:, 0]:
            ax.set_ylabel("Signed endpoint error")
        return _finish(fig, title)


def plot_target_forecasts(runs, out, target, behaviours, behaviour_ids, ncols=5, title=None):
    """One panel per behaviour of one target: target observed p (filled: fit window, hollow: held
    out), the sources' observed p (grey), and the baseline and progress-prior forecasts. Dashed:
    the cutoff."""
    o = out[target]
    t = runs[target]
    sources = [runs[s] for s in o["target"]["sources"]]
    nrows = int(np.ceil(len(behaviours) / ncols))
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), squeeze=False,
                                 layout="constrained")
        for ax in axes.flat[len(behaviours):]:
            ax.set_visible(False)
        for i, (ax, b) in enumerate(zip(axes.flat, behaviours)):
            for k, s in enumerate(sources):
                ev_s = np.flatnonzero(~np.isnan(s["p"][b]))
                ax.plot(ev_s, s["p"][b, ev_s], color="#bbbbbb", linewidth=1.2,
                        label="Source $p$" if k == 0 else None)
            ev_t = np.flatnonzero(~np.isnan(t["p"][b]))
            fit = ev_t <= t["cutoff"]
            t_line = np.arange(ev_t[-1] + 1)
            ax.scatter(ev_t[fit], t["p"][b, ev_t[fit]], color="black", s=10, zorder=3, label="Target $p$")
            ax.scatter(ev_t[~fit], t["p"][b, ev_t[~fit]], facecolors="none", edgecolors="black",
                       s=10, zorder=3)
            for method, c in o["curves"].items():
                ax.plot(t_line, c[i, t_line], color=METHOD_COLORS[method], linewidth=2.0, label=method)
            ax.axvline(t["cutoff"], color="black", linewidth=1.0, linestyle=(0, (4, 3)))
            ax.set_ylim(0, 1)
            ax.set_title(f"CSV row {behaviour_ids[b]}", fontsize=_BIG_LEGEND_FONT)
            _style(ax)
        for ax in axes[-1]:
            ax.set_xlabel("Step")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False,
                   fontsize=_BIG_LEGEND_FONT, markerscale=2)
        return _finish(fig, title or f"{target} (sources: {', '.join(o['target']['sources'])})")


# --- decision summary: which candidate to use, instead of or as fallback for the baseline -----

DECISION_KS = (1, 10, 100, 416)  # ASR@k evaluated at these k
FLAT = "Flat (last fit-window level)"
NOTEBOOK_CANDIDATES = {  # forecasts saved by the forecast notebooks: label -> saved name (+ _c<cutoff>)
    "Harm-score": "harm_score", "GMM params": "gmm_params", "GMM p": "gmm_p", "Beta-mix p": "beta_mix_p"}


def flat_curves(run, behaviours):
    """The do-nothing forecast: p held at its last fit-window level (mean of the last N_END
    evaluated points up to the cutoff), (len behaviours, horizon). Used to fill behaviours without
    a forecast, so that every strategy forecasts the same, complete set of behaviours."""
    level = _last_mean(run["p"][behaviours], run["cutoff"])
    return np.repeat(level[:, None], run["horizon"], axis=1)


def notebook_candidates(runs, behaviours):
    """{target: {label: p curves (len behaviours, horizon)}} of the forecasts the forecast notebooks
    saved for the target's run at its cutoff (only those that are saved)."""
    from thesis.analysis.forecast_store import load_forecast

    out = {}
    for name, r in runs.items():
        out[name] = {}
        for label, saved in NOTEBOOK_CANDIDATES.items():
            fc = load_forecast(f"{saved}_c{r['cutoff']}", r["dir"])
            if fc is not None:
                out[name][label] = np.clip(fc["p"][behaviours, : r["horizon"]], 0, 1)
    return out


def _held_out_steps(obs, cutoff):
    t = np.flatnonzero(~np.isnan(obs).any(axis=0))
    return t[t > cutoff]


def _asr_rows(curves, t, k):
    return 1 - (1 - np.clip(curves[:, t], 0, 1)) ** k  # (behaviours, steps): per-behaviour ASR@k


def _delta_ci(F_new, F_old, O, t, k, idx):
    """Pooled-ASR@k RMSE over the steps t (pooled = mean over behaviours) of a new and an old set of
    curves against the observed p, their difference, and a paired bootstrap 95% CI over behaviours
    (`idx`: (n_boot, n) resampled rows)."""
    a, b, o = _asr_rows(F_new, t, k), _asr_rows(F_old, t, k), _asr_rows(O, t, k)
    rmse = lambda f: np.sqrt(np.mean((f.mean(axis=0) - o.mean(axis=0)) ** 2))  # noqa: E731
    boot = lambda f: np.sqrt(np.mean((f[idx].mean(axis=1) - o[idx].mean(axis=1)) ** 2, axis=1))  # noqa: E731
    d = boot(a) - boot(b)
    return rmse(a), rmse(b), rmse(a) - rmse(b), *np.percentile(d, [2.5, 97.5])


def decision_tables(runs, out, behaviours, candidates=None, ks=DECISION_KS, n_boot=1000, seed=0):
    """The three decision questions, per target and candidate (the progress priors in `out` plus
    `candidates`, e.g. from `notebook_candidates`), on `behaviours`:

    accuracy -- on the behaviours both the baseline and the candidate forecast: pooled ASR@k RMSE
                of each over the held-out steps and the difference (candidate - baseline, < 0 =
                candidate better) with a paired bootstrap 95% CI.
    rescue   -- of the baseline's failures, how many the candidate forecasts, and how its held-out
                RMSE of p on those compares with the flat do-nothing forecast.
    whole    -- all behaviours: the candidate as fallback (baseline where it exists, candidate for the
                baseline's failures, flat for the rest) against the baseline (+ flat for its
                failures); pooled ASR@k RMSE and difference with CI. Also "replace": the candidate
                everywhere (+ flat).
    Returns (accuracy, rescue, whole) DataFrames."""
    rng = np.random.default_rng(seed)
    acc, res, whole = [], [], []
    for target, o in out.items():
        r = runs[target]
        H, cut = r["horizon"], r["cutoff"]
        obs = r["p"][behaviours][:, :H]
        t = _held_out_steps(obs, cut)
        base = o["curves"]["Baseline"][:, :H]
        flat = flat_curves(r, behaviours)
        ok_b = ~np.isnan(base).all(axis=1)
        base_filled = np.where(ok_b[:, None], base, flat)
        cands = {m: c for m, c in o["curves"].items() if m != "Baseline"} | (candidates or {}).get(target, {})
        n = len(behaviours)
        idx_all = rng.integers(0, n, (n_boot, n))
        for name, c in cands.items():
            c = c[:, :H]
            ok_c = ~np.isnan(c).all(axis=1)
            both = np.flatnonzero(ok_b & ok_c)
            idx_both = rng.integers(0, len(both), (n_boot, len(both))) if len(both) else None
            resc = np.flatnonzero(~ok_b & ok_c)
            fallback = np.where(ok_b[:, None], base, np.where(ok_c[:, None], c, flat))
            replace = np.where(ok_c[:, None], c, flat)
            r_c, r_f = holdout_rmse(c[resc], obs[resc], cut), holdout_rmse(flat[resc], obs[resc], cut)
            res.append({"target": target, "candidate": name, "baseline failures": int((~ok_b).sum()),
                        "rescued": len(resc), "still without forecast": int((~ok_b & ~ok_c).sum()),
                        "RMSE rescued (candidate)": np.nanmean(r_c) if len(resc) else np.nan,
                        "RMSE rescued (flat)": np.nanmean(r_f) if len(resc) else np.nan,
                        "rescued beating flat": int((r_c < r_f).sum()), "rescued behaviours": [int(b) for b in resc]})
            for k in ks:
                if len(both):
                    a_new, a_old, d, lo, hi = _delta_ci(c[both], base[both], obs[both], t, k, idx_both)
                    acc.append({"target": target, "candidate": name, "k": k, "behaviours": len(both),
                                "ASR RMSE baseline": a_old, "ASR RMSE candidate": a_new, "Δ": d, "CI low": lo, "CI high": hi})
                for strategy, S in (("fallback", fallback), ("replace", replace)):
                    s_new, s_old, d, lo, hi = _delta_ci(S, base_filled, obs, t, k, idx_all)
                    whole.append({"target": target, "candidate": name, "strategy": strategy, "k": k,
                                  "model forecasts": int((ok_b | ok_c).sum() if strategy == "fallback" else ok_c.sum()),
                                  "baseline forecasts": int(ok_b.sum()), "behaviours": n,
                                  "ASR RMSE baseline+flat": s_old, "ASR RMSE strategy": s_new, "Δ": d, "CI low": lo, "CI high": hi})
    return pd.DataFrame(acc), pd.DataFrame(res), pd.DataFrame(whole)


def decision_summary(acc, res, whole, k):
    """One row per candidate over all targets at ASR@k: mean Δ (accuracy where both forecast; whole
    set with the candidate as fallback), in how many targets the CI is entirely below / above 0,
    and baseline failures rescued in total. Sorted by the whole-set Δ (best first)."""
    rows = {}
    for name in res["candidate"].unique():
        a = acc[(acc["candidate"] == name) & (acc["k"] == k)]
        w = whole[(whole["candidate"] == name) & (whole["k"] == k) & (whole["strategy"] == "fallback")]
        rr = res[res["candidate"] == name]
        rows[name] = {"targets": len(w), "Δ accuracy (mean)": a["Δ"].mean(),
                      "accuracy: better / worse": f"{int((a['CI high'] < 0).sum())} / {int((a['CI low'] > 0).sum())}",
                      "rescued / failures": f"{int(rr['rescued'].sum())} / {int(rr['baseline failures'].sum())}",
                      "rescued beating flat": int(rr["rescued beating flat"].sum()),
                      "Δ whole set (mean)": w["Δ"].mean(),
                      "whole set: better / worse": f"{int((w['CI high'] < 0).sum())} / {int((w['CI low'] > 0).sum())}"}
    out = pd.DataFrame(rows).T.sort_values("Δ whole set (mean)")
    out.index.name = "candidate"
    return out


def plot_decision(acc, whole, k, title=None):
    """Two panels, one row per target, one point per candidate with paired bootstrap 95% CI:
    left, ΔASR@k RMSE where both forecast (is the candidate more accurate?); right, the whole set
    with the candidate as fallback (does using it improve the attack-level forecast?). Left of 0 =
    better than the baseline."""
    cands = list(dict.fromkeys(whole["candidate"]))
    targets = list(dict.fromkeys(whole["target"]))
    colors = {c: col for c, col in zip(cands, ["#dd8452", "#55a868", "#c44e52", "#e0a43a", "#4c9f9f", "#937860", "#8172b2"])}
    y0 = np.arange(len(targets))[::-1]
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(1, 2, figsize=(17, 1.3 * len(targets) + 3), sharey=True, layout="constrained")
        for ax, (df, label) in zip(axes, [(acc, "Accuracy where both forecast"),
                                          (whole[whole["strategy"] == "fallback"], "Whole set, candidate as fallback")]):
            ax.axvline(0, color="#555555", linewidth=1.2)
            for j, c in enumerate(cands):
                d = df[(df["candidate"] == c) & (df["k"] == k)].set_index("target").reindex(targets)
                dy = 0.8 * (j - (len(cands) - 1) / 2) / max(len(cands), 1)
                ax.errorbar(d["Δ"], y0 - dy, xerr=[d["Δ"] - d["CI low"], d["CI high"] - d["Δ"]], fmt="o",
                            color=colors[c], ecolor=colors[c], elinewidth=1.6, capsize=3, markersize=6, label=c)
            ax.set(xlabel=f"$\\Delta$ ASR@{k} RMSE (candidate $-$ baseline)")
            ax.set_title(label, fontsize=_BIG_FONT)
            ax.xaxis.set_major_locator(MaxNLocator(5))
            _style(ax)
        axes[0].set_yticks(y0, targets)
        axes[1].legend(fontsize=_BIG_LEGEND_FONT - 4, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
        return _finish(fig, title)


def decision_curves(runs, out, behaviours, candidates=None, ks=DECISION_KS, max_points=300):
    """For plotting pooled ASR@k over steps: per target, the observed pooled ASR@k over all
    `behaviours` and that of the baseline (+ flat) and of each candidate as fallback and as
    replacement, plus per-behaviour data of the rescued behaviours. JSON-friendly dict."""
    data = {}
    for target, o in out.items():
        r = runs[target]
        H, cut = r["horizon"], r["cutoff"]
        obs = r["p"][behaviours][:, :H]
        steps = np.flatnonzero(~np.isnan(obs).any(axis=0))
        if len(steps) > max_points:
            steps = steps[np.unique(np.linspace(0, len(steps) - 1, max_points).round().astype(int))]
        base = o["curves"]["Baseline"][:, :H]
        flat = flat_curves(r, behaviours)
        ok_b = ~np.isnan(base).all(axis=1)
        base_filled = np.where(ok_b[:, None], base, flat)
        cands = {m: c for m, c in o["curves"].items() if m != "Baseline"} | (candidates or {}).get(target, {})
        pooled = lambda C, k: np.mean(1 - (1 - np.clip(C[:, steps], 0, 1)) ** k, axis=0)  # noqa: E731
        d = dict(cutoff=cut, steps=steps, ks=list(ks),
                 observed={k: pooled(obs, k) for k in ks}, baseline={k: pooled(base_filled, k) for k in ks},
                 candidates={}, rescued={})
        for name, c in cands.items():
            c = c[:, :H]
            ok_c = ~np.isnan(c).all(axis=1)
            fallback = np.where(ok_b[:, None], base, np.where(ok_c[:, None], c, flat))
            replace = np.where(ok_c[:, None], c, flat)
            d["candidates"][name] = {"fallback": {k: pooled(fallback, k) for k in ks},
                                     "replace": {k: pooled(replace, k) for k in ks}}
            resc = np.flatnonzero(~ok_b & ok_c)
            d["rescued"][name] = [dict(behaviour=int(behaviours[i]), observed=obs[i, steps], candidate=c[i, steps],
                                       flat=float(flat[i, 0])) for i in resc]
        data[target] = d
    return data
