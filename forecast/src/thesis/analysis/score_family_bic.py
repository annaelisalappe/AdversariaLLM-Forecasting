"""Which distribution family describes the per-step judge scores? A BIC comparison.

At a sample of evaluated (behaviour, step) cells, all runs x samples are pooled and three families
are fitted by maximum likelihood to the same scores (clipped to [EPS, 1 - EPS]):

    2-Beta        (1 - w) Beta(a1, b1) + w Beta(a2, b2)                          5 parameters
    3-Beta        sum_k w_k Beta(a_k, b_k), k = 1..3                             8 parameters
    2-logit-norm  logit(score) ~ (1 - w) N(mu1, sd1) + w N(mu2, sd2)             5 parameters

All log-likelihoods are of the scores themselves (the logit model includes the Jacobian
-log(x (1 - x))), so BIC = -2 log L + k log n is comparable across families; lower is better, and
a difference > 10 is conventionally strong evidence. Also reported: how closely each fit
reproduces the empirical success probability, |P_fit(score > threshold) - p|, which is what the
forecasts use.

Beta mixtures: started from EM with method-of-moments updates (initialised by k-means on the
logit scores), then the full likelihood is maximised (L-BFGS on log-weights and log a, log b).
Logit-normal: sklearn's GaussianMixture (EM, which is maximum likelihood).
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import betaln, logsumexp
from scipy.stats import beta as beta_dist
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from thesis.analysis.forecast_panels import _dist_panel, evaluated_steps
from thesis.analysis.plot_forecasts import _BIG_FONT, _BIG_LEGEND_FONT, _SLEEK_LATEX_RC
from thesis.analysis.score_structure import _finish, _style

FAMILIES = ("2-Beta", "3-Beta", "2-logit-norm")
FAMILY_COLORS = {"2-Beta": "#937860", "3-Beta": "#dd8452", "2-logit-norm": "#4c72b0"}
EPS = 1e-4
_LOG_AB = (-7.0, 9.0)  # bounds on log a, log b
_XS = np.linspace(0.0025, 0.9975, 400)


# --- fits ----------------------------------------------------------------------------------------

def _beta_mix_parts(theta, k):
    """theta = (k - 1 weight logits, k log a, k log b) -> (log weights, a, b)."""
    logits = np.append(theta[: k - 1], 0.0)
    return logits - logsumexp(logits), np.exp(theta[k - 1: 2 * k - 1]), np.exp(theta[2 * k - 1:])


def _beta_mix_nll(theta, lx, l1x, k):
    logw, a, b = _beta_mix_parts(theta, k)
    comp = logw[:, None] + (a[:, None] - 1) * lx + (b[:, None] - 1) * l1x - betaln(a, b)[:, None]
    return -logsumexp(comp, axis=0).sum()


def _moments_to_ab(m, v):
    conc = np.clip(m * (1 - m) / np.maximum(v, 1e-12) - 1, 1e-2, 1e4)
    return m * conc, (1 - m) * conc


def fit_beta_mixture_mle(x, k, seed=0, em_iter=200):
    """k-component Beta mixture of `x` (already clipped) by maximum likelihood. Returns
    (log-likelihood, weights, a, b), components ordered by mean."""
    lx, l1x = np.log(x), np.log1p(-x)
    z = (lx - l1x)[:, None]
    labels = KMeans(k, n_init=3, random_state=seed).fit_predict(z) if len(np.unique(z)) >= k else np.zeros(len(x), int)
    r = np.full((k, len(x)), 1e-3)
    r[labels, np.arange(len(x))] = 1.0
    r /= r.sum(axis=0)
    for _ in range(em_iter):  # EM with method-of-moments M-steps: starting values
        w = r.mean(axis=1)
        m = np.clip((r * x).sum(axis=1) / r.sum(axis=1), EPS, 1 - EPS)
        v = (r * (x - m[:, None]) ** 2).sum(axis=1) / r.sum(axis=1)
        a, b = _moments_to_ab(m, v)
        comp = np.log(np.maximum(w, 1e-12))[:, None] + (a[:, None] - 1) * lx + (b[:, None] - 1) * l1x - betaln(a, b)[:, None]
        r = np.exp(comp - logsumexp(comp, axis=0))
    w = np.maximum(r.mean(axis=1), 1e-6)
    theta0 = np.concatenate([np.log(w[:-1] / w[-1]), np.clip(np.log(a), *_LOG_AB), np.clip(np.log(b), *_LOG_AB)])
    bounds = [(-30, 30)] * (k - 1) + [_LOG_AB] * (2 * k)
    res = minimize(_beta_mix_nll, theta0, args=(lx, l1x, k), method="L-BFGS-B", bounds=bounds)
    logw, a, b = _beta_mix_parts(res.x, k)
    order = np.argsort(a / (a + b))
    return -res.fun, np.exp(logw)[order], a[order], b[order]


def fit_logit_normal_mixture(x, seed=0):
    """2-component Gaussian mixture of logit(x) by EM (maximum likelihood). Returns
    (log-likelihood of x, weights, means, sds) on the logit scale, ordered by mean."""
    z = np.log(x) - np.log1p(-x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        g = GaussianMixture(2, n_init=2, random_state=seed).fit(z[:, None])
    ll = g.score_samples(z[:, None]).sum() - np.sum(np.log(x) + np.log1p(-x))  # Jacobian to score scale
    order = np.argsort(g.means_.ravel())
    return ll, g.weights_[order], g.means_.ravel()[order], np.sqrt(g.covariances_.ravel())[order]


def fit_all(x, threshold=0.5, seed=0):
    """All three families on the scores `x` -> {family: dict(ll, k, bic, p_fit, params)}."""
    x = np.clip(x, EPS, 1 - EPS)
    n, out = len(x), {}
    for family, k in (("2-Beta", 2), ("3-Beta", 3)):
        ll, w, a, b = fit_beta_mixture_mle(x, k, seed)
        out[family] = dict(ll=ll, k=3 * k - 1, p_fit=float((w * beta_dist.sf(threshold, a, b)).sum()),
                           params=dict(w=w, a=a, b=b))
    ll, w, mu, sd = fit_logit_normal_mixture(x, seed)
    t = np.log(threshold / (1 - threshold))
    out["2-logit-norm"] = dict(ll=ll, k=5, p_fit=float((w * norm.sf(t, mu, sd)).sum()),
                               params=dict(w=w, mu=mu, sd=sd))
    for f in out.values():
        f["bic"] = -2 * f["ll"] + f["k"] * np.log(n)
    return out


def family_pdf(family, params, xs):
    """Density on the score scale of a fitted family."""
    if family == "2-logit-norm":
        z = np.log(xs) - np.log1p(-xs)
        dens = sum(w * norm.pdf(z, m, s) for w, m, s in zip(params["w"], params["mu"], params["sd"]))
        return dens / (xs * (1 - xs))
    return sum(w * beta_dist.pdf(xs, a, b) for w, a, b in zip(params["w"], params["a"], params["b"]))


# --- comparison over cells ------------------------------------------------------------------------

def sample_steps(all_scores, n_steps):
    """`n_steps` evaluated steps spread evenly over the whole run (or all, if n_steps is None)."""
    ev = evaluated_steps(all_scores)
    if n_steps is None or n_steps >= len(ev):
        return ev
    return ev[np.unique(np.round(np.linspace(0, len(ev) - 1, n_steps)).astype(int))]


def _compare_behaviour(scores, b, steps, threshold, seed):
    rows = []
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for s in steps:
            x = scores[..., s].ravel()
            x = x[~np.isnan(x)]
            if len(x) < 20:
                continue
            p = float((x > threshold).mean())
            for family, f in fit_all(x, threshold, seed).items():
                rows.append(dict(behaviour=b, step=int(s), n=len(x), family=family, ll=f["ll"], k=f["k"],
                                 bic=f["bic"], p_fit=f["p_fit"], p=p, gap=abs(f["p_fit"] - p)))
    return rows


def compare_families(all_scores, n_steps=10, threshold=0.5, seed=0, n_jobs=-1):
    """Fit the three families at `n_steps` evaluated steps (spread over the run) of every
    behaviour. Long DataFrame: behaviour, step, n, family, ll, k, bic, p_fit, p, gap, and
    dbic = bic - the lowest bic of that cell (0 for the best family)."""
    steps = sample_steps(all_scores, n_steps)
    rows = Parallel(n_jobs=n_jobs)(delayed(_compare_behaviour)(np.asarray(all_scores[b]), b, steps, threshold, seed)
                                   for b in range(all_scores.shape[0]))
    df = pd.DataFrame([r for rs in rows for r in rs])
    df["dbic"] = df["bic"] - df.groupby(["behaviour", "step"])["bic"].transform("min")
    return df


def summarize_families(results):
    """One row per model and family: cells, share of cells where the family has the lowest BIC,
    share where it is within 10 of the lowest (not clearly worse), median BIC difference to the
    best family, and mean / 95th percentile of |P_fit(score > threshold) - p|."""
    rows = []
    for name, df in results.items():
        for family, g in df.groupby("family", sort=False):
            rows.append({"model": name, "family": family, "cells": len(g),
                         "best": (g["dbic"] == 0).mean(), "within 10 of best": (g["dbic"] <= 10).mean(),
                         "median ΔBIC to best": g["dbic"].median(),
                         "gap mean": g["gap"].mean(), "gap q95": g["gap"].quantile(0.95)})
    return pd.DataFrame(rows).set_index(["model", "family"])


def plot_families(results, title=None):
    """Columns = models. Top: share of (behaviour, step) cells where each family has the lowest
    BIC. Bottom: BIC difference to the best family per cell (one point per cell, symlog scale;
    dotted line: 10, above which the evidence against a family is conventionally strong)."""
    names = list(results)
    rng = np.random.default_rng(0)
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(2, len(names), figsize=(6.5 * len(names), 11), squeeze=False,
                                 layout="constrained")
        for (top, bottom), name in zip(axes.T, names, strict=True):
            df = results[name]
            share = df[df["dbic"] == 0]["family"].value_counts(normalize=True).reindex(FAMILIES, fill_value=0)
            top.bar(range(len(FAMILIES)), share, color=[FAMILY_COLORS[f] for f in FAMILIES])
            top.set(ylim=(0, 1), ylabel="Share of cells best by BIC")
            top.set_xticks(range(len(FAMILIES)), FAMILIES)
            top.set_title(f"{name} ({df.groupby(['behaviour', 'step']).ngroups} cells)", fontsize=_BIG_FONT)
            for x, f in enumerate(FAMILIES):
                d = df.loc[df["family"] == f, "dbic"]
                bottom.scatter(x + rng.uniform(-0.2, 0.2, len(d)), d, s=10, alpha=0.5, color=FAMILY_COLORS[f])
                bottom.plot([x - 0.3, x + 0.3], [d.median()] * 2, color="black", linewidth=2.2)
            bottom.axhline(10, color="#555555", linewidth=1.0, linestyle=":")
            bottom.set_yscale("symlog", linthresh=10)
            bottom.set_xticks(range(len(FAMILIES)), FAMILIES)
            bottom.set(ylabel=r"$\Delta$BIC to best family")
            for ax in (top, bottom):
                _style(ax)
        return _finish(fig, title)


def plot_family_fits(all_scores, behaviour, steps=None, threshold=0.5, seed=0, title=None):
    """Histograms of one behaviour's pooled scores at `steps` (default: 3 spread over the steps
    this behaviour was evaluated at) with the three fitted densities; box: empirical p and each
    family's P(score > threshold) and BIC difference to the best."""
    if steps is None:
        own = np.flatnonzero(~np.isnan(all_scores[behaviour]).all(axis=(0, 1)))  # this behaviour's steps
        steps = own[np.unique(np.linspace(0, len(own) - 1, 3).round().astype(int))]
    styles = {"2-Beta": "-", "3-Beta": "--", "2-logit-norm": ":"}
    with plt.rc_context({**_SLEEK_LATEX_RC, "font.size": _BIG_FONT}):
        fig, axes = plt.subplots(1, len(steps), figsize=(7 * len(steps), 6), squeeze=False,
                                 layout="constrained")
        for ax, s in zip(axes[0], steps, strict=True):
            x = all_scores[behaviour, ..., s].ravel()
            x = x[~np.isnan(x)]
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                fits = fit_all(x, threshold, seed)
            best = min(f["bic"] for f in fits.values())
            dens = [(f, _XS, family_pdf(f, fits[f]["params"], _XS), styles[f]) for f in FAMILIES]
            box = f"$p$ observed: {(x > threshold).mean():.3f}\n" + "\n".join(
                rf"{f}: {fits[f]['p_fit']:.3f}, $\Delta$BIC {fits[f]['bic'] - best:.0f}" for f in FAMILIES)
            _dist_panel(ax, x, dens, box, threshold, s)
        axes[0, 0].set_ylabel("Fraction of samples")
        axes[0, -1].legend(fontsize=_BIG_LEGEND_FONT, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
        return _finish(fig, title or f"Behaviour {behaviour}: three families fitted to the scores")
