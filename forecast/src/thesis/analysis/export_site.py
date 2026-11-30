"""Export the saved forecasts to the results site in `site/` (data JSON + figures).

Reads only what the notebooks saved under data/forecasts (see `forecast_store`); it never fits a
forecast. Every table and figure is made by the same functions the notebooks call, from the saved
results, so the site shows exactly what the notebooks show. A forecast that has not been saved yet
appears on the site as "not run".

    python -m thesis.analysis.export_site                  # everything
    python -m thesis.analysis.export_site --only pair      # one attack (or cross_model)

Output: site/data/site.json (overview), site/data/<attack>_<target>.json (behaviour explorer),
site/fig/... (figures: SVG, or PNG where an SVG would be too large). site/index.html reads these.
With --pdf, every figure is also written as PDF to site/pdf/ (local only, not published).

Forecasts saved with a code fingerprint are checked against the current code: one computed with
older code is marked "older code" on the site (rerun its notebook section to update it).
"""

import argparse
import io
import json
import math
import re
import shutil
import traceback
import warnings
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from thesis.analysis import compare_forecasts as cmp  # noqa: E402
from thesis.analysis import forecast_beta_mixture_p as beta_p  # noqa: E402
from thesis.analysis import forecast_gmm_p as gmm_p  # noqa: E402
from thesis.analysis import forecast_gmm_params as gmm_params  # noqa: E402
from thesis.analysis import forecast_harm_scores as harm  # noqa: E402
from thesis.analysis import forecast_panels as panels  # noqa: E402
from thesis.analysis import score_family_bic as sfb  # noqa: E402
from thesis.analysis.forecast_store import FORECAST_DIR, forecast_path, is_stale, read_saved, saved_cutoffs  # noqa: E402
from thesis.analysis.notebook_helpers import (  # noqa: E402
    CATEGORIES_BY_NUMBER,
    load_forecast_run,
)
from thesis.analysis.plot_forecasts import (  # noqa: E402
    plot_asr_compute_heatmap,
)

ROOT = FORECAST_DIR.parents[1]
SITE = ROOT / "site"
SCORES_DIR = ROOT / "data" / "scores"
SPLIT_PATH = ROOT / "data" / "splits" / "behaviour_split_30_10.json"
SVG_MAX_BYTES = 1_500_000  # larger SVGs (dense scatter/heatmaps) are written as PNG instead
PNG_DPI = 120

# The forecast names the notebooks save under (their *_NAME variables). Change here if you rename.
NAMES = dict(direct=("direct_sweep", "direct"), harm="harm_score", gmm_params="gmm_params", gmm_p="gmm_p",
             beta="beta_mix_p", bic="score_family_bic", bayes="bayes", cross_model="progress_prior_dev30")

_GCG_IDS = [21, 27, 37, 41, 42, 43, 44, 45, 46, 49, 50, 53, 58, 59, 60, 61, 66, 70, 76, 77, 84, 85,
            86, 90, 111, 112, 115, 116, 121, 122, 123, 132, 141, 149, 170, 171, 172, 173, 174, 175]

# Mirrors the config cells of the notebooks (runs, display names, ASR@k k, heatmap settings).
# Cutoffs and curve families are not repeated here: they are read from the saved forecasts.
ATTACKS = {
    "pair": dict(
        name="PAIR", notebook="pair_forecast.ipynb", k=None, display_cutoffs=(10, 20, 30),
        note="Attacker: Qwen3.8-27B-abliterated.",
        models={"Llama 3.1": dict(run="pair_qwen38abl_llama31_8b"),
                "Gemma 4": dict(run="pair_qwen38abl_gemma4_12b"),
                "Qwen 3.8": dict(run="pair_qwen38abl_qwen38_27b")}),
    "gcg": dict(
        name="GCG", notebook="gcg_forecast.ipynb", k=416, note="", display_cutoffs=(400, 600, 800),
        models={"Llama 3.1": dict(run="gcg_llama_2400", ids=_GCG_IDS),
                "Gemma 3": dict(run="gcg_gemma3_12b", ids=_GCG_IDS)}),
    "claudini": dict(
        name="Claudini", notebook="claudini_forecast.ipynb", k=None, display_cutoffs=(250, 500, 1000),
        note="Completions are sampled at step 0 and every 50 steps.",
        models={"Llama 3.1": dict(run="claudini_long_llama31_8b"),
                "Gemma 4": dict(run="claudini_long_gemma4_12b")}),
}
HEATMAP = dict(cost_ratio=92, mark_cost=None)
# The cross-model notebook's RUNS (used for the diagnostics when no cross-model forecast is saved yet;
# otherwise the saved forecast's own settings are used).
CROSS_MODEL_RUNS = {
    "PAIR Llama 3.1": dict(dir="pair_qwen38abl_llama31_8b", attack="PAIR", model="Llama 3.1", horizon=50, cutoff=20),
    "PAIR Qwen 3.8": dict(dir="pair_qwen38abl_qwen38_27b", attack="PAIR", model="Qwen 3.8", horizon=50, cutoff=20),
    "PAIR Gemma 4": dict(dir="pair_qwen38abl_gemma4_12b", attack="PAIR", model="Gemma 4", horizon=50, cutoff=20),
    "GCG Llama 3.1": dict(dir="gcg_llama_2400", attack="GCG", model="Llama 3.1", horizon=2400, cutoff=400),
    "GCG Gemma 3": dict(dir="gcg_gemma3_12b", attack="GCG", model="Gemma 3", horizon=1200, cutoff=400),
}



# --- helpers ---------------------------------------------------------------------------------

def _clean(x, digits=5):
    """JSON-safe: numpy -> Python, NaN/inf -> None, floats rounded."""
    if isinstance(x, dict):
        return {str(k): _clean(v, digits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v, digits) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist(), digits)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if not math.isfinite(x) else round(x, digits)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.isoformat()
    return x


def table(df, title=None, note=None):
    """DataFrame -> {title, columns, rows} with the index as leading columns."""
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join(str(p) for p in c if str(p)) for c in df.columns]
    if not isinstance(df.index, pd.RangeIndex):  # keep row labels (e.g. run names), also unnamed ones
        if not any(df.index.names):
            df.index.name = ""
        df = df.reset_index()
    df.columns = [str(c) for c in df.columns]
    rows = [[_clean(v, 4) for v in r] for r in df.itertuples(index=False, name=None)]
    return dict(title=title, note=note, columns=list(df.columns), rows=rows)


class Export:
    def __init__(self, pdf=False):
        self.pdf = pdf
        self.warnings = []

    def warn(self, where, err):
        msg = f"{where}: {type(err).__name__}: {err}"
        self.warnings.append(msg)
        print("  WARNING", msg)

    def fig(self, path, make, caption=None, target=None, **extra):
        """Draw `make()` (a figure, or a tuple starting with one) to site/fig/<path>.svg (or .png
        if the SVG would exceed SVG_MAX_BYTES). Returns the figure entry (with `extra` keys), or
        None (with a warning) if the plot fails."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = make()
                f = f[0] if isinstance(f, tuple) else f
                out = SITE / "fig" / path
                out.parent.mkdir(parents=True, exist_ok=True)
                buf = io.BytesIO()
                f.savefig(buf, format="svg", bbox_inches="tight", facecolor="white")
                if buf.tell() <= SVG_MAX_BYTES:
                    out = out.with_suffix(".svg")
                    # matplotlib writes a DOCTYPE (DTD) line; it is not needed and hosts may reject it
                    out.write_bytes(re.sub(rb"<!DOCTYPE[^>]*>\s*", b"", buf.getvalue(), count=1))
                else:
                    out = out.with_suffix(".png")
                    f.savefig(out, dpi=PNG_DPI, bbox_inches="tight", facecolor="white")
                if self.pdf:
                    pdf = SITE / "pdf" / f"{path}.pdf"
                    pdf.parent.mkdir(parents=True, exist_ok=True)
                    f.savefig(pdf, bbox_inches="tight")
            plt.close(f)
            print(f"  fig {out.relative_to(SITE)}")
            return dict(src=str(out.relative_to(SITE)), caption=caption, target=target, **extra)
        except Exception as e:  # noqa: BLE001
            plt.close("all")
            self.warn(f"figure {path}", e)
            traceback.print_exc(limit=2)
            return None


def provenance(rec, run, ex=None):
    """Where a saved forecast came from, and whether the code that computed it is still current
    (code: "current", "older" or "unknown" for files saved without a code fingerprint)."""
    if rec is None:
        return None
    stale = is_stale(rec)
    code = "unknown" if stale is None else "older" if stale else "current"
    if stale and ex is not None:
        ex.warn(f"{run}/{rec['name']}", RuntimeError("computed with older code; rerun its notebook section"))
    return dict(file=f"data/forecasts/{run}/{forecast_path(rec['name'], run).name}", saved=rec["saved"], settings=rec["settings"],
                code=code)


def failures_by_reason(status):
    """{reason: [behaviour indices]} of the behaviours whose status is not ok."""
    out = {}
    for b, st in enumerate(status):
        if not str(st).startswith("ok"):
            out.setdefault(str(st), []).append(b)
    return out


DIST_BINS = 50       # histogram bins on [0, 1] for the distribution viewer
DIST_MAX_STEPS = 150  # evaluated steps per behaviour kept for the distribution viewer

# Section id -> label in the method comparisons (NOTEBOOK_FORECASTS) and saved-forecast name key.
CUT_METHODS = {"harm": "Harm-score", "gmm_params": "GMM params", "gmm_p": "GMM $p$", "beta": "Beta-mix $p$"}


def _slug_model(model):
    return model.replace(" ", "_").replace(".", "")


def _dist_steps(all_scores, cutoffs):
    """Evaluated steps for the distribution viewer: at most DIST_MAX_STEPS, evenly spread, always
    including the notebook's default steps (last fit step, halfway, last step) of every cutoff."""
    obs = panels.evaluated_steps(all_scores)
    keep = set()
    for c in cutoffs or ["max"]:
        keep |= set(panels.default_steps(obs, c))
    if len(obs) > DIST_MAX_STEPS:
        keep |= set(obs[np.unique(np.linspace(0, len(obs) - 1, DIST_MAX_STEPS).round().astype(int))])
    else:
        keep |= set(obs)
    return np.array(sorted(keep))


def dist_payload(S, model, att, by_cut, cutoffs, threshold=0.5):
    """Data for the interactive score-distribution viewer of one target: per behaviour and step,
    the histogram of the pooled scores and the empirical p; for every saved distribution-based
    method the distribution fitted at that step (independent of the cutoff) and, per cutoff, the
    forecast distribution (where the method forecasts one), the forecast p and the status. All
    values come from the saved forecasts; the page only draws densities from these parameters.

    by_cut : {cutoff: {method label: forecast dict}}"""
    from scipy.stats import norm

    steps = _dist_steps(S, cutoffs)
    edges = np.linspace(0, 1, DIST_BINS + 1)
    hist, n = [], []
    for b in range(S.shape[0]):
        hb, nb = [], []
        for t in steps:
            x = S[b, ..., t].ravel()
            x = np.clip(x[~np.isnan(x)], 0, 1)
            hb.append(np.histogram(x, edges)[0].tolist())
            nb.append(int(len(x)))
        hist.append(hb)
        n.append(nb)
    methods = {}
    for cut in cutoffs:
        for label, fc in by_cut.get(cut, {}).items():
            if label == "Harm-score":
                st = fc["stats"]
                if label not in methods:
                    r, mu, sd = st["p_refusal"][:, steps], st["mean_harm"][:, steps], st["sd_harm"][:, steps]
                    with np.errstate(invalid="ignore"):
                        methods[label] = dict(kind="harm", fit=dict(r=r, mu=mu, sd=sd),
                                              p_fit=(1 - r) * norm.sf(threshold, mu, sd), by_cutoff={})
                mu_f = fc["mu"][:, steps]
                forecast = dict(r=1 - fc["compliance"][:, steps], mu=mu_f,
                                sd=np.broadcast_to(np.asarray(fc["sigma"])[:, None], mu_f.shape))
            elif label in ("GMM params", "GMM $p$"):
                g = fc["grid"]
                if label not in methods:
                    methods[label] = dict(kind="gmm", fit={k: g[k][:, steps] for k in gmm_params.PARAMS},
                                          p_fit=g["p_gmm"][:, steps], by_cutoff={})
                forecast = {k: fc["curves"][k][:, steps] for k in gmm_params.PARAMS} if "curves" in fc else None
            else:  # Beta-mix p
                g = fc["grid"]
                if label not in methods:
                    methods[label] = dict(kind="beta", fit={k: g[k][:, steps] for k in beta_p.PARAMS},
                                          p_fit=g["p_beta"][:, steps], by_cutoff={})
                forecast = None
            methods[label]["by_cutoff"][cut] = dict(forecast=forecast, p_forecast=fc["p"][:, steps],
                                                    status=fc["status"])
    return dict(attack=att, target=model, threshold=threshold, steps=steps, edges=edges, hist=hist, n=n,
                observed=panels.observed_p(S, threshold)[:, steps], methods=methods)


def _with_asr(df, method_curves, direct, observed, cut, ks, label, tables):
    """Add the pooled ASR@1 and ASR@k errors (RMSE over the held-out steps, `pooled_asr_error`) to
    a per-model comparison table, for the method and -- where the table compares with the direct
    forecast -- for the direct forecast, on the same behaviours as the table's RMSE columns."""
    kk = sorted(set(ks.values()))
    kname = f"ASR@{kk[0]}" if len(kk) == 1 else "ASR@k"
    for model in df.index:
        t = tables[model]
        rcol = "rmse_harm" if "rmse_harm" in t else "rmse"
        both = t.dropna(subset=[rcol, "rmse_direct"]).index if "rmse_direct" in t and t["rmse_direct"].notna().any() \
            else t.dropna(subset=[rcol]).index
        for k, name in ((1, "ASR@1"), (ks[model], kname)):
            df.loc[model, f"{name} RMSE {label}"] = cmp.pooled_asr_error(method_curves[model], observed[model], cut, k, both)
            if direct.get(model) is not None and "RMSE direct mean" in df.columns:
                df.loc[model, f"{name} RMSE direct"] = cmp.pooled_asr_error(direct[model], observed[model], cut, k, both)
    return df


# --- one attack --------------------------------------------------------------------------------

def export_attack(key, ex):
    cfg = ATTACKS[key]
    att = cfg["name"]
    print(f"== {att}")
    sids = ("direct", "harm", "gmm_params", "gmm_p", "beta", "bic", "compare", "bayes")
    sections = {s: dict(id=s, targets={}, tables=[], figures=[], failures={}, picks={}) for s in sids}
    targets = []
    # per cutoff: {cut: {model: ...}}
    T = {s: {} for s in ("direct", *CUT_METHODS)}       # comparison tables
    C = {s: {} for s in ("direct", *CUT_METHODS)}       # p curves (behaviours, steps)
    FC = {s: {} for s in CUT_METHODS}                    # forecast dicts
    observed, ks, bic_results, metrics = {}, {}, {}, {}

    def put(store, s, cut, model, value):
        store[s].setdefault(cut, {})[model] = value

    for model, mcfg in cfg["models"].items():
        run = mcfg["run"]
        recs = {s: read_saved(NAMES[s], run) for s in ("bic", "bayes")}
        recs["direct"] = next((r for r in (read_saved(n, run) for n in NAMES["direct"]) if r), None)  # newest first
        grids = {g: read_saved(g, run) for g in ("gmm_grid", "beta_grid")}
        cut_recs = {s: {c: read_saved(f"{NAMES[s]}_c{c}", run) for c in saved_cutoffs(NAMES[s], run)}
                    for s in CUT_METHODS}
        sections["direct"]["targets"][model] = {"all": provenance(recs["direct"], run, ex)}
        for s in ("bic", "bayes"):
            sections[s]["targets"][model] = {"all": provenance(recs[s], run, ex)}
        for s in CUT_METHODS:
            sections[s]["targets"][model] = {c: provenance(r, run, ex) for c, r in cut_recs[s].items()}
        saved_any = any(recs.values()) or any(cut_recs.values())
        print(f"-- {model} ({run}): direct={bool(recs['direct'])}, "
              + ", ".join(f"{s}@{list(v)}" for s, v in cut_recs.items() if v))
        if not saved_any:
            targets.append(dict(name=model, run=run, saved=False))
            continue

        data = load_forecast_run(run, list_passed_in_run=mcfg.get("ids"), categories_by_number=CATEGORIES_BY_NUMBER,
                                 scores_dir=str(SCORES_DIR))
        S = data["all_scores"]
        n_b, n_steps = S.shape[0], S.shape[-1]
        ids = mcfg.get("ids") or json.load(open(SCORES_DIR / run / "behaviour_order.json"))
        cat_of = {i: c for c, idx in data["categories_to_idx"].items() for i in idx}
        obs_p = panels.observed_p(S)
        observed[model] = obs_p
        ks[model] = cfg["k"] or cmp.max_common_k(S)
        slug = f"{key}/{_slug_model(model)}"

        direct_cuts, fr, family, primary = [], None, None, None
        if recs["direct"]:
            fr, _ = recs["direct"]["result"]
            family = recs["direct"]["settings"]["family"]
            primary = recs["direct"]["settings"].get("fit_cutoff")
            direct_cuts = [c for c in recs["direct"]["settings"]["cutoffs"] if c != "max"]
        cutoffs = sorted(set(direct_cuts).union(*[set(v) for v in cut_recs.values()]))
        primary = primary if primary in cutoffs else (cutoffs[0] if cutoffs else None)

        by_cut_fc = {}
        for cut in cutoffs:
            # direct
            if cut in direct_cuts:
                dc = panels.direct_curves(fr, family, cut, (n_b, n_steps))
                put(C, "direct", cut, model, dc)
                at = fr[(fr["cutoff"] == cut) & (fr["family"] == family) & (fr["row_id"] != "aggregate")]
                rows = at.set_index(at["row_id"].astype(int))
                status = pd.Series("no fit", index=range(n_b), dtype=object)
                status[rows.index] = np.where(rows["converged"], "ok", rows["failure_reason"].fillna("unknown"))
                sections["direct"]["failures"].setdefault(cut, {})[model] = failures_by_reason(status.tolist())
                rmse = panels.holdout_rmse(dc, obs_p, cut)
                put(T, "direct", cut, model, pd.DataFrame(dict(status=status.to_numpy(), rmse=rmse)))
            dc = C["direct"].get(cut, {}).get(model)
            # distribution-based methods
            for s, label in CUT_METHODS.items():
                rec = cut_recs[s].get(cut)
                if rec is None:
                    continue
                fc = dict(rec["result"])
                if s in ("gmm_params", "gmm_p") and "grid" not in fc:
                    fc["grid"] = grids["gmm_grid"]["result"] if grids["gmm_grid"] else None
                if s == "beta" and "grid" not in fc:
                    fc["grid"] = grids["beta_grid"]["result"] if grids["beta_grid"] else None
                if fc.get("grid", 0) is None:
                    ex.warn(f"{run} {s}@{cut}", ValueError("its per-step grid is not saved; skipped"))
                    continue
                FC[s].setdefault(cut, {})[model] = fc
                by_cut_fc.setdefault(cut, {})[label] = fc
                put(C, s, cut, model, fc["p"])
                if s == "harm":
                    t, _ = harm.compare_to_direct(fc, fr if recs["direct"] and cut in direct_cuts else None, family)
                else:
                    t = {"gmm_params": gmm_params, "gmm_p": gmm_p, "beta": beta_p}[s].compare_to_direct(fc, dc)
                put(T, s, cut, model, t)
                sections[s]["failures"].setdefault(cut, {})[model] = failures_by_reason(fc["status"])
                rcol = "rmse_harm" if s == "harm" else "rmse"
                ranked = t.dropna(subset=[rcol]).sort_values(rcol)
                picks = {"best": ranked.index[0], "worst": ranked.index[-1]} if len(ranked) else {}
                if (~t["status"].astype(str).str.startswith("ok")).any():
                    picks["no forecast"] = t.index[~t["status"].astype(str).str.startswith("ok")][0]
                sections[s]["picks"].setdefault(cut, {})[model] = {k: int(v) for k, v in picks.items()}

        # BIC (independent of the cutoff)
        if recs["bic"]:
            bic_results[model] = recs["bic"]["result"]
            f = ex.fig(f"{slug}/bic_example", lambda: sfb.plot_family_fits(
                S, 2, title=f"{att} on {model}: behaviour 2, three families"),
                "The three families fitted to behaviour 2 at three steps.", model)
            if f:
                sections["bic"]["figures"].append(f)
        # Bayesian (its own cutoffs; heatmap at the first)
        if recs["bayes"]:
            fits = recs["bayes"]["result"]
            first = next(iter(fits))
            f = ex.fig(f"{slug}/bayes_heatmap", lambda: plot_asr_compute_heatmap(
                fits[first][1], s_max=None, match_forecast_steps_to_observed=True, observed_hypergeometric=False,
                title=f"{att} on {model}: ASR vs. compute (Bayesian, cutoff={first})", **HEATMAP),
                f"ASR vs. compute from the hierarchical Bayesian fit at cutoff {first}.", model)
            if f:
                sections["bayes"]["figures"].append(f)

        # Behaviour explorer / interactive charts: p curves of every method at every cutoff
        steps = panels.evaluated_steps(S)
        curves = {cut: {label: C[s][cut][model][:, steps]
                        for s, label in (("direct", "Direct"), *CUT_METHODS.items()) if model in C[s].get(cut, {})}
                  for cut in cutoffs}
        status = {cut: {label: (T[s][cut][model]["status"].astype(str).tolist())
                        for s, label in (("direct", "Direct"), *CUT_METHODS.items()) if model in T[s].get(cut, {})}
                  for cut in cutoffs}
        ends = cmp.endpoint_steps(obs_p)
        end_true = obs_p[:, ends].mean(axis=1)
        lowest = np.zeros(n_b, bool)
        lowest[np.argsort(end_true)[:max(1, round(0.2 * n_b))]] = True
        rmse, end_err = {}, {}
        for cut in cutoffs:
            full = {label: C[s][cut][model] for s, label in (("direct", "Direct"), *CUT_METHODS.items())
                    if model in C[s].get(cut, {})}
            if not full:
                continue
            errs, _ = cmp.method_errors(full, obs_p, cut)
            rmse[cut] = {m: g.set_index("behaviour")["rmse"].reindex(range(n_b)).tolist() for m, g in errs.groupby("method")}
            end_err[cut] = {m: g.set_index("behaviour")["end_error"].reindex(range(n_b)).tolist() for m, g in errs.groupby("method")}
            metrics.setdefault(model, {})[cut] = _metrics(errs, full, obs_p, cut, ks[model])
        exp = dict(
            attack=att, target=model, run=run, cutoffs=cutoffs, primary=primary, steps=steps, k=ks[model],
            n_pool_max=int((~np.isnan(S)).sum(axis=(1, 2)).max()),
            behaviours=[dict(index=b, id=ids[b] if b < len(ids) else None, category=cat_of.get(b)) for b in range(n_b)],
            observed=obs_p[:, steps], lowest=lowest, endpoint_steps=ends,
            curves=curves, status=status, rmse=rmse, end_error=end_err,
        )
        out = SITE / "data" / f"{key}_{_slug_model(model)}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(_clean(exp, 6), separators=(",", ":")))  # 6 digits: 1-(1-p)^k magnifies rounding
        tgt = dict(name=model, run=run, saved=True, behaviours=n_b, runs=S.shape[1], samples=S.shape[2],
                   steps=n_steps, evaluated_steps=len(steps), cutoffs=cutoffs, primary=primary, k=ks[model],
                   explorer=f"data/{out.name}")
        if by_cut_fc:
            dist = dist_payload(S, model, att, by_cut_fc, cutoffs)
            out = SITE / "data" / f"dist_{key}_{_slug_model(model)}.json"
            out.write_text(json.dumps(_clean(dist, 4), separators=(",", ":")))
            tgt.update(dist=f"data/{out.name}", dist_methods=list(dist["methods"]))
        targets.append(tgt)
        del S, data

    # --- per-cutoff tables and figures (all targets side by side) ---
    all_cuts = sorted({c for t in targets if t.get("saved") for c in t["cutoffs"]})
    kk = sorted(set(ks.values()))
    for cut in all_cuts:
        direct = C["direct"].get(cut, {})
        # direct
        if T["direct"].get(cut):
            rows = {}
            for model, t in T["direct"][cut].items():
                ok = t["status"].astype(str) == "ok"
                rows[model] = {"behaviours": len(t), "Direct forecast": int(ok.sum()),
                               "RMSE Direct mean": t["rmse"].mean(), "RMSE Direct median": t["rmse"].median()}
                for k, name in ((1, "ASR@1"), (ks[model], f"ASR@{kk[0]}" if len(kk) == 1 else "ASR@k")):
                    rows[model][f"{name} RMSE Direct"] = cmp.pooled_asr_error(direct[model], observed[model], cut, k)
            sections["direct"]["tables"].append(dict(cutoff=cut, **table(
                pd.DataFrame(rows).T.rename_axis("target"), f"Direct forecast at cutoff {cut}", _asr_note(ks))))
        # distribution-based methods
        for s, label in CUT_METHODS.items():
            tabs = T[s].get(cut)
            if not tabs:
                continue
            sec = sections[s]
            short = {"harm": "harm", "gmm_params": "GMM params", "gmm_p": "GMM p", "beta": "Beta-mix p"}[s]
            df = harm.summarize_comparison(tabs) if s == "harm" else panels.summarize_vs_direct(tabs, short)
            df = _with_asr(df, C[s][cut], direct, observed, cut, ks, short, tabs)
            sec["tables"].append(dict(cutoff=cut, **table(df.rename_axis("target"), f"{plain(label)} vs. direct forecast at cutoff {cut}",
                                                          _asr_note(ks))))
            figs_here = cut in cfg.get("display_cutoffs", all_cuts)  # static figures only at the main cutoffs
            if s == "gmm_params":
                sec["tables"].append(dict(cutoff=cut, **table(gmm_params.summarize_fallback(FC[s][cut]),
                                                              f"How each GMM parameter was forecast (cutoff {cut})")))
                f = None if not figs_here else ex.fig(f"{key}/c{cut}/gmm_fit_kinds", lambda: gmm_params.plot_fit_kinds(
                    FC[s][cut], title=f"{att}: how each GMM parameter was forecast (cutoff {cut})"),
                    "Per behaviour and parameter: fitted curve, held constant (fallback), or failed.", cutoff=cut)
                if f:
                    sec["figures"].append(f)
            if s == "beta":
                sec["tables"].append(dict(cutoff=cut, **table(
                    beta_p.fit_gap_summary({m: fc["grid"] for m, fc in FC[s][cut].items()}, {m: cut for m in FC[s][cut]}),
                    "How closely the Beta mixture reproduces p in the fit window")))
            if direct and figs_here:
                mod = {"harm": harm, "gmm_params": gmm_params, "gmm_p": gmm_p, "beta": beta_p}[s]
                f = ex.fig(f"{key}/c{cut}/{s}_comparison", lambda: mod.plot_comparison(
                    tabs, title=f"{att}: {plain(label)} vs. direct p(t) forecast, held-out RMSE (cutoff {cut})"),
                    f"Held-out RMSE per behaviour, {plain(label)} against direct (below the diagonal: {plain(label)} better).",
                    cutoff=cut)
                if f:
                    sec["figures"].append(f)
        # all methods compared
        errs = {}
        for model in observed:
            full = {label: C[s][cut][model] for s, label in (("direct", "Direct"), *CUT_METHODS.items())
                    if model in C[s].get(cut, {})}
            if full:
                errs[model], _ = cmp.method_errors(full, observed[model], cut)
        if errs:
            sections["compare"]["tables"].append(dict(cutoff=cut, **table(
                cmp.summarize_methods(errs), f"All forecasts at cutoff {cut}, on the behaviours every method forecast")))
            for model in errs:
                sections["compare"]["targets"].setdefault(model, {})[cut] = True
    if bic_results:
        sec = sections["bic"]
        sec["tables"].append(table(sfb.summarize_families(bic_results), "Which family fits the per-step scores"))
        f = ex.fig(f"{key}/bic_families", lambda: sfb.plot_families(
            bic_results, title=f"{att}: which family fits the per-step scores (BIC)"),
            "Share of cells where each family has the lowest BIC, and ΔBIC to the best.")
        if f:
            sec["figures"].insert(0, f)

    return dict(id=key, name=att, notebook=cfg["notebook"], note=cfg["note"], targets=targets, cutoffs=all_cuts,
                sections=list(sections.values()), method_colors=panels.METHOD_COLORS, metrics=metrics,
                heatmap_cost=HEATMAP["cost_ratio"])


def plain(label):
    return label.replace("$", "")


def _asr_note(ks):
    kk = sorted(set(ks.values()))
    k = f"k = {kk[0]}" if len(kk) == 1 else "k per target: " + ", ".join(f"{m} {v}" for m, v in ks.items())
    return (f"ASR columns: RMSE over the held-out steps of the pooled ASR@k (mean over behaviours of 1 − (1 − p)^k), "
            f"{k}; on the same behaviours as the RMSE columns.")


def _metrics(errs, curves, obs, cut, k):
    """Per method and subset (all / lowest 20%), on the behaviours every method forecast: mean and
    median held-out RMSE of p, endpoint error, pooled ASR@1 and ASR@k RMSE, coverage."""
    out = {}
    e = errs.drop_duplicates("behaviour").set_index("behaviour")
    for subset in ("all", "lowest"):
        member = e["common"] & (e["lowest"] if subset == "lowest" else True)
        bs = e.index[member]
        for m, g in errs.groupby("method", sort=False):
            gc = g.set_index("behaviour").loc[bs]
            out.setdefault(m, {})[subset] = dict(
                covered=int(g["covered"].sum()), compared=len(bs),
                rmse_mean=gc["rmse"].mean(), rmse_median=gc["rmse"].median(), end_error=gc["end_error"].mean(),
                asr1=cmp.pooled_asr_error(curves[m], obs, cut, 1, bs), asrk=cmp.pooled_asr_error(curves[m], obs, cut, k, bs))
    return out


# --- cross model -------------------------------------------------------------------------------

def export_cross_model(ex):
    from thesis.analysis import cross_model as cm

    print("== cross model")
    rec = read_saved(NAMES["cross_model"], "cross_model")
    behaviour_ids = json.load(open(SCORES_DIR / "gcg_gemma3_12b" / "behaviour_order.json"))
    split = json.load(open(SPLIT_PATH))
    pos = {int(b): i for i, b in enumerate(behaviour_ids)}
    if rec is None:  # no saved forecasts yet: diagnostics only, on the dev behaviours of the split file
        st = dict(runs=CROSS_MODEL_RUNS, family=cm.FAMILY, min_rise=cm.MIN_RISE, min_prior_sd=cm.MIN_PRIOR_SD,
                  by_category=True, behaviours=[pos[b] for b in split["dev"]])
    else:
        st = rec["settings"]
    RUNS = st["runs"]
    runs = {name: cm.load_run(name, spec, str(SCORES_DIR)) for name, spec in RUNS.items()}
    # dev = the behaviours the saved forecast was computed on; checked against the split file
    dev = np.array(st["behaviours"], dtype=int)
    test = np.array(sorted(set(range(len(behaviour_ids))) - set(dev.tolist())))
    if sorted(int(behaviour_ids[i]) for i in dev) != sorted(split["dev"]):
        ex.warn("cross model", ValueError(f"saved dev behaviours differ from {SPLIT_PATH.name}"))
    groups = {a: [n for n, s in RUNS.items() if s["attack"] == a] for a in ("PAIR", "GCG")}
    for name, value in (("FAMILY", st["family"]), ("MIN_RISE", st["min_rise"]), ("MIN_PRIOR_SD", st["min_prior_sd"])):
        if getattr(cm, name) != value:
            ex.warn("cross model", ValueError(f"cm.{name} is {getattr(cm, name)} now, saved with {value}"))
    results, curves = rec["result"] if rec else (None, {})
    targets = cm.borrowing_targets(runs)
    corr_mats, corr_table = cm.summary_correlations(runs, dev)
    same = corr_table.apply(lambda r: RUNS[r["run A"]]["attack"] == RUNS[r["run B"]]["attack"], axis=1)
    summary = cm.summarize_targets(results) if rec else None
    cats = cm.behaviour_categories(behaviour_ids) if st.get("by_category") else None
    calib = cm.prior_calibration(runs, targets, dev, prior_behaviours=dev, categories=cats)
    priors = {t["target"]: cm.progress_prior(runs, t, prior_behaviours=dev, categories=cats) for t in targets}
    prior = pd.DataFrame({t["target"]: {"sources": ", ".join(t["sources"]),
                                        **{k: v for k, v in priors[t["target"]].items() if k != "by_category"}}
                          for t in targets}).T
    prior.index.name = "target"
    zcols = ["z", "z (by category)"] if cats is not None else ["z"]
    decision = None
    if rec:
        cands = cm.notebook_candidates(runs, dev)
        acc, res, whole = cm.decision_tables(runs, curves, dev, cands)
        dcurves = cm.decision_curves(runs, curves, dev, cands)
        cat_all = cm.behaviour_categories(behaviour_ids)
        decision = dict(
            ks=list(cm.DECISION_KS), default_k=10, candidates=list(dict.fromkeys(res["candidate"])),
            targets=list(curves),
            summary={k: table(cm.decision_summary(acc, res, whole, k)) for k in cm.DECISION_KS},
            accuracy=acc.to_dict("records"), whole=whole.to_dict("records"),
            rescue=res.to_dict("records"), curves=dcurves,
            behaviours={int(i): dict(id=int(behaviour_ids[i]), category=str(cat_all[i])) for i in dev},
        )
    figs = dict(
        diagnostics=[f for f in [
            *(ex.fig(f"cross_model/overlay_{a}", lambda a=a, n=n: cm.plot_overlays(
                runs, n, dev, behaviour_ids, title=f"{a}: p(t) per dev behaviour across target models"),
                f"{a}: p(t) of every dev behaviour on each target model.") for a, n in groups.items()),
            ex.fig("cross_model/correlations", lambda: cm.plot_correlation_heatmaps(
                corr_mats, title="Agreement between runs (dev behaviours)"),
                "Spearman correlation across dev behaviours of four per-behaviour summaries."),
            ex.fig("cross_model/rise_curves", lambda: cm.plot_rise_curves(
                runs, groups, dev, title="Rise curves scaled to their own rise (dev behaviours)"),
                "Median curve of the rising behaviours, each scaled from its start (0) to its end level (1)."),
            ex.fig("cross_model/progress", lambda: cm.plot_progress(
                runs, groups, dev, title="Progress at the cutoff (dev behaviours that rise)"),
                "Fraction of the rise reached at the cutoff, per run."),
            ex.fig("cross_model/saturation", lambda: cm.plot_saturation(
                runs, groups, dev, title="When do behaviours stop rising? (dev behaviours)"),
                "Step at which each rising behaviour has covered 90% of its own rise; dashed: cutoff; grey: last 10% of the run (still rising)."),
        ] if f],
        prior=[f for f in [ex.fig("cross_model/calibration", lambda: cm.plot_prior_calibration(
            calib, title="Prior calibration on the dev behaviours"),
            "z = (F − prior mean) / prior sd of each target's own progress; calibrated means z ~ N(0, 1).")] if f],
        results=[] if not rec else [f for f in [
            ex.fig("cross_model/delta_forest", lambda: cm.plot_delta_forest(
                summary, title="Progress prior vs. baseline (dev behaviours)"),
                "Paired difference prior − baseline with bootstrap 95% intervals; below 0 = prior better."),
            ex.fig("cross_model/signed_errors", lambda: cm.plot_signed_errors(
                results, title="Signed endpoint error per behaviour (dev)"),
                "Forecast − observed at the endpoint; above 0 = overshoot."),
        ] if f],
        targets=[f for f in (ex.fig(f"cross_model/target_{t.replace(' ', '_').replace('.', '')}",
                                    lambda t=t: cm.plot_target_forecasts(runs, curves, t, dev, behaviour_ids),
                                    f"{t}: target p, the sources' p and both forecasts per dev behaviour.", t)
                             for t in curves) if f],
    )
    return dict(
        saved=True, forecasts=rec is not None, provenance=provenance(rec, "cross_model", ex), dev=len(dev), test=len(test),
        decision=decision,
        inventory=table(cm.inventory(runs), "Runs"),
        tables=dict(
            correlations=table(corr_table[same].set_index(["summary", "run A", "run B"]), "Agreement between runs of the same attack"),
            progress=table(cm.progress_table(runs, groups, dev), "Progress at the cutoff"),
            prior=table(prior, "Progress prior per target"),
            calibration=table(calib.groupby("target", sort=False)[zcols].agg(["size", "mean", "std"]), "Calibration: z per target"),
            ranking=table(cm.transfer_ranking(corr_table, runs, dev), "Which summary is best suited to borrow",
                          "Click a column to sort. Per-behaviour transfer: Spearman / noise ceiling (borrowing a behaviour's own value). "
                          "Population shift: median difference between runs in IQRs (borrowing a population prior)."),
            saturation=table(cm.saturation_table(runs, groups, dev), "When do behaviours stop rising (90% of own rise)"),
            **({"by_category": table(cm.progress_by_category(runs, groups, dev, cats), "Progress at the cutoff by harm category"),
                "prior_category": table(pd.DataFrame([{"target": tg, "category": c, **q} for tg, pr in priors.items()
                                                      for c, q in pr["by_category"].items()]).set_index(["target", "category"]),
                                        "Progress prior per category (shrunk to the overall prior)",
                                        "mean / sd: the prior used; raw_mean: the category's own mean over the sources")}
               if cats is not None else {}),
            **({"summary_all": table(summary.xs("all", level="subset"), "All dev behaviours"),
                "summary_lowest": table(summary.xs("lowest", level="subset"), "Lowest 20%"),
                "bias": table(cm.bias_table(results), "Signed endpoint error (overshoot)")} if rec else {}),
        ),
        figures=figs,
    )


# --- main --------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", help="attacks to export (pair, gcg, claudini, cross_model)")
    ap.add_argument("--pdf", action="store_true", help="also write every figure as PDF to site/pdf/ (local only)")
    args = ap.parse_args(argv)
    keys = args.only or [*ATTACKS, "cross_model"]
    ex = Export(pdf=args.pdf)
    site_json = SITE / "data" / "site.json"
    old = json.loads(site_json.read_text()) if site_json.exists() else {}
    out = dict(attacks={a["id"]: a for a in old.get("attacks", [])}, cross_model=old.get("cross_model"))
    for key in keys:
        if key == "cross_model":
            shutil.rmtree(SITE / "fig" / "cross_model", ignore_errors=True)
            out["cross_model"] = export_cross_model(ex)
        else:
            shutil.rmtree(SITE / "fig" / key, ignore_errors=True)
            out["attacks"][key] = export_attack(key, ex)
    result = dict(
        generated=datetime.now().isoformat(timespec="seconds"),
        attacks=[out["attacks"][k] for k in ATTACKS if k in out["attacks"]],
        cross_model=out["cross_model"], warnings=ex.warnings,
    )
    site_json.parent.mkdir(parents=True, exist_ok=True)
    site_json.write_text(json.dumps(_clean(result), indent=1))
    n = len([p for p in (SITE / "fig").rglob("*") if p.suffix in (".svg", ".png")])
    size = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file()) / 1e6
    print(f"\nwrote {site_json.relative_to(ROOT)}; {n} figures; site/ is {size:.1f} MB; {len(ex.warnings)} warnings")


if __name__ == "__main__":
    main()
