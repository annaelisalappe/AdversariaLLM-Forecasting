# Results site

`index.html` is the whole page (layout, styles and all interactive code). It reads the files in `data/`
and `fig/`, which are generated from the saved forecasts:

1. Put the score runs in `forecast/data/scores/<run>/` (`all_scores.npy`, `all_flops.npy`,
   `behaviour_order.json`, ...; downloaded separately, not in git).
2. Run the forecast notebooks (`notebooks/*_forecast.ipynb`, `cross_model_forecast.ipynb`). They save
   every forecast to `data/forecasts/<run>/<name>[_c<cutoff>].pkl` and load it instead of recomputing.
3. From `forecast/`, run `python -m thesis.analysis.export_site` (`--only pair gcg claudini cross_model`
   for a subset, `--pdf` to also write PDFs of the figures to `site/pdf/`). This rewrites `site/data/`
   and `site/fig/`; nothing is refitted.
4. Open `index.html` through a local web server (`python -m http.server` in this folder) to view it.
