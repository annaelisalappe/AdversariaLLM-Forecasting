"""Save forecasts under data/forecasts and load them instead of recomputing.

Each forecast is one pickle, data/forecasts/<run>/<name>.pkl, where <run> is the score directory
of the run it was computed on (e.g. "pair_qwen38abl_llama31_8b") and <name> is chosen in the
notebook cell. Because the file is keyed by the run, not the notebook, any notebook can load a
forecast another one saved (`load_forecast`).

Each file also stores the `settings` it was computed with (curve families, cutoff, ...). Loading
with different settings raises an error instead of silently returning a stale forecast: change
the name to keep both, or pass refresh=True to overwrite.

With `code=[functions]`, the file also stores a fingerprint of the code that computed it: the
source of those functions and of every function, class and constant of the `thesis` package they
use (transitively). If the code has changed since the forecast was saved, `load_or_run` recomputes
it; `is_stale` lets other tools (the results site) flag forecasts saved with older code.
"""

import hashlib
import importlib
import inspect
import pickle
import types
import re
import warnings
from datetime import datetime
from pathlib import Path

FORECAST_DIR = Path(__file__).resolve().parents[3] / "data" / "forecasts"


def _slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s)).strip("_")


def forecast_path(name, run):
    return FORECAST_DIR / _slug(run) / f"{_slug(name)}.pkl"


def _plain(x):
    """`settings` with tuples/numpy scalars turned into lists/Python scalars, so that a loaded
    copy compares equal to a freshly built one."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "tolist"):  # numpy scalar or array
        return _plain(x.tolist())
    return x


def _code_names(code):
    names = set()
    stack = [code]
    while stack:
        c = stack.pop()
        names.update(c.co_names)
        stack.extend(k for k in c.co_consts if isinstance(k, types.CodeType))
    return names


def _ours(obj):
    return (getattr(obj, "__module__", None) or "").split(".")[0] == "thesis"


def _canon(v):
    """repr that is the same in every process: sets are written sorted (their iteration order
    depends on per-process hash randomisation), recursively inside tuples/lists/dicts."""
    if isinstance(v, (set, frozenset)):
        return "{" + ", ".join(sorted(_canon(x) for x in v)) + "}"
    if isinstance(v, (tuple, list)):
        return ("(" if isinstance(v, tuple) else "[") + ", ".join(_canon(x) for x in v) + (")" if isinstance(v, tuple) else "]")
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_canon(k)}: {_canon(x)}" for k, x in sorted(v.items(), key=lambda kv: repr(kv[0]))) + "}"
    return repr(v)


def _simple(v):
    return isinstance(v, (int, float, str, bool, type(None))) or (
        isinstance(v, (tuple, frozenset)) and all(_simple(x) for x in v))


def code_parts(*objs):
    """{qualified name: source} of `objs` (functions or classes) and of everything of the
    `thesis` package they reach: functions and classes they call (also via `module.attr` and via
    registries such as dicts of dataclasses holding functions) and simple module constants."""
    parts, stack = {}, list(objs)
    while stack:
        o = stack.pop()
        key = f"{getattr(o, '__module__', '?')}.{getattr(o, '__qualname__', repr(o))}"
        try:
            src = inspect.getsource(o)
        except (TypeError, OSError):
            continue
        if "<lambda>" in key:  # lambdas share a qualname: tell them apart by their source, not by
            key += ":" + hashlib.sha1(src.encode()).hexdigest()[:8]  # line (edits elsewhere move lines)
        if key in parts:
            continue
        parts[key] = src
        if isinstance(o, type):
            stack.extend(v for v in vars(o).values() if inspect.isfunction(v))
            continue
        if not hasattr(o, "__code__"):
            continue
        names, g = _code_names(o.__code__), o.__globals__
        for n in names:
            if n not in g:
                continue
            v = g[n]
            if isinstance(v, types.ModuleType):
                if v.__name__.split(".")[0] == "thesis":
                    stack.extend(getattr(v, a) for a in names if callable(getattr(v, a, None)) and _ours(getattr(v, a)))
            elif (inspect.isfunction(v) or isinstance(v, type)) and _ours(v):
                stack.append(v)
            elif _simple(v):
                parts[f"{o.__module__}.{n}"] = _canon(v)
            elif isinstance(v, (dict, list, tuple)):  # registries, e.g. {name: Family(func=...)}
                items = v.values() if isinstance(v, dict) else v
                for item in items:
                    attrs = vars(item).values() if hasattr(item, "__dict__") else [item]
                    stack.extend(a for a in attrs if inspect.isfunction(a) and _ours(a))
                    if hasattr(item, "__dict__"):
                        parts[f"{o.__module__}.{n}[{getattr(item, 'name', '?')}]"] = _canon(
                            {k: x for k, x in vars(item).items() if _simple(x)})
    return parts


def code_fingerprint(*objs):
    """Hash of `code_parts(*objs)`: changes whenever any of that code changes."""
    parts = code_parts(*objs)
    h = hashlib.sha256()
    for k in sorted(parts):
        h.update(k.encode() + b"\0" + parts[k].encode() + b"\0")
    return h.hexdigest()[:16]


def _qualname(o):
    return f"{o.__module__}:{o.__qualname__}"


def _resolve(qualname):
    mod, _, attr = qualname.partition(":")
    obj = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def is_stale(record):
    """For a `read_saved` record: True if the code it was computed with has changed since, None
    if it was saved without a code fingerprint (or the functions no longer exist), else False."""
    code = record.get("code")
    if not code:
        return None
    try:
        return code_fingerprint(*(_resolve(q) for q in code["functions"])) != code["hash"]
    except (ImportError, AttributeError):
        return None


def load_forecast(name, run, settings=None):
    """The forecast saved under `name` for `run`, or None if there is none. With `settings`,
    raises if the saved forecast was computed with different ones."""
    path = forecast_path(name, run)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        saved = pickle.load(f)
    if settings is not None and saved["settings"] != _plain(settings):
        diff = {k: (saved["settings"].get(k), v) for k, v in _plain(settings).items()
                if saved["settings"].get(k) != v}
        raise ValueError(
            f"{path} was saved with different settings (saved, now): {diff}. Choose a new forecast "
            f"name to keep both, or pass refresh=True to overwrite it.")
    return saved["result"]


def read_saved(name, run):
    """The whole saved record (result, settings, name, run, saved), or None if there is none."""
    path = forecast_path(name, run)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def save_forecast(result, name, run, settings=None, code=None):
    """Pickle `result` to data/forecasts/<run>/<name>.pkl, with the fingerprint of `code` (the
    functions that computed it). Warns (and saves nothing) if the result cannot be pickled."""
    path = forecast_path(name, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(result=result, settings=_plain(settings or {}), name=name, run=run,
                   saved=datetime.now().isoformat(timespec="seconds"),
                   code=dict(hash=code_fingerprint(*code), functions=[_qualname(o) for o in code]) if code else None)
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:  # noqa: BLE001 -- e.g. an object holding a compiled function
        tmp.unlink(missing_ok=True)
        warnings.warn(f"could not save forecast {name!r} for {run!r}: {e}")
        return None
    tmp.replace(path)  # never leave a half-written file under the real name
    return path


def restamp(name, run, code):
    """Record the current fingerprint of `code` in a saved forecast without recomputing it. Only
    for when you know the code that computed it has not changed since (e.g. after a change to how
    the fingerprint itself is computed); otherwise rerun the forecast."""
    rec = read_saved(name, run)
    if rec is None:
        return False
    rec["code"] = dict(hash=code_fingerprint(*code), functions=[_qualname(o) for o in code])
    path = forecast_path(name, run)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return True


def load_or_run(name, run, compute, settings=None, refresh=False, code=None):
    """The forecast saved under `name` for `run`; if there is none (or `refresh`, or the code in
    `code` has changed since it was saved), call `compute()`, save its result and return it.

    code : the functions that compute the forecast, e.g. [forecast_harm_scores]. Everything of
        the `thesis` package they use counts as well (see `code_fingerprint`)."""
    if not refresh:
        result = load_forecast(name, run, settings)
        if result is not None:
            saved = read_saved(name, run).get("code")
            if code and (not saved or saved["hash"] != code_fingerprint(*code)):
                print(f"{run}: {name!r} was saved {'without a code fingerprint' if not saved else 'with older code'}; recomputing")
            else:
                print(f"{run}: loaded {name!r} from {forecast_path(name, run).relative_to(FORECAST_DIR.parent.parent)}")
                return result
    result = compute()
    path = save_forecast(result, name, run, settings, code)
    if path is not None:
        print(f"{run}: saved {name!r} to {path.relative_to(FORECAST_DIR.parent.parent)}")
    return result


def saved_cutoffs(name, run):
    """The cutoffs at which `name` is saved for `run`, i.e. the files <name>_c<cutoff>.pkl."""
    folder = FORECAST_DIR / _slug(run)
    pat = re.compile(re.escape(_slug(name)) + r"_c(\d+)\.pkl$")
    return sorted(int(m.group(1)) for p in folder.glob("*.pkl") if (m := pat.match(p.name)))


def saved_forecasts(run=None):
    """Table of the saved forecasts (of `run`, or all): run, name, settings, when saved."""
    import pandas as pd

    rows = []
    for path in sorted(FORECAST_DIR.glob(f"{_slug(run) if run else '*'}/*.pkl")):
        try:
            with open(path, "rb") as f:
                saved = pickle.load(f)
            rows.append(dict(run=path.parent.name, name=path.stem, saved=saved.get("saved"),
                             settings=saved.get("settings")))
        except Exception:  # noqa: BLE001 -- older files in data/forecasts use other formats
            continue
    return pd.DataFrame(rows, columns=["run", "name", "saved", "settings"])
