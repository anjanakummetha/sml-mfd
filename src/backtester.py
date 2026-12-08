"""
Disagreement-to-Alpha backtester (Task 7, Fall 2026).

Run from the repository root:

    python -m src.backtester config/backtest/baseline.json [more configs ...] [--no-plot]
    python -m src.backtester config/backtest/baseline.json --data data/mfd_120.csv   # same config, other file
    python -m src.backtester --list-data                       # data files found and their strategy types

Results go to results/backtest/<config name>/. Paths inside configs are relative to the repository root.

Input: any stock-month file in data/ (CSV or Parquet) where each row is a stock at a formation month,
with signal columns known at that month, the return realized over the NEXT month and, optionally,
market cap at formation. Column names are recognized through config/backtest/columns.json, which maps
them onto roles (cross-track gap, within-track SDs, track forecasts); STRATEGY_TYPES below are defined on
roles, so a strategy type runs on every file that has its columns.

Each strategy:
  1. builds one score per stock-month from one or more signal columns
     (each standardized cross-sectionally within the month, then combined with weights),
  2. buys the stocks whose score percentile is inside `long_pct` and shorts those inside
     `short_pct` (percentiles run 0 = lowest score .. 100 = highest score),
  3. holds each month's portfolio ("cohort") for `holding_months` months.
  Optionally only stocks inside a market-cap percentile range (`size_pct`, e.g. [20, 100]) enter the sort.

A config may also hold a `fama_macbeth` block: models (lists of variables) run on market-cap ranges, written
to fama_macbeth.csv. See fama_macbeth() below and config/backtest/fama_macbeth.json.

Holding periods (overlapping portfolios, Jegadeesh-Titman style):
  With holding_months = K, a new cohort is formed every month with 1/K of the capital and
  held for K months, so in any month K cohorts are live. The strategy return in a month is
  the average of the live cohorts' returns. Within a cohort the formation weights are kept
  (renormalized over stocks that still have a return that month). K = 1 is the plain
  monthly-rebalanced sort.
  ramp_up = "drop": months before all K cohorts are live are left out (literature standard).
  ramp_up = "cash": they are kept; sleeves not yet invested earn 0.

All output series are indexed by the month the return is EARNED (formation month + 1 for
the first holding month), so Fama-French factors are matched to the same month.
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

MonthEnd = pd.offsets.MonthEnd
REPO_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

@dataclass
class Strategy:
    name: str
    # {column: weight}. Each column is standardized within month, then summed with weights.
    # Leave empty and give `strategy_type` instead in a config: resolve_strategy() fills it.
    signal: dict
    # Which STRATEGY_TYPES entry this is (None = a custom combination of columns)
    strategy_type: str | None = None
    # "low": long the LOW scores, short the high ones (disagreement). "high": the reverse (predictions).
    direction: str = "low"
    # "rank" (percentile rank, default), "zscore", or "raw"
    standardize: str = "rank"
    # Percentile ranges of the combined score (0 = lowest). Explicit ranges override tail_pct.
    long_pct: list | None = None
    short_pct: list | None = None
    # Shortcut: tail_pct=10 means long [0,10], short [90,100] for direction "low" (reversed for "high").
    # With no ranges and no tail_pct, tail_pct defaults to 10.
    tail_pct: float | None = None
    long_only: bool = False             # drop the short leg
    weighting: str = "equal"            # "equal" or "value"
    holding_months: int = 1             # K: each cohort is held K months (overlapping)
    ramp_up: str = "drop"               # "drop" or "cash" (see module docstring)
    n_buckets: int = 10                 # for the full bucket table
    start: str | None = None            # first formation month, e.g. "2005-01"
    end: str | None = None              # last formation month
    months_file: str | None = None      # CSV with an `eom` column: keep only those formation months
    drop_size_pct: float = 0.0          # drop the smallest X% of stocks by `me` each month (= size_pct [X, 100])
    # Market-cap percentile range [lo, hi] (0 = smallest stock that month): keep only stocks inside it, e.g.
    # [20, 100] drops the smallest fifth, [0, 50] keeps the smaller half. None or [0, 100] = every stock.
    size_pct: list | None = None
    nw_lags: int = 6                    # Newey-West lags for t-stats
    # How tied scores are ranked: "average" (default) or "min" (ties pushed to the lower
    # percentile, which reproduces pd.qcut as used in last year's Task 7 code)
    tie_method: str = "average"

    def __post_init__(self):
        if self.direction not in ("low", "high"):
            raise ValueError(f"{self.name}: direction must be 'low' or 'high'")
        if self.tail_pct is None and self.long_pct is None and self.short_pct is None:
            self.tail_pct = 10
        if self.tail_pct is not None:
            t = self.tail_pct
            low_end, high_end = [0, t], [100 - t, 100]
            self.long_pct, self.short_pct = ((low_end, high_end) if self.direction == "low"
                                             else (high_end, low_end))
        if self.long_only:
            self.short_pct = None
        checks = {
            "weighting": ("equal", "value"),
            "standardize": ("rank", "zscore", "raw"),
            "ramp_up": ("drop", "cash"),
            "tie_method": ("average", "min"),
        }
        for k, ok in checks.items():
            if getattr(self, k) not in ok:
                raise ValueError(f"{self.name}: {k} must be one of {ok}")
        if self.long_pct is None and self.short_pct is None:
            raise ValueError(f"{self.name}: need at least one of long_pct / short_pct")
        self.holding_months = int(self.holding_months)
        if self.holding_months < 1:
            raise ValueError(f"{self.name}: holding_months must be >= 1")
        if self.drop_size_pct:                      # the older shortcut, kept for existing configs
            if self.size_pct is not None and float(self.size_pct[0]) != float(self.drop_size_pct):
                raise ValueError(f"{self.name}: give size_pct or drop_size_pct, not both")
            self.size_pct = self.size_pct or [float(self.drop_size_pct), 100.0]
            self.drop_size_pct = 0.0
        if self.size_pct is not None:
            lo, hi = (float(x) for x in self.size_pct)
            if not 0 <= lo < hi <= 100:
                raise ValueError(f"{self.name}: size_pct must be [lo, hi] with 0 <= lo < hi <= 100")
            self.size_pct = None if (lo, hi) == (0.0, 100.0) else [lo, hi]
        if not self.signal:
            raise ValueError(f"{self.name}: signal needs at least one column "
                             "(for a strategy_type, call resolve_strategy() with the data's roles first)")


# Strategy types, in the order the dashboard lists them. `signal` names ROLES, not columns: each data
# file's columns are mapped onto roles by config/backtest/columns.json, so one type runs on any file
# that has the columns it needs (last year's predictions file, mfd_60.csv, mfd_120.csv, ...).
STRATEGY_TYPES = {
    "cross_track_mfd": {
        "label": "Cross-track MFD",
        "signal": {"cross_gap": 1.0}, "direction": "low",
        "description": "Gap between the accounting and market tracks' average forecasts, |accounting − market|. "
                       "Long the stocks where the two tracks agree most, short where they disagree most.",
    },
    "accounting_disagreement": {
        "label": "Accounting disagreement",
        "signal": {"accounting_sd": 1.0}, "direction": "low",
        "description": "Spread (SD) of the accounting track's investors' forecasts. Long where those investors "
                       "agree most, short where they disagree most.",
    },
    "market_disagreement": {
        "label": "Market disagreement",
        "signal": {"market_sd": 1.0}, "direction": "low",
        "description": "Spread (SD) of the market track's investors' forecasts. Long where those investors "
                       "agree most, short where they disagree most.",
    },
    "within_track_average": {
        "label": "Accounting + market disagreement (50/50)",
        "signal": {"accounting_sd": 0.5, "market_sd": 0.5}, "direction": "low",
        "description": "Each month, the average of a stock's two within-track disagreement ranks: how much "
                       "investors disagree inside their own track, ignoring the gap between the tracks.",
    },
    "pooled_mfd": {
        "label": "Pooled MFD (all investors)",
        "signal": {"pooled_mfd": 1.0}, "direction": "low",
        "description": "Spread of all investors' forecasts pooled across both tracks, which combines both "
                       "within-track spreads and the gap between the tracks. Computed from the columns above "
                       "when the file doesn't include it.",
    },
    "accounting_prediction": {
        "label": "Accounting prediction (last year's Task 7)",
        "signal": {"accounting_forecast": 1.0}, "direction": "high",
        "description": "The accounting track's predicted return (this year: the average of its investors). "
                       "Long the highest predicted returns, short the lowest.",
    },
    "market_prediction": {
        "label": "Market prediction (last year's Task 7)",
        "signal": {"market_forecast": 1.0}, "direction": "high",
        "description": "The market track's predicted return (this year: the average of its investors). "
                       "Long the highest predicted returns, short the lowest.",
    },
}


def available_types(roles: dict) -> list[str]:
    """Strategy types a data file supports, given its role -> column map."""
    return [k for k, t in STRATEGY_TYPES.items() if all(r in roles for r in t["signal"])]


def resolve_type(strategy_type: str, roles: dict) -> tuple[dict, str]:
    """(signal as {column: weight}, direction) for a strategy type on one data file."""
    if strategy_type not in STRATEGY_TYPES:
        raise ValueError(f"unknown strategy_type '{strategy_type}'; choose from {list(STRATEGY_TYPES)}")
    t = STRATEGY_TYPES[strategy_type]
    missing = [r for r in t["signal"] if r not in roles]
    if missing:
        raise LookupError(f"this data file has no column for {missing}")
    return {roles[r]: w for r, w in t["signal"].items()}, t["direction"]


def resolve_strategy(d: dict, roles: dict) -> dict:
    """Fill `signal` and `direction` of a strategy dict from its `strategy_type`."""
    d = dict(d)
    if d.get("strategy_type"):
        signal, direction = resolve_type(d["strategy_type"], roles)
        if not d.get("signal"):
            d["signal"] = signal
        d.setdefault("direction", direction)
    return d


def expand_strategies(cfg: dict, roles: dict | None = None, columns=None, has_me: bool = True):
    """Merge `defaults` into each strategy, expand any `sweep` (Cartesian product) and resolve strategy
    types against the data file. Returns (strategies, skipped) where skipped = [(name, reason)]: strategies
    the data file can't support are skipped, not errors, so one config runs on any data file."""
    defaults = cfg.get("defaults", {})
    out, skipped = [], []
    for s in cfg.get("strategies", []):
        s = {k: v for k, v in {**defaults, **s}.items() if not k.startswith("_")}
        sweep = s.pop("sweep", None) or {}
        combos = [dict(zip(sweep, c)) for c in itertools.product(*sweep.values())] if sweep else [{}]
        for v in combos:
            d = {**s, **v}
            if v:
                d["name"] = f"{s['name']}__" + "__".join(f"{k}={_fmt(x)}" for k, x in v.items())
            try:
                if d.get("strategy_type"):
                    if roles is None:
                        raise LookupError("strategy_type needs the data file's columns")
                    d = resolve_strategy(d, roles)
                if columns is not None and (gone := [c for c in d.get("signal", {}) if c not in columns]):
                    raise LookupError(f"this data file has no column {gone}")
                if d.get("weighting") == "value" and not has_me:
                    raise LookupError("value weighting needs a market-cap column")
                if not has_me and (d.get("drop_size_pct") or list(d.get("size_pct") or [0, 100]) != [0, 100]):
                    raise LookupError("a market-cap range needs a market-cap column")
            except LookupError as e:
                skipped.append((d["name"], str(e)))
                continue
            out.append(Strategy(**d))
    return out, skipped


def _fmt(x):
    return "-".join(map(str, x)) if isinstance(x, (list, tuple)) else str(x)

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def month_index(dates: pd.Series) -> pd.Series:
    """Month-end dates -> integer month counter (so month arithmetic is just +/-)."""
    return dates.dt.year * 12 + dates.dt.month - 1


def index_to_month(idx) -> pd.DatetimeIndex:
    idx = np.asarray(idx, dtype=int)
    first = pd.to_datetime(pd.DataFrame({"year": idx // 12, "month": idx % 12 + 1, "day": 1}))
    return pd.DatetimeIndex(first + MonthEnd(0))


def _normalize(df: pd.DataFrame, id_col, date_col, ret_col, me_col, regime_col=None) -> pd.DataFrame:
    """Rename the key columns to id / eom / ret / me / regime and add the integer month `fm`.
    Regime labels are cleaned to lower-case text ("Stressed " -> "stressed")."""
    rename = {id_col: "id", date_col: "eom", ret_col: "ret"}
    if me_col:
        rename[me_col] = "me"
    if regime_col:
        rename[regime_col] = "regime"
    clash = [t for s, t in rename.items() if t != s and t in df.columns]     # e.g. a raw `ret` column
    clash += [c for c, given in (("me", me_col), ("regime", regime_col)) if not given and c in df.columns]
    df = df.drop(columns=clash).rename(columns=rename)
    df["eom"] = pd.to_datetime(df["eom"]) + MonthEnd(0)
    df["fm"] = month_index(df["eom"])
    if regime_col:
        df["regime"] = df["regime"].astype("string").str.strip().str.lower().replace("", pd.NA)
    return df


def load_panel(path, id_col="id", date_col="eom", ret_col="actual_excess_return", me_col="me",
               verbose=True):
    """Rows without a next-month return are KEPT: they are part of the formation universe
    (you can't know at formation that a stock will delist); they just contribute no return."""
    df = _normalize(pd.read_csv(path), id_col, date_col, ret_col, me_col)
    if verbose:
        print(f"Loaded {path}: {len(df):,} rows, {df.ret.isna().sum():,} without a next-month return, "
              f"{df.eom.nunique()} formation months ({df.eom.min():%Y-%m} to {df.eom.max():%Y-%m})")
    return df


# --- any data file: column detection, discovery, derived pooled MFD --------------------------------

COLUMNS_FILE = REPO_ROOT / "config" / "backtest" / "columns.json"
DATA_DIR = REPO_ROOT / "data"
DATA_PATTERNS = ("*.csv", "*.csv.gz", "*.parquet")
SKIP_DIRS = {"raw"}     # data/raw/ holds raw inputs (e.g. the JKP monthly panel), not backtest files: not scanned


def load_column_spec(path=COLUMNS_FILE) -> dict:
    return json.loads(Path(path).read_text())


def _read_table(path, header_only=False):
    path = Path(path)
    if path.suffix == ".parquet":
        if header_only:
            import pyarrow.parquet as pq
            return list(pq.read_schema(path).names)
        return pd.read_parquet(path)
    return list(pd.read_csv(path, nrows=0).columns) if header_only else pd.read_csv(path)


def _first(columns, names):
    return next((n for n in names if n in columns), None)


def _can_pool(roles: dict) -> bool:
    return ("accounting_sd" in roles and "market_sd" in roles
            and ("cross_gap" in roles or ("accounting_forecast" in roles and "market_forecast" in roles)))


def detect_columns(columns, spec: dict | None = None, overrides: dict | None = None) -> dict | None:
    """Map a file's header onto what the backtester needs, using config/backtest/columns.json.
    Returns {"columns": {id, date, return, market_cap, regime}, "roles": {role: column}}, or None when the
    file has no id, date or return column. Market cap and regime are optional. `overrides` forces a column
    name (None = the file has none)."""
    spec = spec or load_column_spec()
    columns = list(columns)
    found = {k: _first(columns, spec.get(k, [])) for k in ("id", "date", "return", "market_cap", "regime")}
    for k, v in (overrides or {}).items():
        if v is not None and v not in columns:
            raise KeyError(f"column '{v}' is not in the file")
        found[k] = v
    if not (found["id"] and found["date"] and found["return"]):
        return None
    roles = {r: c for r, names in spec["roles"].items() if (c := _first(columns, names))}
    if "pooled_mfd" not in roles and _can_pool(roles):
        roles["pooled_mfd"] = "pooled_mfd"                      # derived at load, see add_pooled_mfd
    return {"columns": found, "roles": roles}


def add_pooled_mfd(df: pd.DataFrame, roles: dict) -> bool:
    """SD of ALL investors' forecasts pooled across both tracks, from the per-track columns.
    With n investors in each track and population SDs (ddof=0, as src/evaluate_oos.py computes them):
        pooled variance = (sd_acct^2 + sd_mkt^2) / 2 + (gap / 2)^2,   gap = mean_acct - mean_mkt
    (within-track variance averaged over the two tracks + between-track variance). Exact for equal track
    sizes; approximate otherwise."""
    if "pooled_mfd" in df.columns or not _can_pool(roles):
        return False
    if "accounting_forecast" in roles and "market_forecast" in roles:
        gap = df[roles["accounting_forecast"]] - df[roles["market_forecast"]]
    else:
        gap = df[roles["cross_gap"]]
    df["pooled_mfd"] = np.sqrt((df[roles["accounting_sd"]] ** 2 + df[roles["market_sd"]] ** 2) / 2
                               + (gap / 2) ** 2)
    return True


def dataset_name(path, data_dir=DATA_DIR) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(data_dir).resolve()).as_posix()
    except ValueError:
        return path.name


def discover_datasets(data_dir=DATA_DIR, spec: dict | None = None) -> dict:
    """Every file under data/ the backtester can use: it needs id, date and return columns and the
    columns of at least one strategy type. {name: {"path", "columns", "roles", "types"}}, name = the
    file's path inside data/ (its file name for files directly in data/). Hidden folders and data/raw/
    (raw inputs such as the JKP panel) are not scanned."""
    spec = spec or load_column_spec()
    data_dir = Path(data_dir)
    out = {}
    paths = sorted({p for pat in DATA_PATTERNS for p in data_dir.rglob(pat)})
    for p in paths:
        parts = p.relative_to(data_dir).parts
        if any(part.startswith(".") for part in parts) or any(part in SKIP_DIRS for part in parts[:-1]):
            continue
        try:
            det = detect_columns(_read_table(p, header_only=True), spec)
        except Exception:                                       # unreadable file: not a dataset
            continue
        if det and (types := available_types(det["roles"])):
            out[dataset_name(p, data_dir)] = {"path": p, **det, "types": types}
    return out


def load_dataset(path, spec: dict | None = None, overrides: dict | None = None, verbose=True):
    """Load any data file. Returns (panel, info): the panel has id / eom / fm / ret (/ me) plus the
    file's own columns (and pooled_mfd when derived); info has the detected columns, the role -> column
    map, the strategy types available, the columns usable in a custom combination, and size."""
    spec = spec or load_column_spec()
    det = detect_columns(_read_table(path, header_only=True), spec, overrides)
    if det is None:
        raise ValueError(f"{path}: no id, date or return column found; add its column names to {COLUMNS_FILE}")
    c = det["columns"]
    df = _normalize(_read_table(path), c["id"], c["date"], c["return"], c["market_cap"], c.get("regime"))
    derived = ["pooled_mfd"] if add_pooled_mfd(df, det["roles"]) else []
    skip = {"id", "eom", "fm", "ret", "me", "regime", *(v for v in c.values() if v), *spec.get("not_signals", [])}
    signals = [col for col in df.columns if col not in skip and pd.api.types.is_numeric_dtype(df[col])]
    info = {"name": dataset_name(path), "path": str(path), "columns": c, "roles": det["roles"],
            "derived": derived, "types": available_types(det["roles"]), "signals": signals,
            "rows": len(df), "months": int(df.eom.nunique()),
            "first_month": f"{df.eom.min():%Y-%m}", "last_month": f"{df.eom.max():%Y-%m}",
            "regimes": {}, "regime_mixed_months": 0, "regime_unlabeled_months": 0}
    labels = regime_labels(df)
    if labels is not None:
        counts = labels.value_counts()
        info["regimes"] = {k: int(counts[k]) for k in regime_order(counts.index)}
        info["regime_mixed_months"] = int((df.dropna(subset=["regime"]).groupby("fm")["regime"].nunique() > 1).sum())
        info["regime_unlabeled_months"] = int(df.fm.nunique() - len(labels))
    if verbose:
        print(f"Loaded {path}: {len(df):,} rows, {df.ret.isna().sum():,} without a next-month return, "
              f"{info['months']} formation months ({info['first_month']} to {info['last_month']}); "
              f"strategy types: {', '.join(info['types'])}"
              + (f"; regimes: {info['regimes']}" if info["regimes"] else ""))
    return df, info


# --- market regimes (Task 8): one label per formation month ------------------------------------------

REGIME_ORDER = ("calm", "normal", "neutral", "stressed", "stress", "crisis", "recession")


def regime_order(labels) -> list[str]:
    """Display order: known labels first (calm before stressed), then the rest alphabetically."""
    found = [str(x) for x in pd.unique(pd.Series(list(labels), dtype="object").dropna())]
    known = [x for x in REGIME_ORDER if x in found]
    return known + sorted(x for x in found if x not in known)


def regime_labels(panel: pd.DataFrame) -> pd.Series | None:
    """The regime of each formation month (integer month `fm` -> label): the label most of that month's rows
    carry (Task 8's file labels every stock-month by its signal month, so all rows of a month agree)."""
    if "regime" not in panel.columns:
        return None
    sub = panel.dropna(subset=["regime"])
    if sub.empty:
        return None
    return sub.groupby("fm")["regime"].agg(lambda s: s.value_counts().index[0]).astype(str)


def regimes_for(months, labels: pd.Series, timing: str = "signal", axis: str = "return") -> pd.Series:
    """Regime of each month in a result series or chart.
    axis "return": `months` are months in which returns are earned. timing "signal" classifies the return
      earned in month t+1 by the regime of month t, when the portfolio was formed (with K > 1, the most
      recent formation month); timing "return" uses the regime of the return month itself.
    axis "formation": `months` are formation months (rank IC, universe size); "signal" uses that month,
      "return" the month after."""
    shift = {("return", "signal"): -1, ("return", "return"): 0,
             ("formation", "signal"): 0, ("formation", "return"): 1}[(axis, timing)]
    idx = pd.DatetimeIndex(months)
    m = np.asarray(idx.year * 12 + idx.month - 1) + shift
    return pd.Series(labels.reindex(m).to_numpy(), index=idx, dtype="object")


def regime_summary(res, labels: pd.Series, factors: pd.DataFrame | None = None,
                   timing: str = "signal") -> pd.DataFrame:
    """Long - short results by regime, plus (with exactly two regimes) the second minus the first: the
    difference in mean monthly return with a Newey-West t from regressing returns on a regime dummy, and
    the difference in FF6 alpha from the same regression with the six factors added (same loadings in
    both regimes). Means are decimals per month."""
    s, mo = res.strategy, res.monthly
    reg = regimes_for(mo.index, labels, timing)
    order = regime_order(reg.dropna())
    rows = []
    for name in order:
        sel = (reg == name).to_numpy()
        r = mo.loc[sel, "strategy_ret"].dropna()
        n, lags = len(r), max(0, min(s.nw_lags, len(r) - 2))
        row = {"strategy": s.name, "regime": name, "months": n}
        if n >= 3:
            m = perf_metrics(r, lags)
            row.update(mean=m["mean_monthly"], t_nw=m["t_stat_nw"], sd=m["ann_vol"] / np.sqrt(12),
                       sharpe=m["sharpe"], win_rate=m["win_rate"])
        for side in ("long", "short"):
            if f"{side}_ret" in mo:
                row[f"{side}_mean"] = mo.loc[sel, f"{side}_ret"].mean()
        if factors is not None and n >= 24:                 # 7 coefficients: too noisy with fewer months
            ff6 = factor_regressions(r, factors, lags).query("model == 'FF6'")
            if len(ff6):
                row.update(alpha_FF6=ff6.alpha.iloc[0], alpha_FF6_t=ff6.alpha_t_nw.iloc[0])
        rows.append(row)
    if len(order) == 2:
        base, other = order
        keep = reg.isin(order).to_numpy() & mo["strategy_ret"].notna().to_numpy()
        y = mo.loc[keep, "strategy_ret"]
        d = pd.Series((reg[keep] == other).astype(float).to_numpy(), index=y.index, name="d")
        hac = {"cov_type": "HAC", "cov_kwds": {"maxlags": s.nw_lags}}
        fit = sm.OLS(y, sm.add_constant(d)).fit(**hac)
        row = {"strategy": s.name, "regime": f"{other} − {base}", "months": np.nan,
               "mean": fit.params["d"], "t_nw": fit.tvalues["d"]}
        for side in ("long", "short"):
            if f"{side}_ret" in mo:
                row[f"{side}_mean"] = (mo.loc[(reg == other).to_numpy(), f"{side}_ret"].mean()
                                       - mo.loc[(reg == base).to_numpy(), f"{side}_ret"].mean())
        if factors is not None:
            F = factors[FACTOR_MODELS["FF6"]].reindex(y.index)
            ok = F.notna().all(axis=1)
            if ok.sum() > 10:
                fitf = sm.OLS(y[ok], sm.add_constant(pd.concat([d[ok], F[ok]], axis=1))).fit(**hac)
                row.update(alpha_FF6=fitf.params["d"], alpha_FF6_t=fitf.tvalues["d"])
        rows.append(row)
    return pd.DataFrame(rows)


def bucket_means_by_regime(res, labels: pd.Series, timing: str = "signal") -> pd.DataFrame:
    """Mean monthly return of each score bucket within each regime (rows = buckets, columns = regimes)."""
    b = res.buckets.copy()
    b["regime"] = regimes_for(b["month"], labels, timing).to_numpy()
    b = b.dropna(subset=["regime"])
    return (b.pivot_table(index="bucket", columns="regime", values="ret", aggfunc="mean")
            .reindex(columns=regime_order(b["regime"])))


def load_ff_factors(factors_dir) -> pd.DataFrame:
    """FF5 + Momentum, monthly, in DECIMALS, indexed by month-end."""
    d = Path(factors_dir)

    def read(fn, skip):
        raw = pd.read_csv(d / fn, skiprows=skip)
        raw.columns = [c.strip() for c in raw.columns]
        raw = raw.rename(columns={raw.columns[0]: "ym"})
        raw["ym"] = raw["ym"].astype(str).str.strip()
        raw = raw[raw["ym"].str.fullmatch(r"\d{6}")].copy()   # monthly block only
        for c in raw.columns[1:]:
            raw[c] = pd.to_numeric(raw[c], errors="coerce") / 100.0
        raw["month"] = pd.to_datetime(raw["ym"], format="%Y%m") + MonthEnd(0)
        return raw.drop(columns="ym").set_index("month")

    ff5 = read("F-F_Research_Data_5_Factors_2x3.csv", 3)
    mom = read("F-F_Momentum_Factor.csv", 13)
    return ff5.join(mom[["Mom"]], how="inner")


FACTOR_MODELS = {
    "CAPM": ["Mkt-RF"],
    "FF3": ["Mkt-RF", "SMB", "HML"],
    "FF5": ["Mkt-RF", "SMB", "HML", "RMW", "CMA"],
    "FF6": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"],
}

# --------------------------------------------------------------------------------------
# Portfolio construction
# --------------------------------------------------------------------------------------

@dataclass
class Result:
    strategy: Strategy
    monthly: pd.DataFrame     # index = month return is earned
    buckets: pd.DataFrame     # month, bucket, ret, n
    ic: pd.Series             # per formation month: rank IC of score vs next-month return
    universe: pd.DataFrame    # per formation month: stock counts
    meta: dict                # bookkeeping used by sanity_checks()


def size_mask(df: pd.DataFrame, size_pct) -> pd.Series:
    """Rows whose market-cap percentile within their formation month is in (lo, hi] (lo = 0 keeps the smallest
    stock). Percentiles are taken over the rows given, so they are relative to the stocks in the sample."""
    lo, hi = size_pct
    r = df.groupby("fm")["me"].rank(pct=True)
    return (r > lo / 100.0) & (r <= hi / 100.0)


def formation_panel(panel: pd.DataFrame, s: Strategy, base_dir: Path = REPO_ROOT) -> pd.DataFrame:
    """Formation universe for one strategy with its score, percentile and bucket."""
    cols = ["id", "eom", "fm", "ret"] + list(s.signal) + (["me"] if "me" in panel else [])
    missing = [c for c in s.signal if c not in panel.columns]
    if missing:
        raise KeyError(f"{s.name}: signal columns not in data: {missing}")
    df = panel[list(dict.fromkeys(cols))].dropna(subset=list(s.signal))
    if s.start:
        df = df[df.eom >= pd.Timestamp(s.start) + MonthEnd(0)]
    if s.end:
        df = df[df.eom <= pd.Timestamp(s.end) + MonthEnd(0)]
    if s.months_file:
        keep = pd.to_datetime(pd.read_csv(base_dir / s.months_file)["eom"]) + MonthEnd(0)
        df = df[df.eom.isin(set(keep))]
    if s.weighting == "value" and "me" not in df:
        raise ValueError(f"{s.name}: value weighting needs a market-cap column")
    if s.size_pct is not None:
        if "me" not in df:
            raise ValueError(f"{s.name}: a market-cap range needs a market-cap column")
        df = df[size_mask(df, s.size_pct)]

    score = pd.Series(0.0, index=df.index)
    g = df.groupby("fm")
    for col, w in s.signal.items():
        if s.standardize == "rank":
            z = g[col].rank(pct=True)
        elif s.standardize == "zscore":
            z = (df[col] - g[col].transform("mean")) / g[col].transform("std")
        else:
            z = df[col]
        score = score + w * z
    df = df.assign(score=score)
    df["pct"] = df.groupby("fm")["score"].rank(pct=True, method=s.tie_method) * 100
    df["bucket"] = np.clip(np.ceil(df["pct"] * s.n_buckets / 100), 1, s.n_buckets).astype(int)
    return df


def _in_range(pct: pd.Series, rng) -> pd.Series:
    lo, hi = rng
    return ((pct > lo) & (pct <= hi)) if lo > 0 else (pct <= hi)


def _formation_weights(sel: pd.DataFrame, weighting: str) -> pd.DataFrame:
    """Cohort weights fixed at formation (sum to 1 within each formation month)."""
    if weighting == "value":
        sel = sel.dropna(subset=["me"])
        w = sel["me"] / sel.groupby("fm")["me"].transform("sum")
    else:
        w = 1.0 / sel.groupby("fm")["id"].transform("count")
    return pd.DataFrame({"fm": sel.fm.values, "id": sel.id.values, "w": w.values})


def _cohort_returns(w: pd.DataFrame, rets: pd.DataFrame, K: int) -> pd.DataFrame:
    """Return of each cohort (formation month fm) in each of its K holding months rm.
    Stock return earned in month rm = `ret` on that stock's row at formation month rm - 1."""
    parts = []
    for h in range(1, K + 1):
        x = w.assign(src=w.fm + h - 1).merge(rets, on=["id", "src"], how="inner")
        x["rm"] = x.fm + h
        parts.append(x)
    x = pd.concat(parts, ignore_index=True)
    x["wr"] = x.w * x.ret
    g = x.groupby(["fm", "rm"])
    return pd.DataFrame({"ret": g.wr.sum() / g.w.sum(), "n": g.size(), "w_used": g.w.sum()}).reset_index()


def _combine(cr: pd.DataFrame, K: int, ramp_up: str):
    g = cr.groupby("rm")["ret"]
    r = g.sum() / K if ramp_up == "cash" else g.mean()
    return r, g.size()


def _book(w: pd.DataFrame, K: int, ramp_up: str) -> pd.DataFrame:
    """Aggregate holdings in each return month rm: the live cohorts' formation weights."""
    book = pd.concat([w.assign(rm=w.fm + h) for h in range(1, K + 1)], ignore_index=True)
    if ramp_up == "cash":
        book["w"] = book.w / K
    else:
        book["w"] = book.w / book.groupby("rm")["fm"].transform("nunique")
    return book.groupby(["rm", "id"], as_index=False)["w"].sum()


def _turnover(book: pd.DataFrame) -> pd.Series:
    """One-sided turnover of the aggregate book: 0.5 * sum |w_t - w_{t-1}| (ignores drift)."""
    w = book.pivot_table(index="rm", columns="id", values="w", fill_value=0.0)
    return 0.5 * w.diff().abs().sum(axis=1).iloc[1:]


def run_strategy(panel: pd.DataFrame, s: Strategy, base_dir: Path = REPO_ROOT) -> Result:
    K = s.holding_months
    rets = panel.loc[panel.ret.notna(), ["id", "fm", "ret"]].rename(columns={"fm": "src"})
    df = formation_panel(panel, s, base_dir)

    legs = {side: _in_range(df.pct, rng) for side, rng in (("long", s.long_pct), ("short", s.short_pct))
            if rng is not None}
    cols, books, cohort_tables = {}, {}, {}
    n_cohorts = None
    for side, mask in legs.items():
        w = _formation_weights(df[mask], s.weighting)
        cr = _cohort_returns(w, rets, K)
        r, n_live = _combine(cr, K, s.ramp_up)
        book = _book(w, K, s.ramp_up)
        cols[f"{side}_ret"] = r
        cols[f"n_{side}"] = book[book.w > 0].groupby("rm").size()
        cols[f"turnover_{side}"] = _turnover(book)
        books[side], cohort_tables[side] = book, cr
        n_cohorts = n_live if n_cohorts is None else n_cohorts
    monthly = pd.DataFrame(cols)
    monthly["n_cohorts"] = n_cohorts
    monthly = monthly[monthly[[c for c in monthly if c.endswith("_ret")]].notna().any(axis=1)]
    # the track record ends one month after the last formation month (no tail of winding-down cohorts)
    last_return_month = int(df.fm.max()) + 1
    monthly = monthly[monthly.index <= last_return_month]

    # ramp-up: drop months before all K cohorts are live
    dropped = 0
    if s.ramp_up == "drop" and K > 1 and (monthly.n_cohorts >= K).any():
        first_full = monthly.index[monthly.n_cohorts >= K].min()
        dropped = int((monthly.index < first_full).sum())
        monthly = monthly[monthly.index >= first_full]

    if "long_ret" in monthly and "short_ret" in monthly:
        monthly["ls_ret"] = monthly["long_ret"] - monthly["short_ret"]
        monthly["strategy_ret"] = monthly["ls_ret"]
    elif "long_ret" in monthly:
        monthly["strategy_ret"] = monthly["long_ret"]
    else:
        monthly["strategy_ret"] = -monthly["short_ret"]

    bucket_rows = []
    for b in range(1, s.n_buckets + 1):
        w = _formation_weights(df[df.bucket == b], s.weighting)
        cr = _cohort_returns(w, rets, K)
        r, _ = _combine(cr, K, s.ramp_up)
        n = cr.groupby("rm")["n"].mean()
        bucket_rows.append(pd.DataFrame({"rm": r.index, "bucket": b, "ret": r.values,
                                         "n": n.reindex(r.index).values}))
    buckets = pd.concat(bucket_rows, ignore_index=True)
    buckets = buckets[buckets.rm.isin(monthly.index)]

    # diagnostics
    has_ret = df[df.ret.notna()]
    ic = has_ret.groupby("fm")[["score", "ret"]].apply(lambda g: g["score"].corr(g["ret"], method="spearman"))
    universe = pd.DataFrame({"n_stocks": df.groupby("fm").size(),
                             "n_with_return": has_ret.groupby("fm").size()})
    for side, mask in legs.items():
        universe[f"n_{side}"] = df[mask].groupby("fm").size()
    universe = universe.fillna(0)

    meta = {"min_holding_lag": min(int((ct.rm - ct.fm).min()) for ct in cohort_tables.values()),
            "max_holding_lag": max(int((ct.rm - ct.fm).max()) for ct in cohort_tables.values()),
            "warmup_months_dropped": dropped,
            "n_formation_months": int(df.fm.nunique()),
            "last_formation_month": index_to_month([int(df.fm.max())])[0],
            "book_weight_sums": {side: b.groupby("rm").w.sum() for side, b in books.items()}}

    # integer months -> month-end dates
    monthly.index = index_to_month(monthly.index)
    monthly.index.name = "month"
    buckets["month"] = index_to_month(buckets.pop("rm"))
    ic.index = index_to_month(ic.index)
    universe.index = index_to_month(universe.index)
    universe.index.name = "formation_month"
    for side, sums in meta["book_weight_sums"].items():
        sums.index = index_to_month(sums.index)
    return Result(s, monthly, buckets[["month", "bucket", "ret", "n"]], ic, universe, meta)

# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def _nw_t(x: pd.Series, lags: int) -> float:
    res = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.tvalues[0])


def perf_metrics(r: pd.Series, nw_lags=6) -> dict:
    r = r.dropna()
    n = len(r)
    mu, sd = r.mean(), r.std(ddof=1)
    wealth = (1 + r).cumprod()
    dd = wealth / wealth.cummax() - 1
    downside = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    cagr = wealth.iloc[-1] ** (12 / n) - 1 if wealth.iloc[-1] > 0 else np.nan
    max_dd = dd.min()
    return {
        "n_months": n,
        "mean_monthly": mu,
        "t_stat": mu / (sd / np.sqrt(n)),
        "t_stat_nw": _nw_t(r, nw_lags),
        "ann_return": mu * 12,
        "cagr": cagr,
        "ann_vol": sd * np.sqrt(12),
        "sharpe": mu / sd * np.sqrt(12) if sd > 0 else np.nan,
        "sortino": mu * 12 / (downside * np.sqrt(12)) if downside > 0 else np.nan,
        "max_drawdown": max_dd,
        "calmar": cagr / abs(max_dd) if max_dd < 0 else np.nan,
        "win_rate": (r > 0).mean(),
        "best_month": r.max(),
        "worst_month": r.min(),
        "skew": r.skew(),
        "excess_kurtosis": r.kurt(),
    }


def factor_regressions(r: pd.Series, factors: pd.DataFrame, nw_lags=6) -> pd.DataFrame:
    """Regress strategy returns on factors of the SAME month (series is indexed by return month)."""
    y = r.dropna()
    rows = []
    for model, cols in FACTOR_MODELS.items():
        X = factors[cols].reindex(y.index)
        ok = X.notna().all(axis=1)
        if ok.sum() <= len(cols) + 2:
            continue
        res = sm.OLS(y[ok], sm.add_constant(X[ok])).fit(cov_type="HAC", cov_kwds={"maxlags": nw_lags})
        row = {"model": model, "n": int(res.nobs), "alpha": res.params["const"],
               "alpha_t_nw": res.tvalues["const"], "r2": res.rsquared}
        for c in cols:
            row[f"beta_{c}"] = res.params[c]
            row[f"t_{c}"] = res.tvalues[c]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(res: Result, factors: pd.DataFrame | None) -> tuple[dict, pd.DataFrame | None]:
    s, monthly, buckets = res.strategy, res.monthly, res.buckets
    m = perf_metrics(monthly["strategy_ret"], s.nw_lags)
    for side in ("long", "short"):
        if f"{side}_ret" in monthly:
            m[f"{side}_mean_monthly"] = monthly[f"{side}_ret"].mean()
            m[f"avg_n_{side}"] = monthly[f"n_{side}"].mean()
            m[f"avg_turnover_{side}"] = monthly[f"turnover_{side}"].mean()
    bmeans = buckets.groupby("bucket")["ret"].mean()
    m["bucket_monotonicity"] = pd.Series(bmeans.index).corr(pd.Series(bmeans.values), method="spearman")
    m["bucket_low_minus_high"] = bmeans.iloc[0] - bmeans.iloc[-1]
    ic = res.ic.dropna()
    m["mean_rank_ic"] = ic.mean()
    m["rank_ic_t"] = ic.mean() / (ic.std() / np.sqrt(len(ic))) if len(ic) > 1 else np.nan

    fr = factor_regressions(monthly["strategy_ret"], factors, s.nw_lags) if factors is not None else None
    if fr is not None and len(fr):
        for _, row in fr.iterrows():
            m[f"alpha_{row.model}"] = row.alpha
            m[f"alpha_{row.model}_t"] = row.alpha_t_nw
        fr.insert(0, "strategy", s.name)

    head = {"strategy": s.name, "strategy_type": s.strategy_type or "custom", "direction": s.direction,
            "signal": json.dumps(s.signal), "standardize": s.standardize,
            "long_pct": _fmt(s.long_pct) if s.long_pct else "", "short_pct": _fmt(s.short_pct) if s.short_pct else "",
            "weighting": s.weighting, "holding_months": s.holding_months, "ramp_up": s.ramp_up}
    return {**head, **m}, fr


# --------------------------------------------------------------------------------------
# Fama-MacBeth regressions
# --------------------------------------------------------------------------------------

def fm_variable(name: str, roles: dict, columns) -> dict:
    """A Fama-MacBeth variable as {column: weight}. `name` is a strategy type (its score, e.g.
    "within_track_average" = the 50/50 rank average), a role ("accounting_forecast"), a column of the file,
    or "size" (market cap at formation)."""
    columns = set(columns)
    if name == "size":
        if "me" not in columns:
            raise LookupError("size needs a market-cap column")
        return {"me": 1.0}
    if name in STRATEGY_TYPES:
        return resolve_type(name, roles)[0]
    if name in roles:
        return {roles[name]: 1.0}
    if name in columns:
        return {name: 1.0}
    raise LookupError(f"no column for '{name}' in this data file")


def fama_macbeth(panel: pd.DataFrame, variables: dict, size_pct=None, start=None, end=None, nw_lags: int = 6,
                 min_stocks: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fama-MacBeth (1973) regressions of next-month excess returns on cross-sectional percentile ranks.

    variables: {name: {column: weight}} (see fm_variable). In every formation month, each variable is the
    percentile rank (0-1] of its score among that month's stocks (for several columns: the weighted sum of
    their ranks, ranked again), and next-month returns are regressed on an intercept and these ranks by OLS.
    The monthly slopes are averaged and tested with Newey-West t-statistics, so a slope is the average
    monthly return gap between the top- and bottom-ranked stock with the other variables held fixed.
    size_pct: [lo, hi] keeps only stocks whose market-cap percentile that month is in (lo, hi].
    Returns (table, slopes): one row per variable; one row per return month (slopes, intercept, n, r2)."""
    names = list(variables)
    sized = size_pct is not None and list(size_pct) != [0, 100]
    cols = sorted({c for sig in variables.values() for c in sig} | ({"me"} if sized else set()))
    df = panel.loc[panel.ret.notna(), ["fm", "eom", "ret", *cols]].dropna(subset=cols)
    if start:
        df = df[df.eom >= pd.Timestamp(start) + MonthEnd(0)]
    if end:
        df = df[df.eom <= pd.Timestamp(end) + MonthEnd(0)]
    if sized:
        df = df[size_mask(df, size_pct)]
    g = df.groupby("fm")
    X = pd.DataFrame(index=df.index)
    for name, sig in variables.items():
        if len(sig) == 1:
            X[name] = g[next(iter(sig))].rank(pct=True)
        else:
            score = sum(w * g[c].rank(pct=True) for c, w in sig.items())
            X[name] = score.groupby(df.fm).rank(pct=True)
    rows = []
    for fm, idx in g.groups.items():
        if len(idx) < max(min_stocks, len(names) + 2):
            continue
        A = np.column_stack([np.ones(len(idx)), X.loc[idx, names].to_numpy(dtype=float)])
        y = df.loc[idx, "ret"].to_numpy(dtype=float)
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
        resid = y - A @ beta
        rows.append({"fm": fm, "n": len(idx), "r2": 1 - resid.var() / y.var() if y.var() > 0 else np.nan,
                     "intercept": beta[0], **dict(zip(names, beta[1:]))})
    if not rows:
        raise ValueError("no month has enough stocks for a Fama-MacBeth regression")
    slopes = pd.DataFrame(rows).set_index("fm").sort_index()
    slopes.index = index_to_month(slopes.index.to_numpy() + 1)        # the month the return is earned
    slopes.index.name = "month"
    table = pd.DataFrame([{"variable": v, "slope": slopes[v].mean(), "t_nw": _nw_t(slopes[v], nw_lags),
                           "months": len(slopes), "avg_stocks": slopes["n"].mean(), "avg_r2": slopes["r2"].mean()}
                          for v in names])
    return table, slopes


def run_fama_macbeth(panel: pd.DataFrame, roles: dict, fm_cfg: dict, verbose: bool = True):
    """A config's `fama_macbeth` block: every model on every market-cap range in `size_pct`. Models whose
    variables the data file lacks are skipped. Returns (table, monthly slopes), or (None, None)."""
    tables, slopes = [], []
    for model in fm_cfg["models"]:
        try:
            variables = {v: fm_variable(v, roles, panel.columns) for v in model["variables"]}
        except LookupError as e:
            print(f"  skipped Fama-MacBeth model {model['name']}: {e}")
            continue
        for u in fm_cfg.get("size_pct", [[0, 100]]):
            if list(u) != [0, 100] and "me" not in panel:
                print(f"  skipped Fama-MacBeth model {model['name']}, size {_fmt(u)}: no market-cap column")
                continue
            tbl, sl = fama_macbeth(panel, variables, size_pct=u, start=fm_cfg.get("start"),
                                   end=fm_cfg.get("end"), nw_lags=fm_cfg.get("nw_lags", 6))
            tables.append(tbl.assign(model=model["name"], size_pct=_fmt(u)))
            slopes.append(sl.reset_index().melt(id_vars=["month", "n", "r2"], var_name="variable",
                                                value_name="slope").assign(model=model["name"], size_pct=_fmt(u)))
            if verbose:
                print(f"  FM {model['name']:<26} size {_fmt(u):<7}" + "".join(
                    f"  {r.variable} {r.slope * 100:+.2f}% (t={r.t_nw:.2f})" for r in tbl.itertuples()))
    if not tables:
        return None, None
    cols = ["model", "size_pct", "variable", "slope", "t_nw", "months", "avg_stocks", "avg_r2"]
    return pd.concat(tables, ignore_index=True)[cols], pd.concat(slopes, ignore_index=True)


def sanity_checks(res: Result) -> list[dict]:
    """Quick checks that the engine did what the settings asked. Each: check, ok, detail."""
    s, u, meta, mo = res.strategy, res.universe, res.meta, res.monthly
    out = []

    def add(name, ok, detail):
        out.append({"check": name, "ok": bool(ok), "detail": detail})

    add("No look-ahead", meta["min_holding_lag"] >= 1,
        f"every return is earned 1-{meta['max_holding_lag']} months after the portfolio is formed")
    add("Holding period", meta["max_holding_lag"] == s.holding_months,
        f"longest hold {meta['max_holding_lag']} months (setting: {s.holding_months})")
    for side, rng in (("long", s.long_pct), ("short", s.short_pct)):
        if rng is None:
            continue
        want = rng[1] - rng[0]
        got = (u[f"n_{side}"] / u["n_stocks"]).mean() * 100
        add(f"{side.title()} leg size", abs(got - want) < max(1.0, 0.1 * want),
            f"{got:.2f}% of stocks on average (setting: {want:g}%)")
        sums = meta["book_weight_sums"][side]
        target = (mo["n_cohorts"] / s.holding_months) if s.ramp_up == "cash" else pd.Series(1.0, index=mo.index)
        err = (sums.reindex(mo.index) - target).abs().max()
        add(f"{side.title()} weights", err < 1e-9,
            f"book weights sum to {'1' if s.ramp_up == 'drop' else 'live cohorts / K'} every month "
            f"(max error {err:.1e})")
    full = (mo["n_cohorts"] >= s.holding_months).mean() * 100
    add("Cohorts live", s.ramp_up == "cash" or full == 100,
        f"{full:.0f}% of months have all {s.holding_months} cohorts; "
        f"{meta['warmup_months_dropped']} ramp-up months dropped")
    last = meta["last_formation_month"] + MonthEnd(1)
    add("Return window", mo.index.max() <= last,
        f"returns run {mo.index.min():%Y-%m} to {mo.index.max():%Y-%m}; last formation month "
        f"{meta['last_formation_month']:%Y-%m}")
    cov = (u["n_with_return"] / u["n_stocks"]).mean() * 100
    add("Return coverage", cov > 95, f"{cov:.1f}% of formation stocks have a next-month return")
    # two separate code paths should agree: the end buckets vs the long/short legs
    tail, n = 100 / s.n_buckets, s.n_buckets
    ends = {(0, tail): 1, (100 - tail, 100): n}
    lo_b = ends.get(tuple(s.long_pct)) if s.long_pct else None
    sh_b = ends.get(tuple(s.short_pct)) if s.short_pct else None
    if lo_b and sh_b and lo_b != sh_b and "ls_ret" in mo:
        b = res.buckets.pivot(index="month", columns="bucket", values="ret")
        diff = ((b[lo_b] - b[sh_b]) - mo["ls_ret"]).abs().max()
        add("Buckets match legs", diff < 1e-9, f"bucket {lo_b} - bucket {sh_b} equals long - short "
            f"(max difference {diff:.1e})")
    return out

# --------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------

def run_config(config_path, out_root="results/backtest", plot=True, data=None):
    """Run every strategy in a config. `data` (a path) runs the same config on another data file; results
    then go to results/backtest/<config name>__<file name>/ so runs on different files don't overwrite."""
    config_path = Path(config_path)
    base = REPO_ROOT                                     # config paths are relative to the repo root
    cfg = json.loads(config_path.read_text())

    data_cfg = cfg.get("data", {})
    path = Path(data) if data else Path(data_cfg["path"])
    path = path if path.is_absolute() else base / path
    keys = {"id_col": "id", "date_col": "date", "ret_col": "return", "me_col": "market_cap"}
    overrides = {} if data else {k2: data_cfg[k] for k, k2 in keys.items() if k in data_cfg}
    panel, info = load_dataset(path, overrides=overrides)
    strategies, skipped = expand_strategies(cfg, info["roles"], set(panel.columns), "me" in panel)
    for name, why in skipped:
        print(f"  skipped {name}: {why}")
    fm_cfg = cfg.get("fama_macbeth")                     # optional block of Fama-MacBeth models
    if not strategies and not fm_cfg:
        raise SystemExit(f"No strategy in {config_path} can run on {path.name}.")
    factors = load_ff_factors(base / cfg["factors_dir"]) if cfg.get("factors_dir") else None

    out = base / out_root / (cfg["name"] + (f"__{path.name.split('.')[0]}" if data else ""))
    out.mkdir(parents=True, exist_ok=True)
    labels = regime_labels(panel)                        # None unless the file has a regime column
    timing = cfg.get("regime_timing", "signal")
    summaries, monthly_all, bucket_all, fr_all, regime_all = [], [], [], [], []
    for s in strategies:
        res = run_strategy(panel, s, base)
        summ, fr = summarize(res, factors)
        failed = [c["check"] for c in sanity_checks(res) if not c["ok"]]
        summaries.append(summ)
        monthly_all.append(res.monthly.reset_index().assign(strategy=s.name))
        bucket_all.append(res.buckets.assign(strategy=s.name))
        if fr is not None:
            fr_all.append(fr)
        print(f"  {s.name:<55} mean {summ['mean_monthly']*100:6.2f}%/mo  t(NW)={summ['t_stat_nw']:5.2f}  "
              f"Sharpe {summ['sharpe']:5.2f}  MaxDD {summ['max_drawdown']*100:6.1f}%"
              + (f"  FF6 a={summ['alpha_FF6']*100:5.2f}% (t={summ['alpha_FF6_t']:.2f})" if "alpha_FF6" in summ else "")
              + (f"  CHECKS FAILED: {failed}" if failed else ""))
        if labels is not None:
            rs = regime_summary(res, labels, factors, timing)
            regime_all.append(rs)
            diff = rs[rs.regime.str.contains(" − ")]
            if len(diff):
                print(f"  {'':<55} {diff.regime.iloc[0]}: {diff['mean'].iloc[0]*100:+.2f}%/mo "
                      f"(t={diff.t_nw.iloc[0]:.2f})")
    if regime_all:
        pd.concat(regime_all).to_csv(out / "regime_summary.csv", index=False)

    summary = pd.DataFrame(summaries)
    if strategies:
        summary.to_csv(out / "summary.csv", index=False)
        pd.concat(monthly_all).to_csv(out / "monthly_returns.csv", index=False)
        bucket_tbl = pd.concat(bucket_all)
        bucket_tbl.to_csv(out / "bucket_returns_monthly.csv", index=False)
        (bucket_tbl.groupby(["strategy", "bucket"])["ret"].mean().unstack("bucket")
            .to_csv(out / "bucket_means.csv"))
        if fr_all:
            pd.concat(fr_all).to_csv(out / "factor_regressions.csv", index=False)
    if fm_cfg:
        fm_table, fm_slopes = run_fama_macbeth(panel, info["roles"], fm_cfg)
        if fm_table is not None:
            fm_table.to_csv(out / "fama_macbeth.csv", index=False)
            fm_slopes.to_csv(out / "fama_macbeth_monthly_slopes.csv", index=False)
    (out / "config_used.json").write_text(json.dumps(
        {**cfg, "data_used": {k: v for k, v in info.items() if k != "path"},
         "expanded_strategies": [asdict(s) for s in strategies],
         "skipped": [{"name": n, "reason": r} for n, r in skipped]}, indent=2))
    if plot and strategies:
        _plot_cumulative(pd.concat(monthly_all), out / "cumulative_returns.png")
    print(f"Wrote results to {out}")
    return summary


def _plot_cumulative(monthly_all, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, g in monthly_all.groupby("strategy", sort=False):
        g = g.sort_values("month")
        ax.plot(pd.to_datetime(g.month), (1 + g.strategy_ret.fillna(0)).cumprod(), label=name, lw=1.3)
    ax.axhline(1, color="gray", lw=0.8, ls="--")
    ax.set_title("Growth of $1 (month the return is earned)")
    ax.set_ylabel("Cumulative wealth")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Disagreement portfolio-sort backtester (Task 7)")
    parser.add_argument("configs", nargs="*", type=Path, help="Config files, e.g. config/backtest/baseline.json")
    parser.add_argument("--out", default="results/backtest", help="Output folder, relative to the repo root")
    parser.add_argument("--no-plot", action="store_true", help="Skip the cumulative-return PNG")
    parser.add_argument("--data", help="Run the configs on this data file instead of the one they name")
    parser.add_argument("--list-data", action="store_true",
                        help="List the data files in data/ and the strategy types each supports, then stop")
    args = parser.parse_args()
    if args.list_data:
        for name, d in discover_datasets().items():
            print(f"{name}: {', '.join(d['types'])}")
        return
    if not args.configs:
        parser.error("give at least one config file (or --list-data)")
    for c in args.configs:
        print(f"\n=== {c} ===")
        run_config(c, args.out, plot=not args.no_plot, data=args.data)


if __name__ == "__main__":
    main()
