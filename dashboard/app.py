"""Research dashboard for the Task 7 disagreement backtester. From the repository root:

    streamlit run dashboard/app.py

Data files are found automatically: every CSV or Parquet file in data/ with an id, a formation month, a
next-month return and the columns of at least one strategy type. Column names are matched through
config/backtest/columns.json, so a file with differently named columns only needs an entry there.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

DASH = Path(__file__).resolve().parent
REPO_ROOT = DASH.parent
sys.path[:0] = [str(REPO_ROOT), str(DASH), str(REPO_ROOT / "tests")]
from src import backtester as bt   # noqa: E402
import ui_charts as uc             # noqa: E402
import ui_tables as ut             # noqa: E402

st.set_page_config(page_title="Disagreement Portfolio Sorts", layout="wide")

SPEC = bt.load_column_spec()
DATASETS = bt.discover_datasets(spec=SPEC)        # re-scanned on every rerun, so a new file shows up on refresh
if not DATASETS:
    st.error("No usable data file in data/. Copy mfd_60.csv from $SML_OUTPUT_DIR on NVwulf into data/. A file is "
             "used when it has an id, a formation month, a next-month return and the columns of at least one "
             "strategy type (column names: config/backtest/columns.json).")
    st.stop()
MODE = "dark" if (getattr(st.context, "theme", None) and st.context.theme.type == "dark") else "light"
T = uc.TOKENS[MODE]
MAX_RUNS = 8
EXPORT_DIR = REPO_ROOT / "results" / "backtest" / "ui_runs"
CUSTOM = "custom"
TYPE_LABELS = {**{k: t["label"] for k, t in bt.STRATEGY_TYPES.items()}, CUSTOM: "Custom combination"}
KEY_LABELS = {"id": "Stock id", "date": "Formation month", "return": "Next-month return", "market_cap": "Market cap",
              "regime": "Market regime"}
TIMING = {"signal month": "signal", "return month": "return"}
ROLE_LABELS = {"cross_gap": "Cross-track gap", "accounting_sd": "Accounting disagreement (SD)",
               "market_sd": "Market disagreement (SD)", "pooled_mfd": "Pooled MFD",
               "accounting_forecast": "Accounting forecast", "market_forecast": "Market forecast"}

# --------------------------------------------------------------------------------------
# Data + engine (cached)
# --------------------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading data…", max_entries=8)
def _load(path: str, mtime: float):
    return bt.load_dataset(path, spec=SPEC, verbose=False)


def mtime(name: str) -> float:
    return DATASETS[name]["path"].stat().st_mtime


def data(name: str):
    """(panel, info) for a data file in data/; reloads when the file changes on disk."""
    return _load(str(DATASETS[name]["path"]), mtime(name))


@st.cache_data(show_spinner=False)
def load_factors() -> pd.DataFrame:
    return bt.load_ff_factors(REPO_ROOT / "config/factors")


def label(col: str) -> str:
    return SPEC.get("labels", {}).get(col, col)


@st.cache_data(show_spinner="Running backtest…", max_entries=64)
def run(name: str, file_mtime: float, strat_json: str):
    s = bt.Strategy(**json.loads(strat_json))
    panel, F = data(name)[0], load_factors()
    res = bt.run_strategy(panel, s, REPO_ROOT)
    summ, fr = bt.summarize(res, F)
    chars_bucket, chars_leg = ut.characteristics(bt.formation_panel(panel, s, REPO_ROOT), s)
    tables = {
        "summary": ut.summary_table(res.monthly, s, F, s.nw_lags),
        "deciles": ut.decile_table(res.buckets, chars_bucket, F, s.nw_lags, s.direction),
        "chars_leg": chars_leg,
        "subperiods": ut.subperiod_table(res.monthly["strategy_ret"], F, s.nw_lags),
        "ic": ut.ic_table(res.ic),
    }
    return res, summ, fr, bt.sanity_checks(res), tables


@st.cache_data(show_spinner=False, max_entries=64)
def factor_table(name: str, file_mtime: float, strat_json: str, series: str):
    res = run(name, file_mtime, strat_json)[0]
    return ut.factor_table(res.monthly[series], load_factors(), res.strategy.nw_lags)


@st.cache_data(show_spinner=False)
def regime_labels(name: str, file_mtime: float):
    """The regime of each formation month, or None when the file has no regime column."""
    return bt.regime_labels(data(name)[0])


@st.cache_data(show_spinner=False, max_entries=64)
def regime_table(name: str, file_mtime: float, strat_json: str, timing: str):
    res = run(name, file_mtime, strat_json)[0]
    return bt.regime_summary(res, regime_labels(name, file_mtime), load_factors(), timing)


@st.cache_data(show_spinner="Running the size splits…", max_entries=32)
def size_table(name: str, file_mtime: float, strat_json: str) -> pd.DataFrame:
    """The current strategy on fixed market-cap percentile ranges (SIZE_SPLITS), long − short."""
    panel, F = data(name)[0], load_factors()
    base = json.loads(strat_json)
    rows = []
    for (lo, hi), lab in SIZE_SPLITS.items():
        s = bt.Strategy(**{**base, "size_pct": [lo, hi], "drop_size_pct": 0.0})
        summ = bt.summarize(bt.run_strategy(panel, s, REPO_ROOT), F)[0]
        rows.append({"Stocks": lab, "Market-cap percentiles": f"{lo}–{hi}", "Mean": summ["mean_monthly"],
                     "t (NW)": summ["t_stat_nw"], "Sharpe": summ["sharpe"], "FF6 α": summ.get("alpha_FF6", np.nan),
                     "α t": summ.get("alpha_FF6_t", np.nan), "Stocks per leg": summ.get("avg_n_long", np.nan)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Running Fama-MacBeth regressions…", max_entries=32)
def fm_results(name: str, file_mtime: float, variables: tuple, size_pct: tuple | None, start, end, nw: int):
    panel, info = data(name)
    V = {v: bt.fm_variable(v, info["roles"], panel.columns) for v in variables}
    return bt.fama_macbeth(panel, V, size_pct=list(size_pct) if size_pct else None, start=start, end=end,
                           nw_lags=nw)


@st.cache_data(show_spinner="Running engine tests (about 30 seconds)…")
def engine_tests():
    import test_backtester
    return test_backtester.run_all()

# --------------------------------------------------------------------------------------
# Settings state. st.session_state.cfg is the source of truth; widgets take their starting value from it
# and a key with a version number, which is bumped when the data file or strategy changes to recreate them.
# --------------------------------------------------------------------------------------

DEFAULTS = dict(weights={}, standardize="rank", long_rng=(0, 10), short_rng=(90, 100), use_short=True,
                direction="low", weighting="equal", hold=1, ramp="drop", period=None, size_rng=(0, 100), tie="average",
                nbuckets=10, nw=6)
# Market-cap percentile ranges for the size table in the Robustness tab (0 = smallest stock that month)
SIZE_SPLITS = {(0, 100): "All stocks", (20, 100): "Without the smallest 20%", (50, 100): "Larger half",
               (0, 50): "Smaller half"}
FM_SIZE_LABEL = "Company size (market cap)"


def months_of(name):
    return [m.strftime("%Y-%m") for m in sorted(data(name)[0].eom.unique())]


def preferred_type(types):
    return "cross_track_mfd" if "cross_track_mfd" in types else types[0]


def mirror(rng):
    return (100 - rng[1], 100 - rng[0])


def apply_type(cfg, new_type, info):
    """Switch strategy; the legs flip to the new strategy's direction, keeping their widths."""
    if new_type == CUSTOM:
        if cfg.get("stype") not in (None, CUSTOM):          # start from the strategy you were on
            cfg["weights"] = dict(bt.resolve_type(cfg["stype"], info["roles"])[0])
        elif not any(c in info["signals"] for c in cfg["weights"]):
            cfg["weights"] = {info["signals"][0]: 1.0}
        new_dir = cfg["direction"]
    else:
        new_dir = bt.resolve_type(new_type, info["roles"])[1]
    if new_dir != cfg["direction"]:
        cfg["long_rng"], cfg["short_rng"] = mirror(cfg["long_rng"]), mirror(cfg["short_rng"])
    cfg.update(stype=new_type, direction=new_dir)


def apply_data(cfg, name):
    panel, info = data(name)
    ms = months_of(name)
    cfg.update(data=name, period=(ms[0], ms[-1]))
    if "me" not in panel:
        cfg.update(weighting="equal", size_rng=(0, 100))
    kept = {c: w for c, w in cfg["weights"].items() if c in info["signals"]}
    if cfg.get("stype") == CUSTOM and kept:                 # keep the columns this file also has
        cfg["weights"] = kept
    elif cfg.get("stype") not in info["types"]:             # otherwise start from the file's main strategy
        apply_type(cfg, preferred_type(info["types"]), info)


def changed():
    st.session_state.v += 1
    st.session_state.pending_run = True


def on_data_pick():
    cfg = st.session_state.cfg
    apply_data(cfg, st.session_state.data_pick)
    st.session_state.type_pick = cfg["stype"]
    changed()


def on_type_pick():
    cfg = st.session_state.cfg
    apply_type(cfg, st.session_state.type_pick, data(cfg["data"])[1])
    changed()


if "cfg" not in st.session_state or st.session_state.cfg.get("data") not in DATASETS:
    # open the file with the most strategy types, preferring one with regimes (e.g. Task 8's mfd_60_with_regimes)
    first = sorted(DATASETS, key=lambda n: (-len(DATASETS[n]["types"]), DATASETS[n]["columns"].get("regime") is None,
                                            n))[0]
    cfg0 = {**DEFAULTS, "stype": None}
    apply_data(cfg0, first)
    st.session_state.update(cfg=cfg0, v=st.session_state.get("v", 0) + 1, runs=st.session_state.get("runs", []),
                            active=None, pending_run=True, data_pick=first, type_pick=cfg0["stype"])


def build_strategy(cfg: dict) -> dict:
    info = data(cfg["data"])[1]
    if cfg["stype"] == CUSTOM:
        signal, stype = {c: float(w) for c, w in cfg["weights"].items() if w}, None
    else:
        signal, stype = bt.resolve_type(cfg["stype"], info["roles"])[0], cfg["stype"]
    long_rng, short_rng = list(cfg["long_rng"]), (list(cfg["short_rng"]) if cfg["use_short"] else None)
    mid = lambda r: (r[0] + r[1]) / 2                       # noqa: E731
    direction = "low" if mid(long_rng) <= (mid(short_rng) if short_rng else 50) else "high"
    start, end = cfg["period"]
    return asdict(bt.Strategy(
        name="ui", signal=signal, strategy_type=stype, direction=direction, standardize=cfg["standardize"],
        long_pct=long_rng, short_pct=short_rng, weighting=cfg["weighting"], holding_months=cfg["hold"],
        ramp_up=cfg["ramp"], n_buckets=cfg["nbuckets"], start=start, end=end,
        size_pct=list(cfg.get("size_rng", (0, 100))), nw_lags=cfg["nw"], tie_method=cfg["tie"]))

# --------------------------------------------------------------------------------------
# Sidebar: specification
# --------------------------------------------------------------------------------------

with st.sidebar:
    st.markdown("#### Specification")
    st.selectbox("Data file", list(DATASETS), key="data_pick", on_change=on_data_pick,
                 help="Every usable CSV or Parquet file in data/. Columns are matched through "
                      "config/backtest/columns.json.")
    cfg, v = st.session_state.cfg, st.session_state.v
    name = cfg["data"]
    panel, info = data(name)
    has_me = "me" in panel
    st.caption(f"{info['rows']:,} stock-months · {info['months']} formation months "
               f"({info['first_month']} to {info['last_month']})" + ("" if has_me else " · no market cap"))

    st.selectbox("Strategy", info["types"] + [CUSTOM], key="type_pick", format_func=TYPE_LABELS.get,
                 on_change=on_type_pick)
    stype = cfg["stype"]
    if stype == CUSTOM:
        st.caption("Any columns of the file with any weights: each is standardized within the month, then summed.")
    else:
        t = bt.STRATEGY_TYPES[stype]
        sig = bt.resolve_type(stype, info["roles"])[0]
        uses = " + ".join(f"`{c}`" if w == 1 else f"{w:g} × `{c}`" for c, w in sig.items())
        note = (" Computed from the per-track columns." if stype == "pooled_mfd" and info["derived"] else "")
        note += (" Last year's exact numbers use Ties = min (pd.qcut), which puts tied forecasts in the lower "
                 "bucket, so the top leg can hold under 10% of stocks and the leg-size check flags it."
                 if t["direction"] == "high" else "")
        st.caption(f"{t['description']} Uses {uses}.{note}")
    missing = [TYPE_LABELS[t_] for t_ in bt.STRATEGY_TYPES if t_ not in info["types"]]
    if missing:
        st.caption("Not available for this file (no columns for them): " + ", ".join(missing) + ".")
    if info["regimes"]:
        st.markdown("**Regimes**")
        st.caption(f"Column `{info['columns']['regime']}`: "
                   + ", ".join(f"{k_} {v_} months" for k_, v_ in info["regimes"].items())
                   + (f"; {info['regime_mixed_months']} months with mixed labels use the most common one"
                      if info["regime_mixed_months"] else "") + ".")
        st.toggle("Shade regimes on charts", key="shade_regimes",
                  help="Colors the background of every time chart by regime. Off = the normal charts.")
        st.segmented_control(
            "Classify each return by the regime of its", list(TIMING), default="signal month", key="regime_timing",
            help="signal month: a return earned in month t+1 counts under the regime of month t, when the portfolio "
                 "was formed (how Task 8 labels the file; with K > 1, the most recent formation month). "
                 "return month: the regime of the month the return is earned.")
    ms = months_of(name)

    def k(n):
        return f"{n}_{v}"

    with st.form("settings", border=False):
        edited = None
        if stype == CUSTOM:
            st.markdown("**Custom combination**")
            cols = info["signals"]
            editor = pd.DataFrame({"signal": cols, "description": [label(c) for c in cols],
                                   "weight": [cfg["weights"].get(c, 0.0) for c in cols]})
            edited = st.data_editor(
                editor, key=k(f"weights_{name}"), hide_index=True, width="stretch",
                disabled=["signal", "description"],
                column_config={"signal": None,
                               "description": st.column_config.TextColumn("Column", width=165),
                               "weight": st.column_config.NumberColumn("Weight", step=0.25, format="%.2f",
                                                                       width=70)})
            st.caption("A negative weight flips a column.")
        standardize = cfg["standardize"]
        if stype == CUSTOM or len(bt.STRATEGY_TYPES.get(stype, {}).get("signal", {})) > 1:
            standardize = st.segmented_control(
                "Standardization", ["rank", "zscore", "raw"], default=cfg["standardize"], key=k("std"),
                help="How scores are put on one scale before they are combined. rank: cross-sectional percentile "
                     "rank. zscore: (x − mean) / sd. raw: unscaled.")

        st.markdown("**Portfolio formation**")
        long_help = ("0 = lowest score. The paper's trade is long the lowest-disagreement decile (0–10)."
                     if cfg["direction"] == "low" else
                     "100 = highest score. Last year's trade is long the highest predicted returns (90–100).")
        long_rng = st.slider("Long: score percentiles", 0, 100, value=tuple(cfg["long_rng"]), key=k("long"),
                             help=long_help)
        use_short = st.toggle("Short leg", value=cfg["use_short"], key=k("use_short"))
        short_rng = st.slider("Short: score percentiles", 0, 100, value=tuple(cfg["short_rng"]), key=k("short"))
        weighting = st.segmented_control(
            "Weighting", ["equal", "value"] if has_me else ["equal"], default=cfg["weighting"], key=k("wt"),
            help="value: market cap at formation." + ("" if has_me else " Unavailable: this file has no market cap."))
        hold = st.slider("Holding period K (months)", 1, 12, value=cfg["hold"], key=k("hold"),
                         help="Overlapping portfolios: each month a new cohort receives 1/K of capital and is held "
                              "K months (Jegadeesh-Titman). K = 1 is monthly rebalancing.")
        ramp = st.segmented_control(
            "First K−1 months", ["drop", "cash"], default=cfg["ramp"], key=k("ramp"),
            help="drop: start once all K cohorts are live. cash: keep them, uninvested share earns 0.")

        st.markdown("**Sample**")
        period = st.select_slider("Formation months", options=ms, value=tuple(cfg["period"]), key=k(f"period_{name}"))
        size_rng = st.slider(
            "Market-cap percentiles", 0, 100, value=tuple(cfg.get("size_rng", (0, 100))), step=5, key=k("size"),
            disabled=not has_me,
            help="Keep only stocks whose market cap ranks inside this range each month (0 = smallest). "
                 "20–100 drops the smallest fifth; 0–50 keeps the smaller half. Percentiles are relative to the "
                 "stocks in the file that month." + ("" if has_me else " Unavailable: this file has no market cap."))

        st.markdown("**Inference**")
        nbuckets = st.slider("Number of buckets", 3, 20, value=cfg["nbuckets"], key=k("nb"))
        nw = st.slider("Newey-West lags", 0, 12, value=cfg["nw"], key=k("nw"))
        tie = st.segmented_control("Ties", ["average", "min"], default=cfg["tie"], key=k("tie"),
                                   help="min reproduces pd.qcut (last year's code): ties go to the lower bucket.")
        submitted = st.form_submit_button("Run", type="primary", width="stretch")

    if submitted:
        new = {**cfg, "standardize": standardize or cfg["standardize"], "long_rng": tuple(long_rng),
               "short_rng": tuple(short_rng), "use_short": use_short, "weighting": weighting or cfg["weighting"],
               "hold": hold, "ramp": ramp or cfg["ramp"], "period": tuple(period), "size_rng": tuple(size_rng),
               "nbuckets": nbuckets, "nw": nw, "tie": tie or cfg["tie"]}
        if edited is not None:
            new["weights"] = dict(zip(edited.signal, edited.weight.fillna(0)))
        st.session_state.cfg = new
        st.session_state.pending_run = True

# --------------------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------------------

if st.session_state.pending_run:
    st.session_state.pending_run = False
    cfg = st.session_state.cfg
    if cfg["stype"] == CUSTOM and not any(cfg["weights"].values()):
        st.error("Give at least one column a non-zero weight.")
    elif cfg.get("size_rng", (0, 100))[0] >= cfg.get("size_rng", (0, 100))[1]:
        st.error("The market-cap range is empty: move the two ends of the slider apart.")
    else:
        if cfg["use_short"] and max(cfg["long_rng"][0], cfg["short_rng"][0]) < min(cfg["long_rng"][1],
                                                                                 cfg["short_rng"][1]):
            st.warning("The long and short percentile ranges overlap.")
        st.session_state.active = (cfg["data"], json.dumps(build_strategy(cfg), sort_keys=True))

if not st.session_state.active or st.session_state.active[0] not in DATASETS:
    st.stop()

ACTIVE_DATA, ACTIVE_JSON = st.session_state.active
try:
    res, summ, fr, checks, tables = run(ACTIVE_DATA, mtime(ACTIVE_DATA), ACTIVE_JSON)
except Exception as e:                       # show engine errors instead of a blank page
    st.error(f"The backtest failed: {e}")
    st.stop()
S, mo = res.strategy, res.monthly
F = load_factors()
PANEL, INFO = data(ACTIVE_DATA)
LABELS = regime_labels(ACTIVE_DATA, mtime(ACTIVE_DATA)) if INFO["regimes"] else None
TIMING_SEL = TIMING.get(st.session_state.get("regime_timing") or "signal month", "signal")
TIMING_WORD = next(k_ for k_, v_ in TIMING.items() if v_ == TIMING_SEL)
if LABELS is not None:
    REG_ORDER = list(INFO["regimes"])
    REG_COLORS = uc.regime_colors(REG_ORDER, T)
    REG_RET = bt.regimes_for(mo.index, LABELS, TIMING_SEL, "return")
    REG_FORM = bt.regimes_for(res.universe.index, LABELS, TIMING_SEL, "formation")
SHADE = LABELS is not None and st.session_state.get("shade_regimes", False)

# --------------------------------------------------------------------------------------
# Formatting helpers
# --------------------------------------------------------------------------------------

BLANK = "–"                                                      # shown for a missing value
PCT = lambda x: BLANK if pd.isna(x) else f"{x * 100:.2f}"       # noqa: E731
NUM = lambda x: BLANK if pd.isna(x) else f"{x:.2f}"              # noqa: E731
INT = lambda x: BLANK if pd.isna(x) else f"{x:,.0f}"             # noqa: E731


def show_table(df: pd.DataFrame, fmt: dict, height=None):
    # Streamlit draws an empty cell as "None" whatever the Styler says, so a column with gaps is
    # written out as text (numbers stay right-aligned); full columns stay numeric and sortable.
    gaps = [c for c in df.columns if df[c].isna().any()]
    if gaps:
        df = df.copy()
        for c in gaps:
            f = fmt.get(c, str)
            f = f if callable(f) else f.format
            df[c] = [BLANK if pd.isna(x) else f(x) for x in df[c]]
    st.dataframe(df.style.format({c: f for c, f in fmt.items() if c not in gaps}),
                 column_config={c: st.column_config.TextColumn(alignment="right") for c in gaps if c in fmt},
                 hide_index=True, width="stretch", **({"height": height} if height else {}))


def show(fig, axis=None):
    """axis: "return" or "formation" for charts over time, which get regime shading when it's on."""
    if SHADE and axis:
        uc.shade_regimes(fig, REG_RET if axis == "return" else REG_FORM, REG_COLORS, REG_ORDER[0],
                         opacity=0.22 if MODE == "dark" else 0.14)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False})


def strategy_label(s: bt.Strategy) -> str:
    return TYPE_LABELS[s.strategy_type] if s.strategy_type else TYPE_LABELS[CUSTOM]


def legs_text(s: bt.Strategy, sep=", ") -> str:
    return f"long P{s.long_pct[0]:g}–{s.long_pct[1]:g}" + (f"{sep}short P{s.short_pct[0]:g}–{s.short_pct[1]:g}"
                                                         if s.short_pct else " (long-only)")


def spec_lines(s: bt.Strategy, name: str) -> list[str]:
    sig = " + ".join(c if w == 1 else f"{w:g}·{c}" for c, w in s.signal.items())
    hold = f"K = {s.holding_months}" + (f" ({s.ramp_up} first K−1 months)" if s.holding_months > 1 else "")
    sample = f"formation {s.start} to {s.end}" + (f", market-cap percentiles {s.size_pct[0]:g}–{s.size_pct[1]:g} only"
                                                  if s.size_pct else "")
    return [f"Data file: {name}",
            f"Strategy: {strategy_label(s)} · sorts on {sig} ({s.standardize}) · {legs_text(s)} · "
            f"{s.weighting}-weighted · {hold}",
            f"{sample} · {len(mo)} return months, {mo.index[0]:%Y-%m} to {mo.index[-1]:%Y-%m} · "
            f"Newey-West lags {s.nw_lags}"]


def short_label(s: bt.Strategy) -> str:
    what = (strategy_label(s).split(" (")[0] if s.strategy_type
            else ("+".join(s.signal) if len(s.signal) <= 2 else f"{len(s.signal)} columns"))
    legs = f"P{s.long_pct[0]:g}–{s.long_pct[1]:g}" + (f"/P{s.short_pct[0]:g}–{s.short_pct[1]:g}" if s.short_pct
                                                      else " long-only")
    return f"{what} · {legs} · {'EW' if s.weighting == 'equal' else 'VW'} · K={s.holding_months}"


RET_NOTE = "Returns are monthly excess returns in percent. t-statistics use Newey-West standard errors " \
           f"({S.nw_lags} lags). Sharpe and Sortino ratios are annualized. FF6 = Fama-French five factors + momentum."

# --------------------------------------------------------------------------------------
# Header + summary table
# --------------------------------------------------------------------------------------

st.markdown("### Disagreement portfolio sorts")
st.caption("  \n".join(spec_lines(S, ACTIVE_DATA)))

failed = [c for c in checks if not c["ok"]]
if failed:
    st.error(f"{len(failed)} of {len(checks)} engine checks failed: "
             + "; ".join(f"{c['check']} ({c['detail']})" for c in failed) + ". See Diagnostics.")
else:
    st.caption(f"Engine checks: {len(checks)} of {len(checks)} passed (see Diagnostics).")

st.markdown("**Summary statistics**")
show_table(tables["summary"], {"Mean": PCT, "t (NW)": NUM, "SD": PCT, "Sharpe": NUM, "Sortino": NUM,
                               "Max DD": PCT, "Skew": NUM, "Ex. kurt": NUM, "Min": PCT, "Max": PCT,
                               "Months": INT, "FF6 α": PCT, "α t": NUM})
st.caption(RET_NOTE + " Short-leg statistics are for the stocks sold (the leg's own return).")

# --------------------------------------------------------------------------------------
# Exhibits
# --------------------------------------------------------------------------------------

runs = st.session_state.runs
if SHADE:
    st.caption(f"Shaded bands on the time charts mark {', '.join(REG_ORDER[1:])} months, classified by the regime of "
               f"each return's {TIMING_WORD}; {REG_ORDER[0]} months are unshaded.")
(t_sorts, t_perf, t_fac, t_fm, t_rob, t_reg, t_chars, t_cmp, t_diag) = st.tabs(
    ["Portfolio sorts", "Performance", "Factor regressions", "Fama-MacBeth", "Robustness", "Regimes",
     "Characteristics & turnover", f"Compare ({len(runs)})", "Diagnostics & export"])

with t_sorts:
    d = tables["deciles"]
    st.markdown(f"**Returns of {S.n_buckets} portfolios sorted on the score**")
    fmt = {"Mean": PCT, "t (NW)": NUM, "SD": PCT, "Sharpe": NUM, "CAPM α": PCT, "CAPM t": NUM, "FF6 α": PCT,
           "FF6 t": NUM, "Avg. N": INT, "Median ME ($M)": INT}
    fmt |= {c: "{:.3f}" for c in d.columns if c.startswith("Mean ") and c.endswith("(%)")}
    show_table(d, fmt)
    spread = (f"bucket {S.n_buckets} minus bucket 1" if S.direction == "high"
              else f"bucket 1 minus bucket {S.n_buckets}")
    st.caption(f"Bucket 1 holds the lowest scores. The last row is the {spread} spread, the direction this strategy "
               f"trades. {S.weighting.capitalize()}-weighted, K = {S.holding_months}. Median ME and score means are "
               "time-series averages of monthly cross-sectional values at formation. " + RET_NOTE)
    g = res.buckets.groupby("bucket")["ret"]
    a, b = st.columns(2)
    with a:
        show(uc.bucket_means(pd.DataFrame({"mean": g.mean(), "se": g.std() / np.sqrt(g.count())}), T))
    with b:
        show(uc.bucket_cumulative(res.buckets, T), "return")

with t_perf:
    log = st.toggle("Log scale", key="log_perf")
    show(uc.cumulative(mo, T, log=log), "return")
    a, b = st.columns(2)
    with a:
        show(uc.drawdown(mo, T), "return")
    with b:
        show(uc.monthly_bars(mo, T), "return")

with t_fac:
    choices = {"Long − short": "strategy_ret", "Long leg": "long_ret", "Short leg": "short_ret"}
    choices = {k_: c for k_, c in choices.items() if c in mo}
    pick = st.segmented_control("Dependent variable", list(choices), default=next(iter(choices)), key="fr_dep")
    ft = factor_table(ACTIVE_DATA, mtime(ACTIVE_DATA), ACTIVE_JSON, choices[pick or next(iter(choices))])
    st.dataframe(ft, hide_index=True, width="stretch", height=(len(ft) + 1) * 35 + 3)
    st.caption("Time-series regressions of monthly excess returns on factor returns of the same month. "
               f"Newey-West t-statistics ({S.nw_lags} lags) in parentheses. α in percent per month. "
               "Mkt-RF market excess return; SMB size; HML value; RMW profitability; CMA investment; "
               "Mom momentum (12–2).")

FM_OPTS = list(INFO["types"]) + (["size"] if "me" in PANEL else [])


def fm_name(v: str) -> str:
    return FM_SIZE_LABEL if v == "size" else TYPE_LABELS.get(v, v)


with t_fm:
    own = S.strategy_type if S.strategy_type in FM_OPTS else (FM_OPTS[0] if FM_OPTS else None)
    fm_default = [v for v in dict.fromkeys([own, "accounting_prediction", "market_prediction", "size"])
                  if v in FM_OPTS]
    fm_picked = st.multiselect("Variables in the regression", FM_OPTS, default=fm_default, format_func=fm_name,
                               key=f"fm_vars_{ACTIVE_DATA}_{S.strategy_type}",
                               help="Each is ranked across stocks every month (0 = lowest, 1 = highest) before the "
                                    "regression. A strategy type stands for its score; size is market cap.")
    if not fm_picked:
        st.caption("Pick at least one variable.")
    else:
        try:
            fm_tbl, fm_sl = fm_results(ACTIVE_DATA, mtime(ACTIVE_DATA), tuple(fm_picked),
                                       tuple(S.size_pct) if S.size_pct else None, S.start, S.end, S.nw_lags)
        except Exception as e:                   # e.g. a range that leaves too few stocks
            st.error(f"The Fama-MacBeth regression failed: {e}")
        else:
            st.markdown("**Average monthly slopes**")
            show_table(fm_tbl.assign(variable=fm_tbl.variable.map(fm_name))
                       .rename(columns={"variable": "Variable", "slope": "Slope", "t_nw": "t (NW)"})
                       [["Variable", "Slope", "t (NW)"]], {"Slope": PCT, "t (NW)": NUM})
            st.caption(
                "Fama-MacBeth (1973): every month, each stock's next-month excess return is regressed on the "
                "variables' percentile ranks (0 to 1); the table averages the monthly slopes. A slope is the "
                "return gap, in % a month, between the highest- and lowest-ranked stock with the other variables "
                "held fixed: negative means higher values earn less. Not the same as the Fama-French factor "
                "regressions, which explain one portfolio's returns over time. Uses the sidebar's formation months "
                f"and market-cap range: {int(fm_tbl.months.iat[0])} months, about {fm_tbl.avg_stocks.iat[0]:,.0f} "
                f"stocks a month, average R² {fm_tbl.avg_r2.iat[0]:.3f}. Newey-West t-statistics ({S.nw_lags} lags).")
            fig = uc.lines([(fm_sl[v].rolling(12).mean(), fm_name(v).split(" (")[0], i % 8)
                            for i, v in enumerate(fm_picked)], "Monthly slopes, 12-month moving average", T, yfmt=".1%")
            fig.update_layout(height=340, margin=dict(t=40, b=80), legend=dict(y=-0.16, yanchor="top"))
            show(fig, "return")

with t_rob:
    st.markdown("**By company size, long − short**")
    if "me" in PANEL:
        show_table(size_table(ACTIVE_DATA, mtime(ACTIVE_DATA), ACTIVE_JSON),
                   {"Mean": PCT, "t (NW)": NUM, "Sharpe": NUM, "FF6 α": PCT, "α t": NUM, "Stocks per leg": INT})
        st.caption("The current strategy re-run within fixed market-cap percentile ranges (0 = smallest stock each "
                   "month), whatever the sidebar's range. An effect that weakens as small stocks leave lives mostly "
                   "in small stocks. " + RET_NOTE)
    else:
        st.caption("This data file has no market-cap column, so there is no size split.")
    st.markdown("**Subperiods, long − short**")
    show_table(tables["subperiods"], {"Months": INT, "Mean": PCT, "t (NW)": NUM, "Sharpe": NUM, "Max DD": PCT,
                                      "FF6 α": PCT, "α t": NUM})
    st.caption("The sample is split at the middle return month. " + RET_NOTE)
    a, b = st.columns(2)
    with a:
        show(uc.annual_bars(mo["strategy_ret"], T))
    with b:
        win = st.segmented_control("Rolling window (months)", [12, 24, 36], default=24, key="rwin")
        show(uc.rolling_sharpe(mo, T, window=win or 24), "return")
    st.markdown("**Rank information coefficient**")
    show_table(tables["ic"], {"Mean IC": "{:.3f}", "SD": "{:.3f}", "t": NUM, "IC > 0": "{:.0%}", "Months": INT})
    st.caption("Monthly Spearman correlation between the score at formation and the next-month excess return. "
               "A negative mean IC means low scores earn more.")
    show(uc.rank_ic(res.ic, T), "formation")

with t_reg:
    if LABELS is None:
        st.caption("This data file has no regime column. A file with one, such as Task 8's "
                   "mfd_60_with_regimes.csv (a calm or stressed label for every stock-month), adds results by regime "
                   "here and a shading toggle in the sidebar. Column names: config/backtest/columns.json.")
    else:
        rt = regime_table(ACTIVE_DATA, mtime(ACTIVE_DATA), ACTIVE_JSON, TIMING_SEL)
        st.markdown(f"**Results by regime, long − short and each leg**")
        names = {"regime": "Regime", "months": "Months", "mean": "Mean", "t_nw": "t (NW)", "sd": "SD",
                 "sharpe": "Sharpe", "win_rate": "Win rate", "long_mean": "Long", "short_mean": "Short",
                 "alpha_FF6": "FF6 α", "alpha_FF6_t": "α t"}
        show_table(rt.drop(columns=["strategy"]).rename(columns=names)[[v_ for k_, v_ in names.items() if k_ in rt]],
                   {"Months": INT, "Mean": PCT, "t (NW)": NUM, "SD": PCT, "Sharpe": NUM, "Win rate": "{:.0%}",
                    "Long": PCT, "Short": PCT, "FF6 α": PCT, "α t": NUM})
        diff_note = (f" The last row is the difference between regimes: its t-statistic comes from regressing "
                     f"monthly returns on a {REG_ORDER[1]} dummy, and its FF6 α is that dummy's coefficient with the "
                     f"six factors added (same factor loadings in both regimes)." if len(REG_ORDER) == 2 else "")
        st.caption(f"Each return is classified by the regime of its {TIMING_WORD}"
                   + (" (the month the portfolio was formed, as Task 8 labels the file)" if TIMING_SEL == "signal"
                      else "") + f". K = {S.holding_months}." + diff_note
                   + " FF6 α within a regime is shown from 24 months up. " + RET_NOTE)
        legs = []
        for col, gname in (("long_ret", "Long"), ("short_ret", "Short"), ("strategy_ret", "Long − short")):
            if col in mo:
                for lab in REG_ORDER:
                    x = mo.loc[(REG_RET == lab).to_numpy(), col].dropna()
                    if len(x) > 1:
                        legs.append({"group": gname, "regime": lab, "mean": x.mean(),
                                     "se": x.std() / np.sqrt(len(x)), "months": len(x)})
        bk = res.buckets.assign(regime=bt.regimes_for(res.buckets["month"], LABELS, TIMING_SEL).to_numpy())
        bk = bk.dropna(subset=["regime"]).groupby(["bucket", "regime"])["ret"].agg(["mean", "std", "count"]).reset_index()
        bk = bk.assign(group=bk.bucket.astype(str), se=bk["std"] / np.sqrt(bk["count"]), months=bk["count"])
        a, b = st.columns(2)
        with a:
            show(uc.regime_bars(pd.DataFrame(legs), REG_COLORS, T, "Mean monthly return by regime (95% CI)"))
        with b:
            show(uc.regime_bars(bk, REG_COLORS, T, "Mean monthly return by score bucket and regime (95% CI)",
                                xtitle="Score bucket (1 = lowest)"))

with t_chars:
    leg = tables["chars_leg"]
    rows = []
    for side in ("long", "short"):
        if f"turnover_{side}" not in mo:
            continue
        row = {"Leg": side.capitalize(), "Stocks held": mo[f"n_{side}"].mean(),
               "Turnover / month": mo[f"turnover_{side}"].mean()}
        if side.capitalize() in leg.index:
            row |= leg.loc[side.capitalize()].to_dict()
        rows.append(row)
    ct = pd.DataFrame(rows)
    fmt = {"Stocks held": INT, "Turnover / month": "{:.1%}", "Median ME ($M)": INT}
    fmt |= {c: "{:.3f}" for c in ct.columns if c.startswith("Mean ")}
    show_table(ct, fmt)
    st.caption("Stocks held counts distinct names across all live cohorts. Turnover = ½ Σ|w_t − w_{t−1}| of each "
               "leg's weights (each leg sums to 1), ignoring price drift. Characteristics are measured at formation.")
    a, b = st.columns(2)
    with a:
        show(uc.lines([(mo[f"n_{s}"], name_, uc.LEG[s]) for s, name_ in (("long", "Long"), ("short", "Short"))
                       if f"n_{s}" in mo], "Stocks held per leg", T), "return")
    with b:
        show(uc.lines([(mo[f"turnover_{s}"], name_, uc.LEG[s]) for s, name_ in (("long", "Long"), ("short", "Short"))
                       if f"turnover_{s}" in mo], "Monthly turnover per leg", T, yfmt=".0%"), "return")
    a, b = st.columns(2)
    with a:
        show(uc.lines([(res.universe["n_stocks"], "Universe", 0)], "Stocks in the universe (formation month)", T,
                      legend=False), "formation")
    with b:
        if S.holding_months > 1:
            show(uc.lines([(mo["n_cohorts"], "Cohorts", 0)], "Live cohorts per month", T, yfmt="d", legend=False),
                 "return")

with t_cmp:
    a, b, _ = st.columns([1.2, 1, 3])
    with a:
        if st.button("Add current run", disabled=len(runs) >= MAX_RUNS, width="stretch"):
            slot = min(set(range(MAX_RUNS)) - {r["slot"] for r in runs})
            runs.append({"label": f"{len(runs) + 1}. {short_label(S)}", "slot": slot, "dataset": ACTIVE_DATA,
                         "summary": summ, "returns": mo["strategy_ret"]})
            st.rerun()
    with b:
        if st.button("Clear", disabled=not runs, width="stretch"):
            st.session_state.runs = []
            st.rerun()
    if not runs:
        st.caption(f"Add up to {MAX_RUNS} runs to compare specifications, including across data files.")
    else:
        keys = [("mean_monthly", "Mean", PCT), ("t_stat_nw", "t (NW)", NUM), ("sharpe", "Sharpe", NUM),
                ("max_drawdown", "Max DD", PCT), ("alpha_FF6", "FF6 α", PCT), ("alpha_FF6_t", "α t", NUM),
                ("avg_turnover_long", "Turnover L", PCT), ("avg_turnover_short", "Turnover S", PCT),
                ("n_months", "Months", INT)]
        tbl = pd.DataFrame([{"Specification": r["label"], "Data file": r["dataset"],
                             **{lbl: r["summary"].get(k_, np.nan) for k_, lbl, _ in keys}} for r in runs])
        show_table(tbl, {lbl: f for _, lbl, f in keys})
        st.caption("Long − short statistics. " + RET_NOTE)
        log = st.toggle("Log scale", key="log_cmp")
        show(uc.compare(runs, T, log=log), "return")


STRAT = json.loads(ACTIVE_JSON)
CLI_ENTRY = {"name": "my_strategy", **{k_: v_ for k_, v_ in STRAT.items() if k_ != "name"}}
if CLI_ENTRY.get("strategy_type"):           # a named type resolves its columns on any data file
    CLI_ENTRY.pop("signal")


def save_run() -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = EXPORT_DIR / f"{stamp}_{re.sub(r'[^A-Za-z0-9]+', '-', short_label(S)).strip('-')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({"data_file": ACTIVE_DATA, **STRAT}, indent=2))
    tables["summary"].to_csv(out / "summary_statistics.csv", index=False)
    tables["deciles"].to_csv(out / "portfolio_sorts.csv", index=False)
    tables["subperiods"].to_csv(out / "subperiods.csv", index=False)
    mo.reset_index().to_csv(out / "monthly_returns.csv", index=False)
    res.buckets.to_csv(out / "bucket_returns_monthly.csv", index=False)
    if fr is not None:
        fr.to_csv(out / "factor_regressions.csv", index=False)
    pd.DataFrame([summ]).to_csv(out / "summary_all_metrics.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "engine_checks.csv", index=False)
    if LABELS is not None:
        regime_table(ACTIVE_DATA, mtime(ACTIVE_DATA), ACTIVE_JSON, TIMING_SEL).to_csv(out / "regime_summary.csv",
                                                                                       index=False)
    if "me" in PANEL:
        size_table(ACTIVE_DATA, mtime(ACTIVE_DATA), ACTIVE_JSON).to_csv(out / "size_splits.csv", index=False)
    if fm_picked:
        fm_results(ACTIVE_DATA, mtime(ACTIVE_DATA), tuple(fm_picked), tuple(S.size_pct) if S.size_pct else None,
                   S.start, S.end, S.nw_lags)[0].to_csv(out / "fama_macbeth.csv", index=False)
    return out


with t_diag:
    st.markdown("**Engine checks for this run**")
    show_table(pd.DataFrame([{"Result": "PASS" if c["ok"] else "FAIL", "Check": c["check"], "Detail": c["detail"]}
                             for c in checks]), {})
    st.markdown("**Data coverage**")
    cov = pd.DataFrame([{"Rows": len(PANEL), "Formation months": PANEL.eom.nunique(),
                         "Rows without next-month return": int(PANEL.ret.isna().sum()),
                         "Return months in this run": len(mo),
                         "Ramp-up months dropped": res.meta["warmup_months_dropped"]}])
    show_table(cov, {c: INT for c in cov.columns})
    st.markdown("**Detected columns**")
    det = ([{"Used as": KEY_LABELS[k_], "Column": c or "none"} for k_, c in INFO["columns"].items()]
           + [{"Used as": ROLE_LABELS.get(r, r), "Column": c + (" (computed)" if c in INFO["derived"] else "")}
              for r, c in INFO["roles"].items()])
    show_table(pd.DataFrame(det), {})
    st.caption("Matched through config/backtest/columns.json. To use a file whose columns are named differently, "
               "add the names there; no code change is needed.")

    st.markdown("**Engine tests**")
    st.caption("Reproduces last year's Task 7 numbers, checks the holding-period code against an independent loop "
               "implementation, verifies the pooled MFD formula, column detection, the regime split, the market-cap "
               "range and the Fama-MacBeth regressions, and runs every strategy type on every data file. Same as "
               "`python tests/test_backtester.py`.")
    if st.button("Run engine tests"):
        st.session_state.show_tests = True
    if st.session_state.get("show_tests"):
        tests = engine_tests()
        n = {k_: sum(t_[1] == k_ for t_ in tests) for k_ in ("PASS", "FAIL", "SKIP")}
        st.caption(f"{n['PASS']} passed, {n['FAIL']} failed, {n['SKIP']} skipped (skipped = data file not in data/).")
        show_table(pd.DataFrame([{"Result": status, "Test": name_, "Detail": dt_}
                                 for name_, status, dt_ in tests]), {})

    st.markdown("**Export**")
    a, _ = st.columns([1, 3])
    with a:
        if st.button("Save run to project folder", type="primary", width="stretch"):
            st.session_state.last_export = str(save_run())
    if st.session_state.get("last_export"):
        st.caption("Saved to:")
        st.code(st.session_state.last_export, language=None)
    st.caption("Writes the tables, monthly series, factor and Fama-MacBeth regressions, size splits, checks and "
               "settings to "
               "results/backtest/ui_runs/ (git-ignored). "
               "The download buttons below save through the browser; they don't work in the Claude app's preview "
               "pane, so open the app in Chrome or Safari to use them.")
    a, b, c = st.columns(3)
    a.download_button("monthly_returns.csv", mo.reset_index().to_csv(index=False), "monthly_returns.csv",
                      mime="text/csv", on_click="ignore", width="stretch")
    b.download_button("portfolio_sorts.csv", tables["deciles"].to_csv(index=False), "portfolio_sorts.csv",
                      mime="text/csv", on_click="ignore", width="stretch")
    c.download_button("settings.json", json.dumps({"data_file": ACTIVE_DATA, **STRAT}, indent=2),
                      "settings.json", mime="application/json", on_click="ignore", width="stretch")

    st.markdown("**Settings for the command line**")
    st.caption(f"Paste into the `strategies` list of a config/backtest/*.json file whose data path is "
               f"`data/{ACTIVE_DATA}`, then run `python -m src.backtester <config>`."
               + (" The strategy type finds its columns in any data file." if CLI_ENTRY.get("strategy_type") else ""))
    st.code(json.dumps(CLI_ENTRY, indent=2), language="json")
