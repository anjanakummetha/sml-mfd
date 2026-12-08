"""Backtester self-tests. Run from the repository root after changing src/backtester.py:

    python tests/test_backtester.py        (or: pytest tests/test_backtester.py)

Each check returns (name, status, detail) with status PASS / FAIL / SKIP. A check is skipped when its
input file isn't in data/ (data/ is git-ignored; see README). The dashboard's Diagnostics tab runs the same checks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from src import backtester as bt  # noqa: E402

MFD_FILE = REPO_ROOT / "data" / "mfd_60.csv"
LAST_YEAR_FILE = REPO_ROOT / "data" / "lastyear_bbl_predictions.csv"
# Last year's Task 7: top 10% minus bottom 10% by predicted return, equal-weighted, 70 months, pd.qcut ties.
REPRODUCTION_TARGETS = {"accounting_prediction": (0.015213, 1.9927), "market_prediction": (0.028384, 2.8897)}
# Strategy types each known file must offer (a file not in data/ is skipped)
EXPECTED_TYPES = {
    MFD_FILE: list(bt.STRATEGY_TYPES),
    LAST_YEAR_FILE: ["cross_track_mfd", "accounting_prediction", "market_prediction"],
}


def _skip(name, path):
    return [(name, "SKIP", f"{Path(path).relative_to(REPO_ROOT)} not found")]


def _load(path):
    return bt.load_dataset(path, verbose=False)


def brute_force_ls(panel, signal, K, tail=10):
    """Independent, loop-based K-month overlapping long-short (equal-weighted, low minus high)."""
    p = panel.dropna(subset=[signal]).copy()
    p["pct"] = p.groupby("eom")[signal].rank(pct=True) * 100
    months = sorted(p.eom.unique())
    ret = {(i, e): r for i, e, r in zip(p.id, p.eom, p.ret) if pd.notna(r)}
    cohorts = {e: (list(g.id[g.pct <= tail]), list(g.id[g.pct > 100 - tail])) for e, g in p.groupby("eom")}
    out = {}
    for j, e in enumerate(months):              # returns earned in the month after `e`
        live = []
        for h in range(K):                      # cohort formed h months before `e`
            if j - h < 0:
                continue
            L, S = cohorts[months[j - h]]
            lr = [ret[(i, e)] for i in L if (i, e) in ret]
            sr = [ret[(i, e)] for i in S if (i, e) in ret]
            if lr and sr:
                live.append(np.mean(lr) - np.mean(sr))
        if len(live) == K:
            out[e + pd.offsets.MonthEnd(1)] = np.mean(live)
    return pd.Series(out)


def check_reproduce_last_year():
    if not LAST_YEAR_FILE.exists():
        return _skip("Reproduce last year's Task 7", LAST_YEAR_FILE)
    out = []
    panel, info = _load(LAST_YEAR_FILE)
    for t, (mean, tstat) in REPRODUCTION_TARGETS.items():
        signal, direction = bt.resolve_type(t, info["roles"])
        res = bt.run_strategy(panel, bt.Strategy(name=t, signal=signal, strategy_type=t, direction=direction,
                                                 tail_pct=10, tie_method="min"))
        m = bt.perf_metrics(res.monthly.strategy_ret)
        ok = abs(m["mean_monthly"] - mean) < 5e-4 and abs(m["t_stat"] - tstat) < 0.03
        out.append((f"Reproduce: {bt.STRATEGY_TYPES[t]['label'].split(' (')[0].lower()}", "PASS" if ok else "FAIL",
                    f"{m['mean_monthly']:.2%}/mo, t = {m['t_stat']:.2f} (last year {mean:.2%}, t = {tstat:.2f})"))
    return out


def check_holding_vs_brute_force(Ks=(1, 2, 3, 6)):
    if not MFD_FILE.exists():
        return _skip("Holding periods vs brute force", MFD_FILE)
    out = []
    panel, _ = _load(MFD_FILE)
    for K in Ks:
        res = bt.run_strategy(panel, bt.Strategy(name="t", signal={"mfd": 1}, tail_pct=10, holding_months=K))
        b = brute_force_ls(panel, "mfd", K)
        same_months = res.monthly.index.equals(pd.DatetimeIndex(b.index))
        diff = (res.monthly.ls_ret - b.reindex(res.monthly.index)).abs().max()
        out.append((f"{K}-month hold vs brute force", "PASS" if same_months and diff < 1e-12 else "FAIL",
                    f"{len(res.monthly)} months, max difference {diff:.1e}"))
    return out


def check_ramp_up_modes():
    if not MFD_FILE.exists():
        return _skip("Ramp-up: cash vs drop", MFD_FILE)
    panel, _ = _load(MFD_FILE)
    kw = dict(name="r", signal={"mfd": 1}, tail_pct=10, holding_months=3)
    cash = bt.run_strategy(panel, bt.Strategy(**kw, ramp_up="cash")).monthly
    drop = bt.run_strategy(panel, bt.Strategy(**kw, ramp_up="drop")).monthly
    same = np.allclose(cash.ls_ret.loc[drop.index], drop.ls_ret)
    one_cohort = bt.run_strategy(panel, bt.Strategy(**{**kw, "holding_months": 1})).monthly.ls_ret.iloc[0]
    ok = same and len(cash) == len(drop) + 2 and np.isclose(cash.ls_ret.iloc[0], one_cohort / 3)
    return [("Ramp-up: cash vs drop", "PASS" if ok else "FAIL",
             f"identical once 3 cohorts are live; cash keeps {len(cash) - len(drop)} extra months, "
             f"first month = 1/3 of a single cohort")]


def check_built_in_sanity_checks():
    if not MFD_FILE.exists():
        return _skip("Built-in checks", MFD_FILE)
    panel, _ = _load(MFD_FILE)
    out = []
    for K, w in ((1, "equal"), (12, "value")):
        res = bt.run_strategy(panel, bt.Strategy(name="s", signal={"mfd": 1}, tail_pct=10, holding_months=K,
                                                 weighting=w))
        failed = [c["check"] for c in bt.sanity_checks(res) if not c["ok"]]
        out.append((f"Built-in checks ({K}-month hold, {w})", "FAIL" if failed else "PASS",
                    f"failed: {failed}" if failed else "all pass"))
    return out


def check_pooled_mfd_formula():
    """The pooled MFD derived from per-track columns equals the SD of all investors' forecasts."""
    rng = np.random.default_rng(7)
    acct = rng.normal(0.006, 0.002, size=(500, 50)) + rng.normal(0, 0.003, size=(500, 1))
    mkt = rng.normal(0.004, 0.003, size=(500, 50)) + rng.normal(0, 0.003, size=(500, 1))
    direct = np.concatenate([acct, mkt], axis=1).std(axis=1, ddof=0)
    df = pd.DataFrame({"am": acct.mean(1), "mm": mkt.mean(1), "asd": acct.std(1, ddof=0), "msd": mkt.std(1, ddof=0)})
    bt.add_pooled_mfd(df, {"accounting_forecast": "am", "market_forecast": "mm", "accounting_sd": "asd",
                           "market_sd": "msd"})
    diff = float(np.abs(df["pooled_mfd"].to_numpy() - direct).max())
    return [("Pooled MFD formula", "PASS" if diff < 1e-12 else "FAIL",
             f"matches the SD of all 100 simulated forecasts (max difference {diff:.1e})")]


def check_column_detection():
    """Files with other column names are recognized through config/backtest/columns.json."""
    renamed = bt.detect_columns(["permno", "date", "ret_exc_lead1m", "prediction_market", "prediction_accounting"])
    no_return = bt.detect_columns(["id", "eom", "mfd"])
    ok = (renamed is not None and renamed["columns"]["id"] == "permno" and renamed["columns"]["date"] == "date"
          and bt.available_types(renamed["roles"]) == ["accounting_prediction", "market_prediction"]
          and no_return is None)
    return [("Column detection", "PASS" if ok else "FAIL",
             "alternative column names map to roles; a file without a return column is rejected")]


def check_strategy_types():
    """Every strategy type runs on every data file in data/ that supports it, with all built-in checks."""
    out = []
    found = bt.discover_datasets()
    for path, expected in EXPECTED_TYPES.items():
        name = bt.dataset_name(path)
        if not path.exists():
            out.extend(_skip(f"Strategy types offered for {name}", path))
            continue
        got = found.get(name, {}).get("types", [])
        out.append((f"Strategy types offered for {name}", "PASS" if got == expected else "FAIL",
                    f"{len(got)} types" + ("" if got == expected else f": {got}, expected {expected}")))
    for name, d in found.items():
        panel, info = _load(d["path"])
        failed = []
        for t in info["types"]:
            signal, direction = bt.resolve_type(t, info["roles"])
            res = bt.run_strategy(panel, bt.Strategy(name=t, signal=signal, strategy_type=t, direction=direction))
            failed += [f"{t}: {c['check']}" for c in bt.sanity_checks(res) if not c["ok"]]
        out.append((f"All strategy types run on {name}", "FAIL" if failed else "PASS",
                    f"failed: {failed}" if failed else f"{len(info['types'])} types, all built-in checks pass"))
    return out


TASK8_FILE = REPO_ROOT / "data" / "mfd_60_with_regimes.csv"


def check_regime_split():
    """Results by regime partition the months, match direct means, and use the signal-month timing."""
    if not MFD_FILE.exists():
        return _skip("Regime split", MFD_FILE)
    panel, info = _load(MFD_FILE)
    stressed = (panel.eom >= "2007-12-01") & (panel.eom <= "2009-06-30")       # NBER recession signal months
    panel = panel.assign(regime=np.where(stressed, "stressed", "calm"))
    labels = bt.regime_labels(panel)
    res = bt.run_strategy(panel, bt.Strategy(name="r", signal={"mfd": 1}, tail_pct=10))
    rs = bt.regime_summary(res, labels, None, "signal").set_index("regime")
    reg = bt.regimes_for(res.monthly.index, labels, "signal")
    direct = res.monthly.strategy_ret.groupby(reg.to_numpy()).mean()
    ok_months = rs.loc[["calm", "stressed"], "months"].sum() == reg.notna().sum() == len(res.monthly)
    ok_means = max(abs(rs.loc[k, "mean"] - direct[k]) for k in ("calm", "stressed")) < 1e-12
    ok_diff = abs(rs.loc["stressed − calm", "mean"] - (direct["stressed"] - direct["calm"])) < 1e-12
    ret_t = bt.regimes_for(pd.DatetimeIndex(["2007-12-31", "2008-01-31"]), labels, "return")
    sig_t = bt.regimes_for(pd.DatetimeIndex(["2007-12-31", "2008-01-31"]), labels, "signal")
    ok_timing = list(sig_t) == ["calm", "stressed"] and list(ret_t) == ["stressed", "stressed"]
    ok = ok_months and ok_means and ok_diff and ok_timing
    return [("Regime split", "PASS" if ok else "FAIL",
             f"{int(rs.loc['calm', 'months'])} calm + {int(rs.loc['stressed', 'months'])} stressed months; means and "
             f"difference match direct calculation; a Jan-2008 return counts under Dec-2007's regime"
             if ok else f"months {ok_months}, means {ok_means}, difference {ok_diff}, timing {ok_timing}")]


def check_regime_detection():
    """A regime column with another name and messy labels is found and cleaned; mixed months are flagged."""
    import tempfile
    rows = [("1", "2010-01-31", 0.01, 0.002, " Calm"), ("2", "2010-01-31", 0.02, 0.003, "calm"),
            ("1", "2010-02-28", 0.03, 0.001, "STRESSED"), ("2", "2010-02-28", 0.00, 0.004, "Stressed "),
            ("1", "2010-03-31", 0.01, 0.002, "calm"), ("2", "2010-03-31", 0.01, 0.005, "stressed")]
    df = pd.DataFrame(rows, columns=["permno", "date", "ret_exc_lead1m", "prediction_market", "market_regime"])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "regimes_test.csv"
        df.to_csv(path, index=False)
        panel, info = bt.load_dataset(path, verbose=False)
    ok = (info["columns"]["regime"] == "market_regime" and set(panel.regime) == {"calm", "stressed"}
          and list(info["regimes"]) == ["calm", "stressed"] and info["regime_mixed_months"] == 1
          and "regime" not in info["signals"])
    return [("Regime column detection", "PASS" if ok else "FAIL",
             "a `market_regime` column with labels like ' Calm' and 'STRESSED' is found and cleaned; a month with "
             "mixed labels is flagged" if ok else f"columns {info['columns']}, regimes {info['regimes']}, "
             f"mixed {info['regime_mixed_months']}")]


def check_task8_regime_file():
    """Task 8's file: only calm / stressed, one label per month, every month labelled."""
    if not TASK8_FILE.exists():
        return _skip("Task 8 regime file", TASK8_FILE)
    _, info = _load(TASK8_FILE)
    ok = (set(info["regimes"]) <= {"calm", "stressed"} and info["regime_mixed_months"] == 0
          and info["regime_unlabeled_months"] == 0)
    return [("Task 8 regime file", "PASS" if ok else "FAIL",
             f"regimes {info['regimes']}, {info['regime_mixed_months']} mixed months, "
             f"{info['regime_unlabeled_months']} unlabelled months")]


def check_size_range():
    """The market-cap range matches the older drop_size_pct, splits each month's stocks cleanly in two, and
    rejects an empty range."""
    if not MFD_FILE.exists():
        return _skip("Market-cap range", MFD_FILE)
    panel, _ = _load(MFD_FILE)
    sig = {"mfd": 1.0}
    old = bt.run_strategy(panel, bt.Strategy(name="old", signal=sig, drop_size_pct=20)).monthly.strategy_ret
    new = bt.run_strategy(panel, bt.Strategy(name="new", signal=sig, size_pct=[20, 100])).monthly.strategy_ret
    same = old.index.equals(new.index) and bool(np.allclose(old, new, atol=1e-15, equal_nan=True))
    small = bt.formation_panel(panel, bt.Strategy(name="small", signal=sig, size_pct=[0, 50]))
    large = bt.formation_panel(panel, bt.Strategy(name="large", signal=sig, size_pct=[50, 100]))
    full = bt.formation_panel(panel, bt.Strategy(name="all", signal=sig))
    split = (len(small) + len(large) == len(full)
             and not set(zip(small.id, small.fm)) & set(zip(large.id, large.fm))
             and bool((small.groupby("fm").me.max() <= large.groupby("fm").me.min()).all()))
    try:
        bt.Strategy(name="empty", signal=sig, size_pct=[60, 40])
        rejects = False
    except ValueError:
        rejects = True
    ok = same and split and rejects
    return [("Market-cap range", "PASS" if ok else "FAIL",
             "size_pct [20, 100] gives the same returns as drop_size_pct 20; the smaller and larger halves split "
             "every month's stocks with no overlap; an empty range is rejected"
             + ("" if ok else f" (same {same}, split {split}, rejects {rejects})"))]


def check_fama_macbeth():
    """Fama-MacBeth slopes match a direct month-by-month OLS, recover known slopes, and reproduce the numbers
    reported for mfd_60.csv."""
    import statsmodels.api as sm
    rng = np.random.default_rng(11)
    parts = []
    for m in range(60):                          # 60 months x 400 stocks; true slopes +2% (a) and -1% (b) on ranks
        a, b = rng.normal(size=400), rng.normal(size=400)
        ret = (0.02 * pd.Series(a).rank(pct=True) - 0.01 * pd.Series(b).rank(pct=True)).to_numpy()
        parts.append(pd.DataFrame({"fm": 2005 * 12 + m, "eom": pd.Timestamp("2005-01-31") + pd.offsets.MonthEnd(m),
                                   "ret": ret + rng.normal(0, 0.05, 400), "a": a, "b": b}))
    panel = pd.concat(parts, ignore_index=True)
    tbl, slopes = bt.fama_macbeth(panel, {"a": {"a": 1.0}, "b": {"b": 1.0}})
    direct = np.array([sm.OLS(g.ret, sm.add_constant(g[["a", "b"]].rank(pct=True))).fit().params[["a", "b"]]
                       for _, g in panel.groupby("fm")])
    gap = float(np.abs(slopes[["a", "b"]].to_numpy() - direct).max())
    est = tbl.set_index("variable").slope
    out = [("Fama-MacBeth vs direct OLS", "PASS" if gap < 1e-12 and abs(est["a"] - 0.02) < 0.006
            and abs(est["b"] + 0.01) < 0.006 else "FAIL",
            f"monthly slopes match statsmodels (max difference {gap:.1e}); recovers +2% and -1% as "
            f"{est['a'] * 100:+.2f}% and {est['b'] * 100:+.2f}%")]
    if not MFD_FILE.exists():
        return out + _skip("Fama-MacBeth on mfd_60.csv", MFD_FILE)
    panel, info = _load(MFD_FILE)
    names = ["cross_track_mfd", "accounting_disagreement", "market_disagreement", "accounting_prediction",
             "market_prediction", "size"]
    t = bt.fama_macbeth(panel, {n: bt.fm_variable(n, info["roles"], panel.columns) for n in names})[0]
    gap_row = t.set_index("variable").loc["cross_track_mfd"]
    ok = abs(gap_row.slope - (-0.004186)) < 5e-6 and abs(gap_row.t_nw - (-2.627)) < 0.005
    return out + [("Fama-MacBeth on mfd_60.csv", "PASS" if ok else "FAIL",
                   f"cross-track gap with forecasts and size: {gap_row.slope * 100:.2f}% a month, "
                   f"t = {gap_row.t_nw:.2f} (reported -0.42%, t = -2.63)")]


ALL_CHECKS = [check_reproduce_last_year, check_holding_vs_brute_force, check_ramp_up_modes,
              check_built_in_sanity_checks, check_pooled_mfd_formula, check_column_detection,
              check_strategy_types, check_regime_split, check_regime_detection, check_task8_regime_file,
              check_size_range, check_fama_macbeth]


def run_all():
    results = []
    for c in ALL_CHECKS:
        results.extend(c())
    return results


def test_backtester():
    """pytest entry point: every check passes or is skipped for missing data."""
    failed = [r for r in run_all() if r[1] == "FAIL"]
    assert not failed, failed


if __name__ == "__main__":
    res = run_all()
    for name, status, detail in res:
        print(f"{status:<5} {name:<44} {detail}")
    n = {s: sum(r[1] == s for r in res) for s in ("PASS", "FAIL", "SKIP")}
    print(f"\n{n['PASS']} passed, {n['FAIL']} failed, {n['SKIP']} skipped")
    sys.exit(1 if n["FAIL"] else 0)
