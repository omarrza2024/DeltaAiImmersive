"""Tests for yfinance response normalization (no network)."""

import pandas as pd

from finance_dashboard import data
from finance_dashboard.data import extract_close_prices


def test_extract_close_prices_single_ticker_flat_columns():
    df = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2))
    out = extract_close_prices(df, ["AAPL"])
    assert list(out.columns) == ["AAPL"]
    assert out["AAPL"].tolist() == [1.0, 2.0]


def test_extract_close_prices_single_ticker_multiindex():
    cols = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Volume", "AAPL")])
    df = pd.DataFrame({cols[0]: [1.0, 2.0], cols[1]: [100, 200]}, index=pd.date_range("2024-01-01", periods=2))
    out = extract_close_prices(df, ["AAPL"])
    assert list(out.columns) == ["AAPL"]


def test_extract_close_prices_multiple_tickers():
    cols = pd.MultiIndex.from_product([["Close"], ["AAPL", "MSFT"]])
    df = pd.DataFrame(
        {("Close", "AAPL"): [1.0, 2.0], ("Close", "MSFT"): [10.0, 20.0]},
        index=pd.date_range("2024-01-01", periods=2),
    )
    out = extract_close_prices(df, ["AAPL", "MSFT"])
    assert set(out.columns) == {"AAPL", "MSFT"}


def _prices(**columns):
    return pd.DataFrame(columns, index=pd.date_range("2024-01-01", periods=2))


def _reset_cache():
    data._fetch_complete_history.clear()
    data._incomplete.clear()


def test_fetch_history_retries_missing_tickers(monkeypatch):
    _reset_cache()
    calls = []

    def fake(tickers, period):
        calls.append(tickers)
        return _prices(SPY=[1.0, 2.0]) if len(calls) == 1 else _prices(QQQ=[3.0, 4.0])

    monkeypatch.setattr(data, "_download", fake)
    out = data.fetch_history(("SPY", "QQQ"), "5d")
    assert set(out.columns) == {"SPY", "QQQ"}
    assert calls == [["SPY", "QQQ"], ["QQQ"]]


def test_failed_download_is_not_cached_for_long(monkeypatch):
    _reset_cache()
    monkeypatch.setattr(data, "_INCOMPLETE_TTL_SECONDS", 0)
    monkeypatch.setattr(data, "_download", lambda tickers, period: pd.DataFrame())
    assert data.fetch_history(("SPY",), "5d").empty
    monkeypatch.setattr(data, "_download", lambda tickers, period: _prices(SPY=[1.0, 2.0]))
    assert not data.fetch_history(("SPY",), "5d").empty
