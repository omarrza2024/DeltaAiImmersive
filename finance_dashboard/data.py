"""Market data fetching and normalization."""

from __future__ import annotations

import threading
import time

import pandas as pd
import streamlit as st
import yfinance as yf

from finance_dashboard.company_names import COMPANY_NAMES
from finance_dashboard.config import CACHE_TTL_SECONDS

# yf.download collects results in module-level globals, so two sessions
# downloading at once overwrite each other's data.
_DOWNLOAD_LOCK = threading.Lock()

# Large requests go in chunks so other visitors get a turn at the lock.
# yfinance defaults to 2 threads per CPU core, far too few for a small server.
_CHUNK_SIZE = 60
_MAX_THREADS = 20

# Incomplete downloads are remembered only briefly, so a Yahoo hiccup heals fast.
_INCOMPLETE_TTL_SECONDS = 20
_incomplete: dict[tuple[tuple[str, ...], str], tuple[float, pd.DataFrame]] = {}


def extract_close_prices(df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """
    Normalize a yfinance download into a date-indexed DataFrame of adj. close prices.

    yfinance column layout differs for single vs. multiple tickers.
    """
    if df.empty:
        return df

    if len(tickers) == 1:
        if isinstance(df.columns, pd.MultiIndex):
            out = df["Close"].copy()
        else:
            out = df[["Close"]].copy()
        out.columns = [tickers[0]]
        return out

    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            out = df["Close"].copy()
        else:
            out = df.xs("Close", axis=1, level=0, drop_level=True)
    else:
        out = df[["Close"]].copy() if "Close" in df.columns else df.iloc[:, :1].copy()
    return out.sort_index()


def company_name(ticker: str) -> str | None:
    """Everyday company name for headers, cards and dropdowns."""
    return COMPANY_NAMES.get(ticker) or _yahoo_company_name(ticker)


@st.cache_data(ttl=86400, show_spinner=False)
def _yahoo_company_name(ticker: str) -> str | None:
    try:
        info = yf.Ticker(ticker).info or {}
        return info.get("shortName") or info.get("longName") or None
    except Exception:
        return None


class _IncompleteDownload(Exception):
    """Raised so st.cache_data does not store a download with missing tickers."""

    def __init__(self, prices: pd.DataFrame):
        super().__init__("incomplete download")
        self.prices = prices


def _download(tickers: list[str], period: str) -> pd.DataFrame:
    chunks = [
        _download_chunk(tickers[i:i + _CHUNK_SIZE], period)
        for i in range(0, len(tickers), _CHUNK_SIZE)
    ]
    chunks = [c for c in chunks if not c.empty]
    return pd.concat(chunks, axis=1).sort_index() if chunks else pd.DataFrame()


def _download_chunk(tickers: list[str], period: str) -> pd.DataFrame:
    with _DOWNLOAD_LOCK:
        df = yf.download(
            tickers,
            period=period,
            progress=False,
            auto_adjust=True,
            threads=min(len(tickers), _MAX_THREADS),
        )
    if df is None or df.empty:
        return pd.DataFrame()
    return extract_close_prices(df, tickers).dropna(axis=1, how="all")


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_complete_history(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    prices = _download(list(tickers), period)
    missing = [t for t in tickers if t not in prices.columns]
    if missing:
        retried = _download(missing, period)
        if not retried.empty:
            prices = retried if prices.empty else prices.join(retried, how="outer")
    if any(t not in prices.columns for t in tickers):
        raise _IncompleteDownload(prices)
    return prices


def fetch_history(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    """Adjusted close history for one or more tickers; missing ones are left out."""
    if not tickers:
        return pd.DataFrame()

    key = (tuple(tickers), period)
    recent = _incomplete.get(key)
    if recent and time.monotonic() - recent[0] < _INCOMPLETE_TTL_SECONDS:
        return recent[1].copy()
    try:
        prices = _fetch_complete_history(*key)
    except _IncompleteDownload as exc:
        _incomplete[key] = (time.monotonic(), exc.prices)
        return exc.prices.copy()
    _incomplete.pop(key, None)
    return prices
