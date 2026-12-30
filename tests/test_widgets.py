"""Tests for ticker labels and ticker mentions (no network)."""

import pytest

from finance_dashboard.company_names import COMPANY_NAMES
from finance_dashboard.widgets import (
    POPULAR_TICKERS,
    label_for_ticker,
    mentioned_tickers,
    ticker_from_label,
)


def test_every_selectable_ticker_has_an_offline_name():
    assert [t for t in POPULAR_TICKERS if t not in COMPANY_NAMES] == []


@pytest.mark.parametrize("ticker, name", [("SLB", "Schlumberger"), ("DB", "Deutsche Bank")])
def test_labels_use_everyday_names(ticker, name):
    assert ticker in POPULAR_TICKERS
    label = label_for_ticker(ticker)
    assert label.endswith(name)
    assert ticker_from_label(label) == ticker


@pytest.mark.parametrize("text, expected", [
    ("what is the sentiment on Deutsche Bank", ["DB"]),
    ("news for TSLA now?", ["TSLA"]),
    ("any news on aapl", ["AAPL"]),
    ("how is the mood today", []),
])
def test_mentioned_tickers_matches_whole_words(text, expected):
    assert mentioned_tickers(text, POPULAR_TICKERS) == expected
