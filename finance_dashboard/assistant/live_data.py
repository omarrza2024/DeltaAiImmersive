"""Price facts for the assistant, computed the same way as the Prices tab."""

from __future__ import annotations

from finance_dashboard.analytics import annualized_volatility, period_pct_change
from finance_dashboard.company_names import COMPANY_NAMES
from finance_dashboard.data import fetch_history

_MONTH = 21  # trading days


def price_context(tickers: list[str]) -> str:
    try:
        history = fetch_history(tuple(tickers), "1y")
    except Exception:
        return f"PRICES: the Yahoo Finance lookup failed for {', '.join(tickers)}. Try again in a minute."
    lines, yearly = [], {}
    for ticker in tickers:
        name = f"{COMPANY_NAMES.get(ticker, ticker)} ({ticker})"
        series = history[ticker].dropna() if ticker in history.columns else None
        if series is None or len(series) < 2:
            lines.append(f"PRICES {name}: Yahoo Finance returned nothing just now.")
            continue
        month = series.iloc[-(_MONTH + 1):]
        yearly[ticker] = period_pct_change(series)
        last_year = series[series.index.year < series.index[-1].year]
        ytd = f"year-to-date {(series.iloc[-1] / last_year.iloc[-1] - 1) * 100:+.1f}%, " if len(last_year) else ""
        lines.append(
            f"PRICES {name}, as of {series.index[-1]:%Y-%m-%d}: last close ${series.iloc[-1]:,.2f}, "
            f"last trading day {period_pct_change(series.iloc[-2:]):+.2f}%, past month {period_pct_change(month):+.1f}%, "
            f"past 12 months {yearly[ticker]:+.1f}%, {ytd}"
            f"annualized volatility {annualized_volatility(series.pct_change().dropna()) * 100:.1f}%, "
            f"12-month range ${series.min():,.2f} to ${series.max():,.2f}."
        )
    if len(yearly) > 1:
        # Worked out here because models misjudge ranges ("double-digit gains" for 6-9%).
        best, worst = max(yearly, key=yearly.get), min(yearly, key=yearly.get)
        lines.append(
            f"PRICE SUMMARY: past 12 months ranged from {yearly[worst]:+.1f}% ({worst}) to {yearly[best]:+.1f}% ({best})."
        )
    lines.append(
        "HOW TO USE THE PRICES: keep each figure with its own period label, call the last trading day by its "
        "date rather than \"today\", and don't add descriptions such as \"double-digit\" or \"solid\"."
    )
    return "\n".join(lines)


def sparklines(tickers: list[str], points: int = 40) -> dict[str, list[float]]:
    """About 40 evenly spaced prices per ticker, enough for a tiny chart."""
    try:
        history = fetch_history(tuple(tickers), "1y")
    except Exception:
        return {}
    out = {}
    for ticker in tickers:
        if ticker in history.columns:
            values = history[ticker].dropna().tolist()
            step = max(1, len(values) // points)
            out[ticker] = values[::step] + (values[-1:] if values else [])
    return out
