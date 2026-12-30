"""News for the assistant: marketaux first, Yahoo Finance when it can't deliver.

marketaux scores each article but has a small daily limit. Yahoo has no scores,
so its articles are shown without one rather than with an invented number.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree

import requests
import streamlit as st

from finance_dashboard.company_names import COMPANY_NAMES
from finance_dashboard.sentiment import SentimentUnavailableError, fetch_sentiment

_log = logging.getLogger(__name__)
_YAHOO_RSS = "https://feeds.finance.yahoo.com/rss/2.0/headline"
_MAX_ARTICLES = 5


@dataclass(frozen=True)
class Article:
    title: str
    url: str
    source: str
    date: str                   # YYYY-MM-DD, or "" when unknown
    summary: str = ""
    score: float | None = None  # None when the source doesn't score articles


@dataclass(frozen=True)
class TickerNews:
    ticker: str
    articles: tuple[Article, ...] = ()
    score: float | None = None
    label: str | None = None
    note: str = ""              # why a score or the articles are missing


def _short_name(ticker: str) -> str:
    return COMPANY_NAMES.get(ticker, "").split(" (")[0]


def _mentions(text: str, ticker: str) -> bool:
    name = _short_name(ticker)
    if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE):
        return True
    # One- and two-letter symbols are too common as plain text ("A", "IT").
    pattern = rf"(?<!\w){re.escape(ticker)}(?!\w)" if len(ticker) > 2 else rf"[(:]\s?{re.escape(ticker)}\)"
    return re.search(pattern, text) is not None


def parse_yahoo_feed(xml: str, ticker: str) -> tuple[Article, ...]:
    """Articles that really mention the company; Yahoo's feed includes unrelated ones."""
    in_title, in_summary, seen = [], [], set()
    for item in ElementTree.fromstring(xml).iter("item"):
        title = (item.findtext("title") or "").strip()
        summary = re.sub(r"<[^>]+>", "", item.findtext("description") or "").strip()
        url = (item.findtext("link") or "").strip()
        if not title or not url.startswith(("http://", "https://")) or title.lower() in seen:
            continue
        seen.add(title.lower())
        try:
            date = parsedate_to_datetime(item.findtext("pubDate") or "").date().isoformat()
        except (TypeError, ValueError):
            date = ""
        host = re.sub(r"^www\.", "", url.split("/")[2])
        source = "Yahoo Finance" if host.endswith("yahoo.com") else host
        article = Article(title, url, source, date, summary[:300])
        if _mentions(title, ticker):
            in_title.append(article)
        elif _mentions(summary, ticker):
            in_summary.append(article)
    return tuple((in_title + in_summary)[:_MAX_ARTICLES])


@st.cache_data(ttl=1800, show_spinner=False)
def _yahoo_articles(ticker: str) -> tuple[Article, ...]:
    response = requests.get(
        _YAHOO_RSS,
        params={"s": ticker, "region": "US", "lang": "en-US"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=8,
    )
    response.raise_for_status()
    return parse_yahoo_feed(response.text, ticker)


def fetch_news(ticker: str) -> TickerNews:
    """Never raises: a failure comes back as a note the assistant can explain."""
    try:
        result = fetch_sentiment(ticker)
        if result.articles:
            return TickerNews(
                ticker,
                tuple(
                    Article(a.title, a.url, a.source, a.published_at[:10], a.description[:300], a.score)
                    for a in result.articles
                ),
                result.avg_score,
                result.label,
            )
        reason = "marketaux had no recent articles for it"
    except SentimentUnavailableError as exc:
        # Never pass this error on: request errors can contain the API key.
        over_limit = "HTTP 402" in str(exc) or "HTTP 429" in str(exc)
        reason = (
            "the daily limit of the scoring service (marketaux) is used up"
            if over_limit else "the scoring service (marketaux) didn't respond"
        )

    try:
        articles = _yahoo_articles(ticker)
    except Exception as exc:
        _log.warning("Yahoo news failed for %s: %s", ticker, type(exc).__name__)
        return TickerNews(ticker, note=f"No articles: {reason}, and Yahoo Finance didn't respond either.")
    if not articles:
        return TickerNews(ticker, note=f"No articles: {reason}, and Yahoo Finance had none about it.")
    return TickerNews(
        ticker, articles,
        note=f"No sentiment score today: {reason}. Showing Yahoo Finance articles instead, which have no scores.",
    )


def news_context(news: dict[str, TickerNews]) -> str:
    """The same articles as text for the model."""
    lines: list[str] = []
    for ticker, item in news.items():
        head = f"NEWS {_short_name(ticker) or ticker} ({ticker}):"
        if item.score is not None:
            count = len(item.articles)
            head += f" average sentiment {item.score:+.3f} ({item.label}) from {count} article{'s' if count != 1 else ''}."
        lines.append(f"{head} {item.note}".rstrip())
        for a in item.articles:
            score = f", score {a.score:+.2f}" if a.score is not None else ""
            lines.append(f'- "{a.title}" ({a.source}, {a.date}{score}) {a.summary[:200]}')
    if any(item.articles for item in news.values()):
        # Placed right after the articles because models otherwise just list them.
        lines.append(
            "HOW TO USE THE ARTICLES: the user already sees every title as a link under your reply, so do "
            "NOT list or quote titles. Open with 2-3 sentences saying what is going on at the company and "
            "whether that reads positive, negative or mixed. If there is no score, call it your own reading "
            "of the headlines and mention the missing score in the last sentence."
        )
    return "\n".join(lines)
