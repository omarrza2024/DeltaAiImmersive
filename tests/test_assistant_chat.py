"""The assistant answers what was asked, finds news, and shows picks compactly."""

import json

import pandas as pd
import pytest

from finance_dashboard.assistant import assistant as assistant_module
from finance_dashboard.assistant import live_data
from finance_dashboard.assistant import news as news_module
from finance_dashboard.assistant.assistant import InvestmentAssistant
from finance_dashboard.assistant.goal_parser import GoalParser
from finance_dashboard.assistant.knowledge import APP_KNOWLEDGE
from finance_dashboard.assistant.models import Recommendation
from finance_dashboard.assistant.news import Article, TickerNews, fetch_news, parse_yahoo_feed
from finance_dashboard.assistant.ui import _failure_message, _markdown, articles_html, pick_row_html
from finance_dashboard.recommender.models import (
    RecommendationResult,
    RiskLabel,
    StockRecommendation,
)
from finance_dashboard.recommender.universe import ETF_FALLBACK_HOLDINGS
from finance_dashboard.sentiment import SentimentUnavailableError


def stock(ticker, returns=0.2, volatility=0.3):
    return StockRecommendation(
        ticker=ticker, features={"returns": returns, "volatility": volatility},
        risk_score=0.5, risk_label=RiskLabel.MEDIUM, group_id=0,
    )


class FakeRecommender:
    def __init__(self):
        self.requests = []

    def recommend(self, request):
        self.requests.append(request)
        tickers = ["AAPL", "MSFT", "NVDA", "GOOGL"]
        return RecommendationResult(
            recommendations=[stock(t, returns=i / 10) for i, t in enumerate(tickers)], skipped={}, profile=None,
        )


def plan(intent, **values):
    return json.dumps({"intent": intent, **values})


def chat(*plans, reply="ok"):
    """An assistant whose router returns `plans` in order; records what the writer saw."""
    queue, seen = list(plans), []

    def llm(system, messages, *, json_mode=False, on_text=None):
        if json_mode:
            return queue.pop(0)
        seen.append(system + "\n" + "\n".join(m["content"] for m in messages))
        return reply

    recommender = FakeRecommender()
    assistant = InvestmentAssistant(chat_completion=llm, recommender=recommender)
    return assistant, assistant.new_state(), recommender, seen


@pytest.fixture
def looked_up(monkeypatch):
    calls = []

    def fake(ticker):
        calls.append(ticker)
        return TickerNews(ticker, (Article(f"{ticker} story", "https://x.com/a", "X", "2026-12-24"),))

    monkeypatch.setattr(assistant_module, "fetch_news", fake)
    return calls


@pytest.mark.parametrize("router_reply", [plan("answer"), "{}", "not json"])
def test_question_containing_many_never_runs_picks(router_reply):
    # "how many" used to match the phrase "any" and dump five stock picks.
    assistant, state, recommender, seen = chat(router_reply)
    reply = assistant.handle_message(state, "If I pick SPY, how many stocks get analyzed?")
    assert recommender.requests == [] and reply.recommendations == []
    assert "503" in seen[0]


def test_news_for_a_stock_outside_the_picks(looked_up):
    assistant, state, _, seen = chat(
        plan("recommend", sectors=["Tech"]), plan("answer", tickers=["DB"], needs=["news"]),
    )
    assistant.handle_message(state, "tech stocks please")
    reply = assistant.handle_message(state, "what's the news on Deutsche Bank?")
    assert looked_up == ["DB"] and list(reply.news) == ["DB"]
    assert "DB story" in seen[-1]


def test_follow_up_for_articles_keeps_the_topic(looked_up):
    assistant, state, _, _ = chat(
        plan("answer", tickers=["DB"], needs=["news"]), plan("answer", tickers=[], needs=["news"]),
    )
    assistant.handle_message(state, "sentiment on Deutsche Bank?")
    reply = assistant.handle_message(state, "can u get me the articles?")
    assert list(reply.news) == ["DB"]


@pytest.mark.parametrize("tickers", [["SPY", "QQQ", "DIA", "IWM"], []])
def test_market_question_gets_index_prices(monkeypatch, tickers):
    monkeypatch.setattr(assistant_module, "price_context", lambda t: "PRICES " + ",".join(t))
    assistant, state, _, seen = chat(plan("answer", tickers=tickers))
    assistant.handle_message(state, "How are the markets doing?")
    assert "PRICES SPY,QQQ,DIA,IWM" in seen[0]


def test_picks_that_fell_are_flagged_to_the_writer(monkeypatch):
    assistant, state, recommender, seen = chat(plan("recommend", sectors=["Tech"]))
    recommender.recommend = lambda _r: RecommendationResult(
        recommendations=[stock("ADBE", returns=-0.418), stock("AAPL", volatility=0.5)],
        skipped={}, profile=None)
    state.goal.max_volatility_pct = 35
    assistant.handle_message(state, "tech")
    assert "Lead with: Apple." in seen[0]
    assert "Adobe fell 41.8% over the past year, even though it has the highest match score." in seen[0]


def test_unknown_stock_is_not_looked_up(looked_up):
    assistant, state, _, seen = chat(plan("answer", tickers=["ZZZZQ"], needs=["news"]))
    assistant.handle_message(state, "news on zzzzq?")
    assert looked_up == [] and "NOT AVAILABLE" in seen[0]


def test_whole_market_then_one_sector_only_searches_that_sector():
    assistant, state, recommender, _ = chat(
        plan("recommend", any_sector=True), plan("recommend", sectors=["Energy"]),
    )
    assistant.handle_message(state, "any sector")
    assert set(ETF_FALLBACK_HOLDINGS["SPY"]) <= set(recommender.requests[0].custom_tickers)
    assistant.handle_message(state, "only energy")
    assert recommender.requests[1].universes == ("Energy",)
    assert recommender.requests[1].custom_tickers == ()


def test_asking_again_gives_different_picks():
    first = plan("recommend", sectors=["Tech"], max_recommendations=2)
    assistant, state, _, _ = chat(first, plan("recommend"))
    a = assistant.handle_message(state, "2 tech stocks")
    b = assistant.handle_message(state, "show me others")
    assert [r.stock.ticker for r in a.recommendations] == ["GOOGL", "NVDA"]
    assert [r.stock.ticker for r in b.recommendations] == ["MSFT", "AAPL"]


def test_picks_are_written_with_real_names_and_the_requested_sector():
    assistant, state, _, seen = chat(plan("recommend", sectors=["Tech"]))
    assistant.handle_message(state, "tech")
    assert "Google (Class A) (GOOGL), Tech:" in seen[0]


def test_interrupted_message_is_not_repeated():
    assistant, state, _, _ = chat(plan("answer"))
    state.messages.append({"role": "user", "content": "hello"})
    assistant.handle_message(state, "hello")
    assert [m["role"] for m in state.messages] == ["user", "assistant"]


def test_risk_word_sets_a_volatility_limit_and_bad_values_are_ignored():
    raw = plan("recommend", risk_preference="medium", target_annual_return_pct="12%",
               max_recommendations="lots", sectors="Tech", tickers=[None, "db"])
    result = GoalParser(chat_completion=lambda *a, **k: raw).plan([])
    assert result.goal_data["max_volatility_pct"] == 35
    assert result.goal_data["target_annual_return_pct"] == 12
    assert result.goal_data["max_recommendations"] is None
    assert result.goal_data["sectors"] is None and result.tickers == ["DB"]


# ---- news ----------------------------------------------------------------

FEED = """<rss><channel>
<item><title>Deutsche Bank raises outlook</title><link>https://finance.yahoo.com/a</link>
<pubDate>Thu, 24 Dec 2026 10:00:00 +0000</pubDate></item>
<item><title>Ten recipes for winter</title><link>https://finance.yahoo.com/b</link></item>
<item><title>Deutsche Bank bad link</title><link>javascript:alert(1)</link></item>
</channel></rss>"""


def test_yahoo_feed_keeps_only_articles_about_the_company():
    articles = parse_yahoo_feed(FEED, "DB")
    assert [(a.title, a.source, a.date) for a in articles] == [
        ("Deutsche Bank raises outlook", "Yahoo Finance", "2026-12-24")
    ]


def test_marketaux_limit_falls_back_to_yahoo_without_leaking_the_key(monkeypatch):
    def over_limit(_ticker):
        raise SentimentUnavailableError("HTTP 402 for https://api.marketaux.com/?api_token=SECRET")

    monkeypatch.setattr(news_module, "fetch_sentiment", over_limit)
    monkeypatch.setattr(news_module, "_yahoo_articles", lambda t: parse_yahoo_feed(FEED, t))
    result = fetch_news("DB")
    assert len(result.articles) == 1 and result.score is None
    assert "limit" in result.note and "SECRET" not in result.note


# ---- display -------------------------------------------------------------


def test_article_and_pick_html_is_escaped():
    news = TickerNews("DB", (Article("<script>x</script>", "javascript:alert(1)", "X", ""),))
    page = articles_html(news)
    assert "<script>" not in page and "href" not in page
    row = pick_row_html(Recommendation(stock("AAPL"), 71.0, ""), [1, 2, 3], show_match=False)
    assert "Match" not in row and "Apple" in row and "<svg" in row


def test_dollar_signs_are_not_read_as_formulas():
    assert _markdown("from $20 to \\$30") == "from \\$20 to \\$30"


def test_errors_shown_to_the_user_contain_no_internals():
    message = _failure_message(RuntimeError("429 rate limit for org_abc123"))
    assert "limit" in message and "org_" not in message


def test_knowledge_describes_the_real_tabs():
    assert "no \"Sentiment\" tab" in APP_KNOWLEDGE
    assert "SunDog" not in APP_KNOWLEDGE


def test_price_facts_give_true_year_to_date_and_range(monkeypatch):
    days = pd.bdate_range("2025-12-30", "2026-12-29")
    history = pd.DataFrame({"SPY": 100.0, "QQQ": 100.0}, index=days)
    history.loc[days[0], "SPY"] = 80.0   # before the last close of 2025
    history.loc[days[-1], "SPY"] = 110.0
    monkeypatch.setattr(live_data, "fetch_history", lambda *_: history)
    text = live_data.price_context(["SPY", "QQQ"])
    assert "past 12 months +37.5%, year-to-date +10.0%" in text
    assert "ranged from +0.0% (QQQ) to +37.5% (SPY)" in text
