"""InvestmentAssistant: decides what a message needs, fetches it, then answers.

Each turn: (1) a small model reads the message and says whether the user wants
picks or an answer, and which live data the answer needs; (2) Python fetches or
calculates that data; (3) the large model writes the reply from it. Numbers
never come from the model.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field, replace
from typing import Callable

from finance_dashboard.assistant.financials import financials_summary
from finance_dashboard.assistant.goal_parser import (
    GoalParser,
    TurnPlan,
    merge_goal,
    next_missing_question,
)
from finance_dashboard.assistant.knowledge import (
    ANSWER_SYSTEM,
    APP_KNOWLEDGE,
    ASK_SECTOR,
    PICKS_SYSTEM,
)
from finance_dashboard.assistant.live_data import price_context
from finance_dashboard.assistant.llm import ChatCompletion, groq_chat_completion
from finance_dashboard.assistant.matcher import score_match
from finance_dashboard.assistant.models import InvestmentGoal, Recommendation
from finance_dashboard.assistant.news import TickerNews, fetch_news, news_context
from finance_dashboard.company_names import COMPANY_NAMES
from finance_dashboard.models import UserInputError
from finance_dashboard.recommender.models import (
    FeatureName,
    RecommendationRequest,
    StrategyName,
)
from finance_dashboard.recommender.recommender import StockRecommender
from finance_dashboard.recommender.universe import (
    _SP500_BY_SECTOR,
    ETF_FALLBACK_HOLDINGS,
    PREDEFINED_UNIVERSES,
)
from finance_dashboard.widgets import POPULAR_TICKERS, mentioned_tickers

_log = logging.getLogger(__name__)

_SECTOR_NAMES = {
    "XLK": "Technology", "XLV": "Health Care", "XLF": "Financials", "XLE": "Energy",
    "XLY": "Consumer Discretionary", "XLP": "Consumer Staples", "XLI": "Industrials",
    "XLU": "Utilities", "XLC": "Communications", "XLRE": "Real Estate", "XLB": "Materials",
}
_SECTOR_OF = {t: _SECTOR_NAMES[etf] for etf, tickers in _SP500_BY_SECTOR.items() for t in tickers}
_KNOWN_TICKERS = set(POPULAR_TICKERS) | set(ETF_FALLBACK_HOLDINGS)

# Limits per message. News has a small daily allowance; SEC lookups are slow.
_MAX_NEWS, _MAX_FINANCIALS, _MAX_PRICES = 3, 2, 8
_HISTORY_MESSAGES = 10

_NEWS_WORDS = re.compile(r"\b(sentiment|news|articles?|headlines?|bullish|bearish)\b", re.I)
_FINANCIAL_WORDS = re.compile(
    r"\b(fundamentals?|financials?|revenue|profit|earnings|cash flow|balance sheet|debt|margins?|10-[kq]|sec)\b",
    re.I,
)
_MARKET_QUESTION = re.compile(
    r"\b(how|what|why)\b.*\b(the|stock) (stock )?(markets?|indexes|indices)\b.*\b(doing|today|now|up|down|look\w*|perform\w*|happening)\b",
    re.I,
)
_MARKET_ETFS = ["SPY", "QQQ", "DIA", "IWM"]
_NO_PREFERENCE = re.compile(
    r"\b(any|all|every) sectors?\b|\b(whatever|idk|no preference|not sure|surprise me)\b"
    r"|\b(i don'?t know|doesn'?t matter|just pick|pick for me|you pick)\b|^\W*(any|all)\W*$",
    re.I,
)


def get_watchlists_summary(username: str) -> str:
    """Return a compact plain-text summary of the user's watchlists for LLM context."""
    if not username:
        return ""
    try:
        from finance_dashboard.auth.db import get_db
        from finance_dashboard.watchlist import store
        db = get_db()
        if db is None:
            return ""
        watchlists = store.list_for_user(db, username)
        if not watchlists:
            return ""
        lines = [f"User's watchlists ({len(watchlists)}):"]
        for wl in watchlists:
            lines.append(f"- {wl['name']}: {', '.join(wl.get('tickers', [])) or '(empty)'}")
        return "\n".join(lines)
    except Exception:
        return ""


class LLMUnavailableError(RuntimeError):
    """Raised when the LLM call fails — surfaces the underlying reason."""


@dataclass
class AssistantState:
    """Per-user session state."""

    goal: InvestmentGoal = field(default_factory=InvestmentGoal)
    messages: list[dict] = field(default_factory=list)
    custom_tickers: tuple[str, ...] = ()  # optional override, mainly for tests
    whole_market: bool = False            # search the full S&P 500, not just the sector lists
    has_recommended: bool = False
    last_recommendations: list[Recommendation] = field(default_factory=list)
    shown_tickers: set[str] = field(default_factory=set)  # so "show me others" gives new ones
    # Stocks the conversation was last about, so "get me the articles" works.
    topic: list[str] = field(default_factory=list)
    username: str = ""


@dataclass
class AssistantReply:
    message: str
    recommendations: list[Recommendation] = field(default_factory=list)
    no_perfect_match: bool = False
    # Match scores only mean something when the user set a target to match.
    has_targets: bool = False
    news: dict[str, TickerNews] = field(default_factory=dict)
    sparklines: dict[str, list[float]] = field(default_factory=dict)


def _name(ticker: str) -> str:
    return COMPANY_NAMES.get(ticker, ticker)


def _has_targets(goal: InvestmentGoal) -> bool:
    return any(
        v is not None
        for v in (goal.target_annual_return_pct, goal.max_volatility_pct, goal.risk_preference)
    )


def _describe_goal(goal: InvestmentGoal) -> str:
    bits = []
    if goal.target_annual_return_pct is not None:
        bits.append(f"return target {goal.target_annual_return_pct:g}% a year")
    if goal.max_volatility_pct is not None:
        bits.append(f"volatility limit {goal.max_volatility_pct:g}%")
    if goal.risk_preference:
        bits.append(f"{goal.risk_preference} risk")
    if goal.sectors:
        everything = set(goal.sectors) == set(PREDEFINED_UNIVERSES)
        bits.append("all sectors" if everything else f"sectors: {', '.join(goal.sectors)}")
    return "; ".join(bits) or "nothing yet"


def _describe_pick(rec_stock, match: float, goal: InvestmentGoal) -> str:
    show_match = _has_targets(goal)
    # Name the list the user asked for: Google is in this app's Tech list even
    # though the S&P files it under Communications.
    sector = next(
        (s for s in goal.sectors or [] if rec_stock.ticker in PREDEFINED_UNIVERSES.get(s, [])),
        _SECTOR_OF.get(rec_stock.ticker),
    )
    line = (
        f"- {_name(rec_stock.ticker)} ({rec_stock.ticker})"
        f"{', ' + sector if sector else ''}: "
        f"1-year return {rec_stock.features.get('returns', 0) * 100:+.1f}%, "
        f"volatility {rec_stock.features.get('volatility', 0) * 100:.1f}%, "
        f"{rec_stock.risk_label.value}"
    )
    return line + (f", match {match:.0f}/100" if show_match else "")


class InvestmentAssistant:
    def __init__(
        self,
        chat_completion: ChatCompletion | None = None,
        recommender: StockRecommender | None = None,
    ):
        self._llm = chat_completion or groq_chat_completion
        self._recommender = recommender or StockRecommender()
        self._parser = GoalParser(chat_completion=self._llm)

    def new_state(self) -> AssistantState:
        return AssistantState()

    def handle_message(
        self,
        state: AssistantState,
        user_message: str,
        *,
        on_text: Callable[[str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> AssistantReply:
        """Answer one message. `on_text` and `on_status` let the page show progress."""
        status = on_status or (lambda _text: None)
        turn = {"role": "user", "content": user_message}
        # A turn interrupted by a page refresh is retried with the same message.
        if not state.messages or state.messages[-1] != turn:
            state.messages.append(turn)

        plan = self._plan(state)
        before = replace(state.goal)
        if plan.intent != "answer":
            merge_goal(state.goal, plan.goal_data)

        if self._wants_picks(state, plan, before, user_message):
            if plan.any_sector or (not state.goal.sectors and _NO_PREFERENCE.search(user_message)):
                state.goal.sectors = sorted(PREDEFINED_UNIVERSES)
                state.whole_market = True
            elif plan.goal_data.get("sectors"):
                state.whole_market = False
            if not state.goal.sectors:
                return self._ask_for_sector(state, on_text)
            if state.goal.max_recommendations is None:
                state.goal.max_recommendations = 5
            if state.has_recommended and state.goal == before:
                exclude = set(state.shown_tickers)  # same request again: show new ones
            else:
                exclude = set()
            return self._recommend(state, exclude, on_text, status)
        return self._answer(state, plan, user_message, on_text, status)

    # ---- understanding the message ------------------------------------

    def _plan(self, state: AssistantState) -> TurnPlan:
        recent = [
            {**m, "content": m["content"][:700]} for m in state.messages[-6:]
        ]
        if state.last_recommendations:
            picks = ", ".join(r.stock.ticker for r in state.last_recommendations)
            recent.insert(0, {"role": "system", "content": f"Picks already given: {picks}"})
        try:
            return self._parser.plan(recent)
        except UserInputError:
            return TurnPlan()  # unreadable plan: fall back to the rules below
        except Exception as exc:
            if "json" in str(exc).lower() or re.search(r"\b400\b", str(exc)):
                return TurnPlan()
            raise LLMUnavailableError(f"Goal parser failed: {exc}") from exc

    @staticmethod
    def _wants_picks(state, plan: TurnPlan, before: InvestmentGoal, message: str) -> bool:
        if plan.intent is not None:
            return plan.intent == "recommend"
        # No clear intent. A question never triggers picks; otherwise go by
        # whether the user gave the engine something new to work with.
        if "?" in message:
            return False
        if state.has_recommended:
            return state.goal != before
        return bool(state.goal.sectors) or _NO_PREFERENCE.search(message) is not None

    @staticmethod
    def _targets(state: AssistantState, plan: TurnPlan, message: str) -> tuple[list[str], set[str]]:
        """Which stocks to look up, and what about them."""
        tickers = [t for t in dict.fromkeys(plan.tickers) if t in _KNOWN_TICKERS]
        needs = set(plan.needs)
        if plan.intent is None:
            picks = [r.stock.ticker for r in state.last_recommendations]
            if _NEWS_WORDS.search(message):
                needs.add("news")
            if _FINANCIAL_WORDS.search(message):
                needs.add("financials")
            if needs:
                named = mentioned_tickers(message, list(dict.fromkeys(picks + list(POPULAR_TICKERS))))
                named = [t for t in picks if t in message] or named
                tickers = named or picks[:1 if needs == {"financials"} else _MAX_NEWS]
        if not tickers and _MARKET_QUESTION.search(message):
            tickers = list(_MARKET_ETFS)
        if set(tickers) >= {"SPY", "QQQ", "DIA"}:
            needs.add("price")
        if tickers:
            state.topic = tickers
        elif needs and plan.intent == "answer" and not plan.tickers:
            tickers = state.topic
        return tickers, needs

    # ---- answering ----------------------------------------------------

    def _answer(self, state, plan, message, on_text, status) -> AssistantReply:
        tickers, needs = self._targets(state, plan, message)
        news: dict[str, TickerNews] = {}
        live: list[str] = []

        unknown = [t for t in dict.fromkeys(plan.tickers) if t not in _KNOWN_TICKERS]
        if unknown and needs:
            live.append(f"NOT AVAILABLE in this app, so nothing was looked up: {', '.join(unknown)}.")
        if "news" in needs and tickers:
            status(f"Reading the news on {', '.join(_name(t) for t in tickers[:_MAX_NEWS])}")
            news = {t: fetch_news(t) for t in tickers[:_MAX_NEWS]}
            live.append(news_context(news))
        if "financials" in needs and tickers:
            status(f"Reading SEC filings for {', '.join(_name(t) for t in tickers[:_MAX_FINANCIALS])}")
            live.extend(financials_summary(t) for t in tickers[:_MAX_FINANCIALS])
        if "price" in needs and tickers:
            status("Checking prices")
            live.append(price_context(tickers[:_MAX_PRICES]))

        context = [f"The user's goal so far: {_describe_goal(state.goal)}."]
        if state.last_recommendations:
            context.append("Picks you already gave:\n" + "\n".join(
                _describe_pick(r.stock, r.match_score, state.goal) for r in state.last_recommendations
            ))
        watchlists = get_watchlists_summary(state.username)
        if watchlists:
            context.append(watchlists)
        context.append("LIVE DATA\n" + ("\n\n".join(live) if live else "Nothing was looked up for this message."))

        status("Thinking")
        text = self._write(
            f"{ANSWER_SYSTEM}\n{APP_KNOWLEDGE}",
            [{"role": "system", "content": "\n\n".join(context)}, *state.messages[-_HISTORY_MESSAGES:]],
            on_text,
        )
        return self._record(state, text, news=news)

    def _ask_for_sector(self, state, on_text) -> AssistantReply:
        try:
            text = self._write(
                f"{ANSWER_SYSTEM}\n{ASK_SECTOR}",
                [
                    {"role": "system", "content": (
                        f"Known so far: {_describe_goal(state.goal)}. "
                        f"Sectors available: {', '.join(PREDEFINED_UNIVERSES)}."
                    )},
                    *state.messages[-_HISTORY_MESSAGES:],
                ],
                on_text,
            )
        except LLMUnavailableError:
            text = next_missing_question(replace(state.goal, target_annual_return_pct=0, max_volatility_pct=0))
        return self._record(state, text)

    def _write(self, system: str, messages: list[dict], on_text) -> str:
        extra = {"on_text": on_text} if on_text else {}
        try:
            text = self._llm(system, messages, **extra).strip()
        except Exception as exc:
            raise LLMUnavailableError(f"Chat LLM failed: {exc}") from exc
        if not text:
            raise LLMUnavailableError("Chat LLM returned an empty reply")
        return text

    # ---- picking stocks -----------------------------------------------

    def _recommend(self, state, exclude: set[str], on_text, status) -> AssistantReply:
        goal = state.goal
        custom = state.custom_tickers
        if state.whole_market:
            custom = tuple(dict.fromkeys(custom + tuple(ETF_FALLBACK_HOLDINGS["SPY"])))
            status("Analyzing the S&P 500, this can take up to a minute")
        else:
            status(f"Analyzing {', '.join(goal.sectors)} stocks")
        try:
            result = self._recommender.recommend(RecommendationRequest(
                universes=tuple(goal.sectors),
                custom_tickers=custom,
                features=(FeatureName.VOLATILITY, FeatureName.RETURNS),
                strategy=StrategyName.KMEANS,
                period="1y",
            ))
        except UserInputError as exc:
            return self._record(state, f"I couldn't pick stocks just now. {exc}")
        except Exception as exc:
            _log.warning("Picking stocks failed: %s", type(exc).__name__)
            return self._record(state, "Market data is unavailable right now. Please try again in a minute.")

        # Best fit first. Without targets every stock fits equally, so the
        # highest past return leads instead of the riskiest stock.
        scored = sorted(
            [(s, score_match(s, goal)) for s in result.recommendations if s.ticker not in exclude],
            key=lambda p: (-p[1], -p[0].features.get("returns", 0.0)),
        )
        if not scored:
            return self._record(
                state, "That's every stock in those sectors. Add another sector, or ask me to search the whole S&P 500."
            )
        top = scored[: goal.max_recommendations]
        targets = _has_targets(goal)
        no_perfect_match = not any(score >= 80.0 for _, score in top)

        status("Writing it up")
        lines = [
            f"Request: {_describe_goal(goal)}. Analyzed {len(result.recommendations)} stocks.",
            "Picks:", *(_describe_pick(s, score, goal) for s, score in top),
        ]
        # Chosen here, not by the model, so a stock that crashed is never put
        # forward without saying so.
        best = top[0][0]
        lead = next((s for s, _ in top if s.features.get("returns", 0) > 0), best)
        lines.append(f"Lead with: {_name(lead.ticker)}.")
        if best.features.get("returns", 0) < 0:
            fell = f"{_name(best.ticker)} fell {abs(best.features['returns']) * 100:.1f}% over the past year"
            lines.append(f"You must also say: {fell}" + (
                ", even though it has the highest match score." if targets and lead is not best else "."
            ))
        if not targets:
            lines.append(
                "The user gave no return goal or risk level, so this is simply the highest past returns. "
                "Say so, and that giving one would sharpen the list."
            )
        if no_perfect_match:
            lines.append("None fit the request fully. Mention in the catch that these are the closest matches.")
        text = self._write(PICKS_SYSTEM, [{"role": "user", "content": "\n".join(lines)}], on_text)
        picks = [Recommendation(stock=s, match_score=round(score, 1), explanation=text) for s, score in top]
        state.has_recommended = True
        state.topic = [s.ticker for s, _ in top]
        state.last_recommendations = picks
        state.shown_tickers |= {s.ticker for s, _ in top}
        return self._record(
            state, text,
            recommendations=picks, no_perfect_match=no_perfect_match, has_targets=targets,
        )

    def _record(self, state: AssistantState, message: str, **extra) -> AssistantReply:
        state.messages.append({"role": "assistant", "content": message})
        return AssistantReply(message=message, **extra)
