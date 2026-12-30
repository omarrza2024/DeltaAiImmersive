"""Works out what the user wants this turn, and extracts their investing goal."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from finance_dashboard.assistant.llm import ChatCompletion, groq_chat_completion
from finance_dashboard.assistant.models import InvestmentGoal
from finance_dashboard.models import UserInputError
from finance_dashboard.recommender.universe import PREDEFINED_UNIVERSES

_SYSTEM_PROMPT = f"""You read a chat inside a stock app and decide how to handle the user's LATEST message.
Return ONLY a JSON object with exactly these keys:

intent: "recommend" or "answer".
  "recommend" ONLY if the latest message asks you to pick, suggest or find stocks for them, asks for
  different picks, changes a requirement for picks already given, states what they want from an
  investment, or answers your question about their sectors, return or risk.
  "answer" for everything else: questions about the app, how something is calculated, how many or which
  stocks it covers, a specific stock, news, articles, prices, markets, finance, and small talk. A
  question that merely mentions the Recommender or an ETF is "answer".
any_sector: true only if intent is "recommend" and they have no sector preference or want the whole
  market or the S&P 500. Otherwise false.
tickers: US ticker symbols the latest message is about, e.g. Deutsche Bank -> "DB". Resolve "it",
  "them", "the articles" and "that one" from the earlier messages. If it refers to picks already given,
  list those. For the overall market use ["SPY","QQQ","DIA","IWM"] with needs ["price"]. [] if none.
needs: any of "news" (sentiment, articles, headlines, why it moved), "financials" (revenue, profit,
  debt, fundamentals, SEC), "price" (price, return, performance, volatility, comparing stocks, whether
  to buy). ALWAYS [] for questions about the app itself, how it works, what it covers or where its
  data comes from, and for general concepts.
target_annual_return_pct: number, e.g. 10 for 10%. null if not mentioned.
max_volatility_pct: number, only if they gave a volatility or risk %. Else null.
risk_preference: "low" (conservative, safe), "medium" (moderate, balanced) or "high" (aggressive,
  growth). null if no risk word was used.
sectors: array from {sorted(PREDEFINED_UNIVERSES)}. Map everyday words: healthcare -> Medical,
  banks -> Finance, oil -> Energy, AI or software -> Tech. null if not mentioned.
max_recommendations: integer. "a couple" or "a few" -> 3, "a handful" -> 5. null if not mentioned.

Never invent a value the user did not give. If they changed their mind, use the newest value.
"""

_QUESTIONS = [
    ("target_annual_return_pct", "What annual return are you targeting (e.g. 8%, 12%)?"),
    ("max_volatility_pct", "What's the maximum volatility/risk you're willing to accept? (say low, moderate, high, or a % like 20%)"),
    ("sectors", f"Which sectors interest you? Options: {', '.join(sorted(PREDEFINED_UNIVERSES))}."),
    ("max_recommendations", "How many recommendations would you like (e.g. 3, 5, 10)?"),
]

# A risk word also sets a volatility limit, so "moderate" can't return wild stocks.
_RISK_CAPS = {"low": 20.0, "medium": 35.0, "high": 60.0}
_NEEDS = {"news", "financials", "price"}


@dataclass
class TurnPlan:
    """How to handle one message. `intent` is None if the model didn't say."""

    intent: str | None = None
    any_sector: bool = False
    tickers: list[str] = field(default_factory=list)
    needs: set[str] = field(default_factory=set)
    goal_data: dict = field(default_factory=dict)


def next_missing_question(goal: InvestmentGoal) -> str | None:
    """Return the next predefined question for a field the user hasn't answered."""
    for name, question in _QUESTIONS:
        value = getattr(goal, name)
        if value is None or (isinstance(value, list) and not value):
            return question
    return None


def merge_goal(goal: InvestmentGoal, data: dict) -> InvestmentGoal:
    """Copy the values the user gave into `goal`, leaving the rest alone."""
    sectors = data.get("sectors")
    if sectors:
        unknown = [s for s in sectors if s not in PREDEFINED_UNIVERSES]
        if unknown:
            raise UserInputError(
                f"Unknown sector(s): {', '.join(unknown)}. "
                f"Supported: {', '.join(sorted(PREDEFINED_UNIVERSES))}."
            )
        goal.sectors = sectors

    if data.get("target_annual_return_pct") is not None:
        goal.target_annual_return_pct = float(data["target_annual_return_pct"])
    if data.get("max_volatility_pct") is not None:
        goal.max_volatility_pct = float(data["max_volatility_pct"])
    if data.get("max_recommendations") is not None:
        goal.max_recommendations = max(1, min(20, int(data["max_recommendations"])))
    pref = data.get("risk_preference")
    if pref in ("low", "medium", "high"):
        goal.risk_preference = pref
    return goal


def _number(value) -> float | None:
    """The model sometimes answers "10%" instead of 10."""
    try:
        return float(str(value).strip().rstrip("%"))
    except ValueError:
        return None


def _strings(value) -> list[str]:
    return [v for v in value if isinstance(v, str) and v.strip()] if isinstance(value, list) else []


class GoalParser:
    def __init__(self, chat_completion: ChatCompletion | None = None):
        self._llm = chat_completion or groq_chat_completion

    def _ask(self, messages: list[dict]) -> dict:
        raw = self._llm(_SYSTEM_PROMPT, messages, json_mode=True)
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise UserInputError(f"LLM returned invalid JSON: {raw[:120]}") from exc
        if not isinstance(data, dict):
            raise UserInputError("LLM returned JSON that isn't an object")
        return data

    def update(self, goal: InvestmentGoal, messages: list[dict]) -> InvestmentGoal:
        """Merge any newly-extracted fields into the existing goal."""
        return merge_goal(goal, self._ask(messages))

    def plan(self, messages: list[dict]) -> TurnPlan:
        data = self._ask(messages)
        intent = data.get("intent")
        data["sectors"] = [s for s in _strings(data.get("sectors")) if s in PREDEFINED_UNIVERSES] or None
        for key in ("target_annual_return_pct", "max_volatility_pct", "max_recommendations"):
            data[key] = _number(data.get(key))
        if data.get("max_volatility_pct") is None:
            data["max_volatility_pct"] = _RISK_CAPS.get(data.get("risk_preference"))
        return TurnPlan(
            intent=intent if intent in ("recommend", "answer") else None,
            any_sector=data.get("any_sector") is True,
            tickers=[t.upper().strip() for t in _strings(data.get("tickers"))],
            needs=_NEEDS & set(_strings(data.get("needs"))),
            goal_data=data,
        )
