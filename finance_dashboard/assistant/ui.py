"""Streamlit chat page for the investment assistant."""

from __future__ import annotations

import html
import logging
import time

import streamlit as st
import streamlit.components.v1 as components

from finance_dashboard.assistant.assistant import (
    AssistantReply,
    AssistantState,
    InvestmentAssistant,
    LLMUnavailableError,
)
from finance_dashboard.assistant.financials import (
    FinancialsUnavailableError,
    fetch_company_memo,
    render_memo_markdown,
)
from finance_dashboard.assistant.live_data import sparklines
from finance_dashboard.assistant.llm import get_api_key
from finance_dashboard.assistant.models import Recommendation
from finance_dashboard.assistant.news import TickerNews, fetch_news
from finance_dashboard.assistant.styles import CHAT_CSS
from finance_dashboard.auth import chats
from finance_dashboard.auth.db import get_db
from finance_dashboard.auth.ui import (
    current_chat_id,
    current_user,
    ensure_chat,
    is_guest,
    render_signin_gate,
)
from finance_dashboard.data import company_name
from finance_dashboard.recommender.models import RiskLabel

_log = logging.getLogger(__name__)

_STATE_KEY = "assistant_state"
_HISTORY_KEY = "assistant_history"  # list of (role, content, AssistantReply | None)
_PENDING_KEY = "_assistant_pending_prompt"
_NEW_CHAT_KEY = "_assistant_new_chat"

_GREEN, _RED, _AMBER = "#00E676", "#FF3B30", "#FFB800"
_RISK_DOT = {
    RiskLabel.LOW: _GREEN,
    RiskLabel.MEDIUM: _AMBER,
    RiskLabel.HIGH_POSITIVE: _RED,
    RiskLabel.HIGH_NEGATIVE: _RED,
}

_IDEAS = [
    "Pick 5 stocks for me with moderate risk",
    "What's the latest news on Nvidia?",
    "How is the risk score calculated?",
    "How are the markets doing?",
]


# ---- session -----------------------------------------------------------


def _session() -> tuple[InvestmentAssistant, AssistantState]:
    if _STATE_KEY not in st.session_state:
        assistant = InvestmentAssistant()
        st.session_state[_STATE_KEY] = (assistant, assistant.new_state())
        st.session_state[_HISTORY_KEY] = []
        st.session_state.pop(_PENDING_KEY, None)
    assistant, state = st.session_state[_STATE_KEY]
    state.username = current_user() or ""
    return assistant, state


def _save(role: str, content: str) -> None:
    """Store a message in the user's saved chats. Failing must not break the chat."""
    db, username = get_db(), current_user()
    if db is None or not username:
        return
    try:
        if current_chat_id() is None:
            st.session_state[_NEW_CHAT_KEY] = True
        chat_id = ensure_chat(db, username, first_message=content)
        chats.append_message(db, username, chat_id, role=role, content=content)
    except Exception as exc:
        _log.warning("Saving chat message failed: %s", type(exc).__name__)


def _submit(text: str) -> None:
    st.session_state[_HISTORY_KEY].append(("user", text, None))
    st.session_state[_PENDING_KEY] = text
    _save("user", text)


# ---- pieces of a reply -------------------------------------------------


def _markdown(text: str) -> str:
    # Streamlit reads $...$ as a formula, which garbles "from $20 to $30".
    return text.replace("\\$", "$").replace("$", "\\$")


def _sparkline_svg(values: list[float]) -> str:
    if len(values) < 2:
        return ""
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    points = " ".join(
        f"{i / (len(values) - 1) * 100:.1f},{22 - (v - low) / span * 20:.1f}" for i, v in enumerate(values)
    )
    color = _GREEN if values[-1] >= values[0] else _RED
    return (
        f'<svg viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true"><polyline points="{points}" '
        f'fill="none" stroke="{color}" stroke-width="1.5" vector-effect="non-scaling-stroke"/></svg>'
    )


def pick_row_html(rec: Recommendation, spark: list[float], show_match: bool) -> str:
    stock = rec.stock
    returns = stock.features.get("returns", 0) * 100
    volatility = stock.features.get("volatility", 0) * 100
    match = f"Match {rec.match_score:.0f}/100 · " if show_match else ""
    return (
        '<div class="pick">'
        f'<div class="who"><b>{html.escape(stock.ticker)}</b>{html.escape(company_name(stock.ticker) or "")}'
        f"<small>{match}Volatility {volatility:.0f}%</small></div>"
        f'<div class="spark">{_sparkline_svg(spark)}</div>'
        f'<div class="num" style="color:{_GREEN if returns >= 0 else _RED}">{returns:+.1f}%<small>1 year</small></div>'
        f'<div class="risk" style="--dot:{_RISK_DOT.get(stock.risk_label, "#8A929C")}">'
        f"{html.escape(stock.risk_label.value.replace('High Risk (', 'High (').replace(' Risk', ' risk'))}</div>"
        "</div>"
    )


def articles_html(news: TickerNews) -> str:
    rows = []
    for a in news.articles:
        title = html.escape(a.title)
        if a.url.startswith(("https://", "http://")):
            title = f'<a href="{html.escape(a.url, quote=True)}" target="_blank" rel="noopener noreferrer">{title}</a>'
        meta = [a.source, a.date] + ([f"score {a.score:+.2f}"] if a.score is not None else [])
        rows.append(f'<div class="article">{title}<small>{html.escape(" · ".join(m for m in meta if m))}</small></div>')
    note = f'<div class="news-note">{html.escape(news.note)}</div>' if news.note else ""
    return f"<div>{note}{''.join(rows)}</div>".replace("\n", " ")


@st.cache_data(ttl=3600, show_spinner=False)
def _memo_markdown(ticker: str) -> str:
    return render_memo_markdown(fetch_company_memo(ticker))


def _render_picks(reply: AssistantReply, turn: int) -> None:
    picks = reply.recommendations
    with st.expander(f"View {len(picks)} pick{'s' if len(picks) != 1 else ''}"):
        st.markdown(
            "<div>" + "".join(
                pick_row_html(r, reply.sparklines.get(r.stock.ticker, []), reply.has_targets) for r in picks
            ) + "</div>",
            unsafe_allow_html=True,
        )
        # Loaded on demand: filings are slow and the news allowance is small.
        ticker = st.pills(
            "See news and SEC financials for", [r.stock.ticker for r in picks], key=f"chat-detail-{turn}"
        )
        if not ticker:
            return
        with st.spinner(f"Loading {ticker}…"):
            if ticker not in reply.news:
                reply.news[ticker] = fetch_news(ticker)
            try:
                memo = _memo_markdown(ticker)
            except FinancialsUnavailableError as exc:
                memo = f"SEC financials aren't available: {exc}"
        st.markdown(articles_html(reply.news[ticker]), unsafe_allow_html=True)
        st.markdown(_markdown(memo))


def _render_articles(reply: AssistantReply) -> None:
    for ticker, news in reply.news.items():
        if not news.articles:
            continue
        score = f" · {news.label} {news.score:+.2f}" if news.score is not None else ""
        count = len(news.articles)
        title = f"{count} article{'s' if count != 1 else ''} on {company_name(ticker) or ticker}{score}"
        with st.expander(title, expanded=len(reply.news) == 1):
            st.markdown(articles_html(news), unsafe_allow_html=True)


def _render_reply(content: str, reply: AssistantReply | None, turn: int) -> None:
    st.markdown(_markdown(content))
    if reply is None:
        return
    if reply.recommendations:
        _render_picks(reply, turn)
    else:
        _render_articles(reply)


def _render_user(content: str) -> None:
    text = html.escape(content).replace("\n", "<br>")
    st.html(f'<div class="chat-user"><div>{text}</div></div>')


def _render_welcome() -> None:
    st.html(
        '<div class="chat-hello"><strong>What would you like to know?</strong>'
        "<p>Ask about a stock, the news, the market, or how anything here works.</p></div>"
    )
    with st.container(key="chat_ideas"):
        for row in (_IDEAS[:2], _IDEAS[2:]):
            for column, idea in zip(st.columns(2), row):
                column.button(idea, key=f"idea-{idea}", on_click=_submit, args=(idea,), use_container_width=True)


# ---- page --------------------------------------------------------------


def _follow_newest(turn: int) -> None:
    """Scroll to the newest message, and keep up while a reply is being written.

    Runs once per message (its text only changes with `turn`). It stops as soon
    as the reply is finished or the reader scrolls up, so opening a panel or
    re-reading never makes the page jump.
    """
    components.html(
        f"""<script>
        // message {turn}
        const doc = window.parent.document;
        const box = doc.querySelector('.st-key-assistant_history');
        if (box) {{
          let follow = true, wasLive = false;
          const down = () => {{ box.scrollTop = box.scrollHeight; }};
          const stop = (e) => {{ if (e.type !== 'wheel' || e.deltaY < 0) follow = false; }};
          box.addEventListener('wheel', stop, {{passive: true}});
          box.addEventListener('touchmove', stop, {{passive: true}});
          down(); [60, 200, 500].forEach(t => setTimeout(() => follow && down(), t));
          new MutationObserver(() => {{
            const live = !!box.querySelector('.chat-live');
            if (follow && (live || wasLive)) down();
            if (wasLive && !live) setTimeout(() => {{ if (follow) down(); follow = false; }}, 250);
            wasLive = live;
          }}).observe(box, {{childList: true, subtree: true, characterData: true}});
        }}
        </script>""",
        height=0,
    )


def _failure_message(exc: Exception) -> str:
    text = str(exc).lower()
    if "429" in text or "rate limit" in text or "rate_limit" in text:
        return "I've hit my usage limit for the moment. Give it a minute and ask again."
    return "I couldn't reach the AI service just now. Please try again in a moment."


def _generate(assistant: InvestmentAssistant, state: AssistantState, prompt: str, slot) -> None:
    """Write the reply into `slot` as it arrives, then store it."""
    last_draw = 0.0

    def show_status(text: str) -> None:
        slot.html(f'<div class="chat-status chat-live"><i></i>{html.escape(text)}…</div>')

    def show_text(text: str) -> None:
        nonlocal last_draw
        if time.monotonic() - last_draw > 0.05:  # smooth, without flooding the browser
            last_draw = time.monotonic()
            slot.markdown(_markdown(text) + ' <span class="chat-live"></span>', unsafe_allow_html=True)

    show_status("Thinking")
    try:
        reply = assistant.handle_message(state, prompt, on_text=show_text, on_status=show_status)
        if reply.recommendations:
            reply.sparklines = sparklines([r.stock.ticker for r in reply.recommendations])
        message = reply.message
    except LLMUnavailableError as exc:
        _log.warning("Assistant failed: %s", type(exc.__cause__ or exc).__name__)
        reply, message = None, _failure_message(exc)

    st.session_state[_HISTORY_KEY].append(("assistant", message, reply))
    st.session_state.pop(_PENDING_KEY, None)
    _save("assistant", message)


@st.fragment
def _chat() -> None:
    """The chat reruns on its own, so sending a message doesn't reload every tab."""
    st.html(CHAT_CSS)
    assistant, state = _session()
    typed = st.chat_input("Ask about a stock, the market, or this app", key="assistant_input")
    if typed and typed.strip():
        _submit(typed.strip())

    history = st.session_state[_HISTORY_KEY]
    pending = st.session_state.get(_PENDING_KEY)
    with st.container(height=620, border=False, key="assistant_history"):
        # A placeholder, so the suggestions vanish as soon as a message is sent.
        welcome = st.empty()
        if not history:
            with welcome.container():
                _render_welcome()
        for turn, (role, content, reply) in enumerate(history):
            if role == "user":
                _render_user(content)
            else:
                # Same nesting as a reply being written below. Otherwise the first
                # click inside it would rebuild it and fold an open panel shut.
                with st.container(key=f"chat-bot-{turn}"):
                    with st.empty().container():
                        _render_reply(content, reply, turn)
        if pending:
            turn = len(history)
            with st.container(key=f"chat-bot-{turn}"):
                slot = st.empty()

    _follow_newest(len(history) + bool(pending) if pending else len(history))
    if not pending:
        return

    _generate(assistant, state, pending, slot)
    if st.session_state.pop(_NEW_CHAT_KEY, False):
        st.rerun()  # full reload once, so the new chat shows up in the sidebar
    with slot.container():
        _render_reply(*history[-1][1:], turn)


def render_assistant_tab() -> None:
    # Locked for guests: every message costs API credits, and the chat relies
    # on the signed-in user's saved chats and watchlists.
    if is_guest():
        render_signin_gate(
            headline="Sign in to use the Investment Assistant",
            subcopy="The AI chat is only available to signed-in users. "
                    "Create a free account to save your chats and preferences.",
        )
        return

    if not get_api_key():
        st.error(
            "**Groq API key missing.** Add `GROQ_API_KEY = \"gsk_...\"` to "
            "`.streamlit/secrets.toml`, then rerun the app."
        )
        return
    _chat()
