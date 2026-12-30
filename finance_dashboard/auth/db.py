"""MongoDB connection factory. Reads MONGO_URI from Streamlit secrets or env.

Guests (not signed in) transparently share an in-memory mongomock DB held
in session_state — so Watchlist and chat history features work without an
account. The guest DB survives Streamlit reruns within one browser tab but
not hard refreshes, which is the trial nature of guest mode.
"""

from __future__ import annotations

import os

DB_NAME = "tradematrix"
_GUEST_DB_KEY = "_guest_mongomock_db"
# Session-state key storing the last connection-failure reason, so the
# sign-in gate can tell the user WHY auth is unavailable (dead cluster vs.
# missing config) instead of a generic "not configured" message.
_DB_ERROR_KEY = "_mongo_connect_error"


def get_mongo_uri() -> str | None:
    try:
        import streamlit as st
        return st.secrets.get("MONGO_URI") or os.getenv("MONGO_URI")
    except Exception:
        return os.getenv("MONGO_URI")


def _mongo_client_kwargs() -> dict:
    """MongoClient kwargs — includes certifi's CA bundle so Atlas TLS verifies on macOS."""
    kwargs = {"serverSelectionTimeoutMS": 5000}
    try:
        import certifi
        kwargs["tlsCAFile"] = certifi.where()
    except ImportError:
        pass  # SRV URIs on Linux typically have system CAs available.
    return kwargs


def _get_guest_db():
    """In-memory mongomock DB scoped to the current browser session."""
    import streamlit as st
    if _GUEST_DB_KEY not in st.session_state:
        import mongomock
        st.session_state[_GUEST_DB_KEY] = mongomock.MongoClient()[DB_NAME]
    return st.session_state[_GUEST_DB_KEY]


def _record_db_error(exc: Exception) -> None:
    """Stash a human-readable reason on session_state so render_signin_gate
    can surface it. Falls back silently if streamlit isn't importable."""
    try:
        import streamlit as st
        st.session_state[_DB_ERROR_KEY] = f"{type(exc).__name__}: {exc}"
    except Exception:
        pass


def get_last_db_error() -> str | None:
    """Return the last recorded DB connection error, for UI messaging."""
    try:
        import streamlit as st
        return st.session_state.get(_DB_ERROR_KEY)
    except Exception:
        return None


def get_db():
    """Return the Mongo Database handle for the current session.

    - Signed-in user → real MongoDB (or None when unconfigured/unreachable).
    - Guest         → session-scoped mongomock DB (so Watchlist works).

    Any connection failure (dead Atlas cluster, DNS SRV lookup failure,
    auth error, TLS error) is caught and surfaced through get_last_db_error;
    we never let pymongo raise out of here, otherwise the entire app page
    crashes before the sign-in gate can render.

    The auth.ui import is deferred to avoid a circular import.
    """
    try:
        from finance_dashboard.auth.ui import is_guest
        if is_guest():
            return _get_guest_db()
    except Exception:
        pass  # auth.ui not importable yet — fall through to real Mongo

    uri = get_mongo_uri()
    if not uri:
        return None

    # Build the client inside a cached resource so Streamlit doesn't open a
    # new connection every rerun. If construction raises (DNS/SRV failure,
    # auth error, invalid URI), record and return None instead of crashing.
    try:
        import streamlit as st

        @st.cache_resource(show_spinner=False)
        def _client(u: str):
            from pymongo import MongoClient
            return MongoClient(u, **_mongo_client_kwargs())

        return _client(uri)[DB_NAME]
    except Exception as exc:
        _record_db_error(exc)
        return None
