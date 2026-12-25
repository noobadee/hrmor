"""Streamlit chat UI for the secure HR assistant, behind a Clerk login.

Run with:  PYTHONPATH=src uv run streamlit run src/app/streamlit_app.py
"""

import logging
import os
import uuid

import streamlit as st

from app import config
from app.auth import PROVIDER, is_open_mode_allowed, is_provider_configured
from logging_config import configure_logging
from pipeline import (
    INPUT_BLOCKED_MESSAGE,
    OUTPUT_BLOCKED_MESSAGE,
    ask,
    build_hr_assistant,
)
from tracing import check_langsmith_tracing, enable_tracing

logger = logging.getLogger(__name__)


def _auth_configured() -> bool:
    """Report whether Clerk login is configured.

    Returns:
        False if the secrets file or its ``[auth.clerk]`` section is missing.
    """
    try:
        return is_provider_configured(st.secrets)
    except FileNotFoundError:
        logger.warning("No Streamlit secrets file could be loaded.")
        return False


def _require_access() -> None:
    """Stop the script unless the visitor is signed in."""
    if not _auth_configured():
        if is_open_mode_allowed(os.environ):
            st.sidebar.warning("Open local mode: login is disabled.")
            return
        st.error("Login is not configured, so the assistant is unavailable.")
        st.stop()

    if not st.user.is_logged_in:
        st.info("Please sign in with your Google account.")
        st.button("Log in", on_click=st.login, args=(PROVIDER,))
        st.stop()

    st.sidebar.caption(f"Logged in as {st.user.to_dict().get('email', 'unknown')}")
    st.sidebar.button("Log out", on_click=st.logout)


@st.cache_resource(show_spinner=False)
def _tracing_status() -> tuple[bool, str]:
    """Run the LangSmith connectivity check once per server process."""
    try:
        return check_langsmith_tracing()
    except Exception as exc:  # a health check must never break the app
        logger.exception("LangSmith check failed.")
        return False, f"LangSmith check errored: {type(exc).__name__}"


@st.cache_resource(show_spinner="Setting up the assistant (only happens once)...")
def _get_assistant():
    """Build the guarded, cached assistant once per server process."""
    return build_hr_assistant()


def _start_conversation() -> None:
    """Begin a new conversation with its own agent memory thread."""
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.messages = []


def _answer(question: str) -> None:
    """Show one question and answer, and record them in the transcript.

    Args:
        question: The text the user submitted.
    """
    agent, cache = _get_assistant()
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = ask(agent, cache, question, thread_id=st.session_state.thread_id)
        if answer in (INPUT_BLOCKED_MESSAGE, OUTPUT_BLOCKED_MESSAGE):
            st.warning(answer)
        else:
            st.markdown(answer)

    # ask() keeps a blocked input out of agent memory, so keep it out of the
    # transcript too. Blocked outputs are recorded in both.
    if answer != INPUT_BLOCKED_MESSAGE:
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": answer})


def main() -> None:
    """Render the page."""
    st.set_page_config(page_title="Hrmor: HR Policy Assistant")
    st.title("Hrmor: HR Policy Assistant")
    st.caption(
        "Ask me anything about company HR policy: leave, maternity, "
        "notice period, and more."
    )
    _require_access()

    ok, message = _tracing_status()
    st.sidebar.caption(f"{'OK' if ok else 'Off'}: {message}")
    st.sidebar.caption(f"Safety guardrail: {config.GUARDRAIL_PROVIDER}")
    _get_assistant()

    if "thread_id" not in st.session_state:
        _start_conversation()
    st.sidebar.button("New conversation", on_click=_start_conversation)

    for entry in st.session_state.messages:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])

    question = st.chat_input("Ask a question about HR policy...")
    if question:
        _answer(question)


configure_logging()
enable_tracing()
main()
