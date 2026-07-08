"""
Week 4 — Streamlit chat UI
----------------------------
Run from inside the app/ folder:
    streamlit run app.py
"""

import os
import sys

import streamlit as st

sys.path.append(os.path.dirname(__file__))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from chatbot import HelpDeskBot

st.set_page_config(page_title="HelpDesk AI", page_icon="💬", layout="centered")

st.markdown(
    """
    <style>
    .stApp { background-color: #ECE5DD; }
    .chat-bubble-user {
        background-color: #DCF8C6;
        color: #111;
        padding: 8px 14px;
        border-radius: 14px;
        max-width: 75%;
        margin: 4px 0 4px auto;
        text-align: left;
    }
    .chat-bubble-bot {
        background-color: #FFFFFF;
        color: #111;
        padding: 8px 14px;
        border-radius: 14px;
        max-width: 75%;
        margin: 4px auto 4px 0;
        border: 1px solid #E0E0E0;
        text-align: left;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("💬 HelpDesk AI")
st.caption("Seq2Seq chatbot with Bahdanau Attention — try \"hi\", \"my wifi keeps disconnecting\", \"i forgot my password\"")


@st.cache_resource
def load_bot():
    return HelpDeskBot()


try:
    bot = load_bot()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    css_class = "chat-bubble-user" if role == "user" else "chat-bubble-bot"
    st.markdown(f'<div class="{css_class}">{text}</div>', unsafe_allow_html=True)

with st.form("chat_form", clear_on_submit=True):
    col1, col2 = st.columns([5, 1])
    user_input = col1.text_input(
        "Message", placeholder="Type a message...", label_visibility="collapsed"
    )
    submitted = col2.form_submit_button("Send")

if submitted and user_input.strip():
    st.session_state.history.append(("user", user_input))
    reply = bot.reply(user_input)
    st.session_state.history.append(("bot", reply))
    st.rerun()

if st.session_state.history:
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()
