import os
import json
from dotenv import load_dotenv
import time
import streamlit as st
load_dotenv()

# Web search deps
from duckduckgo_search import DDGS   # NEW
# If you prefer Tavily:  from tavily import TavilyClient

# LLM
try:
    from langchain_groq import ChatGroq
except Exception as e:
    st.set_page_config(page_title="Basic Groq Chatbot", layout="centered")
    st.title("Basic Groq Chatbot — Missing dependency")
    st.error(
        "Cannot import ChatGroq.\nInstall: `pip install langchain-groq`.\n\n"
        f"Details: {e}"
    )
    st.stop()

DEFAULT_GROQ_KEY = os.getenv("GROQ_API_KEY", "")

st.set_page_config(page_title="Groq Chat + Web Search", layout="centered")
st.title("Groq Chatbot (with Web Search Mode)")

# ------------------------------------
# SIDEBAR CONFIG
# ------------------------------------
with st.sidebar:
    st.header("Configuration")

    mode = st.selectbox(
        "Mode",
        ["Chat", "Web Search + Chat"],   # 2 modes
        index=0
    )

    groq_input = st.text_input(
        "Groq API Key",
        value=st.session_state.get("groq_api_key", DEFAULT_GROQ_KEY),
        type="password",
    )

    if groq_input:
        st.session_state["groq_api_key"] = groq_input

    st.markdown("---")

    if mode == "Web Search + Chat":
        st.subheader("Web search settings")
        num_results = st.slider("Search results to fetch", 3, 10, 5)
        include_snippets = st.checkbox("Include snippets in prompt", True)

# ------------------------------------
# Init chat history
# ------------------------------------
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Show history
for msg in st.session_state["messages"]:
    role = msg["role"]
    with st.chat_message(role):
        st.markdown(msg["content"])

# ------------------------------------
# Input box
# ------------------------------------
user_input = st.chat_input("Write a message...")

if user_input:
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    groq_key = st.session_state.get("groq_api_key", "")
    if not groq_key:
        st.error("Missing Groq API Key.")
        st.stop()

    # Prepare LLM
    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=groq_key)

    # -------------------------------------------
    # 🔍 NEW: If mode == Web Search → Search first
    # -------------------------------------------
    search_context = ""

    if mode == "Web Search + Chat":
        with st.spinner("Searching the web..."):
            try:
                ddg = DDGS()
                results = ddg.text(user_input, max_results=num_results)

                if include_snippets:
                    search_context = "\n\n".join(
                        [f"Title: {r.get('title')}\nURL: {r.get('href')}\nSnippet: {r.get('body')}" for r in results]
                    )
                else:
                    search_context = "\n".join([r.get("href") for r in results])

            except Exception as e:
                search_context = f"[Search error: {e}]"

        # System prompt injection
        user_input = (
            f"Use the following web search results to answer:\n\n"
            f"{search_context}\n\n"
            f"User question: {user_input}"
        )

        # Display raw JSON results on right panel
        with st.expander("🔎 Raw search JSON (top results)"):
            st.json(results)

    # ------------------------------------
    # LLM CONVERSATION
    # ------------------------------------
    convo = st.session_state["messages"][-6:]
    convo_for_llm = [{"role": m["role"], "content": m["content"]} for m in convo]

    convo_for_llm.append({"role": "user", "content": user_input})

    assistant_text = ""
    with st.chat_message("assistant"):
        placeholder = st.empty()

        try:
            stream = llm.stream(convo_for_llm)
            for event in stream:
                chunk = getattr(event, "content", None)
                if chunk:
                    assistant_text += chunk
                    placeholder.markdown(assistant_text)
                    time.sleep(0.01)

        except:
            out = llm.invoke(convo_for_llm)
            assistant_text = out.content
            placeholder.markdown(assistant_text)

    st.session_state["messages"].append({"role": "assistant", "content": assistant_text})
