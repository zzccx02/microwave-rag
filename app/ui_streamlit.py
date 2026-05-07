"""Minimal Streamlit demo for microwave-rag.

Connects to the FastAPI server (default http://localhost:8080) and offers a
single-page Q&A box with answer + citations rendered. Supports KaTeX math via
streamlit's native st.markdown(latex=True).

Run: streamlit run app/ui_streamlit.py
"""
from __future__ import annotations
import os
import requests
import streamlit as st


API_URL = os.environ.get("MWRAG_API_URL", "http://localhost:8080")


st.set_page_config(page_title="微波电子学 RAG 问答", layout="wide")
st.title("微波电子学教材问答")
st.caption(f"API: {API_URL}")

# Session state for query history (last 5)
if "history" not in st.session_state:
    st.session_state.history = []

with st.form("query_form", clear_on_submit=False):
    query = st.text_area(
        "请输入您的问题",
        placeholder="例如：什么是传输线的特性阻抗？",
        height=80,
    )
    submitted = st.form_submit_button("提问", use_container_width=False)

if submitted and query.strip():
    with st.spinner("正在检索并生成回答..."):
        try:
            r = requests.post(
                f"{API_URL}/query",
                json={"query": query.strip()},
                timeout=300,
            )
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            st.error(f"请求失败：{e}")
            st.stop()

    # Cache result in history
    st.session_state.history.insert(0, {"query": query.strip(), "data": data})
    st.session_state.history = st.session_state.history[:5]

# Render most recent
if st.session_state.history:
    latest = st.session_state.history[0]
    st.subheader("回答")
    # st.markdown handles inline $...$ and block $$...$$ via KaTeX automatically
    st.markdown(latest["data"]["answer"])

    st.subheader("引用")
    for cite in latest["data"]["citations"]:
        path = " > ".join(cite["section_path"])
        with st.expander(f"📖 {path}"):
            # Prefer full content for verification; fall back to snippet for
            # compatibility with older API responses that didn't return content.
            body = cite.get("content") or cite.get("snippet", "")
            # st.markdown renders $..$ / $$..$$ via KaTeX so formula blocks
            # (which our chunks preserve as atoms) display correctly.
            st.markdown(body)
            st.caption(f"chunk_id: {cite['chunk_id']}")

    with st.expander("⚙️ Trace（调试信息）"):
        st.json(latest["data"]["trace"])

    if len(st.session_state.history) > 1:
        st.divider()
        st.caption("历史问题（点击展开）")
        for past in st.session_state.history[1:]:
            with st.expander(past["query"][:60]):
                st.markdown(past["data"]["answer"])
