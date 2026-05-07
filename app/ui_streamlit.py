"""Minimal Streamlit demo for microwave-rag.

Connects to the FastAPI server (default http://localhost:8080) and offers a
single-page Q&A box with answer + citations rendered. Supports KaTeX math via
streamlit's native st.markdown.

Run: streamlit run app/ui_streamlit.py
"""
from __future__ import annotations
import os
import requests
import streamlit as st


API_URL = os.environ.get("MWRAG_API_URL", "http://localhost:8080")


@st.cache_data(ttl=60)
def _fetch_models() -> dict:
    """Fetch available models from /models. Cached for 60 seconds.

    Returns dict with `default` (tag string) and `models` (list of dicts with
    tag/label/reasoning/is_default). Falls back to a deepseek-r1 single entry
    if /models is unreachable (e.g., older API server).
    """
    try:
        r = requests.get(f"{API_URL}/models", timeout=5)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {
            "default": "deepseek-r1:14b",
            "models": [{
                "tag": "deepseek-r1:14b",
                "label": "DeepSeek-R1 14B",
                "reasoning": True,
                "is_default": True,
            }],
        }


st.set_page_config(page_title="微波电子学 RAG 问答", layout="wide")
st.title("微波电子学教材问答")
st.caption(f"API: {API_URL}")


# Session state for query history (last 5)
if "history" not in st.session_state:
    st.session_state.history = []


# Sidebar: model selection + global controls
models_data = _fetch_models()
model_options = models_data["models"]
default_tag = models_data["default"]

with st.sidebar:
    st.header("⚙️ 设置")
    enable_thinking: bool | None = None  # None = server-side default
    if model_options:
        labels = [m["label"] for m in model_options]
        tags = [m["tag"] for m in model_options]
        # Default index points at the server's default tag
        try:
            default_idx = tags.index(default_tag)
        except ValueError:
            default_idx = 0
        selected_label = st.selectbox(
            "选择回答模型",
            options=labels,
            index=default_idx,
            help="不同模型的速度和推理能力不同。切换后立即生效，无需重启服务。",
        )
        selected_tag = tags[labels.index(selected_label)]
        chosen = next(m for m in model_options if m["tag"] == selected_tag)

        # Thinking-mode toggle for Qwen3-family models
        if chosen.get("supports_thinking"):
            think_on = st.toggle(
                "🧠 开启思考模式",
                value=False,
                help="开启后模型会先思考再回答（速度慢 3-5 倍，但推导题更准确）。"
                     "默认关闭，适合定义、公式、概念查询。",
            )
            enable_thinking = bool(think_on)
            if think_on:
                st.caption("🧠 思考模式：~30-60 秒，适合推导题")
            else:
                st.caption("⚡ 直答模式：~10-15 秒，适合定义/公式查找")
        elif chosen.get("reasoning"):
            st.caption("⚙️ 内置推理模式：会生成思考过程，速度较慢但推导能力强")
        else:
            st.caption("⚡ 直答模式：速度快，适合定义、公式、概念查询")
    else:
        selected_tag = default_tag
        st.warning("API 未返回可用模型列表")

    if st.button("清空历史", use_container_width=True):
        st.session_state.history = []
        st.rerun()


# Main: query form
with st.form("query_form", clear_on_submit=False):
    query = st.text_area(
        "请输入您的问题",
        placeholder="例如：什么是传输线的特性阻抗？",
        height=80,
    )
    submitted = st.form_submit_button("提问", use_container_width=False)

if submitted and query.strip():
    spinner_msg = f"正在检索并生成回答（{selected_tag}"
    if enable_thinking is True:
        spinner_msg += " · 🧠 思考"
    elif enable_thinking is False:
        spinner_msg += " · ⚡ 直答"
    spinner_msg += "）..."

    with st.spinner(spinner_msg):
        payload: dict = {"query": query.strip(), "model": selected_tag}
        if enable_thinking is not None:
            payload["enable_thinking"] = enable_thinking
        try:
            r = requests.post(f"{API_URL}/query", json=payload, timeout=600)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            st.error(f"请求失败：{e}")
            st.stop()

    # Cache result in history (record which model + thinking mode was used)
    st.session_state.history.insert(0, {
        "query": query.strip(),
        "model": selected_tag,
        "thinking": enable_thinking,
        "data": data,
    })
    st.session_state.history = st.session_state.history[:5]


# Render most recent
if st.session_state.history:
    latest = st.session_state.history[0]
    st.subheader("回答")
    _think_label = ""
    _t = latest.get("thinking")
    if _t is True:
        _think_label = " · 🧠 思考模式"
    elif _t is False:
        _think_label = " · ⚡ 直答模式"
    st.caption(f"使用模型：`{latest.get('model', '?')}`{_think_label}")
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
            label = f"[{past.get('model', '?')}] {past['query'][:60]}"
            with st.expander(label):
                st.markdown(past["data"]["answer"])
