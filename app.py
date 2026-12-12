import re
from datetime import datetime

import streamlit as st

from agents import build_search_agent, build_reader_agent, writer_chain, critic_chain

# ---------------------------------------------------------------- page setup
st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔎",
    layout="wide",
)

# ---------------------------------------------------------------- session state
if "history" not in st.session_state:
    st.session_state.history = []      # list of finished runs
if "current" not in st.session_state:
    st.session_state.current = None    # run currently displayed
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""


# ---------------------------------------------------------------- helpers
def extract_score(feedback: str):
    """Pull 'Score: X/10' out of the critic's response."""
    m = re.search(r"Score:\s*(\d+(?:\.\d+)?)\s*/\s*10", feedback)
    return float(m.group(1)) if m else None


def run_pipeline(topic: str) -> dict:
    """Same 4 steps as pipeline.py, but with live progress shown in the UI."""
    state = {"topic": topic, "time": datetime.now().strftime("%d %b %Y, %H:%M")}

    # Step 1 - search agent
    with st.status("🔎 Step 1 — Search agent is searching the web...", expanded=True) as s:
        search_agent = build_search_agent()
        result = search_agent.invoke({
            "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
        })
        state["search_results"] = result["messages"][-1].content
        st.markdown(state["search_results"])
        s.update(label="✅ Step 1 — Search complete", state="complete", expanded=False)

    # Step 2 - reader agent
    with st.status("📄 Step 2 — Reader agent is scraping the top resource...", expanded=True) as s:
        reader_agent = build_reader_agent()
        result = reader_agent.invoke({
            "messages": [("user",
                f"Based on the following search results about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{state['search_results'][:800]}"
            )]
        })
        state["scraped_content"] = result["messages"][-1].content
        st.markdown(state["scraped_content"])
        s.update(label="✅ Step 2 — Scraping complete", state="complete", expanded=False)

    # Step 3 - writer chain
    with st.status("✍️ Step 3 — Writer is drafting the report...", expanded=False) as s:
        research_combined = (
            f"SEARCH RESULTS : \n {state['search_results']} \n\n"
            f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
        )
        state["report"] = writer_chain.invoke({"topic": topic, "research": research_combined})
        s.update(label="✅ Step 3 — Report drafted", state="complete")

    # Step 4 - critic chain
    with st.status("🧐 Step 4 — Critic is reviewing the report...", expanded=False) as s:
        state["feedback"] = critic_chain.invoke({"report": state["report"]})
        s.update(label="✅ Step 4 — Review complete", state="complete")

    return state


def render_result(run: dict):
    st.subheader(f"Results: {run['topic']}")
    st.caption(f"Generated on {run['time']}")

    score = extract_score(run["feedback"])
    if score is not None:
        st.metric("Critic score", f"{score:g} / 10")

    tab_report, tab_feedback, tab_search, tab_scrape = st.tabs(
        ["📝 Final Report", "🧐 Critic Feedback", "🔎 Search Results", "📄 Scraped Content"]
    )

    with tab_report:
        st.markdown(run["report"])
        st.download_button(
            "⬇️ Download report (.md)",
            data=run["report"],
            file_name=f"report_{re.sub(r'[^a-zA-Z0-9]+', '_', run['topic'])[:40]}.md",
            mime="text/markdown",
        )
    with tab_feedback:
        st.markdown(run["feedback"])
    with tab_search:
        st.markdown(run["search_results"])
    with tab_scrape:
        st.markdown(run["scraped_content"])


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ About")
    st.write(
        "A multi-agent pipeline:\n\n"
        "1. **Search agent** finds sources\n"
        "2. **Reader agent** scrapes the best one\n"
        "3. **Writer** drafts a report\n"
        "4. **Critic** scores the report"
    )

    st.divider()
    st.header("🕘 History")
    if not st.session_state.history:
        st.caption("No research yet.")
    for i, h in enumerate(reversed(st.session_state.history)):
        if st.button(f"{h['topic'][:35]}", key=f"hist_{i}", help=h["time"], use_container_width=True):
            st.session_state.current = h
            st.rerun()

    if st.session_state.history and st.button("🗑️ Clear history", use_container_width=True):
        st.session_state.history = []
        st.session_state.current = None
        st.rerun()

# ---------------------------------------------------------------- main page
st.title("🔎 Multi-Agent Research System")
st.write("Enter a topic and let the agents research, write and review a report for you.")

with st.form("research_form", clear_on_submit=False):
    topic = st.text_input(
        "Research topic",
        placeholder="e.g. Latest advances in solid-state batteries",
    )
    submitted = st.form_submit_button("🚀 Run research", type="primary")

if submitted:
    if not topic.strip():
        st.warning("Please enter a topic first.")
    else:
        try:
            run = run_pipeline(topic.strip())
            st.session_state.history.append(run)
            st.session_state.current = run
        except Exception as e:
            st.error(f"Something went wrong while running the pipeline: {e}")

if st.session_state.current:
    st.divider()
    render_result(st.session_state.current)