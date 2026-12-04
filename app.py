"""Language Learning Pal — single-user local Streamlit interface."""
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from uuid import uuid4
import re

import streamlit as st
from agents import SCENARIOS, bridge
from memory import Memory, installed_models

st.set_page_config(page_title="Language Learning Pal", page_icon="💬", layout="centered")
state = st.session_state
state.setdefault("session_id", str(uuid4()))
state.setdefault("turns", {})
state.setdefault("pending", {})


@st.cache_data(ttl=60, show_spinner=False)
def discover():
    return installed_models()


@st.cache_resource(show_spinner=False)
def memory_store():
    return Memory()


def commit(record):
    memory_store().save(**record)


with st.sidebar:
    st.title("Language Learning Pal")
    scenario = st.selectbox("Scenario", list(SCENARIOS))
    if st.button("Refresh models"):
        discover.clear()
    try:
        models, has_embeddings = discover()
    except (RuntimeError, ValueError, KeyError) as exc:
        st.error(str(exc))
        models, has_embeddings = [], False
    model = st.selectbox("Local Ollama model", models, index=models.index("llama3.1:8b") if "llama3.1:8b" in models else 0,
                         placeholder="No chat model available")
    remember = st.toggle("Use phrasing memory", value=True,
                         help="Retrieve and save examples on this computer across sessions.")
    if not models:
        st.code("ollama pull llama3.1:8b")
    if remember and not has_embeddings:
        st.caption("Install the embedding model, then refresh models.")
        st.code("ollama pull nomic-embed-text")
    if st.button("Start a new exchange"):
        state.turns.pop(scenario, None)
        state.pop("draft_" + scenario, None)
        state.pop("reply_" + scenario, None)
        state.session_id = str(uuid4())
        st.rerun()

st.title(scenario)
st.caption("Write it the way you would say it to a teammate. English, Telugu–English, and other mixed-language drafts are welcome.")
turn = state.turns.get(scenario)
reply = bool(turn) and st.checkbox("Respond to the previous follow-up", key="reply_" + scenario)
if reply:
    st.info(turn["result"].next_follow_up)
with st.form("compose_" + scenario):
    draft = st.text_area("Your response" if reply else "Your draft", key="draft_" + scenario,
                         max_chars=2400, height=155,
                         placeholder="Yesterday API timeout vachindi. I checked the logs; root cause is still unclear.")
    submitted = st.form_submit_button("Build my response", type="primary",
                                      disabled=not model or (remember and not has_embeddings))

if submitted and not draft.strip():
    st.warning("Enter a draft to begin.")
elif submitted:
    source = draft.strip()
    previous = {"draft": turn["draft"], "question": turn["result"].next_follow_up,
                "response": turn["result"].professional_bridge_version} if reply else {}
    with st.status("Preparing your response", expanded=True) as status:
        try:
            vector, examples = None, []
            if remember:
                st.write("Searching local phrasing memory…")
                vector, examples = memory_store().retrieve(source)
            events = Queue()
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(bridge, model, scenario, source, previous, examples, events.put)
                while not future.done() or not events.empty():
                    try:
                        st.write(events.get(timeout=0.2) + " is working…")
                    except Empty:
                        pass
                result = future.result()
            state.turns[scenario] = {"draft": source, "result": result}
            if remember:
                terms = sorted(set(re.findall(r"\b(?:[A-Z][A-Z0-9]+|[A-Za-z]+[A-Z][A-Za-z0-9]*)\b", source)))
                turn_id = str(uuid4())
                record = dict(turn_id=turn_id, vector=vector, scenario=scenario, draft=source,
                              result=result, terms=terms, session_id=state.session_id)
                state.pending[turn_id] = record
                try:
                    commit(record)
                except Exception:
                    st.warning("Your response is ready. The memory write needs a retry.")
                else:
                    del state.pending[turn_id]
            status.update(label="Response ready", state="complete", expanded=False)
            st.rerun()
        except Exception as exc:
            status.update(label="This draft could not be processed", state="error", expanded=True)
            st.error(f"{type(exc).__name__}: {str(exc)[:400]}")
            st.caption("Check Ollama, the selected model and available disk space. Your draft is still in the editor.")

if state.pending:
    st.warning("Some completed responses are waiting to be saved to local memory.")
    if st.button("Retry pending saves"):
        try:
            for key, record in list(state.pending.items()):
                commit(record)
                del state.pending[key]
            st.rerun()
        except Exception as exc:
            st.error(f"Memory is unavailable: {type(exc).__name__}.")

turn = state.turns.get(scenario)
if turn:
    result = turn["result"]
    with st.expander("Source draft for this result"):
        st.text(turn["draft"])
    with st.container(border=True):
        st.subheader("Professional Bridge Version")
        st.text(result.professional_bridge_version)
    with st.container(border=True):
        st.subheader("Key Upgrades")
        for item in result.key_upgrades:
            st.text("• " + item)
    with st.container(border=True):
        st.subheader("Next Follow-Up")
        st.text(result.next_follow_up)

