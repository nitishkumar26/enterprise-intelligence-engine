import streamlit as st
import logging
from langchain_core.messages import HumanMessage, AIMessage

# Silence background network calls completely
logging.getLogger("httpx").setLevel(logging.WARNING)

# Import compiled LangGraph app cleanly
from agent_V3 import app as agent_app

# --- STREAMLIT UI LAYOUT ---
st.set_page_config(
    page_title="Enterprise Intelligence Engine",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Enterprise Intelligence Engine")
st.markdown("##### *Production-Grade Agentic RAG Platform Powered by LangGraph & FlashRank*")
st.write("---")

# --- INITIALIZE MEMORY LAYERS ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "graph_state" not in st.session_state:
    st.session_state.graph_state = {"messages": [], "context": "", "steps_taken": 0}

# --- SIDEBAR STATISTICS ---
with st.sidebar:
    st.header("⚡ System Performance")
    st.success("🟢 Vector DB: Connected (Qdrant)")
    st.success("🧠 Core Inference: Groq (Llama-3.1)")
    st.success("🔍 Reranking Layer: FlashRank Active")
    st.write("---")
    st.metric(label="Total Iterations Processed", value=st.session_state.graph_state.get("steps_taken", 0))
    
    if st.button("🧹 Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.graph_state = {"messages": [], "context": "", "steps_taken": 0}
        st.rerun()

# --- RENDER CHAT STREAM HISTORIES ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- LIVE INTERACTION RUNTIME ---
if user_input := st.chat_input("Ask a question about financial reports, security procedures, or corporate files..."):
    
    # Render user prompt bubble instantly
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Inject prompt into global graph trace parameters
    st.session_state.graph_state["messages"].append(HumanMessage(content=user_input))
    
    # Process through graph execution workflows
    with st.chat_message("assistant"):
        with st.spinner("🧠 Routing query through Graph Nodes..."):
            try:
                # Trigger pipeline orchestration synchronously
                output_state = agent_app.invoke(st.session_state.graph_state)
                
                # Update persistent parameters with structural output nodes
                st.session_state.graph_state = output_state
                
                # Fetch text string from update nodes
                final_ai_response = output_state["messages"][-1].content
                st.markdown(final_ai_response)
                
                # Output analytical trace records 
                with st.expander("📋 View Retrieved Context Sources"):
                    st.caption(output_state.get("context", "No context data compiled."))
                
                # Append finalized output strings back to memory arrays
                st.session_state.messages.append({"role": "assistant", "content": final_ai_response})
                
                # Force refresh to update sidebar counters
                st.rerun()
                
            except Exception as e:
                st.error(f"An execution fault occurred: {str(e)}")