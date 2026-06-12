import os
import logging
from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from query import compression_retriever, client

# Silence network background warnings completely
logging.getLogger("httpx").setLevel(logging.WARNING)

class AgentState(TypedDict):
    messages: List[BaseMessage]
    context: str

# 1. Focused Local Processing Node
def core_agent_node(state: AgentState):
    print("\n🧠 [Agent Engine] Processing query...")
    latest_user_message = state["messages"][-1].content
    
    # Context Query Expansion Layer (Resolves lazy/shorthand follow-up questions)
    history_context = ""
    for msg in state["messages"][-3:-1]:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        history_context += f"{role}: {msg.content}\n"
        
    print("🔮 [Rewriter] Optimizing query context from conversation history...")
    rewrite_prompt = (
        "You are an expert search optimization engine.\n"
        "Convert the latest user message into a descriptive, standalone search query "
        "optimized for extracting facts out of corporate financial and strategy reports.\n"
        "Do not answer the question, just return the optimized search string.\n\n"
        f"CHAT HISTORY:\n{history_context}\n"
        f"LATEST USER MESSAGE: {latest_user_message}\n\n"
        "OPTIMIZED SEARCH QUERY:"
    )
    
    try:
        rewrite_completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": rewrite_prompt}],
            temperature=0.0
        )
        search_query = rewrite_completion.choices[0].message.content.strip()
        print(f"🎯 [Rewriter] Expanded vector search target: '{search_query}'")
    except Exception:
        search_query = latest_user_message

    # Core Local Knowledge Extraction via Qdrant & FlashRank
    print("📦 Querying local enterprise knowledge base...")
    docs = compression_retriever.invoke(search_query)
    local_context = "\n---\n".join([d.page_content for d in docs]).strip()

    # Authoritative Enterprise-Only Prompts
    system_prompt = (
        "You are an elite corporate intelligence consultant. Your objective is to answer questions with total accuracy.\n"
        "You have direct access to the secure corporate database provided below.\n\n"
        "CRITICAL BEHAVIORAL INSTRUCTIONS:\n"
        "1. Answer using ONLY the factual evidence present inside the corporate database layer.\n"
        "2. Speak directly and confidently. NEVER use phrases like 'According to the context provided' or 'Based on the document'.\n"
        "3. Structure your responses for extreme readability using bolding and clear bullet points.\n"
        "4. If the database layer does not contain the explicit facts required to answer the query, state: "
        "'I cannot find that specific information in the secure corporate knowledge base.' Do not make up facts.\n\n"
        f"SECURE CORPORATE DATABASE LAYER:\n{local_context}"
    )

    formatted_messages = [{"role": "system", "content": system_prompt}]
    # Pass recent messages to preserve personal variables like names
    for msg in state["messages"][-3:]:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        formatted_messages.append({"role": role, "content": msg.content})

    # Execute deterministic local inference
    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=formatted_messages,
        temperature=0.1
    )
    
    ai_response = completion.choices[0].message.content
    return {"messages": [AIMessage(content=ai_response)], "context": local_context}

# 2. Build and Compile the Local-Only Workflow Graph
workflow = StateGraph(AgentState)
workflow.add_node("agent", core_agent_node)
workflow.add_edge(START, "agent")
workflow.add_edge("agent", END)
app = workflow.compile()

if __name__ == "__main__":
    print("🔒 Guarded Enterprise Core compiled successfully. Web bypass removed.")