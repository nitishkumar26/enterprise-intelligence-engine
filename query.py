import os
from groq import Groq

# 1. Base Framework & Vector DB Integrations
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings

# 2. Advanced Retrieval & Reranking Layers
# (Importing Ranker first fixes a sneaky background Pydantic validation requirement)
from flashrank import Ranker 
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank

# 1. Initialize local embedding model
print("⏳ Loading local embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

# 2. Connect to local Qdrant Vector DB
persist_path = "./qdrant_storage"
print(f"📦 Connecting to local Vector DB at {persist_path}...")

vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    path=persist_path,
    collection_name="enterprise_knowledge"
)

# 3. Setup the Base Retriever (Pulling more documents for reranking)
# We pull top 10 chunks initially because the reranker will filter out the noise.
base_retriever = vector_store.as_retriever(search_kwargs={"k": 10})

# 4. ADVANCED: Add the Cross-Encoder Reranker Layer
print("🧠 Initializing FlashRank Reranker...")
compressor = FlashrankRerank(model="ms-marco-MiniLM-L-12-v2", top_n=3)
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor, base_retriever=base_retriever
)

# 5. Setup Groq Client
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") # Keep your key here
client = Groq(api_key=GROQ_API_KEY)

def ask_enterprise_engine(user_query: str):
    print(f"\n🔍 Retrieving & Reranking contexts for: '{user_query}'...")
    
    # This now pulls 10 documents, recalculates their exact relevance score, and keeps the top 3
    found_docs = compression_retriever.invoke(user_query)
    
    if not found_docs:
        print("⚠️ No relevant contexts survived the reranking phase.")
        return
    
    # Optional: Print out what documents the reranker picked to prove it works!
    print("📋 Top Reranked Contexts selected:")
    for i, doc in enumerate(found_docs):
        source = doc.metadata.get('source', 'Unknown')
        print(f"  [{i+1}] Relevance Score: {doc.metadata.get('relevance_score', 'N/A') :.4f} | Source: {source}")
    
    context_text = "\n---\n".join([doc.page_content for doc in found_docs])
    
    # 6. Construct Prompt
    system_prompt = (
        "You are an elite Enterprise Intelligence Assistant.\n"
        "Your task is to answer the user's question using ONLY the provided context below.\n"
        "If the context does not contain the answer, say 'I cannot find the answer in the corporate knowledge base.'\n\n"
        f"CONTEXT:\n{context_text}"
    )
    
    print("\n🤖 Querying Groq LLM...")
    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_query}
        ],
        temperature=0.2,
        stream=True
    )
    
    print("\n💡 ANSWER:")
    for chunk in completion:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
    print("\n")
    
    # Clean cleanup to stop the sys.meta_path error
    vector_store.client.close()

if __name__ == "__main__":
    query = "What are the main security guidelines or financial metrics mentioned?"
    ask_enterprise_engine(query)