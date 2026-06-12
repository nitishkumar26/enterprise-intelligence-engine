import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings  # Local & Free
# from langchain_community.vectorstores import Qdrant
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# 1. Initialize Local Embeddings (BAAI/bge-small-en-v1.5 is top-tier for its size)
print("Loading local embedding model (HuggingFace)...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

def run_ingestion():
    # 2. Setup paths
    data_path = "./data"
    persist_path = "./qdrant_storage"
    
    if not os.path.exists(data_path):
        os.makedirs(data_path)
        print(f"Created {data_path} folder. Please drop your PDFs there!")
        return

    # 3. Load PDFs (Supports the 'worthy data' we discussed)
    print("Loading PDFs...")
    loader = DirectoryLoader(data_path, glob="*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()
    
    if not docs:
        print("❌ No documents found in ./data")
        return

    # 4. Semantic Chunking
    print(f"Splitting {len(docs)} pages into semantic chunks...")
    text_splitter = SemanticChunker(embeddings, breakpoint_threshold_type="percentile")
    chunks = text_splitter.split_documents(docs)

    # 5. Persistent Storage in a Local Folder
    print(f"Storing {len(chunks)} chunks in {persist_path}...")
    
    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        path=persist_path,
        collection_name="enterprise_knowledge",
    )
    
    print("Success! Your database is saved locally in ./qdrant_storage")

if __name__ == "__main__":
    run_ingestion()