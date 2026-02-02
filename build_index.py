from document_loader import load_documents, split_documents
from vector_store import create_vector_store

print("📄 Loading documents...")
docs = load_documents()

print("✂️ Splitting into chunks...")
chunks = split_documents(docs)

print("🧠 Building vector database...")
create_vector_store(chunks)

print("🎉 Knowledge base ready!")
