from document_loader import load_documents, split_documents

docs = load_documents()
chunks = split_documents(docs)

print("\n📌 Sample chunk:\n")
print(chunks[0].page_content)
