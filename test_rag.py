from rag_chain import get_rag_chain

qa_chain = get_rag_chain()

query = "How many leave days do interns get?"

response = qa_chain.invoke(query)

print("\nAnswer:\n", response)
