from rag_utils import load_vectorstore

vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

query = "What causes low recovery?"
docs = retriever.get_relevant_documents(query)

print("Query:", query)
print("\nTop results:\n")

for i, doc in enumerate(docs, start=1):
    print(f"Result {i}:")
    print(doc.page_content)
    print("-" * 40)