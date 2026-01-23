from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Load embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Load vector database
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Load LLM
llm = OllamaLLM(model="llama3")

# Prompt template
prompt = ChatPromptTemplate.from_template(
    """
You are a data science assistant.
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}
"""
)

# LangChain Runnable RAG pipeline
rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
)

print("📊 Student Performance RAG Chatbot (Resume Version)")
print("Type 'exit' to quit\n")

while True:
    query = input("You: ")
    if query.lower() == "exit":
        break

    response = rag_chain.invoke(query)
    print("Bot:", response)
