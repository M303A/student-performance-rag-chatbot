from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings.ollama import OllamaEmbeddings
import os

# Path to your knowledge base file
kb_file = "knowledge_base/student_performance.txt"

# Read the text
with open(kb_file, "r", encoding="utf-8") as f:
    kb_text = f.read()

# Split text into chunks
text_splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
kb_chunks = text_splitter.split_text(kb_text)

# Create Ollama embeddings
embeddings = OllamaEmbeddings(model="text-embedding-ollama")  # Ollama model for embeddings

# Path to store Chroma database
persist_dir = "knowledge_base/chroma_db"

# Create vector database
vectordb = Chroma.from_texts(
    texts=kb_chunks,
    embedding=embeddings,
    persist_directory=persist_dir
)

# Save the database
vectordb.persist()

print("Vector database created successfully with Ollama embeddings!")
