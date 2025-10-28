import os
from typing import List
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from openai import OpenAI

# --- Configuration ---
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"   # embedding model
NVIDIA_BASE_URL   = "https://integrate.api.nvidia.com/v1"
NVIDIA_API_KEY    = os.getenv("NVIDIA_API_KEY", "")             # set your key in env

# Embedding model setup
embedder = SentenceTransformer(EMBED_MODEL_NAME)

# Knowledge base ingestion functions
def load_texts_from_folder(folder_path: str) -> List[str]:
    texts = []
    for root, _, files in os.walk(folder_path):
        for fname in files:
            if fname.lower().endswith(".txt") or fname.lower().endswith(".md"):
                with open(os.path.join(root, fname), encoding="utf-8") as f:
                    texts.append(f.read())
    return texts

def split_into_chunks(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end])
        if end == length:
            break
        start = end - overlap
    return chunks

# Build vector store
kb_folder = "./data/knowledge_base"
raw_texts = load_texts_from_folder(kb_folder)

all_chunks = []
for text in raw_texts:
    all_chunks.extend(split_into_chunks(text))

print(f"Total KB chunks: {len(all_chunks)}")

embeddings = embedder.encode(all_chunks, convert_to_tensor=False, show_progress_bar=True)
embeddings = np.array(embeddings, dtype="float32")

d = embeddings.shape[1]
index = faiss.IndexFlatL2(d)
index.add(embeddings)

idx2chunk = {i: all_chunks[i] for i in range(len(all_chunks))}

def retrieve(query: str, top_k: int = 5) -> List[str]:
    q_emb = embedder.encode([query], convert_to_tensor=False)
    q_emb = np.array(q_emb, dtype="float32")
    scores, idxs = index.search(q_emb, top_k)
    return [ idx2chunk[idx] for idx in idxs[0] ]

# Setup NVIDIA client
client = OpenAI(
    base_url=NVIDIA_BASE_URL,
    api_key=NVIDIA_API_KEY
)

SYSTEM_PROMPT = """
You are an expert assistant.
- If the user’s question likely needs external context, you should first retrieve relevant documents from the knowledge base.
- Use the retrieved text as context, quote any relevant passages, and cite them.
- If the knowledge base doesn’t cover the user’s query, admit you don’t know.
"""

def agent_query(question: str) -> str:
    retrieved = retrieve(question, top_k=5)
    context   = "\n---\n".join(retrieved)
    prompt    = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"

    response = client.chat.completions.create(
        model="nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        messages=[
            {"role": "system", "content": "/think"},
            {"role": "user",   "content": prompt}
        ],
        temperature=0.6,
        top_p=0.95,
        max_tokens=2048,
        stream=False
    )
    return response.choices[0].message.content

# Interactive loop
if __name__ == "__main__":
    print("Enter your question (or ‘exit’ to quit):")
    while True:
        user_q = input("> ").strip()
        if user_q.lower() in ("exit", "quit"):
            break
        answer = agent_query(user_q)
        print("\n---\nResponse:\n", answer, "\n")
