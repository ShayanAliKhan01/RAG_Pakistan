import os
from dotenv import load_dotenv
from docx import Document
import requests
import json
from sentence_transformers import SentenceTransformer,util
import torch

device = "cpu"  # force CPU

embed_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)


# 1️⃣ Load Together API key
load_dotenv()
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")
if not TOGETHER_API_KEY:
    raise ValueError("Together API key missing in .env!")

# 2️⃣ Load Word document
def load_docx(file_path):
    doc = Document(file_path)
    text = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
    return "\n".join(text)

text_data = load_docx("data/pakistan_info.docx")

# 3️⃣ Chunk text
def chunk_text(text, max_tokens=500):
    sentences = text.split(". ")
    chunks = []
    chunk = ""
    tokens = 0
    for sentence in sentences:
        chunk += sentence + ". "
        tokens += len(sentence.split())
        if tokens >= max_tokens:
            chunks.append(chunk.strip())
            chunk = ""
            tokens = 0
    if chunk:
        chunks.append(chunk.strip())
    return chunks

chunks = chunk_text(text_data)

# 4️⃣ Create embeddings
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = embed_model.encode(chunks, convert_to_tensor=True)

# 5️⃣ Function to query Together AI LLaMA 3
def query_together(context, question, model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", max_output_tokens=512):
    url = "https://api.together.xyz/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json"
    }
    data = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"}
        ],
        "stream": False,
        "max_output_tokens": max_output_tokens
    }

    response = requests.post(url, headers=headers, json=data)
    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"]
    else:
        return f"Error {response.status_code}: {response.text}"

# 6️⃣ Interactive query loop
print("=== RAG Ready! Ask questions about Pakistan. Type 'exit' to quit. ===")
while True:
    query = input("\nYour question: ")
    if query.lower() in ["exit", "quit"]:
        break

    # Embed query and find top-k chunks
    query_emb = embed_model.encode(query, convert_to_tensor=True)
    scores = util.cos_sim(query_emb, chunk_embeddings)[0]
    top_k = 3
    top_indices = scores.topk(k=top_k).indices.tolist()
    context = "\n".join([chunks[i] for i in top_indices])

    # Generate answer using Together AI
    answer = query_together(context, query)
    print("\nAnswer:", answer)
