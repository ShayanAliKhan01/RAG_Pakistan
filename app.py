import streamlit as st
import torch, pickle
from sentence_transformers import SentenceTransformer, util
from dotenv import load_dotenv
import os
import requests
# -------------------------

load_dotenv()  # loads .env
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")
if not TOGETHER_API_KEY:
    raise ValueError("API key not found! Set TOGETHER_API_KEY in .env")

# -------------------------
# Simple Together LLaMA 3 wrapper (replace with your function)

TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")  # set in .env
def query_together(context, question):
    url = "https://api.together.xyz/v1/chat/completions"
    headers = {"Authorization": f"Bearer {TOGETHER_API_KEY}", "Content-Type": "application/json"}
    prompt = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
    data = {
        "model": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False
    }
    response = requests.post(url, headers=headers, json=data)
    if response.status_code == 200:
        return response.json()["choices"][0]["message"]["content"]
    else:
        return f"Error {response.status_code}: {response.text}"

# -------------------------
# Streamlit App
# -------------------------
st.set_page_config(page_title="Pakistan RAG", layout="wide")
st.title("📖 Pakistan RAG Assistant")
st.markdown("Ask questions about Pakistan and get answers from the document!")

# -------------------------
# Load precomputed embeddings & chunks
# -------------------------
chunks = pickle.load(open("chunks.pkl", "rb"))          # Precomputed text chunks
chunk_embeddings = torch.load("chunk_embeddings.pt")    # Precomputed embeddings

# -------------------------
# Session state for history
# -------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -------------------------
# User input
# -------------------------
user_question = st.text_input("Ask a question:")

if user_question:
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    query_emb = model.encode(user_question, convert_to_tensor=True)

    # Find top 3 relevant chunks
    scores = util.cos_sim(query_emb, chunk_embeddings)[0]
    top_indices = scores.topk(k=3).indices.tolist()
    context = "\n".join([chunks[i] for i in top_indices])

    # Get answer from Together LLaMA 3
    answer = query_together(context, user_question)

    # Save to history
    st.session_state.history.append((user_question, answer))

# -------------------------
# Display history
# -------------------------
for q, a in st.session_state.history:
    st.markdown(f"**Q:** {q}")
    st.markdown(f"**A:** {a}")
    st.markdown("---")
