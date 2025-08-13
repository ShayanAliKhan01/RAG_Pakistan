from docx import Document
from sentence_transformers import SentenceTransformer
import torch, pickle

# Load Word document
def load_docx(file_path):
    doc = Document(file_path)
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip() != ""])

# Simple text chunking (adjust chunk size if needed)
def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

# -------------------------
# Run precompute
# -------------------------
text = load_docx("data/pakistan_info.docx")   # <-- Your Word doc path
chunks = chunk_text(text)

# Embedding model (CPU)
model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
embeddings = model.encode(chunks, convert_to_tensor=True)

# Save for Streamlit app
torch.save(embeddings, "chunk_embeddings.pt")
with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("✅ Precomputed embeddings saved!")
