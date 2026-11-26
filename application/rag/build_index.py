import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle

print("Loading embedding model (this may take a minute the first time)...")
# Using a fast, lightweight embedding model perfect for CPU and local apps
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# 1. Load your two Knowledge Base files
documents = []

print("Loading PMUS and Route Profile JSONs...")
with open("niteroi_knowledge_base.json", "r", encoding="utf-8") as f:
    documents.extend(json.load(f))
    
with open("route_profiles_kb.json", "r", encoding="utf-8") as f:
    documents.extend(json.load(f))

with open("transit_domain_kb.json", "r", encoding="utf-8") as f:
    documents.extend(json.load(f))

# 2. Extract just the text content to embed
print(f"Embedding {len(documents)} total documents...")
texts = [doc["content"] for doc in documents]

# 3. Convert text to mathematical vectors (Embeddings)
embeddings = embedding_model.encode(texts, show_progress_bar=True)
embeddings = np.array(embeddings).astype("float32")

# 4. Create the FAISS Vector Index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# 5. Save the searchable index and the document metadata to your folder!
print("Saving Vector Database to disk...")
faiss.write_index(index, "knowledge_base.index")

with open("knowledge_base_meta.pkl", "wb") as f:
    pickle.dump(documents, f)

print("Success! knowledge_base.index and knowledge_base_meta.pkl created.")