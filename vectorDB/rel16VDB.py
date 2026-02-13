import numpy as np
import os
import faiss
import json

# Load embeddings
embeddings = np.load('D:/SAMSUNG/Samsung-Prism/embedding/embeddings_rel18.npy')

chunk_directory = 'D:/SAMSUNG/Samsung-Prism/chunking/chunks_rel18'
chunks = []

# Read all chunks into a list in order
for chunk_file in sorted(os.listdir(chunk_directory)):
    with open(os.path.join(chunk_directory, chunk_file), 'r') as f:
        chunks.append(f.read())
        
# Map Embeddings to Chunks
embedding_chunk_mapping = [{'embedding': embeddings[i], 'chunk': chunks[i]} for i in range(len(embeddings))]

# Initialize FAISS index
embedding_dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(embedding_dimension)

# Add embeddings to FAISS index
index.add(embeddings)
print(f"Number of vectors in the index: {index.ntotal}")

# Store chunk metadata separately for retrieval later
chunk_map = {i: chunks[i] for i in range(len(chunks))}

# Save FAISS index
faiss.write_index(index, 'D:/SAMSUNG/Samsung-Prism/vectorDB/faiss_indexrel18.index')

# Save chunk map as a JSON file
with open('D:/SAMSUNG/Samsung-Prism/vectorDB/chunk_map_rel18.json', 'w') as f:
    json.dump(chunk_map, f)

# Load FAISS index
index = faiss.read_index('D:/SAMSUNG/Samsung-Prism/vectorDB/faiss_indexrel18.index')