import numpy as np
import faiss
import json
from sentence_transformers import SentenceTransformer

# Load the pre-trained model for query embedding
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load FAISS index (using IndexFlatIP for cosine similarity)
index = faiss.read_index('vectorDB/faiss_indexrel18.index')

# Load chunk map (to retrieve the text associated with embeddings)
with open('vectorDB/chunk_map_rel18.json', 'r') as f:
    chunk_map = json.load(f)

# Function to normalize a vector to unit length (for cosine similarity)
def normalize_vector(vector):
    norm = np.linalg.norm(vector)
    if norm == 0: 
        return vector
    return vector / norm

# Function to handle the query and find the most relevant chunks using cosine similarity
def query_chunks_faiss(query, top_k=5):
    # Step 1: Encode the query into an embedding
    query_embedding = model.encode(query)

    # Step 2: Normalize the query embedding to unit length (for cosine similarity)
    query_embedding = normalize_vector(query_embedding)

    # Step 3: Reshape query_embedding to match FAISS input requirements (1, embedding_dimension)
    query_embedding = np.expand_dims(query_embedding, axis=0)

    # Step 4: Search the FAISS index for the top_k most similar embeddings (using cosine similarity)
    distances, indices = index.search(query_embedding, top_k)

    # Step 5: Retrieve the top-k chunks based on FAISS results, filtering out duplicates
    seen_chunks = set()  # To track unique chunks
    top_chunks = []
    for i in range(top_k):
        chunk_id = indices[0][i]  # Get the chunk index
        similarity_score = distances[0][i]  # Get the cosine similarity score (dot product)
        chunk_text = chunk_map[str(chunk_id)]  # Retrieve the corresponding chunk text
        
        # Filter out duplicate chunk texts
        if chunk_text not in seen_chunks:
            top_chunks.append((chunk_text, similarity_score))
            seen_chunks.add(chunk_text)

    return top_chunks

# Example usage
if __name__ == '__main__':
    query = "What if the REGISTER request contains the reg-id header field?"
    top_chunks = query_chunks_faiss(query, top_k=5)

    # Display the top results
    print("\nTop relevant chunks:\n")
    for i, (chunk, score) in enumerate(top_chunks):
        print(f"Chunk {i+1} (Cosine Similarity Score: {score:.4f}):\n{chunk}\n")
