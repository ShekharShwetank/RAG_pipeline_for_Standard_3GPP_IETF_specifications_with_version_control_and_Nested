import numpy as np
import faiss
import json
from sentence_transformers import SentenceTransformer
from transformers import BartForConditionalGeneration, BartTokenizer

# Load the pre-trained model for query embedding
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load FAISS indexes for different documents
index_rfc = faiss.read_index('vectorDB/faiss_index.index')
index_rel16 = faiss.read_index('vectorDB/faiss_indexrel16.index')
index_rel17 = faiss.read_index('vectorDB/faiss_indexrel17.index')
index_rel18 = faiss.read_index('vectorDB/faiss_indexrel18.index')

# Load chunk maps for each document set
with open('vectorDB/chunk_map.json', 'r') as f:
    chunk_map_rfc = json.load(f)
with open('vectorDB/chunk_map_rel16.json', 'r') as f:
    chunk_map_rel16 = json.load(f)
with open('vectorDB/chunk_map_rel17.json', 'r') as f:
    chunk_map_rel17 = json.load(f)
with open('vectorDB/chunk_map_rel18.json', 'r') as f:
    chunk_map_rel18 = json.load(f)

# Load the BART model and tokenizer for summarization
summarizer_tokenizer = BartTokenizer.from_pretrained('facebook/bart-large-cnn')
summarizer_model = BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')

# Function to normalize a vector to unit length (for cosine similarity)
def normalize_vector(vector):
    norm = np.linalg.norm(vector)
    if norm == 0: 
        return vector
    return vector / norm

# Function to handle the query and find the most relevant chunks across multiple indexes
def query_chunks_faiss_combined(query, top_k=5):
    # Step 1: Encode the query into an embedding
    query_embedding = model.encode(query)

    # Step 2: Normalize the query embedding (for cosine similarity)
    query_embedding = normalize_vector(query_embedding)

    # Step 3: Reshape query_embedding to match FAISS input requirements (1, embedding_dimension)
    query_embedding = np.expand_dims(query_embedding, axis=0)

    # Step 4: Search the FAISS indexes for the top_k most similar embeddings
    distances_rfc, indices_rfc = index_rfc.search(query_embedding, top_k)
    distances_rel16, indices_rel16 = index_rel16.search(query_embedding, top_k)
    distances_rel17, indices_rel17 = index_rel17.search(query_embedding, top_k)
    distances_rel18, indices_rel18 = index_rel18.search(query_embedding, top_k)

    # Combine all distances and indices
    all_distances = np.concatenate([distances_rfc, distances_rel16, distances_rel17, distances_rel18], axis=1)
    all_indices = np.concatenate([indices_rfc, indices_rel16, indices_rel17, indices_rel18], axis=1)

    # Step 5: Flatten and sort results based on distance (ascending order)
    flat_distances = all_distances.flatten()
    flat_indices = all_indices.flatten()
    sorted_indices = np.argsort(flat_distances)

    # Step 6: Retrieve the top-k chunks based on sorted results, filtering duplicates
    seen_chunks = set()  # To track unique chunks
    top_chunks = []
    for i in sorted_indices[:top_k]:
        chunk_id = flat_indices[i]
        similarity_score = flat_distances[i]  # Get the similarity score

        # Determine which document the chunk belongs to based on index ranges
        if i < top_k:  # First k results belong to RFC
            chunk_text = chunk_map_rfc[str(chunk_id)]
        elif i < 2 * top_k:  # Next k belong to rel16
            chunk_text = chunk_map_rel16[str(chunk_id - top_k)]
        elif i < 3 * top_k:  # Next k belong to rel17
            chunk_text = chunk_map_rel17[str(chunk_id - 2 * top_k)]
        else:  # Last k belong to rel18
            chunk_text = chunk_map_rel18[str(chunk_id - 3 * top_k)]

        # Filter out duplicate chunk texts
        if chunk_text not in seen_chunks:
            top_chunks.append((chunk_text, similarity_score))
            seen_chunks.add(chunk_text)

    return top_chunks

# Function to summarize the chunks using BART
def summarize_chunks(chunks):
    # Concatenate chunks into a single text for summarization
    combined_text = ' '.join([chunk for chunk, _ in chunks])

    # Tokenize and generate summary
    inputs = summarizer_tokenizer(combined_text, return_tensors='pt', max_length=1024, truncation=True)
    summary_ids = summarizer_model.generate(inputs['input_ids'], max_length=150, min_length=40, length_penalty=2.0, num_beams=4, early_stopping=True)

    # Decode the summary
    summary = summarizer_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

# Example usage
if __name__ == '__main__':
    query = "Explain Stateless proxy"
    top_chunks = query_chunks_faiss_combined(query, top_k=5)

    # Summarize the top chunks
    summary = summarize_chunks(top_chunks)

    # Display the summary
    print("\nSummary of top relevant chunks:\n")
    print(summary)

    print("\nTop relevant chunks:\n")
    for i, (chunk, score) in enumerate(top_chunks):
        print(f"Chunk {i+1} (L2 Distance: {score:.4f}):\n{chunk}\n")

