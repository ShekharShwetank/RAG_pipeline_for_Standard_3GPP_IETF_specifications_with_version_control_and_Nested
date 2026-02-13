import numpy as np
import faiss
import json
from sentence_transformers import SentenceTransformer
from transformers import BartForConditionalGeneration, BartTokenizer

# Load the pre-trained model for query embedding
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load FAISS indexes for different documents
index_rel16 = faiss.read_index('vectorDB/faiss_indexrel16.index')
index_rel17 = faiss.read_index('vectorDB/faiss_indexrel17.index')
index_rel18 = faiss.read_index('vectorDB/faiss_indexrel18.index')

# Load chunk maps for each document set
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

# Define version weights for prioritization
version_weights = {"rel16": 1.0, "rel17": 0.8, "rel18": 0.6}  # Lower weight = higher priority

# Function to handle the query and find the most relevant chunks across multiple indexes
def query_chunks_faiss_combined(query, top_k=5, version="ALL"):
    # Step 1: Encode the query into an embedding
    query_embedding = normalize_vector(model.encode(query))
    query_embedding = np.expand_dims(query_embedding, axis=0)

    # Initialize storage for results
    combined_results = []

    # Process each version based on the user's selection
    if version in ("ALL", "rel16"):
        distances, indices = index_rel16.search(query_embedding, top_k)
        print(f"Release 16 distances: {distances}, indices: {indices}")
        for dist, idx in zip(distances[0], indices[0]):
            combined_results.append((dist * version_weights["rel16"], idx, chunk_map_rel16))

    if version in ("ALL", "rel17"):
        distances, indices = index_rel17.search(query_embedding, top_k)
        print(f"Release 17 distances: {distances}, indices: {indices}")
        for dist, idx in zip(distances[0], indices[0]):
            combined_results.append((dist * version_weights["rel17"], idx, chunk_map_rel17))

    if version in ("ALL", "rel18"):
        distances, indices = index_rel18.search(query_embedding, top_k)
        print(f"Release 18 distances: {distances}, indices: {indices}")
        for dist, idx in zip(distances[0], indices[0]):
            combined_results.append((dist * version_weights["rel18"], idx, chunk_map_rel18))

    # Sort combined results based on distance
    combined_results.sort(key=lambda x: x[0])  # Sort by distance

    # Retrieve unique top chunks
    seen_chunks = set()
    top_chunks = []
    for distance, index, chunk_map in combined_results:
        if str(index) in chunk_map:
            chunk_text = chunk_map[str(index)]
            if chunk_text not in seen_chunks:
                top_chunks.append((chunk_text, distance))
                seen_chunks.add(chunk_text)
                if len(top_chunks) >= top_k:
                    break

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

# Function to handle nested queries
def query_nested_chunks(query_list, top_k=5, version="ALL"):
    """
    Handle nested queries sequentially.
    query_list: A list of queries to process in sequence.
    """
    combined_results = []
    for i, query in enumerate(query_list):
        print(f"Processing query {i+1}: {query}")
        # Get top chunks for the current query
        top_chunks = query_chunks_faiss_combined(query, top_k, version)
        combined_results.append(top_chunks)

        # Optionally summarize intermediate results
        summary = summarize_chunks(top_chunks)
        print(f"\nSummary after query {i+1}:\n{summary}\n")

    return combined_results

# Example usage
if __name__ == '__main__':

    # query = "What if the REGISTER request contains the reg-id header field?"
    # top_chunks = query_chunks_faiss_combined(query, top_k=5, version="ALL")
    # summary = summarize_chunks(top_chunks)

    # print("\nSummary of top relevant chunks:\n")
    # print(summary)

    # print("\nTop relevant chunks:\n")
    # for i, (chunk, score) in enumerate(top_chunks):
    #     print(f"Chunk {i+1} (Weighted Distance: {score:.4f}):\n{chunk}\n")

    query_list = [
        "What if the REGISTER request contains the reg-id header field?",
        "What if a 401 response to a register request is received?"
    ]
    results = query_nested_chunks(query_list, top_k=5, version="ALL")
    flat_results = [item for sublist in results for item in sublist]
    summary = summarize_chunks(flat_results)

