import numpy as np
import faiss
import json
from sentence_transformers import SentenceTransformer
from transformers import BartForConditionalGeneration, BartTokenizer

# Load the pre-trained model for query embedding
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load FAISS index
index = faiss.read_index('vectorDB/faiss_indexrel18.index')

# Load chunk map (to retrieve the text associated with embeddings)
with open('vectorDB/chunk_map_rel18.json', 'r') as f:
    chunk_map = json.load(f)

# Load the BART model and tokenizer for summarization
summarizer_tokenizer = BartTokenizer.from_pretrained('facebook/bart-large-cnn')
summarizer_model = BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')

# Function to handle the query and find the most relevant chunks
def query_chunks_faiss(query, top_k=5):
    # Step 1: Encode the query into an embedding
    query_embedding = model.encode(query)

    # Step 2: Reshape query_embedding to match FAISS input requirements (1, embedding_dimension)
    query_embedding = np.expand_dims(query_embedding, axis=0)

    # Step 3: Search the FAISS index for the top_k most similar embeddings (using L2 distance)
    distances, indices = index.search(query_embedding, top_k)

    # Step 4: Retrieve the top-k chunks based on FAISS results
    top_chunks = []
    for i in range(top_k):
        chunk_id = indices[0][i]  # Get the chunk index
        similarity_score = distances[0][i]  # Get the L2 distance (lower is better)
        chunk_text = chunk_map[str(chunk_id)]  # Retrieve the corresponding chunk text
        top_chunks.append(chunk_text)  # Store only the text

    return top_chunks

# Function to summarize the chunks using BART
def summarize_chunks(chunks):
    # Concatenate chunks into a single text for summarization
    combined_text = ' '.join(chunks)

    # Tokenize and generate summary
    inputs = summarizer_tokenizer(combined_text, return_tensors='pt', max_length=1024, truncation=True)
    summary_ids = summarizer_model.generate(inputs['input_ids'], max_length=150, min_length=40, length_penalty=2.0, num_beams=4, early_stopping=True)

    # Decode the summary
    summary = summarizer_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary

# Example usage
if __name__ == '__main__':
    query = "What if the REGISTER request contains the reg-id header field?"
    top_chunks = query_chunks_faiss(query, top_k=5)

    # Summarize the top chunks
    summary = summarize_chunks(top_chunks)

    # Display the summary
    print("\nSummary of top relevant chunks:\n")
    print(summary)