import os
import numpy as np
from sentence_transformers import SentenceTransformer

# Load pre-trained model from Sentence-Transformers
model = SentenceTransformer('all-MiniLM-L6-v2')

# Directory where the chunks are stored
chunks_dir = 'D:/SAMSUNG/Samsung-Prism/chunking/chunks_rel18'
output_file = 'D:/SAMSUNG/Samsung-Prism/embedding/embeddings_rel18.npy'

# Function to load a chunk file
def load_chunk(chunk_file):
    with open(chunk_file, 'r', encoding='utf-8') as file:
        return file.read()

# List all chunk files in the directory
chunk_files = sorted([os.path.join(chunks_dir, file) for file in os.listdir(chunks_dir)])

# Process chunks in batches
batch_size = 100  # Adjust this value based on available memory
num_chunks = len(chunk_files)

# Open the file in append mode
for start_idx in range(0, num_chunks, batch_size):
    end_idx = min(start_idx + batch_size, num_chunks)
    batch_files = chunk_files[start_idx:end_idx]
    
    # Generate embeddings for the current batch
    batch_embeddings = []
    for chunk_file in batch_files:
        chunk = load_chunk(chunk_file)
        chunk_embedding = model.encode(chunk, show_progress_bar=True)
        batch_embeddings.append(chunk_embedding)
    
    # Convert the list of embeddings to a numpy array
    batch_embeddings = np.array(batch_embeddings)
    
    # If it's the first batch, create the file; otherwise, append to it
    if start_idx == 0:
        # Save the first batch (overwrite/create)
        np.save(output_file, batch_embeddings)
    else:
        # Load the current embeddings file and concatenate the new batch
        current_embeddings = np.load(output_file)
        updated_embeddings = np.concatenate((current_embeddings, batch_embeddings), axis=0)
        
        # Save the updated embeddings back to the file
        np.save(output_file, updated_embeddings)

    print(f"Processed and saved chunks {start_idx+1} to {end_idx}.")

print("All embeddings successfully generated and saved.")
