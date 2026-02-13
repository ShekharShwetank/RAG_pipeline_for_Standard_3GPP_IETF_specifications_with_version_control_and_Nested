import nltk
from nltk.tokenize import sent_tokenize
import os

nltk.download('punkt')
# Specify custom download directory
nltk.data.path.append('nltk_data')

# Path to the folder containing text files
input_folder_path = 'D:/SAMSUNG/Samsung-Prism/Data/3GPP 24.229/rel18data'
# Output directory for the chunks
output_dir = 'D:/SAMSUNG/Samsung-Prism/chunking/chunks_rel18'


def load_text(path):
    encodings = ['utf-8', 'latin-1', 'windows-1252']  # List of potential encodings
    for encoding in encodings:
        try:
            with open(path, 'r', encoding=encoding) as file:
                text = file.read()
            return text.strip()
        except UnicodeDecodeError:
            print(f"Failed to decode {path} with encoding {encoding}. Trying next encoding...")
    raise ValueError(f"Failed to decode {path} with all specified encodings.")

# Function to create chunks from tokenized sentences
def create_chunks(sentences, max_chunk_size=1000):
    chunks = []
    current_chunk = []
    current_size = 0

    for sentence in sentences:
        sentence_size = len(sentence)
        if current_size + sentence_size <= max_chunk_size:
            current_chunk.append(sentence)
            current_size += sentence_size
        else:
            chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_size = sentence_size

    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

# Function to save chunks into separate text files
def save_chunks(chunks, file_base_name):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for i, chunk in enumerate(chunks):
        chunk_file_path = os.path.join(output_dir, f'{file_base_name}_chunk_{i + 1}.txt')
        with open(chunk_file_path, 'w', encoding='utf-8') as chunk_file:
            chunk_file.write(chunk)

# Process each text file in the specified folder
for filename in os.listdir(input_folder_path):
    if filename.endswith('.txt'):
        file_path = os.path.join(input_folder_path, filename)
        
        # Load the text from the file
        try:
            rfc_text = load_text(file_path)

            # Tokenize the text into sentences
            sentences = sent_tokenize(rfc_text)

            # Create chunks of the tokenized sentences
            chunks = create_chunks(sentences, max_chunk_size=1000)

            # Save the chunks to files
            save_chunks(chunks, os.path.splitext(filename)[0])  # Use the base name of the file for chunk naming

            # Optional: Print the first few chunks of the current file for verification
            print(f"Processed {filename}:")
            for i, chunk in enumerate(chunks[:3]):  # Change the slice to see more chunks if needed
                print(f"  Chunk {i + 1}:\n  {chunk}\n")
        except ValueError as e:
            print(e)
