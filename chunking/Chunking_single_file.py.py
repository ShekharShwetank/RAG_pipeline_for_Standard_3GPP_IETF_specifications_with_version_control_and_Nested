import nltk
from nltk.tokenize import sent_tokenize
nltk.download('punkt')
# Specify custom download directory
nltk.data.path.append('nltk_data')

file_path = 'C:/Users/HP/Downloads/24229-g00.txt'


def load_text(path):
    with open(path, 'r') as file:
        text = file.read()
    return text.strip()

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
def save_chunks(chunks, output_dir='D:/SAMSUNG/Samsung-Prism/chunking/chunks_rel16'):
    import os
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    for i, chunk in enumerate(chunks):
        with open(f'{output_dir}/chunk_{i+1}.txt', 'w') as chunk_file:
            chunk_file.write(chunk)


# Load the RFC 3261 document
rfc_text = load_text(file_path)

# Tokenize the text into sentences
sentences = sent_tokenize(rfc_text)

# Create chunks of the tokenized sentences
chunks = create_chunks(sentences, max_chunk_size=1000)

# Save the chunks to files (optional)
save_chunks(chunks)

# Check the first 3 chunks
for i, chunk in enumerate(chunks[:10]):
    print(f"Chunk {i+1}:\n{chunk}\n")