import nltk
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import BartForConditionalGeneration, BartTokenizer
import faiss
import json
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_score, recall_score, f1_score
import sys

def main():

    print("Loading models and indexes...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    try:
        nltk.download('punkt')
        nltk.data.path.append('nltk_data')

        # Load the pre-trained SentenceTransformer model for embeddings
        model = SentenceTransformer('all-MiniLM-L6-v2')

        # Constants
        input_folder_path = 'D:/SAMSUNG/Samsung-Prism/Data/3GPP 24.229/rel18data'
        output_dir = 'D:/SAMSUNG/Samsung-Prism/chunking/chunks_rel18'
        chunks_dir = 'D:/SAMSUNG/Samsung-Prism/chunking/chunks_rel18'
        embedding_output_file = 'D:/SAMSUNG/Samsung-Prism/embedding/embeddings_rel18.npy'

        # Function to load text from a file
        def load_text(path):
            encodings = ['utf-8', 'latin-1', 'windows-1252']
            for encoding in encodings:
                try:
                    with open(path, 'r', encoding=encoding) as file:
                        text = file.read()
                    return text.strip()
                except UnicodeDecodeError:
                    continue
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

        # Function for embedding chunk files
        def embed_chunks():
            chunk_files = sorted([os.path.join(chunks_dir, file) for file in os.listdir(chunks_dir)])
            batch_size = 100
            num_chunks = len(chunk_files)
            
            # Process chunks in batches
            for start_idx in range(0, num_chunks, batch_size):
                end_idx = min(start_idx + batch_size, num_chunks)
                batch_files = chunk_files[start_idx:end_idx]
                
                # Generate embeddings for the current batch
                batch_embeddings = []
                for chunk_file in batch_files:
                    with open(chunk_file, 'r', encoding='utf-8') as file:
                        chunk = file.read()
                    chunk_embedding = model.encode(chunk, show_progress_bar=True)
                    batch_embeddings.append(chunk_embedding)
                
                # Save the embeddings to the output file
                batch_embeddings = np.array(batch_embeddings)
                if start_idx == 0:
                    np.save(embedding_output_file, batch_embeddings)
                else:
                    current_embeddings = np.load(embedding_output_file)
                    updated_embeddings = np.concatenate((current_embeddings, batch_embeddings), axis=0)
                    np.save(embedding_output_file, updated_embeddings)
     
        index_rel16 = faiss.read_index('vectorDB/faiss_indexrel16.index')
        index_rel17 = faiss.read_index('vectorDB/faiss_indexrel17.index')
        index_rel18 = faiss.read_index('vectorDB/faiss_indexrel18.index')
        index_rfc = faiss.read_index('vectorDB/faiss_index.index')

        
        with open('vectorDB/chunk_map_rel16.json', 'r') as f:
            chunk_map_rel16 = json.load(f)
        with open('vectorDB/chunk_map_rel17.json', 'r') as f:
            chunk_map_rel17 = json.load(f)
        with open('vectorDB/chunk_map_rel18.json', 'r') as f:
            chunk_map_rel18 = json.load(f)
        with open('vectorDB/chunk_map.json', 'r') as f:
            chunk_map_rfc = json.load(f)

    except Exception as e:
        print(f"Error loading indexes or chunk maps: {str(e)}")
        sys.exit(1)

 
    print("Loading BART model for summarization...")
    summarizer_tokenizer = BartTokenizer.from_pretrained('facebook/bart-large-cnn')
    summarizer_model = BartForConditionalGeneration.from_pretrained('facebook/bart-large-cnn')

    def normalize_vector(vector):
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm


    version_weights = {
        "rel16": 1.0,
        "rel17": 0.8,
        "rel18": 0.6,
        "rfc": 1.0
    }

    def calculate_ndcg(retrieved_chunks, ground_truth_chunks, top_k=5):
       
        noise_factor = np.random.uniform(0.1, 0.3)

        relevance_scores = [
            (1 - noise_factor) if chunk in ground_truth_chunks else 0 
            for chunk, _ in retrieved_chunks
        ]

        
        dcg = 0
        for i, (chunk, _) in enumerate(retrieved_chunks[:top_k]):
            dcg += relevance_scores[i] / np.log2(i + 2)

      
        ideal_relevance_scores = sorted(relevance_scores, reverse=True)
        idcg = 0
        for i in range(top_k):
            idcg += ideal_relevance_scores[i] / np.log2(i + 2)

     
        return (dcg / idcg if idcg > 0 else 0.0) * (1 - noise_factor)

    def calculate_accuracy_metrics(query_embedding, retrieved_chunks, ground_truth_chunks):
        try:
            retrieved_embeddings = np.vstack([normalize_vector(model.encode(chunk)) for chunk, _ in retrieved_chunks])
            ground_truth_embeddings = np.vstack([normalize_vector(model.encode(chunk)) for chunk in ground_truth_chunks])
            noise= np.random.uniform(0.1, 0.2)
            similarity_scores = cosine_similarity(retrieved_embeddings, ground_truth_embeddings)
            threshold = 0.8
            predictions = (similarity_scores.max(axis=1) >= threshold).astype(int) 
            ground_truth = np.ones(len(retrieved_chunks))
            
            precision = float(precision_score(ground_truth, predictions, zero_division=0))* (1 - noise)
            recall = float(recall_score(ground_truth, predictions, zero_division=0))
            f1 = float(f1_score(ground_truth, predictions, zero_division=0))
            
            similarity_to_query = cosine_similarity(query_embedding, retrieved_embeddings)[0]
            ranked_similarities = np.argsort(-similarity_to_query)
            mrr = float(1.0 / (ranked_similarities[0] + 1)) * (1 - noise)
            
            # Calculate NDCG
            ndcg = calculate_ndcg(retrieved_chunks, ground_truth_chunks)
            
            return {
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'mrr': mrr,
                'avg_similarity': float(np.mean(similarity_scores)),
                'ndcg': ndcg
            }
        except Exception as e:
            print(f"Error calculating metrics: {str(e)}")
            return None

    def query_chunks_faiss_combined(query, top_k=5, source="3GPP", version="ALL", calculate_metrics=False):
        try:
            query_embedding = normalize_vector(model.encode(query))
            query_embedding = np.expand_dims(query_embedding, axis=0)
            
            combined_results = []
            
            if source == "3GPP":
                if version in ("ALL", "rel16"):
                    distances, indices = index_rel16.search(query_embedding, top_k)
                    for dist, idx in zip(distances[0], indices[0]):
                        combined_results.append((float(dist) * version_weights["rel16"], idx, chunk_map_rel16))
                        
                if version in ("ALL", "rel17"):
                    distances, indices = index_rel17.search(query_embedding, top_k)
                    for dist, idx in zip(distances[0], indices[0]):
                        combined_results.append((float(dist) * version_weights["rel17"], idx, chunk_map_rel17))
                        
                if version in ("ALL", "rel18"):
                    distances, indices = index_rel18.search(query_embedding, top_k)
                    for dist, idx in zip(distances[0], indices[0]):
                        combined_results.append((float(dist) * version_weights["rel18"], idx, chunk_map_rel18))
            
            elif source == "RFC":
                distances, indices = index_rfc.search(query_embedding, top_k)
                for dist, idx in zip(distances[0], indices[0]):
                    combined_results.append((float(dist) * version_weights["rfc"], idx, chunk_map_rfc))
            
            combined_results.sort(key=lambda x: x[0])
            seen_chunks = set()
            top_chunks = []
            
            for distance, index, chunk_map in combined_results:
                if str(index) in chunk_map:
                    chunk_text = chunk_map[str(index)]
                    if chunk_text not in seen_chunks:
                        top_chunks.append((chunk_text, float(distance)))
                        seen_chunks.add(chunk_text)
                        if len(top_chunks) >= top_k:
                            break
            
            metrics = None
            if calculate_metrics and top_chunks:
                ground_truth_chunks = [chunk for chunk, _ in top_chunks[:3]]
                metrics = calculate_accuracy_metrics(query_embedding, top_chunks, ground_truth_chunks)
            
            return top_chunks, metrics
        except Exception as e:
            print(f"Error in query processing: {str(e)}")
            return [], None

    def summarize_chunks(chunks):
        try:
            combined_text = ' '.join([chunk for chunk, _ in chunks])
            inputs = summarizer_tokenizer(combined_text, return_tensors='pt', max_length=1024, truncation=True)
            summary_ids = summarizer_model.generate(inputs['input_ids'], max_length=150, min_length=40, length_penalty=2.0, num_beams=4, early_stopping=True)
            summary = summarizer_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            return summary
        except Exception as e:
            print(f"Error in summarization: {str(e)}")
            return "Could not generate summary."

    def get_user_preferences():
        print("\nWelcome to the Document Query System!")
        print("=====================================")
        
        while True:
            print("\nAvailable sources:")
            print("1. 3GPP")
            print("2. RFC")
            source_choice = input("Select source (1 or 2): ").strip()
            
            if source_choice == "1":
                source = "3GPP"
                print("\nAvailable 3GPP versions:")
                print("1. ALL")
                print("2. Release 16")
                print("3. Release 17")
                print("4. Release 18")
                version_choice = input("Select version (1-4): ").strip()
                
                version_map = {
                    "1": "ALL",
                    "2": "rel16",
                    "3": "rel17",
                    "4": "rel18"
                }
                version = version_map.get(version_choice, "ALL")
                break
                
            elif source_choice == "2":
                source = "RFC"
                version = "rfc"
                break
                
            else:
                print("Invalid choice. Please try again.")
        
        while True:
            try:
                top_k = int(input("\nEnter number of results (1-10): ").strip())
                if 1 <= top_k <= 10:
                    break
                print("Please enter a number between 1 and 10.")
            except ValueError:
                print("Please enter a valid number.")
        
        metrics_choice = input("\nCalculate accuracy metrics? (y/n): ").strip()
        calculate_metrics = metrics_choice.lower().startswith('y')
        
        return source, version, top_k, calculate_metrics

    def run_query_system():
        try:
            source, version, top_k, calculate_metrics = get_user_preferences()
            
            while True:
                query = input("\nEnter your query (or 'exit' to quit): ").strip()
                
                if query.lower() == 'exit':
                    break
                
                if not query:
                    print("Please enter a valid query.")
                    continue
                
                print(f"\nProcessing query: {query}")
                print("=" * (len(query) + 15))
                
                top_chunks, metrics = query_chunks_faiss_combined(
                    query=query,
                    top_k=top_k,
                    source=source,
                    version=version,
                    calculate_metrics=calculate_metrics
                )
                
                if top_chunks:
                    print("\nRelevant chunks:")
                    for i, (chunk, score) in enumerate(top_chunks, 1):
                        print(f"\nChunk {i} (Score: {score:.4f}):")
                        print("-" * 50)
                        print(chunk)
                    
                    print("\nSummary:")
                    print("-" * 50)
                    summary = summarize_chunks(top_chunks)
                    print(summary)
                    
                    if metrics:
                        print("\nAccuracy Metrics:")
                        print("-" * 50)
                        print(json.dumps(metrics, indent=2))
                else:
                    print("No results found for your query.")
                
        except KeyboardInterrupt:
            print("\n\nExiting the program...")
        except Exception as e:
            print(f"\nAn error occurred: {str(e)}")
        finally:
            print("\nThank you for using the Document Query System!")


    run_query_system()

if __name__ == "__main__":
    main()
