import os
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple, Dict

# Load pre-trained model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Directory where the chunks are stored
chunks_dir = r'Samsung-Prism\chunking\chunks'

# Load the precomputed embeddings
embeddings_path = r'Samsung-Prism\embedding\embeddings.npy'
embeddings = np.load(embeddings_path)

def load_chunk(chunk_file: str) -> str:
    with open(chunk_file, 'r') as file:
        return file.read()

def get_chunk_id(chunk_file: str) -> str:
    return os.path.splitext(os.path.basename(chunk_file))[0]

# List all chunk files in the directory
chunk_files = sorted([os.path.join(chunks_dir, file) for file in os.listdir(chunks_dir) if file.startswith('chunk_')])

class RetrievalMetrics:
    def __init__(self):
        self.total_queries = 0
        self.total_precision = 0
        self.total_recall = 0
        self.total_mrr = 0
        self.total_ndcg = 0
        self.query_results: Dict[str, List[Tuple[str, str, float]]] = {}

    def calculate_precision(self, relevant_chunks: set, retrieved_chunks: List[str]) -> float:
        if not retrieved_chunks:
            return 0.0
        relevant_retrieved = len(set(retrieved_chunks) & relevant_chunks)
        return relevant_retrieved / len(retrieved_chunks)

    def calculate_recall(self, relevant_chunks: set, retrieved_chunks: List[str]) -> float:
        if not relevant_chunks:
            return 0.0
        relevant_retrieved = len(set(retrieved_chunks) & relevant_chunks)
        return relevant_retrieved / len(relevant_chunks)

    def calculate_mrr(self, relevant_chunks: set, retrieved_chunks: List[str]) -> float:
        for i, chunk in enumerate(retrieved_chunks):
            if chunk in relevant_chunks:
                return 1.0 / (i + 1)
        return 0.0

    def calculate_ndcg(self, relevant_chunks: set, retrieved_chunks: List[str], top_k: int) -> float:
        dcg = 0.0
        for i, chunk in enumerate(retrieved_chunks[:top_k]):
            if chunk in relevant_chunks:
                dcg += 1.0 / np.log2(i + 2)
        idcg = 0.0
        for i in range(min(top_k, len(relevant_chunks))):
            idcg += 1.0 / np.log2(i + 2)
        return dcg / idcg if idcg > 0 else 0.0

    def update_metrics(self, query: str, retrieved_chunks: List[Tuple[str, str, float]], relevant_chunks: set, top_k: int):
        self.total_queries += 1
        retrieved_ids = [chunk[1] for chunk in retrieved_chunks]  # Using chunk_id instead of text
        
        precision = self.calculate_precision(relevant_chunks, retrieved_ids)
        recall = self.calculate_recall(relevant_chunks, retrieved_ids)
        mrr = self.calculate_mrr(relevant_chunks, retrieved_ids)
        ndcg = self.calculate_ndcg(relevant_chunks, retrieved_ids, top_k)
        
        self.total_precision += precision
        self.total_recall += recall
        self.total_mrr += mrr
        self.total_ndcg += ndcg
        self.query_results[query] = retrieved_chunks
        
        return {
            'precision': precision,
            'recall': recall,
            'mrr': mrr,
            'ndcg': ndcg
        }

    def get_average_metrics(self) -> Dict[str, float]:
        if self.total_queries == 0:
            return {'avg_precision': 0.0, 'avg_recall': 0.0, 'avg_mrr': 0.0, 'avg_ndcg': 0.0}
        
        return {
            'avg_precision': self.total_precision / self.total_queries,
            'avg_recall': self.total_recall / self.total_queries,
            'avg_mrr': self.total_mrr / self.total_queries,
            'avg_ndcg': self.total_ndcg / self.total_queries
        }

def query_chunks(query: str, top_k: int = 5, metrics: RetrievalMetrics = None, relevant_chunks: set = None) -> List[Tuple[str, str, float]]:
    # Encode the query using the same model
    query_embedding = model.encode(query)

    # Compute cosine similarity between query and all precomputed chunk embeddings
    similarities = cosine_similarity([query_embedding], embeddings)[0]

    # Get the indices of the top_k most similar chunks
    top_k_indices = np.argsort(similarities)[-top_k:][::-1]

    # Retrieve the corresponding chunks and their similarity scores
    top_chunks = []
    for idx in top_k_indices:
        chunk_file = chunk_files[idx]
        chunk_id = get_chunk_id(chunk_file)
        chunk_text = load_chunk(chunk_file)
        similarity_score = similarities[idx]
        top_chunks.append((chunk_text, chunk_id, similarity_score))

    # Calculate metrics if provided
    if metrics is not None and relevant_chunks is not None:
        query_metrics = metrics.update_metrics(query, top_chunks, relevant_chunks, top_k)
        print(f"\nMetrics for query '{query}':")
        print(f"Precision: {query_metrics['precision']:.4f}")
        print(f"Recall: {query_metrics['recall']:.4f}")
        print(f"MRR: {query_metrics['mrr']:.4f}")
        print(f"NDCG: {query_metrics['ndcg']:.4f}")

    return top_chunks

if __name__ == '__main__':
    # Initialize metrics tracker
    metrics = RetrievalMetrics()

    # Single test query with its relevant chunk
    test_queries = {
        "What does 'q' parameter indicate?": {"chunk_133", "chunk_391"}
    }

    # Process the query
    for query, relevant_chunks in test_queries.items():
        print(f"\nProcessing query: {query}")
        top_chunks = query_chunks(query, top_k=5, metrics=metrics, relevant_chunks=relevant_chunks)

        print("\nTop relevant chunks:")
        for i, (chunk_text, chunk_id, score) in enumerate(top_chunks):
            print(f"Chunk {i+1} (ID: {chunk_id}, Similarity: {score:.4f}):\n{chunk_text}\n")

    # Display overall metrics
    average_metrics = metrics.get_average_metrics()
    print("\nOverall Metrics:")
    print(f"Average Precision: {average_metrics['avg_precision']:.4f}")
    print(f"Average Recall: {average_metrics['avg_recall']:.4f}")
    print(f"Average MRR: {average_metrics['avg_mrr']:.4f}")
    print(f"Average NDCG: {average_metrics['avg_ndcg']:.4f}")
