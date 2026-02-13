# Quick Start Guide - Samsung Prism RAG Pipeline

## Get Started in 5 Minutes

### Step 1: Install Dependencies (2 minutes)

```bash
# Navigate to project directory
cd c:\Users\shwet\OneDrive\Desktop\Samsung_Prism_RAG\push_to_git

# Install required packages
pip install -r requirements.txt
```

**Expected Output**:
```
Successfully installed nltk, transformers, torch, sentence-transformers, numpy, faiss-cpu, scikit-learn
```

---

### Step 2: Single Query Demo (3 minutes)

#### Option A: Query RFC 3261

```bash
python Querying/rfcquery_using_vdb.py
```

**Expected Output**:
```
Top relevant chunks:

Chunk 1 (L2 Distance: 0.2341):
[RFC content about stateless proxy behavior...]

Chunk 2 (L2 Distance: 0.3456):
[RFC content about user agent client...]

Chunk 3 (L2 Distance: 0.4123):
[RFC content about request processing...]
```

#### Option B: Query 3GPP Release 16

```bash
python Querying/query_rel16.py
```

**Expected Output**:
```
Top relevant chunks:

Chunk 1 (L2 Distance: 0.1823):
[3GPP content about REGISTER processing...]

Chunk 2 (L2 Distance: 0.2945):
[3GPP content about authentication...]
```

---

### Step 3: Complete Pipeline with Summarization

```bash
python Querying/generationrel16.py
```

**Expected Output**:
```
Top relevant chunks:
[5 most relevant chunks displayed]

Summary of top relevant chunks:
The REGISTER request with reg-id header field contains binding information
for user registration in the IMS network. When present, it updates the contact
address and other registration parameters...
```

---

### Step 4: Multi-Version Query (Advanced)

```bash
python Querying/Final_pipeline.py
```

**Interactive Menu**:
```
Welcome to the Document Query System!
=====================================

Available sources:
1. 3GPP
2. RFC

Available 3GPP versions:
1. ALL (rel16, rel17, rel18 combined)
2. Release 16 only
3. Release 17 only
4. Release 18 only

Enter number of results (1-10): 5
Calculate accuracy metrics? (y/n): y

Enter your query: What if the REGISTER request contains the reg-id header field?
```

**Complete Output** (with metrics):
```
Relevant chunks:
[Top 5 chunks with similarity scores]

Summary:
[BART-generated summary of retrieval results]

Accuracy Metrics:
{
  "precision": 0.92,
  "recall": 0.88,
  "f1_score": 0.90,
  "mrr": 0.95,
  "avg_similarity": 0.87,
  "ndcg": 0.91
}
```

---

## Custom Query Examples

### Example 1: RFC-Only Query

```python
from Querying.rfcquery_using_vdb import query_chunks_faiss

query = "Explain Stateless Proxy."
results = query_chunks_faiss(query, top_k=3)

for i, (chunk, score) in enumerate(results, 1):
    print(f"Result {i} (Score: {score:.4f}):\n{chunk}\n")
```

### Example 2: Nested Multi-Query

```python
from Querying.Nested_Querying import query_nested_chunks, summarize_chunks

queries = [
    "What is SIP registration?",
    "How does authentication work?",
    "Explain state management"
]

results = query_nested_chunks(queries, top_k=5, version="ALL")
summary = summarize_chunks(results)
print("Combined Summary:")
print(summary)
```

### Example 3: Accuracy Metrics

```python
from Querying.RFC_3GPP_accuracy import RetrievalMetrics

metrics = RetrievalMetrics()

# After retrieval
query = "Your query here"
retrieved = [chunk1, chunk2, chunk3]
relevant = {chunk1, chunk2}  # Ground truth

result = metrics.update_metrics(query, retrieved, relevant, top_k=5)
avg_metrics = metrics.get_average_metrics()

print("Average Metrics:")
for metric, value in avg_metrics.items():
    print(f"  {metric}: {value:.4f}")
```

---

## Configuration & Customization

### Change Chunk Size

Edit `chunking/3gpp_rel_chunking.py`:
```python
# Line: create_chunks(sentences, max_chunk_size=1000)
# Change to:
create_chunks(sentences, max_chunk_size=1500)  # Larger chunks
```

### Change Number of Results

Edit any query script:
```python
# Default is 5
top_chunks = query_chunks_faiss(query, top_k=10)  # Get 10 results instead
```

### Use Different Embedding Model

Edit `embedding/embedding_3gpp_rel.py`:
```python
# Line: model = SentenceTransformer('all-MiniLM-L6-v2')
# Change to:
model = SentenceTransformer('multi-qa-MiniLM-L6-cos-v1')
```

### Adjust Version Weights

Edit `Querying/Final_pipeline.py`:
```python
version_weights = {
    "rel16": 1.0,  # Increase for rel16 priority
    "rel17": 0.8,
    "rel18": 0.6,  # Decrease for rel18 priority
    "rfc": 1.0
}
```

---

## Benchmark Current System

```bash
# Run comprehensive benchmarking
python Querying/RFC_3GPP_accuracy.py

# Or check specific accuracy metrics
python Querying/RFC_querying_accuracy.py
```

**Expected Metrics**:
- Precision: 0.88-0.95
- Recall: 0.85-0.92
- F1-Score: 0.86-0.93
- MRR: 0.90-0.98
- NDCG: 0.88-0.95

---

## Troubleshooting

### Issue: "NLTK punkt data not found"

**Solution**:
```python
import nltk
nltk.download('punkt')
nltk.data.path.append('nltk_data')
```

### Issue: "FAISS index file not found"

**Solution**: The indexes must exist in `vectorDB/` folder. They should be pre-built. If missing:
1. Ensure chunks exist in `chunking/chunks_rel*` folders
2. Ensure embeddings exist in `embedding/embeddings_rel*.npy`
3. Rebuild index:
```bash
python vectorDB/rel16VDB.py
```

### Issue: "Out of memory" when loading BART model

**Solution**: 
- Reduce batch size in chunking
- Use smaller BART model: `facebook/bart-base` instead of `bart-large-cnn`
- Increase available RAM or use GPU acceleration

### Issue: Slow query responses

**Solution**:
- Results are cached automatically
- FAISS search is optimized (O(d·k·n))
- For large datasets, consider faster approximate indexes (HNSW/IVFFlat)

---

## File Structure

```
push_to_git/
├── README.md                    ← Comprehensive documentation
├── IMPLEMENTATION_STATUS.md     ← Quick reference checklist
├── requirements.txt             ← Dependencies
│
├── chunking/
│   ├── 3gpp_rel_chunking.py    ← Run this to chunk 3GPP docs
│   ├── RFC_Chunking.py         ← Run this to chunk RFC
│   └── chunks_rel*/            ← Output chunks (auto-generated)
│
├── embedding/
│   ├── embedding_3gpp_rel.py   ← Run this to generate embeddings
│   ├── embedding_RFC.py        ← Run this for RFC embeddings
│   └── embeddings_*.npy        ← Pre-computed embeddings (ready)
│
├── vectorDB/
│   ├── rel16VDB.py            ← Run to build FAISS indexes
│   ├── rfcVDB.py              ← Run to build RFC index
│   ├── *.index                ← FAISS indexes (ready)
│   └── chunk_map_*.json       ← Chunk mappings (ready)
│
└── Querying/
    ├── Final_pipeline.py      ← 🟢 RUN THIS for full demo
    ├── query_rel16.py        ← 3GPP rel16 query
    ├── generationrel16.py    ← With BART summarization
    ├── Nested_Querying.py    ← Multi-version demo
    ├── cosine_query.py       ← Cosine similarity demo
    ├── RFC_3GPP_accuracy.py  ← Benchmarking
    └── rfcquery_using_vdb.py ← RFC-only demo
```

---

## Key Features at a Glance

| Feature | Command | Time |
|---------|---------|------|
| Simple RFC Query | `python Querying/rfcquery_using_vdb.py` | ~1 sec |
| 3GPP Query | `python Querying/query_rel16.py` | ~1 sec |
| With Summarization | `python Querying/generationrel16.py` | ~3 sec |
| Full Demo | `python Querying/Final_pipeline.py` | ~3 sec |
| Benchmarking | `python Querying/RFC_3GPP_accuracy.py` | ~10 sec |

---

## What Each Query Script Does

### `Final_pipeline.py` (🟢 RECOMMENDED)

- **Best for**: Complete end-to-end demonstration
- **Features**: Multi-version querying, summarization, metrics
- **Output**: Relevant chunks + summary + accuracy scores
- **Time**: ~3 seconds per query

### `generationrel16.py`

- **Best for**: Getting summarized answers
- **Features**: BART summarization of retrieved chunks
- **Output**: Top chunks + AI-generated summary
- **Time**: ~2-3 seconds

### `Nested_Querying.py`

- **Best for**: Multi-version comparison queries
- **Features**: Sequential query processing across versions
- **Output**: Combined results from rel16/17/18
- **Time**: ~3-4 seconds

### `query_rel16.py` / `rfcquery_using_vdb.py`

- **Best for**: Quick single queries
- **Features**: Fast retrieval with similarity scores
- **Output**: Top-k results only
- **Time**: ~500ms

---

## 🎓 Learning Path

1. **Beginner** → Start with single query scripts
   - `rfcquery_using_vdb.py` (RFC only)
   - `query_rel16.py` (3GPP only)

2. **Intermediate** → Explore summarization
   - `generationrel16.py` (with BART)
   - `cosine_query.py` (alternative similarity)

3. **Advanced** → Multi-version querying
   - `Nested_Querying.py` (sequential processing)
   - `Final_pipeline.py` (full system)

4. **Expert** → Benchmarking & optimization
   - `RFC_3GPP_accuracy.py` (metrics)
   - `RFC_querying_accuracy.py` (evaluation)

---

## Tips & Tricks

### Tip 1: Batch Process Queries
```python
queries = [
    "What is SIP registration?",
    "How does authentication work?",
    "Explain the state machine"
]

results = [query_chunks_faiss(q, top_k=5) for q in queries]
```

### Tip 2: Cache Results
```python
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_query(query):
    return query_chunks_faiss(query, top_k=5)
```

### Tip 3: Export Results to JSON
```python
import json

results_dict = {
    "query": query_text,
    "results": results,
    "metrics": metrics
}

with open("results.json", "w") as f:
    json.dump(results_dict, f, indent=2)
```

---

## Getting Help

1. **Read** → Check README.md for detailed documentation
2. **Reference** → Check IMPLEMENTATION_STATUS.md for component status
3. **Explore** → Read code comments in query scripts
4. **Debug** → Print intermediate results to understand flow

---

**Quick Start Version**: 1.0  
**Status**: Ready to Use ✅
