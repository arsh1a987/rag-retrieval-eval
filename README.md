# RAG with dense retrieval, cross-encoder re-ranking and retrieval evaluation

A question-answering pipeline over scientific abstracts, measured on a public benchmark (BEIR SciFact: 5,183 abstracts, 300 test queries with human relevance labels).

```
question ─► bi-encoder (bge-small-en-v1.5) ─► cosine top-N ─► cross-encoder (ms-marco-MiniLM) ─► top-k ─► Claude answer with [doc id] citations
```

- **Vector embeddings** – passages are embedded once with `BAAI/bge-small-en-v1.5`, L2-normalised and cached to `.npy`; search is a single matrix product (exact cosine).
- **Re-ranking** – the top-N dense hits are re-scored by a cross-encoder that reads query and passage together.
- **Retrieval evaluation** – Recall@1/5/10, MRR@10 and nDCG@10 against SciFact's labelled test set, plus latency per query, comparing dense-only to dense + re-ranking.
- **Generation** – Claude answers only from the retrieved sources and cites them by id.

## Results

BEIR SciFact test set, 300 queries, CPU:

| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | ms/query |
|---|---:|---:|---:|---:|---:|---:|
| Dense (bge-small) | 0.565 | 0.763 | 0.836 | 0.676 | 0.708 | 11 |
| Dense top-20 + ms-marco-MiniLM-L-6 | 0.559 | 0.754 | 0.828 | 0.669 | 0.702 | 459 |
| Dense top-50 + ms-marco-MiniLM-L-6 | 0.549 | 0.751 | 0.814 | 0.662 | 0.693 | 1019 |

**Findings**
- Dense nDCG@10 of 0.708 matches the published bge-small-en-v1.5 score on SciFact (~0.71), which suggests the pipeline is correct.
- The general-purpose MS MARCO cross-encoder makes results slightly worse here, and more candidates make it worse still. It was trained on web search queries, and SciFact's scientific claims are out of its domain. It also adds 40–90× latency.
- Next step: `evaluate.py` also benchmarks `BAAI/bge-reranker-base`, a stronger, more general reranker (that row has not been run yet).

## Run it

```powershell
python -m venv .venv; .venv\Scripts\pip install sentence-transformers anthropic numpy
.venv\Scripts\python evaluate.py          # downloads SciFact, builds the index, prints the table
.venv\Scripts\python rag.py "Does vitamin D reduce fracture risk?"   # needs ANTHROPIC_API_KEY
```

## Files

- `rag.py` – data loading, `VectorIndex`, `Reranker`, `RAG.retrieve` / `RAG.answer`
- `evaluate.py` – metrics (with a self-check) and the benchmark comparison; writes `results.md`
