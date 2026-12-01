"""Retrieval-augmented generation: dense retrieval -> cross-encoder re-ranking -> Claude answer with citations."""
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from sentence_transformers import CrossEncoder, SentenceTransformer

DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_beir(name="scifact"):
    """Download a BEIR dataset from Hugging Face (cached); return corpus, queries and qrels {qid: {doc_id: rel}}."""
    get = lambda repo, f: hf_hub_download(f"BeIR/{repo}", f, repo_type="dataset")
    read = lambda f: pq.read_table(get(name, f)).to_pylist()
    corpus = {d["_id"]: f"{d['title']}. {d['text']}".strip(". ") for d in read("corpus/corpus-00000-of-00001.parquet")}
    queries = {q["_id"]: q["text"] for q in read("queries/queries-00000-of-00001.parquet")}
    qrels = {}
    for line in list(open(get(f"{name}-qrels", "test.tsv"), encoding="utf-8"))[1:]:
        qid, did, rel = line.split("\t")
        qrels.setdefault(qid, {})[did] = int(rel)
    return corpus, queries, qrels


class VectorIndex:
    """In-memory vector store: L2-normalised embeddings, cosine similarity via one matrix product.

    shortcut: brute-force search is exact and fast up to ~1M vectors; switch to FAISS/HNSW beyond that.
    """

    def __init__(self, corpus, model=EMBED_MODEL, cache=None):
        self.ids = list(corpus)
        self.encoder = SentenceTransformer(model)
        if cache and Path(cache).exists():
            self.vectors = np.load(cache)
        else:
            self.vectors = self.encoder.encode(
                [corpus[i] for i in self.ids], batch_size=64, normalize_embeddings=True, show_progress_bar=True
            )
            if cache:
                np.save(cache, self.vectors)
        assert len(self.vectors) == len(self.ids), "stale embedding cache: delete it and re-run"

    def search(self, query, k=10):
        # bge models expect this instruction prefix on queries (not on passages)
        q = self.encoder.encode("Represent this sentence for searching relevant passages: " + query, normalize_embeddings=True)
        scores = self.vectors @ q
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.ids[i], float(scores[i])) for i in top]


class Reranker:
    """Cross-encoder: reads query and passage together, so it scores relevance more precisely than cosine."""

    def __init__(self, model=RERANK_MODEL):
        self.model = CrossEncoder(model)

    def rerank(self, query, hits, corpus, k=10):
        scores = self.model.predict([(query, corpus[doc_id]) for doc_id, _ in hits])
        order = np.argsort(-scores)[:k]
        return [(hits[i][0], float(scores[i])) for i in order]


class RAG:
    def __init__(self, corpus, index, reranker=None, candidates=50):
        self.corpus, self.index, self.reranker, self.candidates = corpus, index, reranker, candidates

    def retrieve(self, query, k=5):
        hits = self.index.search(query, self.candidates if self.reranker else k)
        return self.reranker.rerank(query, hits, self.corpus, k) if self.reranker else hits

    def answer(self, question, k=5):
        import anthropic

        hits = self.retrieve(question, k)
        context = "\n\n".join(f"[{doc_id}] {self.corpus[doc_id]}" for doc_id, _ in hits)
        response = anthropic.Anthropic().beta.messages.create(
            model="claude-opus-5-5",
            max_tokens=2048,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # if a safety classifier declines, the API retries on a fallback model
            output_config={"effort": "low"},
            system="Answer only from the sources given. Cite each claim with its source id in brackets, "
            "e.g. [12345]. If the sources do not answer the question, say so.",
            messages=[{"role": "user", "content": f"Sources:\n{context}\n\nQuestion: {question}"}],
        )
        if response.stop_reason == "refusal":
            return "The model declined to answer this question.", hits
        return "".join(b.text for b in response.content if b.type == "text"), hits


if __name__ == "__main__":
    corpus, _, _ = load_beir()
    rag = RAG(corpus, VectorIndex(corpus, cache=DATA / "scifact_bge-small.npy"), Reranker())
    question = " ".join(sys.argv[1:]) or "Does vitamin D supplementation reduce the risk of fractures?"
    text, hits = rag.answer(question)
    print(text, "\n\nRetrieved:", [doc_id for doc_id, _ in hits])
