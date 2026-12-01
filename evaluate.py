"""Retrieval evaluation on BEIR SciFact: dense retrieval vs dense + cross-encoder re-ranking."""
import math
import time

from rag import DATA, RAG, Reranker, VectorIndex, load_beir

K = 10


def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr_at_k(ranked, relevant, k):
    return next((1 / (i + 1) for i, d in enumerate(ranked[:k]) if d in relevant), 0.0)


def ndcg_at_k(ranked, relevant, k):
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(relevant.values(), reverse=True)[:k]))
    return dcg / ideal


def evaluate(rag, queries, qrels, k=K):
    totals = {"Recall@1": 0, "Recall@5": 0, f"Recall@{k}": 0, f"MRR@{k}": 0, f"nDCG@{k}": 0}
    start = time.perf_counter()
    for qid, rel in qrels.items():
        ranked = [d for d, _ in rag.retrieve(queries[qid], k)]
        totals["Recall@1"] += recall_at_k(ranked, rel, 1)
        totals["Recall@5"] += recall_at_k(ranked, rel, 5)
        totals[f"Recall@{k}"] += recall_at_k(ranked, rel, k)
        totals[f"MRR@{k}"] += mrr_at_k(ranked, rel, k)
        totals[f"nDCG@{k}"] += ndcg_at_k(ranked, rel, k)
    ms = (time.perf_counter() - start) / len(qrels) * 1000
    return {name: v / len(qrels) for name, v in totals.items()} | {"ms/query": ms}


def _self_check():
    rel = {"a": 1, "c": 1}
    assert recall_at_k(["a", "b", "c"], rel, 2) == 0.5
    assert mrr_at_k(["b", "a"], rel, 10) == 0.5
    assert ndcg_at_k(["a", "c", "b"], rel, 10) == 1.0
    assert 0 < ndcg_at_k(["b", "a", "c"], rel, 10) < 1


if __name__ == "__main__":
    _self_check()
    corpus, queries, qrels = load_beir("scifact")
    print(f"SciFact: {len(corpus)} documents, {len(qrels)} test queries")
    index = VectorIndex(corpus, cache=DATA / "scifact_bge-small.npy")
    rows = {"Dense (bge-small)": evaluate(RAG(corpus, index), queries, qrels)}
    for model in ("cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base"):
        reranker = Reranker(model)
        for n in (20, 50):
            rows[f"Dense top-{n} + {model.split('/')[1]}"] = evaluate(
                RAG(corpus, index, reranker, candidates=n), queries, qrels)

    cols = list(next(iter(rows.values())))
    lines = ["| Pipeline | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    lines += [f"| {name} | " + " | ".join(f"{m[c]:.0f}" if c == "ms/query" else f"{m[c]:.3f}" for c in cols) + " |"
              for name, m in rows.items()]
    table = "\n".join(lines)
    print(table)
    (DATA.parent / "results.md").write_text(table + "\n", encoding="utf-8")
