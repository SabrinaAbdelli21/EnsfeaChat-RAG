from langchain_community.retrievers import BM25Retriever
from langchain.schema import Document
from typing import List
from collections import defaultdict
from rag.reranker import rerank

def reciprocal_rank_fusion(
    bm25_results: List[Document],
    dense_results: List[Document],
    k: int = 60,
    bm25_weight: float = 0.3,
    dense_weight: float = 0.7
) -> List[Document]:

    scores = defaultdict(float)
    doc_map = {}

    # BM25
    for rank, doc in enumerate(bm25_results):
        key = doc.page_content[:200] 
        scores[key] += bm25_weight * (1 / (k + rank + 1))
        doc_map[key] = doc

    # Dense
    for rank, doc in enumerate(dense_results):
        key = doc.page_content[:200]
        scores[key] += dense_weight * (1 / (k + rank + 1))
        doc_map[key] = doc

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [doc_map[key] for key, _ in ranked]


def hybrid_retrieve(
    question: str,
    bm25_retriever: BM25Retriever,
    vector_store,
    top_k: int = 5,
    reranker=None,         
    rerank_top_k: int = 20 
) -> List[Document]:

    # récupérer plus de candidats si reranker activé
    candidate_k = rerank_top_k if reranker is not None else 10

    bm25_retriever.k = candidate_k
    bm25_results  = bm25_retriever.invoke(question)
    dense_results = vector_store.similarity_search(question, k=candidate_k)

    fused = reciprocal_rank_fusion(
        bm25_results,
        dense_results,
        k=60,
        bm25_weight=0.3,
        dense_weight=0.7
    )[:candidate_k]

    # reranking si activé
    if reranker is not None:
        return rerank(question, fused, reranker, top_k=top_k)
    return fused[:top_k]