from sentence_transformers import CrossEncoder
from langchain.schema import Document
from typing import List


def get_reranker(model_name: str = "BAAI/bge-reranker-v2-m3"):
    print(f"Chargement du reranker: {model_name}...")
    return CrossEncoder(
        model_name,
        max_length=512
    )


def rerank(
    question: str,
    documents: List[Document],
    reranker: CrossEncoder,
    top_k: int = 5
) -> List[Document]:
    if not documents:
        return []

    pairs = [[question, doc.page_content] for doc in documents]
    scores = reranker.predict(pairs)

    scored_docs = sorted(
        zip(scores, documents),
        key=lambda x: x[0],
        reverse=True
    )

    reranked = []
    for score, doc in scored_docs[:top_k]:
        doc.metadata["rerank_score"] = round(float(score), 4)
        reranked.append(doc)

    return reranked