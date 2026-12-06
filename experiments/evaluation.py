from rag import retriever
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, answer_correctness,context_precision, context_recall 
from langchain_ollama import ChatOllama
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain.schema import Document
from datasets import Dataset
import numpy as np
from rag.retriever import retrieve_context
from rag.hybride_retreiver import hybrid_retrieve
from rag.embeddings import get_embedding_model
from datasets import Dataset
from rag.chunking import chunk_documents  


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def mrr_contexte(data, embedding_model, threshold=0.5):
    mrr_scores = []

    for i in range(len(data["question"])):

        retrieved_chunks = data["contexts"][i]
        references = [data["ground_truth"][i]] + data["reference_contexts"][i]

        ref_embeddings = embedding_model.embed_documents(references)
        chunk_embeddings = embedding_model.embed_documents(retrieved_chunks)

        score = 0.0
        for rank, chunk_emb in enumerate(chunk_embeddings):
            print(rank)
            
            similarities = [
                cosine_similarity(chunk_emb, ref_emb)
                for ref_emb in ref_embeddings
            ]

            if max(similarities) >= threshold:
                score = 1 / (rank + 1)
                break 
        
        mrr_scores.append(score)

    return mrr_scores


def mrr_contexte_bm25(data, retriever, top_k=10, overlap_threshold=0.5):
    mrr_scores = []

    for i in range(len(data["question"])):
        question = data["question"][i]
        references = [data["ground_truth"][i]] + data["reference_contexts"][i]

        retriever.k = top_k
        retrieved_docs = retriever.invoke(question)

        score = 0.0
        for rank, doc in enumerate(retrieved_docs):
            chunk = doc.page_content.strip()
            for ref in references:
                ref = ref.strip()
                if chunk in ref or ref in chunk:
                    score = 1 / (rank + 1)
                    break
                # overlap partiel : mots en commun
                chunk_words = set(chunk.lower().split())
                ref_words   = set(ref.lower().split())
                if len(chunk_words) > 0:
                    overlap = len(chunk_words & ref_words) / len(chunk_words)
                    if overlap >= overlap_threshold:
                        score = 1 / (rank + 1)
                        break
            if score > 0:
                break

        mrr_scores.append(score)

    return mrr_scores

def mrr_contexte_hybrid(data, bm25_retriever, vector_store, reranker=None,rerank_top_k=20,
                        top_k=10, overlap_threshold=0.5):
    mrr_scores = []

    for i in range(len(data["question"])):
        question   = data["question"][i]
        references = [data["ground_truth"][i]] + data["reference_contexts"][i]

        retrieved_docs = hybrid_retrieve(
        question,
        bm25_retriever=bm25_retriever,
        vector_store=vector_store,
        reranker=reranker,  
        rerank_top_k=rerank_top_k,
        top_k=top_k
        )

        score = 0.0
        for rank, doc in enumerate(retrieved_docs):
            chunk = doc.page_content.strip()
            for ref in references:
                ref = ref.strip()
                if chunk in ref or ref in chunk:
                    score = 1 / (rank + 1)
                    break
                chunk_words = set(chunk.lower().split())
                ref_words   = set(ref.lower().split())
                if len(chunk_words) > 0:
                    overlap = len(chunk_words & ref_words) / len(chunk_words)
                    if overlap >= overlap_threshold:
                        score = 1 / (rank + 1)
                        break
            if score > 0:
                break

        mrr_scores.append(score)

    return mrr_scores

def f_mesure_contexte(df_results):
    
    df_results["context_f1"] = 2 * (
        df_results["context_precision"] * df_results["context_recall"]
    ) / (
        df_results["context_precision"] + df_results["context_recall"] + 1e-8
    )
    return df_results

def evaluate_rag(
    test_dataset,
    bm25_retriever=None,
    vector_store=None,
    reranker=None,
    rerank_top_k=20,
    top_k=3,
    chunk_size=800,
    chunk_overlap=100,
    model_name="qwen2.5:7b-instruct",
    answers=None
):

    data = {
        "question": [],          
        "contexts": [],          
        "ground_truth": [],       
        "reference_contexts": [],
        "answer": []
    }

    for idx, item in enumerate(test_dataset):
        question = item["user_input"]

        # HYBRID retrieval avec reranking
        relevant_chunks = hybrid_retrieve(
        question,
        bm25_retriever=bm25_retriever,
        vector_store=vector_store,
        reranker=reranker, 
        rerank_top_k=rerank_top_k,
        top_k=top_k
        )

        chunk_texts = [doc.page_content for doc in relevant_chunks]

        data["question"].append(question)
        data["contexts"].append(chunk_texts)
        data["ground_truth"].append(item["reference"])

        if answers is not None:
            data["answer"].append(answers[idx])
        else:
            data["answer"].append("")

        ref_docs = [
            Document(page_content=ctx)
            for ctx in item["reference_contexts"]
        ]

        ref_chunks = chunk_documents(
            ref_docs,
            chunk_size,
            chunk_overlap
        )

        ref_texts = [chunk.page_content for chunk in ref_chunks]

        data["reference_contexts"].append(ref_texts)

    dataset = Dataset.from_dict(data)

    # embeddings pour ragas
    judge_embeddings_model = get_embedding_model()

    ragas_embeddings = LangchainEmbeddingsWrapper(
        judge_embeddings_model
    )

    langchain_llm = ChatOllama(
        model=model_name,
        base_url="http://host.docker.internal:11434",
        temperature=0.0,
        timeout=300
    )

    judge_llm = LangchainLLMWrapper(langchain_llm)

    results = evaluate(
        dataset,
        metrics=[
            context_precision,
            context_recall,
            faithfulness,
            answer_relevancy,
            answer_correctness
        ],
        llm=judge_llm,
        embeddings=ragas_embeddings
    )

    df_results = results.to_pandas()

    df_results["mrr_hybride"] = mrr_contexte_hybrid(
        data,
        bm25_retriever=bm25_retriever,
        vector_store=vector_store,
        reranker=reranker, 
        top_k=top_k
    )

    df_results = f_mesure_contexte(df_results)

    means = df_results.select_dtypes(include="number").mean()

    print("\n" + "="*30)
    print("     RÉSULTATS HYBRIDE")
    print("="*30)

    print(f"Precision        : {means.get('context_precision', 0):.4f}")
    print(f"Recall           : {means.get('context_recall', 0):.4f}")
    print(f"F1 Score         : {means.get('context_f1', 0):.4f}")
    print(f"MRR Hybride      : {means.get('mrr_hybride', 0):.4f}")

    print("\n--- Générateur ---")
    print(f"Faithfulness     : {means.get('faithfulness', 0):.4f}")
    print(f"Answer Relevance : {means.get('answer_relevancy', 0):.4f}")
    print(f"Answer Correctness : {means.get('answer_correctness', 0):.4f}")

    print("="*30)

    return df_results

