from rag.reranker import get_reranker
from rag.generator import generate_answer
from rag.hybride_retreiver import hybrid_retrieve
from rag.parsing import get_loader_clean 
from rag.chunking import chunk_documents
from rag.embeddings import get_embedding_model
from rag.vector_store import save_to_chroma
from experiments.evaluation import evaluate_rag
from langchain_community.retrievers import BM25Retriever
import json

if __name__ == "__main__":
    
    with open("data/test_dataset.json", "r", encoding="utf-8") as f:
        test_data = json.load(f)

    documents = get_loader_clean("data/corpus/") 
    chunks = chunk_documents(documents, chunk_size=800, chunk_overlap=100)

    # BM25
    bm25_retriever = BM25Retriever.from_documents(chunks)
    print("BM25 Retriever initialisé.")

    # Dense
    embed_model = get_embedding_model()

    vector_store = save_to_chroma(
        embedding_model=embed_model,
        chunks=chunks
    )
    print("DB size:", vector_store._collection.count()) 

    reranker = get_reranker()

    # PARTIE 1 : TEST SUR UNE SEULE QUESTION 

    print("\n--- TEST SUR UNE QUESTION UNIQUE ---")
    # Question à tester
    single_question = "Quel décret est mentionné dans ce réglement intérieur concernant les comités sociaux d'administration?" 
    print(f"Question posée : '{single_question}'\n")

    # 1. Recherche de la réponse attendue 
    expected_answer = "Aucune réponse attendue trouvée pour cette question dans le dataset."
    for item in test_data:
        if item["user_input"].strip() == single_question.strip():
            expected_answer = item["reference"]
            break

    # 2. Récupération des chunks pertinents
    single_relevant_chunks = hybrid_retrieve(
        single_question,
        bm25_retriever=bm25_retriever,
        vector_store=vector_store,
        top_k=5,
        reranker=reranker,
        rerank_top_k=20
    )
    print("="*80)

    # 3. Affichage des chunks récupérés
    print("Chunks récupérés :")
    for i, chunk in enumerate(single_relevant_chunks, start=1):
        content = getattr(chunk, 'page_content', str(chunk))
        print(f"[Chunk {i}] : {content[:150]}...") 
    print("="*80)

    # 4. Génération de la réponse
    print("\nGénération de la réponse en cours...")
    single_answer = generate_answer(
        single_question,
        single_relevant_chunks,
        model_name="mistral:7b-instruct"
    )

    print("\n" + "="*80)
    print(f"Réponse attendue:\n{expected_answer}")
    print("-" * 80)
    print(f"Réponse générée :\n{single_answer}")
    print("="*80 + "\n")
    
    # PARTIE 2 : ÉVALUATION SUR LE DATASET CODE TEST 
    """
    print("Génération des réponses sur le dataset de test...")
    answers = []

    for item in test_data:
        question = item["user_input"]

        relevant_chunks = hybrid_retrieve(
            question,
            bm25_retriever=bm25_retriever,
            vector_store=vector_store,
            top_k=5,
            reranker=reranker,
            rerank_top_k=20
        )

        answer = generate_answer(
            question,
            relevant_chunks,
            model_name="mistral:7b-instruct"
        )

        answers.append(answer)
    print("Génération terminée.")

    print("Evaluation ...")
    report = evaluate_rag(
        test_data,
        bm25_retriever=bm25_retriever,
        vector_store=vector_store,
        reranker=reranker,
        top_k=5,
        chunk_size=800,
        chunk_overlap=100,
        model_name="qwen2.5:7b-instruct",
        answers=answers
    )

    """
