from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model(
    model_name: str = "BAAI/bge-m3"
):
    encode_kwargs = {'normalize_embeddings': True} 
    
    print(f"Chargement du modèle d'embeddings: {model_name}...")
    
    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs=encode_kwargs,
        cache_folder="/app/models_cache" 
    )

def embed_documents(chunks, model):
    texts = [chunk.page_content for chunk in chunks]
    embeddings = model.embed_documents(texts)
    return embeddings