import requests

def generate_answer(question, context_chunks, model_name="llama3.1:latest"):
    
    context_text = "\n\n".join([doc.page_content for doc in context_chunks])

    prompt = f"""
        Tu es un assistant expert en extraction d'information.

        OBJECTIF :
        Répondre à la question UNIQUEMENT à partir du contexte fourni.

        RÈGLES STRICTES :
        - Tu dois EXTRAIRE l'information du contexte, pas la deviner
        - Tu n'as PAS le droit d'utiliser tes connaissances personnelles
        - Si la réponse n'est pas clairement présente → réponds EXACTEMENT :
        "Information non trouvée"
        - Ne fais aucune supposition
        - Ne reformule pas de manière vague

        FORMAT DE RÉPONSE :
        - Une phrase claire et précise
        - Si possible, reprendre les termes du texte

        CONTEXTE :
        {context_text}

        QUESTION :
        {question}

        RÉPONSE :
        """

    url = "http://host.docker.internal:11434/api/generate"
    
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0 
        }
    }

    try:
        response = requests.post(url, json=payload, timeout=180)
        
        if response.status_code == 404:
            return f"Erreur 404 : Le modèle '{model_name}' est introuvable."
            
        return response.json().get("response", "Erreur : Champ 'response' absent.")
    
    except Exception as e:
        return f"Erreur de connexion : {e}"

