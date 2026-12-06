# 🔍 Pipeline RAG

Un pipeline de **Retrieval-Augmented Generation (RAG)** modulaire avec récupération hybride (BM25 + dense), reranking sémantique et génération via un LLM local (Ollama).

---

## 📋 Table des matières

- [🔍 Pipeline RAG](#-pipeline-rag)
  - [📋 Table des matières](#-table-des-matières)
  - [⚙️ Fonctionnement](#️-fonctionnement)
  - [📁 Structure du projet](#-structure-du-projet)
  - [🧰 Prérequis](#-prérequis)
  - [🐳 Lancement avec Docker](#-lancement-avec-docker)
    - [1. Démarrer Ollama sur la machine hôte](#1-démarrer-ollama-sur-la-machine-hôte)
    - [2. Préparer les données](#2-préparer-les-données)
    - [3. Construire l'image Docker](#3-construire-limage-docker)
    - [4. Lancer le conteneur](#4-lancer-le-conteneur)
  - [⚙️ Configuration](#️-configuration)
  - [📦 Dépendances principales](#-dépendances-principales)
  - [📝 Notes](#-notes)

---

## ⚙️ Fonctionnement

Le pipeline s'exécute en 6 étapes séquentielles :

```
Parsing → Chunking → Embeddings → Vector Store → Récupération hybride → Génération
```

| Étape | Description |
|---|---|
| **1. Parsing** | Chargement des fichiers `.txt`, `.pdf`, `.docx` (fichiers seuls ou répertoires entiers). Nettoyage Unicode, suppression des artefacts OCR, dédoublonnage des en-têtes répétés. |
| **2. Chunking** | Découpage avec `RecursiveCharacterTextSplitter`. Paramètres par défaut : 950 tokens, overlap 100, index de départ conservé dans les métadonnées. |
| **3. Embeddings** | Encodage des chunks avec `BAAI/bge-m3` (HuggingFace). Embeddings normalisés, mis en cache dans `/app/models_cache`. |
| **4. Vector Store** | Persistance dans ChromaDB. La base est reconstruite à chaque exécution (l'ancienne est supprimée). |
| **5. Récupération hybride** | BM25 (30%) + similarité dense (70%) fusionnés par Reciprocal Rank Fusion. Reranking optionnel avec `BAAI/bge-reranker-v2-m3`. |
| **6. Génération** | Appel HTTP à un modèle Ollama local (ex. `mistral:7b-instruct`).|

---

## 📁 Structure du projet

```
.
├── app/
│   └── main.py                  # Point d'entrée principal
├── rag/
│   ├── parsing.py               # Chargement et nettoyage des documents
│   ├── chunking.py              # Découpage en chunks
│   ├── embeddings.py            # Modèle d'embeddings
│   ├── vector_store.py          # Sauvegarde dans ChromaDB
│   ├── hybride_retreiver.py     # Récupération hybride + fusion RRF
│   ├── reranker.py              # Reranker cross-encoder
│   └── generator.py            # Génération de réponse via Ollama
├── experiments/
│   └── evaluation.py            # Évaluation du pipeline RAG
├── data/
│   ├── corpus/                  # 📂 Déposer ici les documents sources
│   ├── chroma_db/               # Généré automatiquement
│   └── test_dataset.json        # [{"user_input": "...", "reference": "..."}]
├── models_cache/                # Modèles HuggingFace mis en cache (généré automatiquement)
├── Dockerfile
├── .dockerignore
├── .gitignore
└── requirements.txt
```

---

## 🧰 Prérequis

- [Docker](https://docs.docker.com/get-docker/) 
- [Ollama](https://ollama.com/) installé et en cours d'exécution sur la machine hôte

---

## 🐳 Lancement avec Docker

### 1. Démarrer Ollama sur la machine hôte

```bash
ollama pull mistral:7b-instruct
ollama serve
```

> Ollama doit écouter sur `localhost:11434`. Le conteneur y accède via `host.docker.internal`.

### 2. Préparer les données

Déposer les documents sources (`.txt`, `.pdf`, `.docx`) dans le dossier `data/corpus/`.

### 3. Construire l'image Docker

```bash
docker build -t rag_pipeline .
```

### 4. Lancer le conteneur

```bash
docker run --rm \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/models_cache:/app/models_cache" \
  --add-host=host.docker.internal:host-gateway \
  rag_pipeline
```

> Le volume `models_cache` est monté pour éviter de re-télécharger les modèles HuggingFace à chaque exécution.

---

## ⚙️ Configuration

Les principaux paramètres se trouvent dans `app/main.py` :

| Paramètre | Valeur par défaut | Description |
|---|---|---|
| `chunk_size` | `800` | Taille maximale d'un chunk (en tokens) |
| `chunk_overlap` | `100` | Chevauchement entre chunks consécutifs |
| `top_k` | `5` | Nombre de chunks retournés par la récupération |
| `rerank_top_k` | `20` | Nombre de candidats envoyés au reranker |
| `model_name` | `mistral:7b-instruct` | Modèle Ollama utilisé pour la génération |
| Modèle d'embeddings | `BAAI/bge-m3` | Défini dans `rag/embeddings.py` |
| Modèle de reranking | `BAAI/bge-reranker-v2-m3` | Défini dans `rag/reranker.py` |
| Endpoint Ollama | `http://host.docker.internal:11434` | Défini dans `rag/generator.py` — à adapter hors Docker |

---

## 📦 Dépendances principales

| Package | Rôle |
|---|---|
| `langchain` / `langchain-community` | Orchestration du pipeline |
| `langchain-chroma` | Vector store |
| `langchain-huggingface` | Modèle d'embeddings |
| `sentence-transformers` | Cross-encoder pour le reranking |
| `rank-bm25` | Récupération sparse BM25 |
| `ollama` (local) | Génération de réponses |

---

## 📝 Notes

- Le pipeline **écrase la base ChromaDB à chaque exécution**. Pour conserver une base existante, commenter la ligne `shutil.rmtree(persist_directory)` dans `rag/vector_store.py`.
- Le format attendu pour `test_dataset.json` est : `[{"user_input": "question","reference_contexts" : "Chunk qui répond à la question" ,"reference": "réponse attendue"}, ...]`