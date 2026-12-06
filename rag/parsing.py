from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader
)
from langchain_core.documents import Document 
from pathlib import Path
from typing import List, Union
from pathlib import Path
from langchain.schema import Document
import unicodedata, re
from collections import Counter
    
    

# Fonction de parsing des documents
def get_loader(file_path: Union[str, Path], **kwargs) -> List[Document]:
    file_path = Path(file_path)
    
    if not file_path.exists():
       raise ValueError(f"Le chemin spécifié n'existe pas: {file_path}")
    
    if file_path.is_dir():
        return _load_directory(file_path, **kwargs)
    
    file_extension = file_path.suffix.lower()
    
    if file_extension == ".txt":
        loader = TextLoader(str(file_path), encoding="utf-8")
    elif file_extension == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif file_extension == ".docx":
        loader = Docx2txtLoader(str(file_path))
    else:
        raise ValueError(f"Format de fichier non supporté: {file_extension}")
    
    documents = loader.load()
    return documents

# Fonction de nettoyage du texte
def clean_text_full(text: str, 
                    remove_repeated_lines: bool = True,
                    clean_tables: bool = True) -> str:
    # 1. Normalisation Unicode
    text = unicodedata.normalize("NFKC", text)
    
    # 2. Typographie
    text = text.replace('\u2018', "'").replace('\u2019', "'")
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2013', '-').replace('\u2014', '-')
    text = text.replace('\u2026', '...')
    
    # 3. Caractères non-imprimables
    text = ''.join(c for c in text if unicodedata.category(c) != 'Cc' or c in '\n\t')
    
    # 4. Mots coupés par saut de ligne (OCR/PDF)
    text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)
    
    # 5. Artefacts de tableaux
    if clean_tables:
        text = re.sub(r'\|[\s\|]+\|', '', text)
        text = re.sub(r'^[\s\-_=]{5,}$', '', text, flags=re.MULTILINE)
    
    # 6. Numéros de page isolés
    text = re.sub(r'^\s*\d{1,3}\s*$', '', text, flags=re.MULTILINE)
    
    # 7. Numéros de section orphelins
    text = re.sub(r'^\s*(\d+\.)+\d*\s*$', '', text, flags=re.MULTILINE)
    
    # 8. Puces parasites
    text = re.sub(r'^[\u2022\u25e6\u25aa\s]+', '', text, flags=re.MULTILINE)
    
    # 9. Headers/footers répétés
    if remove_repeated_lines:
        lines = text.split('\n')
        counts = Counter(l.strip() for l in lines if len(l.strip()) > 8)
        repeated = {l for l, c in counts.items() if c >= 3}
        lines = [l for l in lines if l.strip() not in repeated]
        text = '\n'.join(lines)
    
    # 10. Espaces et sauts de ligne multiples
    text = re.sub(r' {2,}', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    return text.strip()

def get_loader_clean(file_path, **kwargs):
 
    documents = get_loader(file_path, **kwargs)
    
    cleaned = []
    for doc in documents:
        cleaned_text = clean_text_full(doc.page_content)
        cleaned.append(Document(
            page_content=cleaned_text,
            metadata=doc.metadata
        ))
    
    return cleaned

# Fonction pour charger tous les documents du corpus
def _load_directory(directory_path: Path, **kwargs) -> List[Document]:
    all_docs = []

    for p in directory_path.rglob("*"):
        if p.suffix.lower() in [".txt", ".pdf", ".docx"]:
            try:
                all_docs.extend(get_loader(p))
            except Exception as e:
                print(f"Erreur sur {p.name}: {e}")
    return all_docs

