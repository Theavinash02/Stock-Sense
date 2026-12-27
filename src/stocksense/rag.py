"""Finds the supplier policy section that best matches a question.

Uses Gemini embeddings when a key is set, TF-IDF otherwise.
"""
import os
import pickle
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DOCS_DIR = Path("data/supplier_docs")
INDEX_PATH = Path("data/policy_index.pkl")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


def load_chunks(doc_dir=DOCS_DIR):
    chunks = []
    for path in sorted(Path(doc_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        supplier = title.split("—")[0].strip()
        sections = text.split("\n## ")
        for sec in sections[1:]:
            heading, body = sec.split("\n", 1)
            chunks.append({
                "supplier": supplier,
                "source": path.name,
                "section": heading.strip(),
                "text": f"{supplier}: {heading.strip()}\n{body.strip()}",
            })
    return chunks


def _normalize(m):
    m = np.asarray(m, dtype=float)
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


class PolicyIndex:
    def __init__(self, chunks, vectors, kind, vectorizer=None):
        self.chunks = chunks
        self.vectors = vectors
        self.kind = kind
        self.vectorizer = vectorizer

    @classmethod
    def build(cls, doc_dir=DOCS_DIR, kind=None):
        kind = kind or ("gemini" if _has_key() else "tfidf")
        chunks = load_chunks(doc_dir)
        texts = [c["text"] for c in chunks]
        if kind == "gemini":
            vectors = _gemini().embed_documents(texts)
            return cls(chunks, _normalize(vectors), kind)
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts)
        return cls(chunks, _normalize(vec.transform(texts).toarray()), kind, vec)

    def embed_query(self, query):
        if self.kind == "gemini":
            return _normalize([_gemini().embed_query(query)])[0]
        return _normalize(self.vectorizer.transform([query]).toarray())[0]

    def search(self, query, k=3, supplier=None):
        scores = self.vectors @ self.embed_query(query)
        order = np.argsort(-scores)
        hits = []
        for i in order:
            c = self.chunks[i]
            if supplier and c["supplier"] != supplier:
                continue
            hits.append(c)
            if len(hits) == k:
                break
        return hits

    def save(self, path=INDEX_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path=INDEX_PATH):
        with open(path, "rb") as f:
            return pickle.load(f)


def _has_key():
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))


def _gemini():
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)


_index = None


def get_index(path=INDEX_PATH):
    global _index
    if _index is None:
        _index = PolicyIndex.load(path) if Path(path).exists() else PolicyIndex.build()
    return _index
