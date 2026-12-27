"""Two interchangeable embedders.

GeminiEmbedder  semantic embeddings (default when an API key is present)
HashingEmbedder offline, deterministic, lexical only; lets the project and its
                tests run with no key and no model download
"""
import os
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer

# `min_score` is the cosine similarity below which a chunk is treated as unrelated.
# The right value depends on the model, so each embedder carries its own.


class HashingEmbedder:
    name = "hashing-2048"
    min_score = 0.12

    def __init__(self):
        self._vectorizer = HashingVectorizer(
            n_features=2048, analyzer=self._terms, norm="l2", alternate_sign=False
        )

    @staticmethod
    def _terms(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        # Crude stemming so "vibrating"/"vibration" and "bearings"/"bearing" match.
        return [re.sub(r"(ations?|ating|ings?|ed|es|s)$", "", w) if len(w) > 5 else w
                for w in words if w not in ENGLISH_STOP_WORDS]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._vectorizer.transform(texts).toarray().tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class GeminiEmbedder:
    # Deliberately permissive: it only drops clearly unrelated chunks. The model's
    # `answerable` flag and the citation check are the real grounding gates.
    BATCH = 50

    def __init__(self, client=None, model: str | None = None, dimensions: int = 768):
        from google import genai

        self.min_score = float(os.getenv("RAG_MIN_SCORE", "0.3"))
        self.client = client or genai.Client()
        self.model = model or os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-2")
        self.dimensions = dimensions
        self.name = f"{self.model}-{dimensions}"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        from google.genai import types

        vectors = []
        for start in range(0, len(texts), self.BATCH):
            batch = texts[start : start + self.BATCH]
            response = self.client.models.embed_content(
                model=self.model,
                # One Content per text. A plain list of strings would be merged into ONE vector.
                contents=[types.Content(parts=[types.Part.from_text(text=t)]) for t in batch],
                config=types.EmbedContentConfig(output_dimensionality=self.dimensions),
            )
            if len(response.embeddings) != len(batch):
                raise RuntimeError(f"expected {len(batch)} embeddings, got {len(response.embeddings)}")
            vectors.extend(e.values for e in response.embeddings)
        return vectors

    # gemini-embedding-2 takes the retrieval task as a text prefix, not a parameter.
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"title: none | text: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"task: question answering | query: {text}"])[0]
