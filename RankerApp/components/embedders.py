import numpy as np
from core import register
from .llm_clients import embed


@register("embedder", "MiniLM (geral, rápido)", name="sentence-transformers/all-MiniLM-L6-v2")
@register("embedder", "PubMedBERT (biomédico)", name="NeuML/pubmedbert-base-embeddings")
@register("embedder", "S-PubMedBert MS-MARCO", name="pritamdeka/S-PubMedBert-MS-MARCO")
class STEmbedder:
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def encode(self, texts):
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


@register("embedder", "OpenAI text-embedding-3-small (Azure)", provider="azure")
class AzureEmbedder:
    def __init__(self, provider):
        self.provider = provider

    def encode(self, texts):
        v = np.asarray(embed(self.provider, list(texts)), dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)