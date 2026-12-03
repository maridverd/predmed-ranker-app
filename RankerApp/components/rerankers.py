import re
from core import register
from .llm_clients import chat


def _doc(s):
    return f"{s.title}. {s.abstract}"


@register("reranker", "Nenhum")
class NoReranker:
    pass  # tratado como None pela UI


@register("reranker", "Cross-encoder (MS-MARCO MiniLM)", name="cross-encoder/ms-marco-MiniLM-L-6-v2")
class CrossEncoderReranker:
    def __init__(self, name):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name)

    def score(self, target, studies):
        return self.model.predict([(target.as_text(), _doc(s)) for s in studies]).tolist()


@register("reranker", "Bi-encoder (NeuML PubMedBERT-Base)", name="NeuML/pubmedbert-base-embeddings")
class BiEncoderReranker:
    def __init__(self, name):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def score(self, target, studies):
        t = self.model.encode([target.as_text()], normalize_embeddings=True)[0]
        d = self.model.encode([_doc(s) for s in studies], normalize_embeddings=True)
        return (d @ t).tolist()


@register("reranker", "LLM - Llama 3.3 70B (Groq, nota 0-10)", provider="groq", model="llama-3.3-70b-versatile")
@register("reranker", "LLM - GPT-4.1 (Azure, nota 0-10)", provider="azure", model="gpt-4.1")
class LLMReranker:
    FAILED = -1.0  # resposta sem nota válida: fica abaixo de qualquer nota 0-10 e é visível na tabela

    def __init__(self, provider, model):
        self.provider, self.model = provider, model

    @classmethod
    def parse(cls, text):
        """Pega a ÚLTIMA nota entre 0 e 10 ("Based on PICO 2, I'd give 8" -> 8; "8/10" -> 8)."""
        text = re.sub(r"/\s*10\b", "", text)
        nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)]
        nums = [n for n in nums if 0 <= n <= 10]
        return nums[-1] if nums else cls.FAILED

    def score(self, target, studies):
        out = []
        for s in studies:
            p = ("Rate from 0 to 10 how relevant this study is for a meta-analysis with the target PICO. "
                 f"Reply with only a number.\n\nTarget PICO: {target.as_text()}\n\nStudy: {_doc(s)}")
            out.append(self.parse(chat(self.provider, self.model, p, max_tokens=20)))
        return out