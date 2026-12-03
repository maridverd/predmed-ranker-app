import json, re
from core import PICO, register
from .llm_clients import chat

PICO_KEYS = ("population", "intervention", "control", "outcome")


def _sentences(title, abstract):
    text = f"{str(title).rstrip('. ')}. {abstract}"
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


@register("extractor", "Heurístico (baseline, sem modelo)")
class HeuristicExtractor:
    """Baseline por palavras-chave: útil para demo rápida e como ponto de comparação.
    Trabalha por frase, então uma frase pode cair em mais de um campo (limitação do baseline)."""
    # \b...\b: palavra inteira ("men" não casa com "treatment", "control" não casa com "controlled")
    CUES = {
        "population": r"\b(patients|participants|adults|children|women|men|subjects|individuals)\b",
        "intervention": r"\b(randomi[sz]ed|received|treated|treatment|intervention|administered)\b",
        "control": r"\b(placebo|controls?|versus|compared with|usual care)\b",
        "outcome": r"\b(outcomes?|mortality|measured|endpoints?|incidence|improvement|hospitali[sz]ations?)\b",
    }

    def extract(self, title, abstract):
        sents = _sentences(title, abstract)
        out = {f: " ".join(s for s in sents if re.search(p, s, re.I)) for f, p in self.CUES.items()}
        return PICO(**out)


@register("extractor", "BioELECTRA-PICO", model_name="kamalkraj/BioELECTRA-PICO")
class BertPicoExtractor:
    """NER fine-tunado em PICO. Rótulos: Participants / Intervention / Outcome (sem Control)."""
    MAP = {"PARTICIPANTS": "population", "INTERVENTION": "intervention", "OUTCOME": "outcome"}

    def __init__(self, model_name):
        from transformers import pipeline
        self.nlp = pipeline("token-classification", model=model_name, aggregation_strategy="simple")
        labels = {l.upper().split("-")[-1] for l in self.nlp.model.config.id2label.values()}
        if not labels & set(self.MAP):
            raise ValueError(f"Rótulos {labels} não batem com o MAP.")

    CHUNK_CHARS = 1500  # ~350-400 tokens: cabe no limite de 512 do modelo

    def _chunks(self, title, abstract):
        """Agrupa frases inteiras em blocos curtos para o modelo ler o abstract todo, não só o início."""
        chunks, cur = [], ""
        for s in _sentences(title, abstract):
            if cur and len(cur) + len(s) + 1 > self.CHUNK_CHARS:
                chunks.append(cur)
                cur = ""
            cur = f"{cur} {s}".strip()
        return chunks + [cur] if cur else chunks

    def extract(self, title, abstract):
        buckets = {f: [] for f in PICO_KEYS}
        chunks = self._chunks(title, abstract)
        results = self.nlp(chunks) if chunks else []
        for ent in (e for r in results for e in r):
            field = self.MAP.get(ent["entity_group"].upper())
            word = ent["word"].replace(" ##", "").replace("##", "").strip()
            if field and word and word not in buckets[field]:
                buckets[field].append(word)
        return PICO(**{f: " ".join(v) for f, v in buckets.items()})


def _to_str(v):
    if v is None:
        return ""
    if isinstance(v, list):
        return ", ".join(str(x) for x in v if x is not None)
    return str(v)


# Um mesmo código para qualquer LLM: só muda (provider, model).
@register("extractor", "LLM - Llama 3.3 70B (Groq)", provider="groq", model="llama-3.3-70b-versatile")
@register("extractor", "LLM - Llama 3.1 8B (Groq)", provider="groq", model="llama-3.1-8b-instant")
@register("extractor", "LLM - GPT-4.1 (Azure)", provider="azure", model="gpt-4.1")
class LLMExtractor:
    PROMPT = ("Extract the PICO elements from this clinical study. Reply ONLY with JSON with keys "
              "population, intervention, control, outcome (short strings, empty if absent).\n\n"
              "Title: {t}\nAbstract: {a}")

    def __init__(self, provider, model):
        self.provider, self.model = provider, model

    def extract(self, title, abstract):
        text = chat(self.provider, self.model, self.PROMPT.format(t=title, a=abstract))
        m = re.search(r"\{.*\}", text, re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            d = {}  # resposta malformada -> PICO vazio, não derruba o lote
        if not isinstance(d, dict):  # ex.: o modelo devolveu uma lista
            d = {}
        return PICO(**{k: _to_str(d.get(k)) for k in PICO_KEYS})