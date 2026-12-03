"""Testes isolados dos componentes (sem Streamlit).
Rodar de dentro de RankerApp/:  pytest -v
Um componente específico:       pytest -v -k "MiniLM"
Ver prints:                     pytest -v -s
"""
import copy
import numpy as np
import pytest
import core
from core import PICO, Study, REGISTRY, FIELDS
import components  # noqa: F401  (registra tudo)

from components.llm_clients import available, azure_deployment
from components.extractors import HeuristicExtractor, LLMExtractor, BertPicoExtractor
from components.rerankers import LLMReranker

ABSTRACT = ("In this randomized trial, 412 adults with type 2 diabetes received once-weekly "
            "semaglutide or placebo for 40 weeks. The primary outcome was change in HbA1c.")
TARGET = PICO("adults with type 2 diabetes", "semaglutide", "placebo", "HbA1c reduction")
REL = Study("r", "Semaglutide versus placebo in type 2 diabetes", ABSTRACT)
IRR = Study("i", "CBT for adolescent depression",
            "Adolescents with depression were randomized to CBT or usual care. The outcome was depressive symptom score.")


def _skip_if_unavailable(stage, label):
    provider = REGISTRY[stage][label][1].get("provider")
    if provider and not available(provider):
        pytest.skip(f"credenciais/servidor de '{provider}' não disponíveis")


# ---------------- Extractors ----------------
@pytest.mark.parametrize("label", list(REGISTRY["extractor"]))
def test_extractor(label):
    _skip_if_unavailable("extractor", label)
    ext = core.build("extractor", label)
    pico = ext.extract(REL.title, REL.abstract)
    assert isinstance(pico, PICO)
    assert all(isinstance(getattr(pico, f), str) for f in FIELDS)
    filled = [f for f in FIELDS if getattr(pico, f).strip()]
    print(f"\n[{label}] campos preenchidos: {filled}\n{pico}")
    assert filled, "nenhum campo PICO foi extraído"


# ---------------- Embedders ----------------
@pytest.mark.parametrize("label", list(REGISTRY["embedder"]))
def test_embedder(label):
    _skip_if_unavailable("embedder", label)
    emb = core.build("embedder", label)
    texts = ["adults with type 2 diabetes", "patients with diabetes mellitus", "adolescent depression therapy"]
    v = np.asarray(emb.encode(texts))
    assert v.ndim == 2 and v.shape[0] == 3
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-3), "vetores devem ser normalizados"
    # sanidade semântica: frases parecidas > frases distintas
    assert v[0] @ v[1] > v[0] @ v[2]


# ---------------- Rerankers ----------------
@pytest.mark.parametrize("label", [l for l in REGISTRY["reranker"] if l != "Nenhum"])
def test_reranker(label):
    _skip_if_unavailable("reranker", label)
    rr = core.build("reranker", label)
    scores = rr.score(TARGET, [REL, IRR])
    print(f"\n[{label}] relevante={scores[0]:.3f} irrelevante={scores[1]:.3f}")
    assert len(scores) == 2 and all(isinstance(s, float) for s in scores)
    assert scores[0] > scores[1], "estudo relevante deveria pontuar mais"


# ---------------- Pipeline (core.py) com componentes falsos: rápido e sem downloads ----------------
def test_pipeline_with_fakes():
    class FakeExt:
        def extract(self, t, a):
            return PICO(population=t, intervention=t, control=t, outcome=t)

    class FakeEmb:  # vetor = contagem de letras a/d/m (determinístico)
        def encode(self, texts):
            v = np.array([[s.lower().count(c) for c in "adm"] + [1] for s in texts], float)
            return v / np.linalg.norm(v, axis=1, keepdims=True)

    # cópias: run_pipeline altera os Study, e REL/IRR são usados por outros testes
    out = core.run_pipeline(TARGET, copy.deepcopy([IRR, REL]), FakeExt(), FakeEmb(), reranker=None)
    assert len(out) == 2 and out[0].base_score >= out[1].base_score
    assert REL.pico is None and IRR.pico is None


# ---------------- Lógica de parsing: rápida, sem modelos nem API ----------------
def test_heuristic_whole_words():
    pico = HeuristicExtractor().extract(
        "Semaglutide in adults inadequately controlled on metformin",
        "The treatment was given weekly. Mortality was low.")
    assert "controlled" not in pico.control           # "control" não casa com "controlled"
    assert "treatment" not in pico.population          # "men" não casa com "treatment"
    assert "Mortality" in pico.outcome
    assert ".." not in pico.as_text()


@pytest.mark.parametrize("reply,expected", [
    ("8", 8.0), ("8/10", 8.0), ("Score: 7.5", 7.5), ("Based on PICO 2, I'd give 8", 8.0),
    ("I cannot rate this", LLMReranker.FAILED), ("42", LLMReranker.FAILED),
])
def test_llm_reranker_parse(reply, expected):
    assert LLMReranker.parse(reply) == expected


@pytest.mark.parametrize("reply", [
    '[{"population": "adults"}]', '["a", "b"]', "not json", '{"population": null, "outcome": 0}',
])
def test_llm_extractor_bad_replies(monkeypatch, reply):
    monkeypatch.setattr("components.extractors.chat", lambda *a, **k: reply)
    pico = LLMExtractor("groq", "x").extract("t", "a")
    assert all(isinstance(getattr(pico, f), str) for f in FIELDS)


def test_llm_extractor_keeps_zero(monkeypatch):
    monkeypatch.setattr("components.extractors.chat", lambda *a, **k: '{"outcome": 0}')
    assert LLMExtractor("groq", "x").extract("t", "a").outcome == "0"


def test_azure_deployment_per_model(monkeypatch):
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "default-dep")
    monkeypatch.delenv("AZURE_OPENAI_DEPLOYMENT_GPT_4_1", raising=False)
    assert azure_deployment("gpt-4.1") == "default-dep"
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_GPT_4_1", "my-gpt41")
    assert azure_deployment("gpt-4.1") == "my-gpt41"


def test_bert_chunks_cover_whole_abstract():
    ext = BertPicoExtractor.__new__(BertPicoExtractor)  # sem carregar o modelo
    abstract = " ".join(f"Sentence number {i} about the trial." for i in range(200))
    chunks = ext._chunks("Title", abstract)
    assert len(chunks) > 1 and all(len(c) <= ext.CHUNK_CHARS for c in chunks)
    assert "Sentence number 199" in chunks[-1]