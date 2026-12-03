"""Tipos, registro de componentes e pipeline. Nenhuma dependência de UI ou de modelo aqui."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

FIELDS = ["population", "intervention", "control", "outcome"]
LABELS = {"population": "P (Participantes)", "intervention": "I (Intervenção)",
          "control": "C (Controle)", "outcome": "O (Desfecho)"}


@dataclass
class PICO:
    population: str = ""
    intervention: str = ""
    control: str = ""
    outcome: str = ""

    def as_text(self) -> str:
        vals = {f: getattr(self, f).strip().rstrip(".") for f in FIELDS}
        return ". ".join(f"{f}: {v}" for f, v in vals.items() if v)


@dataclass
class Study:
    id: str
    title: str
    abstract: str
    pico: Optional[PICO] = None
    field_sims: Optional[dict] = None
    base_score: float = 0.0
    rerank_score: Optional[float] = None


# ---------- Registro (plugin system) ----------
# Cada etapa tem um catálogo {rótulo: (classe, parâmetros)}.
# Para adicionar um modelo: escreva a classe e use @register("etapa", "Nome na UI", **params).
REGISTRY: dict[str, dict] = {"extractor": {}, "embedder": {}, "reranker": {}}


def register(stage: str, label: str, **params):
    def deco(cls):
        REGISTRY[stage][label] = (cls, params)
        return cls
    return deco


def build(stage: str, label: str):
    cls, params = REGISTRY[stage][label]
    return cls(**params)


# ---------- Interfaces esperadas ----------
# Extractor: .extract(title, abstract) -> PICO
# Embedder : .encode(list[str]) -> np.ndarray (N, D), já normalizado
# Reranker : .score(target: PICO, studies: list[Study]) -> list[float]


# ---------- Pipeline ----------
def run_pipeline(target: PICO, studies: list[Study], extractor, embedder,
                 reranker=None, weights: dict | None = None, top_k: int = 10,
                 progress=None) -> list[Study]:
    weights = weights or {f: 1.0 for f in FIELDS}

    # 1) Extração de PICO de cada estudo
    for i, s in enumerate(studies):
        s.pico = extractor.extract(s.title, s.abstract)
        if progress:
            progress((i + 1) / len(studies))

    # 2) Similaridade semântica campo a campo (só campos preenchidos no alvo)
    fields = [f for f in FIELDS if getattr(target, f).strip() and weights.get(f, 0) > 0]
    if not fields:
        raise ValueError("Preencha ao menos um campo do PICO alvo (com peso > 0).")
    t_vecs = embedder.encode([getattr(target, f) for f in fields])

    jobs = [(i, j, getattr(s.pico, f)) for i, s in enumerate(studies)
            for j, f in enumerate(fields) if getattr(s.pico, f).strip()]
    sims = np.zeros((len(studies), len(fields)))
    if jobs:
        vecs = embedder.encode([t for _, _, t in jobs])
        for (i, j, _), v in zip(jobs, vecs):
            sims[i, j] = float(np.dot(v, t_vecs[j]))

    w = np.array([weights[f] for f in fields])
    for i, s in enumerate(studies):
        s.field_sims = {f: float(sims[i, j]) for j, f in enumerate(fields)}
        s.base_score = float(np.dot(sims[i], w) / w.sum())
    ranked = sorted(studies, key=lambda s: s.base_score, reverse=True)

    # 3) Re-ranking opcional dos top-k
    if reranker is not None:
        head, tail = ranked[:top_k], ranked[top_k:]
        for s, sc in zip(head, reranker.score(target, head)):
            s.rerank_score = float(sc)
        head.sort(key=lambda s: s.rerank_score, reverse=True)
        ranked = head + tail
    return ranked
